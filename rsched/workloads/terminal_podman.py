"""Container sandbox for Terminal-Bench 1 tasks, using podman-hpc.

Set RSCHED_SANDBOX_BACKEND=podman to use it. A sandbox's env_id is either:
  * a live container, named rsched-<id>
  * a snapshot image, localhost/rsched-snap:<id>, made by fork()

Images must be in the node's writable storage. On Perlmutter, `commit` fails for
containers started from migrated (squashed) images, so jobs load saved images
with scripts/tbench_images.py instead.

Forks keep files, the working directory and exported variables, but not running
processes, because `commit` only saves the filesystem.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import os
import random
import re
import time
import uuid
from typing import Optional

from tvclient import Sandbox, TestToolCall, ToolCall

from rsched.workloads.terminal import (
    BashToolCall,
    CMD_TIMEOUT_S,
    format_result,
    get_task,
    run_argv,
    truncate_output,
)

PODMAN = "podman-hpc"
CONTAINER_PREFIX = "rsched-"
SNAPSHOT_REPO = "localhost/rsched-snap"
TEST_DIR = "/tests"  # CONTAINER_TEST_DIR in the Terminal-Bench 1 harness
STATE_FILE = "/var/tmp/.rsched_shell_state"
PODMAN_TIMEOUT_S = 300.0
# Concurrent `run` calls can fail with "pasta failed ... netlink: Unexpected
# sequence number", so starts on a node go one at a time, across all workers.
# Always under /tmp: a shared lock can't depend on each process's TMPDIR.
START_LOCK = f"/tmp/rsched-podman-start-{os.getuid()}.lock"
# RSCHED_START_SLOTS=K lets K starts run at once (K lock files instead of one).
# The simulator's ``start_slots`` models this. Pasta failures are retried below.
START_SLOTS = max(1, int(os.environ.get("RSCHED_START_SLOTS", "1")))
# Log how each command's output arrived (an ``exec_output`` timeline event): the
# longest silence decides whether an idle-output timeout would cut real work.
LOG_OUTPUT_GAPS = os.environ.get("RSCHED_LOG_OUTPUT_GAPS", "1") != "0"
# RSCHED_TRACE_TESTS=1 runs run-tests.sh under `bash -x` with a timestamp on each
# line, and logs how long its setup (installing curl, uv and pytest) takes before
# pytest starts: the data for pre-installing test dependencies.
TRACE_TESTS = os.environ.get("RSCHED_TRACE_TESTS", "0") != "0"
# Idle-output timeout: stop a command (cmd) or run-tests.sh (test) once its output
# has not grown for this many seconds; 0 turns it off. Phase-1 data: no test that
# was silent for over 30 s passed. A command's output goes through SHELL_WRAPPER's
# `head`, which buffers it until the command ends, so for commands silence is
# about the whole run time and this acts as a wall-clock limit instead.
IDLE_TIMEOUT = {
    "cmd": float(os.environ.get("RSCHED_IDLE_TIMEOUT_CMD", "0")),
    "test": float(os.environ.get("RSCHED_IDLE_TIMEOUT_TEST", "0")),
}
# RSCHED_PRESTART=1: take a container from the warm pool (rsched/pool.py) if one is ready.
PRESTART = os.environ.get("RSCHED_PRESTART", "0") != "0"
TRACE_PS4 = "+ $(date +%s.%N) "


# RSCHED_PRESTAGED_UV=<dir with uv and uvx>: skip the test script's tool setup
# (apt-get update, apt-get install curl, the uv installer: ~10 s of a ~12 s
# test) and copy these binaries in instead. Same uv version as the installer
# (0.7.13); the venv and pytest are still made by the script.
PRESTAGED_UV = os.environ.get("RSCHED_PRESTAGED_UV", "")
PRESTAGED_BIN = "/tests/.rsched-bin"
_UV_INSTALL = re.compile(r"^\s*curl [^\n]*astral\.sh/uv/[^\n]*\|\s*sh\s*$", re.MULTILINE)
_UV_ENV = re.compile(r"^\s*(source|\.) \$HOME/\.local/bin/env\s*$", re.MULTILINE)
_APT_UPDATE = re.compile(r"^\s*apt-get update[^\n]*$", re.MULTILINE)
_APT_CURL = re.compile(r"^\s*apt-get install -y curl\s*$", re.MULTILINE)


def prestaged_body(body: str, tests_text: str = "") -> Optional[str]:
    """``body`` without its uv setup, using PRESTAGED_BIN instead, or None if it
    does not install uv the standard way. curl is still installed if the script
    or the tests (``tests_text``) use it for anything else, and apt-get update
    is kept if anything else is installed with apt."""
    if not (_UV_INSTALL.search(body) and _UV_ENV.search(body)):
        return None
    out = _UV_ENV.sub("", _UV_INSTALL.sub("", body))
    code = re.sub(r"^\s*#.*$", "", out, flags=re.MULTILINE)  # what runs, without comments
    if "curl" not in _APT_CURL.sub("", code) and "curl" not in tests_text:
        out = _APT_CURL.sub("", out)
        code = _APT_CURL.sub("", code)
    if "apt-get install" not in code and "apt install" not in code:
        out = _APT_UPDATE.sub("", out)
    lines = out.split("\n")
    at = 1 if lines and lines[0].startswith("#!") else 0  # keep the shebang first
    lines.insert(at, f'export PATH="{PRESTAGED_BIN}:$PATH"  # rsched: uv copied in, not installed')
    return "\n".join(lines)


def traced_body(body: str) -> str:
    """``body`` tracing itself with timestamps. PS4 is set in the script, not the
    environment: bash ignores an inherited PS4 when run as root, which the tests are."""
    return f"PS4='{TRACE_PS4}'\nset -x\n{body}"


def traced_script(path: str) -> str:
    """A temp copy of ``path`` that traces itself (see ``traced_body``)."""
    with open(path) as fh:
        return _temp_script(traced_body(fh.read()))


def _temp_script(body: str) -> str:
    import tempfile

    fd, out = tempfile.mkstemp(prefix="rsched-run-tests-", suffix=".sh")
    with os.fdopen(fd, "w") as fh:
        fh.write(body)
    return out


def _tests_text(tests_dir: str) -> str:
    """All text in the task's tests/ dir, to see whether the tests use curl."""
    parts = []
    for root, _, files in os.walk(tests_dir):
        for name in files:
            try:
                with open(os.path.join(root, name), errors="replace") as fh:
                    parts.append(fh.read(1_000_000))
            except OSError:
                pass
    return "\n".join(parts)


_TRACE_LINE = re.compile(r"^\++ (\d+\.\d+) (.*)$", re.MULTILINE)


def test_stages(out: str, t_start: float, t_end: float) -> dict:
    """Split a traced run-tests.sh into setup (until the pytest run on the task's
    tests starts) and pytest. Empty if the trace has no pytest line."""
    for m in _TRACE_LINE.finditer(out):
        if "pytest" in m.group(2) and "test_outputs" in m.group(2):
            ts = float(m.group(1))
            return {"setup_s": ts - t_start, "pytest_s": t_end - ts}
    return {}
START_ATTEMPTS = 3
MAX_EXEC_OUTPUT_BYTES = 10_000_000  # far above what's kept: see MAX_OUTPUT_CHARS in terminal.py
# Extra time for podman itself, on top of the timeout enforced inside the container.
EXEC_GRACE_S = 30.0
TIMED_OUT = "Failed to execute: command timed out"

# Each call is a new bash process, so restore the previous call's working
# directory and exports, and save them again on exit. The file is inside the
# container, so `commit` carries it into forks.
#
# Output goes through `head -c`, so a command that prints forever (like `yes`)
# gets SIGPIPE at the cap. Otherwise it fills run_argv's temp file, which is in
# memory-backed /tmp, at about 0.8 GB/s. On exit, give head a moment to pass on
# the last output, without waiting for background jobs that still hold the pipe.
SHELL_WRAPPER = f"""
if [ -f {STATE_FILE} ]; then . {STATE_FILE} >/dev/null 2>&1; fi
exec > >(head -c {MAX_EXEC_OUTPUT_BYTES}) 2>&1
_rsched_head=$!
trap '_rsched_rc=$?; {{ export -p; printf "cd %q\\n" "$PWD"; }} > {STATE_FILE} 2>/dev/null; exec >&- 2>&-; for _rsched_i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do kill -0 "$_rsched_head" 2>/dev/null || break; sleep 0.01; done; exit $_rsched_rc' EXIT
_rsched_cmd=$1
shift
eval "$_rsched_cmd"
"""

_PYTEST_FAILED = {"FAILED", "XPASS", "ERROR"}


def pytest_passed(output: str) -> bool:
    """Same rule as the Terminal-Bench 1 harness: read pytest's short summary,
    and pass only if no listed test failed. No summary counts as a failure."""
    parts = re.split(r"=+\s*short test summary info\s*=+", output, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) < 2:
        return False
    for line in parts[1].splitlines():
        words = line.split(maxsplit=1)
        if len(words) < 2:
            continue
        status = words[0].strip().strip(":")
        if status in _PYTEST_FAILED:
            return False
    return True


async def podman(*args: str, timeout: float = PODMAN_TIMEOUT_S, prefix: tuple[str, ...] = ()) -> str:
    code, out = await run_argv([*prefix, PODMAN, *args], timeout)
    if code != 0:
        raise RuntimeError(f"{PODMAN} {args[0]} failed (exit {code}): {out[-1000:]}")
    return out


@contextlib.asynccontextmanager
async def start_slot(slots: int = START_SLOTS, poll_s: float = 0.05):
    """Hold one of ``slots`` node-wide start locks (slots > 1 only). Polls without
    blocking the event loop. The lock fd is close-on-exec, so podman's detached
    helpers don't inherit it."""
    paths = [f"{START_LOCK}.{i}" for i in range(slots)]
    while True:
        first = random.randrange(slots)
        for path in paths[first:] + paths[:first]:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            try:
                yield path
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            return
        await asyncio.sleep(poll_s)


async def _podman_run(*args: str) -> str:
    """``podman run`` behind the start lock: one flock (the default) or one of
    RSCHED_START_SLOTS slots."""
    if START_SLOTS == 1:
        # -o: don't pass the lock to podman's detached helpers, which would
        # keep it held for the container's whole life.
        return await podman(*args, prefix=("flock", "-o", START_LOCK))
    async with start_slot():
        return await podman(*args)


def _log_output(kind: str, task: str, label: str, t_start: float, code: int, progress: dict) -> None:
    """One ``exec_output`` timeline event per command or test. Never raises."""
    try:
        from rsched.timeline import get_timeline

        get_timeline().log(
            "exec_output", kind=kind, task=task, command=label[:300], t_start=t_start, code=code,
            timed_out=code in (-9, 124, 137), **progress,
        )  # fmt: skip
    except Exception:
        pass


async def start_container(image: str, prefix: str = CONTAINER_PREFIX) -> str:
    """Start a detached ``sleep infinity`` container behind the start lock; returns its name."""
    for attempt in range(1, START_ATTEMPTS + 1):
        name = prefix + uuid.uuid4().hex[:16]
        try:
            await _podman_run(
                "run", "-d", "--name", name, "--entrypoint=", "--pull=never", "--stop-timeout=0",
                "--env", f"TEST_DIR={TEST_DIR}", "--env", "TERM=dumb",
                image, "sleep", "infinity",
            )  # fmt: skip
            return name
        except RuntimeError as e:
            # The lock doesn't prevent every pasta failure. They're quick and
            # transient, but leave a container behind that holds the name.
            if "pasta failed" not in str(e) or attempt == START_ATTEMPTS:
                raise
            await run_argv([PODMAN, "rm", "-f", name], PODMAN_TIMEOUT_S)
            await asyncio.sleep(attempt)
    raise AssertionError("unreachable")


class PodmanSandbox(Sandbox):
    async def start(self) -> None:
        t0 = time.time()
        self.pooled = False
        if not self.env_id and PRESTART:  # a fresh sandbox (not a fork): try the warm pool
            from rsched.pool import claim

            name = claim(self.task_name)
            if name is not None:
                self.pooled = True
                self.start_seconds = time.time() - t0
                self.env_id = name
                return
        image = self.env_id or get_task(self.task_name).image
        name = await start_container(image)
        self.start_seconds = time.time() - t0  # includes waiting for the lock
        self.env_id = name

    async def fork(self) -> "PodmanSandbox":
        snapshot = f"{SNAPSHOT_REPO}:{uuid.uuid4().hex[:16]}"
        await podman("commit", self.env_id, snapshot)
        return PodmanSandbox(task_name=self.task_name, env_id=snapshot)

    async def run_command(self, command: str, timeout: float = CMD_TIMEOUT_S) -> tuple[int, str]:
        """Run in the shared shell state. Returns (exit code, output); a timeout returns code -9."""
        code, out = await self._exec(timeout, "bash", "-c", SHELL_WRAPPER, "rsched", command, kind="cmd", label=command)
        if code in (-9, 124, 137):
            return -9, TIMED_OUT
        return code, out

    async def copy_in(self, source: str, dest: str) -> None:
        await podman("cp", source, f"{self.env_id}:{dest}")

    async def execute(self, tool_call: ToolCall) -> str:
        if isinstance(tool_call, TestToolCall):
            return await self._run_tests()
        assert isinstance(tool_call, BashToolCall)
        code, out = await self.run_command(tool_call.command)
        if code == -9:
            return out
        return format_result(code, truncate_output(out))

    async def stop(self) -> None:
        if not self.env_id:
            return
        if self.env_id.startswith(SNAPSHOT_REPO):
            await podman("rmi", self.env_id)
        else:
            await podman("rm", "-f", self.env_id)

    async def _exec(
        self, timeout: float, *argv: str, user: Optional[str] = None, kind: str = "", label: str = ""
    ) -> tuple[int, str]:
        # `timeout` runs inside the container, because killing podman exec on
        # the host would leave the command running.
        user_args = ["--user", user] if user else []
        idle = IDLE_TIMEOUT.get(kind) or None
        progress: Optional[dict] = {} if (LOG_OUTPUT_GAPS or idle) and kind else None
        t_start = time.time()
        code, out = await run_argv(
            [PODMAN, "exec", *user_args, self.env_id, "timeout", "-k", "5", str(timeout), *argv],
            timeout + EXEC_GRACE_S,
            progress=progress,
            idle_timeout=idle,
        )
        if progress and progress.get("idle_killed"):
            # Killing podman exec on the host leaves the command running in the
            # container; stop everything there but PID 1 (and this kill itself).
            await run_argv(
                [PODMAN, "exec", "--user", "root", self.env_id, "sh", "-c", "kill -9 -1"], PODMAN_TIMEOUT_S
            )
        if progress is not None:
            if kind == "test" and TRACE_TESTS:
                progress.update(test_stages(out, t_start, time.time()))
            _log_output(kind, self.task_name, label, t_start, code, progress)
        if code == 125:
            raise RuntimeError(f"{PODMAN} exec failed in {self.env_id}: {out[-1000:]}")
        return code, out

    async def _run_tests(self) -> str:
        task = get_task(self.task_name)
        await podman("exec", "--user", "root", self.env_id, "mkdir", "-p", TEST_DIR)
        tests = os.path.join(task.task_dir, "tests")
        if os.path.isdir(tests):
            await self.copy_in(tests + "/.", TEST_DIR + "/")
        with open(os.path.join(task.task_dir, "run-tests.sh")) as fh:
            body = fh.read()
        prestaged = prestaged_body(body, _tests_text(tests)) if PRESTAGED_UV else None
        if prestaged is not None:
            await self.copy_in(PRESTAGED_UV, PRESTAGED_BIN)  # creates the dir
            body = prestaged
        if TRACE_TESTS:
            body = traced_body(body)
        source = _temp_script(body)
        try:
            await self.copy_in(source, f"{TEST_DIR}/run-tests.sh")
        finally:
            os.unlink(source)
        # Not in the shared shell state: the harness also runs tests in a new shell.
        script = f"{TEST_DIR}/run-tests.sh"
        argv = ("bash", script)
        code, out = await self._exec(task.test_timeout, *argv, user="root", kind="test", label="run-tests.sh")
        if code in (-9, 124, 137):
            return TIMED_OUT
        return "PASS" if pytest_passed(out) else f"FAIL (exit {code})\n{out[-2000:]}"
