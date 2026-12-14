"""Output timing recorded by run_argv (the data for an idle-output timeout).
Needs tvclient (imported by rsched.workloads), not podman."""

import asyncio

import pytest

pytest.importorskip("tvclient")


def test_progress_records_longest_silence():
    from rsched.workloads.terminal import run_argv

    p: dict = {}
    code, out = asyncio.run(run_argv(["bash", "-c", "echo a; sleep 2; echo b; sleep 1"], 10, progress=p, poll_s=0.1))
    assert code == 0 and out.split() == ["a", "b"]
    assert p["first_output_s"] < 0.5
    assert 1.8 <= p["max_silence_s"] <= 2.6  # the 2 s sleep between outputs
    assert 0.8 <= p["trailing_silence_s"] <= 1.5
    assert p["out_bytes"] == 4


def test_progress_on_timeout():
    from rsched.workloads.terminal import run_argv

    p: dict = {}
    code, out = asyncio.run(run_argv(["bash", "-c", "echo a; sleep 30"], 1.5, progress=p, poll_s=0.1))
    assert code == -9
    assert 1.3 <= p["max_silence_s"] <= 2.0 and p["wall_s"] >= 1.5


def test_idle_timeout_stops_silent_command():
    from rsched.workloads.terminal import run_argv

    p: dict = {}
    code, _ = asyncio.run(
        run_argv(["bash", "-c", "echo a; sleep 30"], 20, progress=p, poll_s=0.1, idle_timeout=1.0)
    )
    assert code == -9 and p["idle_killed"]
    assert p["wall_s"] < 2.0  # long before the 20 s timeout


def test_idle_timeout_spares_steady_output():
    from rsched.workloads.terminal import run_argv

    p: dict = {}
    code, out = asyncio.run(
        run_argv(["bash", "-c", "for i in 1 2 3 4; do echo $i; sleep 0.5; done"], 20, progress=p, poll_s=0.1,
                 idle_timeout=1.0)
    )  # fmt: skip
    assert code == 0 and out.split() == ["1", "2", "3", "4"]  # 2 s in all, never 1 s silent
    assert "idle_killed" not in p


def test_traced_test_stages():
    """bash -x with a timestamped PS4 splits a test script into setup and pytest."""
    import time

    from rsched.workloads.terminal import run_argv
    from rsched.workloads.terminal_podman import TRACE_PS4, test_stages

    script = "sleep 1; echo installing; echo pytest /tests/test_outputs.py -rA; sleep 0.5"
    t0 = time.time()
    code, out = asyncio.run(run_argv(["env", f"PS4={TRACE_PS4}", "bash", "-x", "-c", script], 10))
    st = test_stages(out, t0, time.time())
    assert code == 0
    assert 0.9 <= st["setup_s"] <= 1.6 and 0.4 <= st["pytest_s"] <= 1.0
    assert test_stages("no trace here", t0, t0 + 1) == {}


def test_traced_script_times_setup(tmp_path):
    pytest.importorskip("tvclient")
    import subprocess
    import time

    from rsched.workloads import terminal_podman as tp

    src = tmp_path / "run-tests.sh"
    src.write_text('#!/bin/bash\nsleep 0.3\necho "pytest $TEST_DIR/test_outputs.py" > /dev/null\nsleep 0.2\n')
    traced = tp.traced_script(str(src))
    try:
        t0 = time.time()
        # env -i: PS4 must come from the script itself, as it does for root
        out = subprocess.run(["env", "-i", "bash", traced], capture_output=True, text=True).stderr
        stages = tp.test_stages(out, t0, time.time())
    finally:
        import os

        os.unlink(traced)
    assert 0.25 < stages["setup_s"] < 1.0
    assert 0.15 < stages["pytest_s"] < 1.0


BOILERPLATE = """#!/bin/bash
# Install curl
apt-get update
apt-get install -y curl

# Install uv
curl -LsSf https://astral.sh/uv/0.7.13/install.sh | sh

source $HOME/.local/bin/env

uv venv .tbench-testing
source .tbench-testing/bin/activate
uv pip install pytest==8.4.1
uv run pytest $TEST_DIR/test_outputs.py -rA
"""


def test_prestaged_body_drops_tool_setup():
    from rsched.workloads.terminal_podman import PRESTAGED_BIN, prestaged_body

    out = prestaged_body(BOILERPLATE)
    assert out.startswith("#!/bin/bash\nexport PATH=\"" + PRESTAGED_BIN)
    code = "\n".join(line for line in out.splitlines() if not line.startswith("#"))
    for gone in ("apt-get", "curl", "astral.sh", "local/bin/env"):
        assert gone not in code
    for kept in ("uv venv .tbench-testing", "uv pip install pytest==8.4.1", "uv run pytest $TEST_DIR/test_outputs.py"):
        assert kept in out


def test_prestaged_body_keeps_curl_when_used():
    from rsched.workloads.terminal_podman import prestaged_body

    out = prestaged_body(BOILERPLATE, tests_text="subprocess.run(['curl', 'localhost:8000'])")
    assert "apt-get update" in out and "apt-get install -y curl" in out and "astral.sh" not in out
    extra = BOILERPLATE.replace("apt-get install -y curl", "apt-get install -y curl jq")
    out = prestaged_body(extra)
    assert "apt-get update" in out and "jq" in out  # other apt packages still need the update


def test_prestaged_body_leaves_other_scripts():
    from rsched.workloads.terminal_podman import prestaged_body

    assert prestaged_body("#!/bin/bash\npip install pytest\npytest /tests/test_outputs.py\n") is None
