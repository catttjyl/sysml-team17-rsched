"""Warm container pool for Terminal-Bench (RSCHED_PRESTART=1).

Without it, a rollout starts its podman container at its first tool call or
test, behind the node-wide start lock, so 32 rollouts that start together queue
for tens of seconds. With it, a pool process started by launch/run.sh starts one
container per rollout of the *next* step while the current step runs, and a
rollout takes a ready container instead of starting one. The simulator's
``prestart`` option models this.

How the pool knows the next step's tasks: veRL's train sampler is a torchdata
RandomSampler with ``torch.Generator()`` (data.seed is null, so the generator's
fixed default seed), and the trainer draws one permutation before each epoch
that it does not use. ``predict_steps`` replays this; the pool checks each step
it sees in the timeline against the prediction and logs a ``pool_step`` event.
veRL samples from the dataset *after* ``data.filter_overlong_prompts`` drops
prompts longer than ``data.max_prompt_length``, so one dropped row changes every
step; ``overlong_rows`` applies the same filter (pass ``--model`` and
``--max-prompt-len``). A wrong prediction only wastes starts: a rollout with no
pooled container starts its own, as before. After ``MISS_LIMIT`` wrong steps in a
row the pool stops starting containers and logs ``pool_off``.

Hand-off between processes: a ready container is an empty file
``<POOL_DIR>/<step>/<task>/<container name>``. A rollout claims it by renaming
the file to a name of its own (only one rename can succeed; two unlinks of the
same file can both succeed on macOS), then deleting it, so no lock is needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import threading
import time
from typing import Optional

POOL_DIR = os.environ.get("RSCHED_POOL_DIR") or f"/tmp/rsched-pool-{os.getuid()}"
PRESTART = os.environ.get("RSCHED_PRESTART", "0") != "0"
MISS_LIMIT = 2  # wrong step predictions in a row before the pool stops


def _task_dir_name(task: str) -> str:
    return task.replace("|", "_").replace("/", "_")


def claim(task: str, pool_dir: str = POOL_DIR) -> Optional[str]:
    """Take a ready container for ``task`` (any step), or None."""
    want = _task_dir_name(task)
    try:
        steps = sorted(os.listdir(pool_dir), key=lambda s: int(s) if s.isdigit() else 0)
    except FileNotFoundError:
        return None
    for step in steps:
        d = os.path.join(pool_dir, step, want)
        try:
            names = os.listdir(d)
        except (FileNotFoundError, NotADirectoryError):
            continue
        for name in names:
            if name.startswith("."):
                continue  # being claimed
            src = os.path.join(d, name)
            mine = os.path.join(d, f".{name}.{os.getpid()}.{threading.get_ident()}")
            try:
                os.rename(src, mine)  # only one claimer's rename finds src
            except FileNotFoundError:
                continue  # another rollout took it
            os.unlink(mine)
            return name
    return None


def tool_schemas(tools_yaml: Optional[str]) -> Optional[list[dict]]:
    """The tool schemas veRL adds to the chat template (data.tool_config_path)."""
    if not tools_yaml:
        return None
    import yaml

    with open(tools_yaml) as fh:
        return [t["tool_schema"] for t in yaml.safe_load(fh)["tools"]]


def overlong_rows(prompts: list, model: str, max_len: int, tools: Optional[list[dict]] = None) -> list[int]:
    """Rows veRL's filter_overlong_prompts drops (RLHFDataset): the chat template
    with the generation prompt, and the tool schemas if any, is over max_len tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    kw = {"tools": tools} if tools else {}
    return [i for i, p in enumerate(prompts)
            if len(tok.apply_chat_template(list(p), add_generation_prompt=True, **kw)) > max_len]  # fmt: skip


def predict_steps(train_parquet: str, batch: int, steps: int, drop: frozenset = frozenset()) -> list[list[str]]:
    """Task ids per training step, in veRL's sampling order (see module doc).
    ``drop``: row numbers veRL filters out before sampling."""
    import pandas as pd
    import torch
    from torchdata.stateful_dataloader.sampler import RandomSampler

    df = pd.read_parquet(train_parquet)
    ids = [row["tvcache_task_id"] for i, row in enumerate(df["extra_info"]) if i not in drop]
    sampler = RandomSampler(data_source=list(range(len(ids))), generator=torch.Generator())
    out: list[list[str]] = []
    while len(out) < steps:
        list(iter(sampler))  # drawn but not used by the trainer
        order = list(iter(sampler))
        for i in range(0, len(order) - batch + 1, batch):  # drop_last
            out.append([ids[j] for j in order[i : i + batch]])
    return out[:steps]


class StepWatcher:
    """Reads rollout_start events from the workers' timeline files and reports
    each new step (by counting GRPO groups: ``batch`` groups per step)."""

    def __init__(self, timeline_dir: str, batch: int, own_file: str):
        self.dir, self.batch, self.own = timeline_dir, batch, own_file
        self.offsets: dict[str, int] = {}
        self.uids: list[str] = []
        self.tasks: dict[str, str] = {}

    def poll(self) -> list[tuple[int, list[str]]]:
        """New steps since the last poll: (step number from 1, tasks seen so far)."""
        before = len(self.uids)
        try:
            names = sorted(os.listdir(self.dir))
        except FileNotFoundError:
            return []
        for name in names:
            path = os.path.join(self.dir, name)
            if not name.endswith(".jsonl") or path == self.own:
                continue
            with open(path) as fh:
                fh.seek(self.offsets.get(path, 0))
                data = fh.read()
            end = data.rfind("\n") + 1  # leave a half-written line for later
            self.offsets[path] = self.offsets.get(path, 0) + len(data[:end].encode())
            for line in data[:end].splitlines():
                if '"rollout_start"' not in line:
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                uid = e.get("uid")
                if uid and uid not in self.tasks:
                    self.uids.append(uid)
                    self.tasks[uid] = e.get("task", "")
        new = []
        for i in range(before, len(self.uids)):
            if i % self.batch == 0:
                step = i // self.batch + 1
                new.append((step, [self.tasks[u] for u in self.uids[i : i + self.batch]]))
        return new


async def _start_one(task: str, step: int, n: int, sem: asyncio.Semaphore, timeline) -> None:
    from rsched.workloads.terminal import get_task
    from rsched.workloads.terminal_podman import start_container

    d = os.path.join(POOL_DIR, str(step), _task_dir_name(task))
    os.makedirs(d, exist_ok=True)
    async with sem:
        t0 = time.time()
        try:
            name = await start_container(get_task(task).image, prefix="rsched-pool-")
        except Exception as e:  # a failed pool start only means a rollout starts its own
            timeline.log("pool_start", task=task, step=step, t_start=t0, t_end=time.time(), error=str(e)[:300])
            return
        open(os.path.join(d, name), "w").close()
        timeline.log("pool_start", task=task, step=step, t_start=t0, t_end=time.time(), container=name, n=n)


async def _remove_step(step: int, timeline) -> None:
    from rsched.workloads.terminal import run_argv
    from rsched.workloads.terminal_podman import PODMAN, PODMAN_TIMEOUT_S

    d = os.path.join(POOL_DIR, str(step))
    names = [n for _, _, files in os.walk(d) for n in files if not n.startswith(".")]
    shutil.rmtree(d, ignore_errors=True)  # first, so nobody claims what we remove
    if names:
        await run_argv([PODMAN, "rm", "-f", *names], PODMAN_TIMEOUT_S)
    timeline.log("pool_remove", step=step, unused=len(names))


async def run_pool(train_parquet: str, batch: int, n: int, steps: int, poll_s: float = 1.0,
                   model: Optional[str] = None, max_prompt_len: Optional[int] = None,
                   tools_yaml: Optional[str] = None) -> None:  # fmt: skip
    from rsched.timeline import get_timeline
    from rsched.workloads.terminal_podman import START_SLOTS

    timeline = get_timeline()
    drop = frozenset(_dropped_rows(train_parquet, model, max_prompt_len, tools_yaml, timeline))
    plan = predict_steps(train_parquet, batch, steps, drop)
    sem = asyncio.Semaphore(START_SLOTS)
    watcher = StepWatcher(os.path.dirname(timeline.path), batch, timeline.path)
    shutil.rmtree(POOL_DIR, ignore_errors=True)
    os.makedirs(POOL_DIR, exist_ok=True)
    timeline.log("pool_plan", steps=plan, batch=batch, n=n, dropped_rows=sorted(drop))
    gate = MissGate()

    def fill(step: int) -> list[asyncio.Task]:
        if step > len(plan) or gate.off:
            return []
        return [asyncio.create_task(_start_one(t, step, n, sem, timeline)) for t in plan[step - 1] for _ in range(n)]

    pending = fill(1)  # during veRL's start-up
    while True:
        for step, seen in watcher.poll():
            predicted = plan[step - 1] if step <= len(plan) else []
            match = bool(seen) and seen[0] in predicted
            timeline.log("pool_step", step=step, predicted=predicted, seen_first=seen[:1], match=match)
            if gate.update(match):
                timeline.log("pool_off", step=step, misses=MISS_LIMIT)
            if step >= 2:
                await _remove_step(step - 1, timeline)  # its rollouts are done: steps are synchronous
            pending = [p for p in pending if not p.done()] + fill(step + 1)
        await asyncio.sleep(poll_s)


class MissGate:
    """Turns the pool off after MISS_LIMIT wrong step predictions in a row."""

    def __init__(self, limit: int = MISS_LIMIT):
        self.limit, self.misses, self.off = limit, 0, False

    def update(self, match: bool) -> bool:
        """Record one step; True when this step turns the pool off."""
        self.misses = 0 if match else self.misses + 1
        if not self.off and self.misses >= self.limit:
            self.off = True
            return True
        return False


def _dropped_rows(train_parquet: str, model: Optional[str], max_len: Optional[int], tools_yaml: Optional[str],
                  timeline) -> list[int]:  # fmt: skip
    if not model or not max_len:
        return []
    import pandas as pd

    try:
        return overlong_rows(list(pd.read_parquet(train_parquet)["prompt"]), model, max_len, tool_schemas(tools_yaml))
    except Exception as e:  # no tokenizer: predict without the filter; MissGate limits the waste
        timeline.log("pool_filter_error", error=str(e)[:300])
        return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", required=True, help="train.parquet that veRL reads")
    ap.add_argument("--batch", type=int, required=True, help="prompts per step (data.train_batch_size)")
    ap.add_argument("--n", type=int, required=True, help="rollouts per prompt")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--model", help="model dir, for veRL's overlong-prompt filter")
    ap.add_argument("--max-prompt-len", type=int, help="data.max_prompt_length")
    ap.add_argument("--tools", help="tool config yaml (data.tool_config_path)")
    ap.add_argument("--print-plan", action="store_true", help="print the predicted tasks per step and exit")
    args = ap.parse_args()
    if args.print_plan:
        import pandas as pd

        prompts = list(pd.read_parquet(args.train)["prompt"])
        drop = frozenset(overlong_rows(prompts, args.model, args.max_prompt_len, tool_schemas(args.tools))
                         if args.model and args.max_prompt_len else [])  # fmt: skip
        print("dropped rows:", sorted(drop))
        for i, tasks in enumerate(predict_steps(args.train, args.batch, args.steps, drop), 1):
            print(i, " ".join(tasks))
        return
    asyncio.run(run_pool(args.train, args.batch, args.n, args.steps, model=args.model,
                         max_prompt_len=args.max_prompt_len, tools_yaml=args.tools))


if __name__ == "__main__":
    main()
