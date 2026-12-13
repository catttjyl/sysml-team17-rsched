"""Warm container pool (rsched/pool.py, RSCHED_PRESTART=1)."""

import asyncio
import json
import os
import threading

import pytest

from rsched import pool


def _ready(pool_dir, step, task, name):
    d = pool_dir / str(step) / pool._task_dir_name(task)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).touch()


def test_claim_takes_each_container_once(tmp_path):
    for i in range(3):
        _ready(tmp_path, 2, "term|hello-world", f"rsched-pool-{i}")
    _ready(tmp_path, 2, "term|other", "rsched-pool-x")
    got, lock = [], threading.Lock()

    def worker():
        name = pool.claim("term|hello-world", str(tmp_path))
        with lock:
            got.append(name)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    taken = [g for g in got if g]
    assert sorted(taken) == [f"rsched-pool-{i}" for i in range(3)]  # each once, none of the other task
    assert got.count(None) == 3


def test_claim_without_pool(tmp_path):
    assert pool.claim("term|x", str(tmp_path / "missing")) is None


def test_claim_prefers_older_step(tmp_path):
    _ready(tmp_path, 10, "term|a", "new")
    _ready(tmp_path, 9, "term|a", "old")
    assert pool.claim("term|a", str(tmp_path)) == "old"  # numeric order, not "10" < "9"


def test_step_watcher_counts_groups(tmp_path):
    own = tmp_path / "pool.jsonl"
    own.write_text(json.dumps({"ev": "rollout_start", "uid": "ignored", "task": "x"}) + "\n")
    w = pool.StepWatcher(str(tmp_path), batch=2, own_file=str(own))
    f = tmp_path / "worker.jsonl"

    def start(uid, task):
        with open(f, "a") as fh:
            fh.write(json.dumps({"ev": "rollout_start", "uid": uid, "task": task}) + "\n")

    assert w.poll() == []
    start("g1", "a"), start("g1", "a")  # siblings share a uid
    assert w.poll() == [(1, ["a"])]
    start("g2", "b")
    assert w.poll() == []  # second group of step 1
    start("g3", "c")
    with open(f, "a") as fh:
        fh.write('{"ev": "rollout_st')  # half-written line is left for the next poll
    assert w.poll() == [(2, ["c"])]
    with open(f, "a") as fh:
        fh.write('art", "uid": "g4", "task": "d"}\n')
    assert w.poll() == []
    assert w.uids == ["g1", "g2", "g3", "g4"]


def test_sandbox_takes_pooled_container(tmp_path, monkeypatch):
    pytest.importorskip("tvclient")
    from rsched.workloads import terminal_podman as tp

    _ready(tmp_path, 1, "term|hello-world", "rsched-pool-abc")
    monkeypatch.setattr(pool, "POOL_DIR", str(tmp_path))
    monkeypatch.setattr(tp, "PRESTART", True)
    monkeypatch.setattr(pool.claim, "__defaults__", (str(tmp_path),))
    started = []

    async def fake_start(image, prefix=tp.CONTAINER_PREFIX):
        started.append(image)
        return "rsched-fresh"

    monkeypatch.setattr(tp, "start_container", fake_start)
    monkeypatch.setattr(tp, "get_task", lambda name: type("T", (), {"image": "img"})())

    async def go():
        a = tp.PodmanSandbox(task_name="term|hello-world")
        await a.start()
        b = tp.PodmanSandbox(task_name="term|hello-world")
        await b.start()  # pool is empty now
        c = tp.PodmanSandbox(task_name="term|hello-world", env_id="localhost/rsched-snap:1")
        await c.start()  # a fork never uses the pool
        return a, b, c

    a, b, c = asyncio.run(go())
    assert (a.env_id, a.pooled) == ("rsched-pool-abc", True)
    assert (b.env_id, b.pooled) == ("rsched-fresh", False)
    assert started == ["img", "localhost/rsched-snap:1"]
    assert not c.pooled


def test_miss_gate_turns_off_after_consecutive_misses():
    g = pool.MissGate(limit=2)
    assert g.update(False) is False  # one miss
    assert g.update(True) is False  # a match resets the count
    assert g.update(False) is False
    assert g.update(False) is True and g.off  # second miss in a row
    assert g.update(False) is False and g.off  # reported once


def test_overlong_rows_counts_template_and_tools(monkeypatch):
    import sys
    import types

    class Tok:  # one token per character of the rendered prompt
        def apply_chat_template(self, msgs, add_generation_prompt, tools=None):
            text = "".join(m["content"] for m in msgs) + ("T" * 5 if tools else "") + "G"
            return list(text)

    fake = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _: Tok()))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    prompts = [[{"content": "a" * 3}], [{"content": "b" * 8}], [{"content": "c" * 5}]]
    assert pool.overlong_rows(prompts, "m", max_len=8) == [1]  # 4, 9, 6 tokens
    assert pool.overlong_rows(prompts, "m", max_len=10, tools=[{"x": 1}]) == [1, 2]  # 9, 14, 11


def test_tool_schemas_reads_config(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schemas = pool.tool_schemas(os.path.join(root, "configs", "terminal_tools.yaml"))
    assert [s["function"]["name"] for s in schemas] == ["bash"]
    assert pool.tool_schemas(None) is None


def test_predict_steps_skips_dropped_rows(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("torchdata")
    path = tmp_path / "train.parquet"
    pd.DataFrame({"extra_info": [{"tvcache_task_id": f"t{i}"} for i in range(9)]}).to_parquet(path)
    full = pool.predict_steps(str(path), batch=2, steps=8)
    dropped = pool.predict_steps(str(path), batch=2, steps=8, drop=frozenset({4}))
    assert all("t4" not in s for s in dropped)
    assert dropped != full  # one dropped row changes the order of every epoch
