"""One row per run directory: reuse, timing misses, test reuse, step time, GPU use,
and the test-time data behind the idle timeout (D) and prestaged uv (F).

    python scripts/summarize_runs.py results/phase1_3b_tb-easy/*_3b_tb-easy > table.md
"""

from __future__ import annotations

import csv
import glob
import json
import os
import statistics
import sys


def load(run_dir: str) -> list[dict]:
    ev = []
    for path in glob.glob(os.path.join(run_dir, "timeline", "*.jsonl")):
        with open(path) as fh:
            for line in fh:
                try:
                    ev.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return ev


def node_settings(run_dir: str) -> str:
    try:
        with open(os.path.join(run_dir, "node.txt")) as fh:
            return fh.read().strip().splitlines()[-1]
    except OSError:
        return ""


POLICY_NAMES = {"default": "Baseline", "hold:10+test:inf": "Hold", "scout:10": "Scout"}


def config_label(policy: str, settings: str) -> str:
    """Full name of a run's configuration: the scheduling policy, then every
    system change that is on, e.g. "Hold + 4 parallel starts + warm pool"."""
    kv = dict(x.split("=", 1) for x in settings.split() if "=" in x)
    parts = [POLICY_NAMES.get(policy, policy)]
    if kv.get("RSCHED_START_SLOTS", "1") not in ("", "1"):
        parts.append(f"{kv['RSCHED_START_SLOTS']} parallel starts")
    if kv.get("RSCHED_CMD_TIMEOUT", "600") not in ("", "600"):
        parts.append(f"{kv['RSCHED_CMD_TIMEOUT']} s cmd limit")
    if kv.get("RSCHED_PRESTART", "0") not in ("", "0"):
        parts.append("warm pool")
    if kv.get("RSCHED_IDLE_TIMEOUT_TEST", "0") not in ("", "0"):
        parts.append(f"{kv['RSCHED_IDLE_TIMEOUT_TEST']} s idle test stop")
    if kv.get("RSCHED_PRESTAGED_UV"):
        parts.append("prestaged test tools")
    return " + ".join(parts)


def step_times(ev: list[dict]) -> list[float]:
    """Wall time of each step: groups (uids) in start order, `batch` groups per step."""
    starts = sorted((e["t"], e["uid"]) for e in ev if e["ev"] == "rollout_start")
    ends: dict[str, float] = {}
    for e in ev:
        if e["ev"] == "rollout_end":
            ends[e["uid"]] = max(ends.get(e["uid"], 0), e["t"])
    order, first = [], {}
    for t, uid in starts:
        if uid not in first:
            first[uid] = t
            order.append(uid)
    batch = 4
    out = []
    for i in range(0, len(order) - batch + 1, batch):
        g = order[i : i + batch]
        out.append(max(ends.get(u, first[u]) for u in g) - min(first[u] for u in g))
    return out


def gpu_busy(run_dir: str) -> float | None:
    """Mean GPU utilization (%) over all GPUs, from the first sample with any
    use (the model loaded) to the end of gpu.csv."""
    path = os.path.join(run_dir, "gpu.csv")
    if not os.path.exists(path):
        return None
    vals = []
    with open(path) as fh:
        for row in csv.reader(fh):
            try:
                vals.append(float(row[2]))
            except (ValueError, IndexError):
                continue
    first = next((i for i, v in enumerate(vals) if v > 0), None)
    return statistics.mean(vals[first:]) if first is not None else None


def summarize(run_dir: str) -> dict:
    ev = load(run_dir)
    tools = [e for e in ev if e["ev"] == "tool"]
    with open(os.path.join(run_dir, "report.json")) as fh:
        rep = json.load(fh)
    term = rep.get("terminal", {})
    cls = term.get("classes", {})
    tests = [e for e in ev if e["ev"] == "exec_output" and e.get("kind") == "test"]
    scores = [e for e in ev if e["ev"] == "score"]
    rs = [e for e in ev if e["ev"] == "rollout_start"]
    re_ = [e for e in ev if e["ev"] == "rollout_end"]
    t0 = min(e["t"] for e in rs)
    t1 = max(e["t"] for e in re_)
    steps = step_times(ev)
    with_stages = [e for e in tests if "setup_s" in e]
    test_wall = sum(e["wall_s"] for e in tests)
    pool_steps = [e for e in ev if e["ev"] == "pool_step"]
    pooled = [e for e in tools if e.get("sandbox_pooled") is not None]
    return {
        "run": os.path.basename(run_dir.rstrip("/")).split("_")[0].rstrip("i"),
        "settings": node_settings(run_dir),
        "policy": rs[0].get("policy", ""),
        "config": config_label(rs[0].get("policy", ""), node_settings(run_dir)),
        "rollouts": len(re_),
        "steps": len(steps),
        "tool_calls": term.get("tool_calls", len(tools)),
        "tool_hit": cls.get("hit", 0),
        "tool_hit_rate": term.get("hit_rate"),
        "timing_miss": cls.get("timing", 0),
        "timing_miss_rate": term.get("timing_miss_rate"),
        "tool_upper_bound": term.get("upper_bound_hit_rate"),
        "tests_run": len(tests),
        "test_hit_rate": 1 - len(tests) / len(scores) if scores else None,
        "test_holds": sum(1 for e in scores if e.get("hold") not in (None, "none")),
        "test_seconds": test_wall,
        "test_timeouts": sum(1 for e in tests if e.get("timed_out")),
        "test_idle_killed": sum(1 for e in tests if e.get("idle_killed")),
        "test_setup_share": (sum(e["setup_s"] for e in with_stages) / sum(e["wall_s"] for e in with_stages))
        if with_stages
        else None,
        "test_setup_median_s": statistics.median(e["setup_s"] for e in with_stages) if with_stages else None,
        "tool_seconds": term.get("tool_seconds_total"),
        "timing_miss_seconds": term.get("tool_seconds_by_class", {}).get("timing"),
        "mean_reward": rep.get("mean_reward"),
        "train_minutes": (t1 - t0) / 60,
        "mean_step_s": statistics.mean(steps) if steps else None,
        "max_step_s": max(steps) if steps else None,
        "gpu_util_mean_pct": gpu_busy(run_dir),
        "pool_steps_matched": f"{sum(e['match'] for e in pool_steps)}/{len(pool_steps)}" if pool_steps else "",
        "sandbox_starts_pooled": f"{sum(bool(e['sandbox_pooled']) for e in pooled)}/{len(pooled)}" if pool_steps else "",
    }


def pct(x):
    return "" if x is None else f"{100 * x:.1f}%"


def num(x, d=0):
    return "" if x is None else f"{x:.{d}f}"


def main() -> None:
    rows = [summarize(d) for d in sys.argv[1:]]
    print(
        "| run | configuration | tool hit rate | timing misses | tests run / 640 | test hit rate | test time (s) |"
        " test timeouts | setup share of test | train time (min) | mean step (s) | max step (s) |"
        " GPU util | reward | warm pool |"
    )
    print("|" + "---|" * 15)
    for r in rows:
        print(
            f"| {r['run']} | {r['config']} | {pct(r['tool_hit_rate'])} ({r['tool_hit']}/{r['tool_calls']}) |"
            f" {r['timing_miss']} | {r['tests_run']} | {pct(r['test_hit_rate'])} | {num(r['test_seconds'])} |"
            f" {r['test_timeouts']} | {pct(r['test_setup_share'])} | {num(r['train_minutes'], 1)} |"
            f" {num(r['mean_step_s'])} | {num(r['max_step_s'])} | {num(r['gpu_util_mean_pct'], 1)}% |"
            f" {num(r['mean_reward'], 3)} | {r['sandbox_starts_pooled']} |"
        )
    json.dump(rows, sys.stderr, indent=1)


if __name__ == "__main__":
    main()
