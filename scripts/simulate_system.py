"""Compare system-level changes to the rollout loop, alone and with a reuse policy.

    python scripts/simulate_system.py results/tbench_full_b4n8_qwen3B/tb-easy_cache-on \
        [--configs queue queue+slots:4 queue+prestart queue+cap:120 ...] \
        [--policies default hold:10+test:inf] [--json out.json]

A config is ``queue`` (the node's start lock, as recorded) or ``free`` (starts
cost nothing), plus any of:

* ``slots:K``   K container starts at once (B: a semaphore instead of one flock)
* ``prestart``  warm pool: start each step's containers ahead of time (A)
* ``eager``     ask for the container when the rollout starts, not at its first call
* ``cap:S``     cut tool commands at S seconds (C: a lower command timeout)
* ``nohang``    remove hung (timed-out) commands' time: the ceiling for any timeout policy

Every row is compared with the first config under the first policy (by default
``queue`` and ``default``: what our runs did), as the change in total time (sum
of step makespans) with a 95% bootstrap interval over steps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rsched.sim import Policy, load_run, simulate, summarize  # noqa: E402
from rsched.sim.engine import cap_commands  # noqa: E402
from rsched.sim.metrics import total_change_ci  # noqa: E402

DEFAULT_CONFIGS = ["queue", "queue+slots:4", "queue+prestart", "queue+cap:120",
                   "queue+prestart+cap:120", "queue+slots:4+prestart+cap:120", "free"]


def parse_config(spec: str) -> dict:
    parts = spec.split("+")
    if parts[0] not in ("queue", "free"):
        raise ValueError(f"a config starts with queue or free, not {parts[0]!r}")
    cfg = {"sandbox": parts[0], "start_slots": 1, "prestart": False, "eager": False, "cap": None, "nohang": False}
    for p in parts[1:]:
        kind, _, arg = p.partition(":")
        if kind == "slots":
            cfg["start_slots"] = int(arg)
        elif kind == "prestart" and not arg:
            cfg["prestart"] = True
        elif kind == "eager" and not arg:
            cfg["eager"] = True
        elif kind == "nohang" and not arg:
            cfg["nohang"] = True
        elif kind == "cap":
            cfg["cap"] = float(arg)
        else:
            raise ValueError(f"unknown config part {p!r}")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--policies", nargs="+", default=["default", "hold:10+test:inf"])
    ap.add_argument("--json")
    args = ap.parse_args()
    out = []
    for path in args.runs:
        run = load_run(path)
        print(f"\n### {path}\n")
        print("| config | policy | mean step s | total s | total change [95% CI] | sandbox s | exec s | timed-out calls |")
        print("|---|---|---|---|---|---|---|---|")
        base = None
        capped: dict[float, object] = {}
        for c in args.configs:
            cfg = parse_config(c)
            r = run
            if cfg["cap"] and cfg["nohang"]:
                raise ValueError("cap and nohang are alternatives")
            if cfg["cap"]:
                r = capped.setdefault(cfg["cap"], cap_commands(run, cfg["cap"]))
            if cfg["nohang"]:
                r = capped.setdefault(-1.0, cap_commands(run, 1e-3, only_timed_out=True))
            for p in args.policies:
                s = summarize(simulate(r, Policy.parse(p), sandbox=cfg["sandbox"],
                                       start_slots=cfg["start_slots"], prestart=cfg["prestart"], eager=cfg["eager"]))
                s["config"] = c
                base = base or s
                lo, hi = total_change_ci(s, base)
                ch = s["makespan_total"] / base["makespan_total"] - 1
                execs = s["tool"]["cmd_s"] + s["tool"]["replay_s"] + s["test"]["cmd_s"] + s["test"]["replay_s"]
                print(f"| {c} | {p} | {s['makespan_mean']:.1f} | {s['makespan_total']:,.0f} | "
                      f"{ch:+.1%} [{lo:+.1%}, {hi:+.1%}] | {s['sandbox_s']:,.0f} | {execs:,.0f} | {s['timed_out_calls']} |")
                out.append(s)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
