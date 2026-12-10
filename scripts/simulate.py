"""Replay recorded runs under several scheduling policies and compare them.

    python scripts/simulate.py results/tbench_full_b4n8/tb-easy_cache-on \
        --policies default hold:5 hold:30 hold:inf scout:30 scout:inf+hold:inf \
        [--sandbox free|queue|fixed] [--gpu fixed|shared] [--json out.json]

Prints, per run, the trace's own numbers (``trace``: what actually happened)
and a markdown table per policy. Tool seconds exclude sandbox start. Step-time
changes are against the first policy: per step (median, 10th-90th percentile
over steps) and in total (sum of step makespans, a paired comparison, with a
95% bootstrap interval over steps). ``oracle`` is the ceiling: every timing miss
a free, instant hit. Container starts are free by default (``--sandbox free``).
``--sandbox fixed`` charges each rollout its recorded sandbox start instead of
modelling the start lock (exact replay of the default schedule). ``--sandbox
free`` makes starts cost nothing, as with a warm pool of pre-started containers.
With ``--sandbox queue``, ``--start-slots K`` lets K starts run at once and
``--prestart`` starts each step's containers ahead of time (see engine.py).
``--cmd-cap S`` cuts tool commands at S seconds (a lower command timeout).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rsched.sim import Policy, load_run, simulate, summarize  # noqa: E402
from rsched.sim.engine import cap_commands, lock_service  # noqa: E402
from rsched.sim.metrics import total_change_ci  # noqa: E402

DEFAULT_POLICIES = ["default", "oracle", "hold:2", "hold:10", "hold:30", "hold:inf", "scout:30", "scout:inf", "scout:30+hold:inf"]


def trace_summary(run) -> dict:
    """The recorded run's own numbers, computed with the simulator's conventions."""
    tools = [s for st in run.steps for r in st.rollouts for s in r.segs if s.kind == "tool"]
    tests = [s for st in run.steps for r in st.rollouts for s in r.segs if s.kind == "score" and s.key]
    mk = [st.t_end - st.t0 for st in run.steps]
    return {
        "tool_hits": sum(s.trace_hit for s in tools),
        "tool_calls": len(tools),
        "test_hits": sum(s.trace_hit for s in tests),
        "test_calls": len(tests),
        "makespan_mean": sum(mk) / len(mk),
    }


def _total_cell(s: dict, base: dict) -> str:
    ch = s["makespan_total"] / base["makespan_total"] - 1
    if s is base:
        return f"{ch:+.1%}"
    lo, hi = total_change_ci(s, base)
    return f"{ch:+.1%} [{lo:+.1%}, {hi:+.1%}]"


def fmt_row(s: dict, base: dict) -> str:
    t, x = s["tool"], s["test"]
    d = sorted(a / b - 1 for a, b in zip(s["makespans"], base["makespans"]) if b)
    q = statistics.quantiles(d, n=10) if len(d) > 1 else d * 9
    cells = [
        s["policy"],
        f"{t['hit_rate']:.1%} ({t['hits']}/{t['calls']})",
        f"{t['reuse_bound']:.1%}",
        str(t["timing"]),
        f"{x['hit_rate']:.1%} ({x['hits']}/{x['calls']})" if x["calls"] else "-",
        f"{x['reuse_bound']:.1%}" if x["calls"] else "-",
        f"{t['cmd_s'] + x['cmd_s']:,.0f}",
        f"{t['cmd_s_no_timeout'] + x['cmd_s_no_timeout']:,.0f}",
        f"{s['sandbox_s']:,.0f}",
        f"{t['wait_s'] + x['wait_s']:,.0f}",
        f"{s['scout_delay_s']:,.0f}",
        f"{s['makespan_mean']:.1f}",
        f"{statistics.median(d):+.1%} [{q[0]:+.0%}, {q[-1]:+.0%}]" if d else "-",
        _total_cell(s, base),
        f"{s['straggler_tail_mean']:.1f}",
        f"{s['gen_busy_frac']:.1%}",
    ]
    return "| " + " | ".join(cells) + " |"


HEADER = (
    "| policy | tool hit rate | tool reuse bound | timing misses | test hit rate | test reuse bound | exec s "
    "| exec s (no timeouts) | sandbox s | wait s | scout delay s | mean step s | step change, median [p10, p90] "
    "| total time change [95% CI over steps] | straggler tail s | gen-busy |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders (each with timeline/)")
    ap.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    ap.add_argument("--step-gap", type=float, default=5.0, help="rollout-start gap (s) that separates steps")
    ap.add_argument("--cmd-timeout", type=float, default=600.0)
    ap.add_argument("--hit-latency", type=float, default=None, help="default: median trace hit, else 5 ms")
    ap.add_argument("--sandbox", choices=["queue", "fixed", "free"], default="free",
                    help="free (default): starts cost nothing, as with a warm pool of containers; "
                         "queue: model the node's sandbox start lock; fixed: recorded start times")
    ap.add_argument("--gpu", choices=["fixed", "shared"], default="fixed",
                    help="fixed: recorded generation times; shared: generations slow down under load (gpu.py)")
    ap.add_argument("--gpu-bg", type=float, default=0.0,
                    help="with --gpu shared: generations from other work running on every replica (busier GPUs)")
    ap.add_argument("--start-slots", type=int, default=1, help="with --sandbox queue: starts that may run at once")
    ap.add_argument("--prestart", action="store_true", help="with --sandbox queue: warm pool, one container per rollout")
    ap.add_argument("--cmd-cap", type=float, default=None, help="cut tool commands at this many seconds")
    ap.add_argument("--json", help="write all summaries here")
    args = ap.parse_args()

    out = []
    for path in args.runs:
        run = load_run(path, step_gap=args.step_gap, cmd_timeout=args.cmd_timeout, hit_latency=args.hit_latency)
        tr = trace_summary(run)
        if args.cmd_cap:
            run = cap_commands(run, args.cmd_cap)
        print(f"\n### {path}  ({run.workload}, cache {run.cache}, {len(run.steps)} steps, "
              f"hit latency {run.hit_latency * 1e3:.1f} ms, test hit {run.test_hit_latency:.2f} s, "
              + (f"sandbox lock {lock_service(run):.2f} s/start (uncontended {run.lone_svc:.2f} s), "
                 if run.has_lock else "no sandbox lock, ") + f"model {args.sandbox}, gpu {args.gpu}" + (f" +{args.gpu_bg:g} bg" if args.gpu_bg else "") + ")")
        print(f"trace: tool hits {tr['tool_hits']}/{tr['tool_calls']}, test hits {tr['test_hits']}/{tr['test_calls']}, "
              f"step makespan {tr['makespan_mean']:.1f} s\n")
        print(HEADER)
        base = None
        for p in args.policies:
            s = summarize(simulate(run, Policy.parse(p), sandbox=args.sandbox, gpu=args.gpu, gpu_bg=args.gpu_bg,
                                   start_slots=args.start_slots, prestart=args.prestart))
            s["trace"] = tr
            s["sandbox_model"] = args.sandbox
            s["gpu_model"] = args.gpu
            base = base or s
            out.append(s)
            print(fmt_row(s, base))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
