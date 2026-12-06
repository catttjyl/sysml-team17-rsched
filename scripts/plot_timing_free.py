"""Where timing misses happen with free container starts, and what waiting for them would cost.

    python scripts/plot_timing_free.py [RUN_DIR ...] [--out DIR]

Replays each run with rsched.sim under the default policy (nobody waits) and
``sandbox="free"``: every container start costs nothing, so sandbox start is
out of the picture for all rollouts alike. The simulator decides each call's
outcome again under those timings; the trace's own classes are not used.

Per run (one row), three panels:

* Calls by position: tool calls by their position in the rollout (1 = first
  call), and the reward test, split into hit / timing miss / cold miss.
  Uncacheable calls (timeouts, errors) count as cold.
* Command seconds by position: the same split, in execution seconds. A hit
  shows the seconds it saved; a timing miss the seconds a wait could save.
* Waiting vs. running it yourself: one dot per timing miss. x is how long the
  call took to run itself (command, plus replaying earlier hits); y is how long
  it would have waited for the copy already running to become visible. Below
  the diagonal, waiting is faster. Axes are log scale; waits under 0.05 s (or
  under half the fastest call, if lower) are drawn at that floor.

Writes timing_free.png into --out (default: <first run's parent>/figures).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from plot import COLD, GRID, HIT, INK, INK2, TEST, TIMING, VIOLET, WORKLOADS  # noqa: E402  (also sets rcParams)
from rsched.sim import Policy, load_run, simulate  # noqa: E402

DEFAULT_RUNS = [
    ROOT / "results" / "tbench_full_b4n8_qwen7B" / "tb-easy_cache-off",
    ROOT / "results" / "tbench_full_b4n8_qwen7B" / "tb-medium_cache-on",
]
OUTCOMES = [("hit", "hit", HIT), ("timing", "timing miss", TIMING), ("cold", "cold miss", COLD)]
WAIT_FLOOR = 0.05


def collect(run_dir: Path) -> dict:
    run = load_run(str(run_dir))
    seg = {}
    for st in run.steps:
        for ro in st.rollouts:
            for s in ro.segs:
                if s.kind in ("tool", "score"):
                    seg[(ro.id, s.kind, s.seq)] = s
    calls = [c for c in simulate(run, Policy.parse("default"), sandbox="free").calls
             if c.kind == "score" or (c.kind == "tool" and c.seq >= 1)]
    positions = sorted({c.seq for c in calls if c.kind == "tool"})
    if any(c.kind == "score" for c in calls):  # SQL has no reward test
        positions.append("test")

    def pos(c):
        return "test" if c.kind == "score" else c.seq

    def outcome(c):
        return c.outcome if c.outcome in ("hit", "timing") else "cold"

    counts, seconds = defaultdict(Counter), defaultdict(Counter)
    for c in calls:
        counts[pos(c)][outcome(c)] += 1
        # A hit ran nothing: show the seconds its own execution would have taken.
        seconds[pos(c)][outcome(c)] += seg[(c.rollout, c.kind, c.seq)].cmd_s

    # Timing misses: how long until the copy already running becomes visible, vs. running it yourself.
    running = defaultdict(list)
    for c in calls:
        if c.cmd_s > 0:
            running[c.key].append(c)
    waits = []
    for c in calls:
        if c.outcome != "timing":
            continue
        fill = [x.t_end - seg[(x.rollout, x.kind, x.seq)].fill_lead
                for x in running[c.key] if x is not c and x.t_issue <= c.t_issue < x.t_end]
        if fill:
            waits.append((c.kind, c.t_end - c.t_issue, max(min(fill) - c.t_issue, 0.0)))
    workload, _, cache = run_dir.name.partition("_cache-")
    label = WORKLOADS.get(workload, workload) + (f" (cache-{cache} trace)" if cache else "")
    return {"label": label, "positions": positions, "counts": counts, "seconds": seconds, "waits": waits}


def stacked(ax, d, table, ylabel, fmt):
    xs = range(len(d["positions"]))
    bottom = [0.0] * len(xs)
    for key, _, color in OUTCOMES:
        vals = [table[p][key] for p in d["positions"]]
        ax.bar(xs, vals, bottom=bottom, color=color, width=0.7, edgecolor="white", linewidth=2)
        bottom = [b + v for b, v in zip(bottom, vals)]
    top = max(bottom)
    for x, p, b in zip(xs, d["positions"], bottom):  # label only the timing misses: the subject of the figure
        t = table[p]["timing"]
        if t:
            ax.text(x, b + top * 0.02, fmt(t), ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(list(xs), [str(p) for p in d["positions"]])
    ax.set_xlabel("tool call position  ·  reward test" if "test" in d["positions"] else "tool call position")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top * 1.15)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def scatter(ax, d):
    # Floor: 0.05 s, or lower if a call ran faster than that (SQL queries do).
    lo = min([WAIT_FLOOR] + [own / 2 for _, own, _ in d["waits"] if own > 0])
    hi = lo
    for kind, name, color in (("tool", "tool call", VIOLET), ("score", "reward test", TEST)):
        pts = [(max(own, lo), max(w, lo)) for k, own, w in d["waits"] if k == kind]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=40, color=color, alpha=0.75, edgecolor="white", linewidth=1, label=name, zorder=3)
        hi = max(hi, *xs, *ys)
    hi *= 1.5
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1.2, linestyle="--", zorder=2)
    ax.text(0.97, 0.03, "dashed: wait = run it yourself\nbelow it, waiting is faster", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=11, color=INK2)
    below = sum(w < own for _, own, w in d["waits"])
    ax.text(0.03, 0.97, f"waiting is faster for\n{below} of {len(d['waits'])} timing misses",
            transform=ax.transAxes, ha="left", va="top", fontsize=12, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):  # short ranges get crowded minor labels otherwise
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("run it yourself (s)")
    ax.set_ylabel("wait for the running copy (s)")
    ax.grid(True, color=GRID, linewidth=0.8, which="major")
    ax.set_axisbelow(True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--title", default="timing misses sit at the first call and the reward test")
    args = ap.parse_args()
    out = args.out or args.runs[0].parent / "figures"
    out.mkdir(parents=True, exist_ok=True)

    data = [collect(r) for r in args.runs]
    height = 5.6 * len(data)
    fig, axes = plt.subplots(len(data), 3, figsize=(20, height), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for row, d in zip(axes, data):
        stacked(row[0], d, d["counts"], "calls", lambda v: f"{v}")
        stacked(row[1], d, d["seconds"], "command seconds", lambda v: f"{v:,.0f} s" if v >= 10 else f"{v:.2g} s")
        scatter(row[2], d)
        row[0].set_title(f"{d['label']}\ncalls by position", fontsize=15)
        row[1].set_title("command seconds by position", fontsize=15)
        row[2].set_title("each timing miss: wait, or run it?", fontsize=15)
    # Header in inches, so it sits the same way whatever the number of rows.
    top = 1 - 0.8 / height
    dots = [("tool call (right)", VIOLET)]
    if any("test" in d["positions"] for d in data):
        dots.append(("reward test (right)", TEST))
    fig.legend(handles=[Patch(color=c, label=n) for _, n, c in OUTCOMES]
               + [Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=n) for n, c in dots],
               loc="lower left", bbox_to_anchor=(0.0, top), ncol=5, fontsize=13)
    fig.suptitle(f"Free container starts, default policy (Qwen2.5-7B): {args.title} "
                 "(numbers above bars: timing misses)",
                 x=0.0, y=1 + 0.45 / height, ha="left", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, top))
    path = out / "timing_free.png"
    fig.savefig(path, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
