"""Figures for the reuse-sched runs.

    python scripts/plot.py toy              # results/toy_n4
    python scripts/plot.py full             # results/{sql,tbench}_full_b4n8_qwen7B (Qwen2.5-7B, the main runs)
    python scripts/plot.py full-1.5b        # results/{sql,tbench}_full_b4n8 (Qwen2.5-1.5B), plus the legacy n16 figures
    python scripts/plot.py concept          # timing-miss concept sketch (no data)
    python scripts/plot.py toy full concept # several at once
    python scripts/plot.py full concept --out results/final_figures   # the final figures

Figures go to <--out>/<name>/ as PNG (300 dpi). Font sizes are large enough for a poster panel.

Data figures (toy, full, full-1.5b):
  time_breakdown     LLM generation vs tool time, one bar per rollout, one panel per workload
  tool_latency       time per cold tool call, every run
  miss_classes       hit / timing miss / cold miss share, every run, as recorded
  miss_classes_free  the same, with classes decided again with free container starts (see free_classes)
  by_turn            tool calls and timing misses by turn, cache-on runs, as recorded
  by_turn_free       the same, with free container starts
  rollout_timelines  one GRPO group's timeline per workload, cache-on runs
  time_budget        mean seconds per rollout by segment (generation, sandbox, tool, test), cache-on runs
  siblings_<workload>  one GRPO group's timeline, the group with the most timing misses, cache-on runs
  by_position_free_calls / _seconds  cache-on runs of every workload, free container starts, default policy:
                     calls by position split by class, and a box plot of the seconds of each timing miss
  timing_free_<family> free container starts, default policy, one row per run (tb: easy and medium together):
                     calls by position split by class, a box plot of the seconds of each timing miss by
                     position, and wait vs. run for each timing miss

Legacy n16 figures (full-1.5b only; SkyRL-SQL, 8 prompts × 16 rollouts, before and after the TCP_NODELAY fix):
  n16_tcp_nodelay_fix          median cold call and timing misses, before vs after the fix vs cache off
  n16_siblings_sql_before_fix  one GRPO group's timeline before the fix
  n16_siblings_sql_after_fix   the same task after the fix

A run is any subfolder with a tool_calls.csv, named <workload>_cache-<on|off>.
To add a dataset, add an entry to DATASETS.
"""

from __future__ import annotations

import argparse
import json
import statistics
import textwrap
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"
sys.path.insert(0, str(ROOT.parent))  # rsched, for the free-container classes

# Glob patterns (relative to results/) whose subfolders are the runs of a dataset.
DATASETS = {
    "toy": ["toy_n4"],
    "full": ["sql_full_b4n8_qwen7B", "tbench_full_b4n8_qwen7B"],  # Qwen2.5-7B: the main runs
    "full-1.5b": ["sql_full_b4n8", "tbench_full_b4n8"],  # Qwen2.5-1.5B: the midpoint runs
}
# Legacy datasets: drawn only as the n16_* figures in the full-1.5b folder, not a command-line target.
LEGACY_DATASETS = {
    # SkyRL-SQL, 20 steps × 8 prompts × 16 rollouts: the only runs from before the TVCache TCP_NODELAY fix
    # (sql_cache-on), plus the same run after the fix (sql_cache-on-nodelay) and with the cache off.
    "n16": ["sql_full_n16"],
}

# The policy model of each dataset, for figure titles that name it.
MODELS = {"full": "Qwen2.5-7B", "full-1.5b": "Qwen2.5-1.5B"}

# How a run's cache setting is written on charts; anything not listed is written as "cache <setting>".
CACHES = {"on-nodelay": "cache on, after the TCP_NODELAY fix"}

# Titles that state a finding, by dataset and figure. They hold only for that dataset's runs;
# any figure not listed here gets its neutral title.
TAKEAWAYS = {
    "full": {
        "timing_free_tb": "timing misses sit at the first call and the reward test",
        "timing_free_sql": "all timing misses are at the first call, and they are cheap",
    },
    "full-1.5b": {
        "miss_classes": "Most tool calls miss cold; Timing misses are rare on SQL, "
                        "but as common as hits on Terminal-Bench",
        "rollout_timelines": "One GRPO group per workload: generation dominates SQL; "
                             "the sandbox dominates Terminal-Bench",
        "time_budget": "Where a rollout's time goes: environment work is ~0% for SQL "
                       "and most of it for Terminal-Bench",
    },
}

# Order on every chart; anything not listed goes last.
WORKLOADS = {
    "sql": "SkyRL-SQL",
    "terminal": "Terminal",
    "tb-easy": "Terminal-Bench easy",
    "tb-medium": "Terminal-Bench medium",
}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e2dc"
HIT, TIMING, COLD = "#2a78d6", "#eb6834", "#b5b3ad"
GEN, TOOL = "#c9c7c0", "#4f81bd"
GEN_LIGHT = "#e4e2dc"  # LLM generation on the sibling timelines
FILLER = "#6f6e69"     # the first (cold) copy of a call that timing misses waited on
SANDBOX = "#cfcbe8"    # sandbox (container) start
VIOLET = "#6250d6"     # tool call in the midpoint figures
TEST = "#1baf7a"       # reward test
TIMEOUT = "#9a99a3"    # tool calls that hit the command timeout
# Workload identity in by_turn: teal / lavender / mustard / brown. Hues stay away from HIT (blue) and
# TIMING (orange) so a workload is never read as a miss class; all pairs pass the colorblind check.
WL_COLORS = ["#2a9d8f", "#8e6bbf", "#c9a227", "#7a5c48"]


def grayer(color, amount=0.5):
    """Blend a color toward COLD gray; amount 0 keeps it, 1 is plain gray."""
    c, g = np.array(to_rgb(color)), np.array(to_rgb(COLD))
    return tuple((1 - amount) * c + amount * g)

# Font sizes are for a poster panel (readable from about 1.5 m).
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14,
    "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 300,
})


# ---------------------------------------------------------------- loading
def load_events(run_dir: Path) -> list[dict]:
    ev = []
    for f in sorted((run_dir / "timeline").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                ev.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return ev


def command_seconds(total, sandbox_start):
    """Tool time without starting the sandbox (container), which is not what scheduling can change.
    A scheduler evaluation should leave sandbox start out the same way."""
    return (total - sandbox_start).clip(lower=0) if hasattr(total, "clip") else max(total - sandbox_start, 0.0)


def load_run(d: Path) -> dict:
    workload, cache = d.name.rsplit("_cache-", 1)
    df = pd.read_csv(d / "tool_calls.csv")
    # With the cache off, "would_hit" means the call would have hit.
    df["cls"] = df["class"].replace({"would_hit": "hit", "late": "cold"})
    df["seconds"] = df["t_end"] - df["t_start"]
    ev = load_events(d)
    # A "Failed to execute" result is not cached; for these tools it means the command timed out.
    tools = pd.DataFrame([{"rollout": e["rollout"], "seq": e["seq"], "timed_out": bool(e.get("uncacheable")),
                           "sandbox_s": e.get("sandbox_start_s") or 0.0}
                          for e in ev if e["ev"] == "tool"])
    if len(tools):
        df = df.merge(tools.drop_duplicates(["rollout", "seq"]), on=["rollout", "seq"], how="left")
    df["timed_out"] = df.get("timed_out", False)
    df["timed_out"] = df["timed_out"].fillna(False).astype(bool)
    df["sandbox_s"] = df.get("sandbox_s", 0.0)
    df["sandbox_s"] = df["sandbox_s"].fillna(0.0)
    df["exec_seconds"] = command_seconds(df["seconds"], df["sandbox_s"])
    label = WORKLOADS.get(workload, workload)  # with_cache() adds "cache on/off" where a chart mixes both
    return {"dir": d, "workload": workload, "cache": cache, "label": label, "df": df, "events": ev}


def load_dataset(name: str) -> list[dict]:
    patterns = DATASETS[name] if name in DATASETS else LEGACY_DATASETS[name]
    dirs = sorted({d for pat in patterns for folder in ROOT.glob(pat)
                   for d in folder.iterdir() if (d / "tool_calls.csv").exists()})
    runs = [load_run(d) for d in dirs]
    order = list(WORKLOADS)
    runs.sort(key=lambda r: (order.index(r["workload"]) if r["workload"] in order else len(order),
                             r["workload"], r["cache"] != "on"))
    if not runs:
        raise SystemExit(f"no runs found for {name}: {patterns}")
    return runs


def free_classes(run) -> dict:
    """The run with each tool call's class decided again with free container starts.

    The recorded classes depend on container starts: starts queue one at a time on the node's start
    lock, which decides which identical calls overlap. Here the run is replayed with the simulator
    (rsched/sim) under sandbox="free" (every start costs nothing) and the default policy (nobody
    waits), and the simulator decides each call's class. Uncacheable calls (timeouts, errors) count
    as cold, as in the recorded classes. Calls the trace logs at position 0 have no row in
    tool_calls.csv and are left out, as in the recorded figures.
    """
    from rsched.sim import Policy, load_run as sim_load_run, simulate

    sim = simulate(sim_load_run(str(run["dir"])), Policy(), sandbox="free")
    cls = {(c.rollout, c.seq): ("hit" if c.outcome in ("hit", "held_hit")
                                else "timing" if c.outcome == "timing" else "cold")
           for c in sim.calls if c.kind == "tool"}
    df = run["df"].copy()
    keys = list(zip(df["rollout"], df["seq"]))
    missing = [k for k in keys if k not in cls]
    if missing:
        raise ValueError(f"{run['dir']}: {len(missing)} tool calls not in the simulated replay, e.g. {missing[0]}")
    df["cls"] = [cls[k] for k in keys]
    return {**run, "df": df}


FREE_NOTE = ("Classes decided again by the simulator with free container starts (default policy, nobody waits): "
             "queueing for the node's start lock no longer decides which identical calls overlap.")


def with_cache(run) -> str:
    return f"{run['label']} · {CACHES.get(run['cache'], 'cache ' + run['cache'])}"


def by_workload(runs):
    out = {}
    for r in runs:
        out.setdefault(r["workload"], {})[r["cache"]] = r
    return out


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)

def workload_separators(ax, runs, offset=0):
    """Dashed lines between workloads on a chart with one row per run (row i at y = i + offset)."""
    for i in range(1, len(runs)):
        if runs[i]["workload"] != runs[i - 1]["workload"]:
            ax.axhline(i - 0.5 + offset, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))


# ---------------------------------------------------------------- time breakdown
def rollout_segments(run) -> pd.DataFrame:
    """One row per rollout, in step/group order, with its segments in the order they happened:
    segs = [("gen" | "tool", seconds), ...]. Tool seconds leave out sandbox start;
    gaps between segments (queueing) are left out too."""
    ev = run["events"]
    starts = {e["rollout"]: (e["t"], e["uid"]) for e in ev if e["ev"] == "rollout_start"}
    segs = {r: [] for r in starts}
    for e in ev:
        if e.get("rollout") not in segs:
            continue
        if e["ev"] == "gen_end":
            segs[e["rollout"]].append((e["t_start"], "gen", e["t"] - e["t_start"]))
        elif e["ev"] == "tool":
            secs = command_seconds(e["t_end"] - e["t_start"], e.get("sandbox_start_s") or 0.0)
            segs[e["rollout"]].append((e["t_start"], "tool", secs))
    rows = []
    for r, (t, u) in starts.items():
        s = [(k, w) for _, k, w in sorted(segs[r])]
        rows.append({"rollout": r, "t0": t, "uid": u, "segs": s,
                     "gen": sum(w for k, w in s if k == "gen"), "tool": sum(w for k, w in s if k == "tool")})
    df = pd.DataFrame(rows)
    # Groups in the order they started; siblings of one prompt stay adjacent.
    df["group_t0"] = df.groupby("uid")["t0"].transform("min")
    return df.sort_values(["group_t0", "uid", "t0"]).reset_index(drop=True)


def prefer_cache_off(runs):
    """One run per workload: cache off if there is one (every call runs its command in full), else cache on."""
    return [caches.get("off") or caches["on"] for caches in by_workload(runs).values()]


def fig_time_breakdown(runs, out):
    # Cache OFF. Toy SQL has no cache-off run, so it falls back to cache ON.
    picked = prefer_cache_off(runs)
    fig, axes = plt.subplots(len(picked), 1, figsize=(13, 2.9 * len(picked) + 0.6), squeeze=False)
    for ax, run in zip(axes[:, 0], picked):
        t = rollout_segments(run)
        x = np.arange(len(t))
        # Stack segments in the order they happened: gen, tool, gen, tool, ..., gen.
        bottom = np.zeros(len(t))
        for k in range(max(len(s) for s in t["segs"])):
            w = np.array([s[k][1] if k < len(s) else 0.0 for s in t["segs"]])
            kind = [s[k][0] if k < len(s) else "gen" for s in t["segs"]]
            ax.bar(x, w, bottom=bottom, width=1.0, linewidth=0,
                   color=[GEN if c == "gen" else TOOL for c in kind])
            bottom += w
        share = t["tool"].sum() / (t["gen"].sum() + t["tool"].sum())
        n_sib = int(t.groupby("uid").size().median())
        ax.set_title(f"{run['label']}: tool executions are {share:.1%} of the time", fontsize=13)
        ax.set_xlim(-0.5, len(t) - 0.5)
        # A few rollouts with timed-out commands would flatten the rest: clip them and print their value.
        total = t["gen"] + t["tool"]
        cap = total.quantile(0.99) * 1.3
        clipped = ""
        if total.max() > cap * 1.5:
            ax.set_ylim(0, cap)
            over = total > cap
            ax.plot(x[over], [cap] * over.sum(), marker="^", linestyle="", color=INK, markersize=6, clip_on=False)
            clipped = f" · ▲ {over.sum()} clipped (up to {total.max():.0f} s)"
        ax.set_ylabel("Seconds")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.text(1.0, 1.02, f"{len(t)} rollouts, {n_sib} siblings per prompt{clipped}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=11, color=INK2)
    axes[-1, 0].set_xlabel("Rollout index (training order; siblings of one prompt are adjacent)")
    fig.legend([Patch(color=GEN), Patch(color=TOOL)],
               ["LLM generation", "Tool call execution (sandbox start left out)"],
               ncol=2, loc="lower left", bbox_to_anchor=(0.01, -0.02), fontsize=12)
    fig.suptitle(f"Where each rollout's time goes?",
                 x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "time_breakdown")


# ---------------------------------------------------------------- latency
def fig_latency(runs, out):
    # Cache OFF. Toy SQL has no cache-off run, so it falls back to cache ON with hits left out.
    runs = prefer_cache_off(runs)
    fig, ax = plt.subplots(figsize=(12, 0.7 * len(runs) + 1.8))
    # Cache off: every call ran its command. Cache on (fallback only): leave out hits, which ran nothing.
    tool = [r["df"] if r["cache"] == "off" else r["df"][r["df"]["executed"] >= 1] for r in runs]
    data = [t["exec_seconds"].clip(lower=1e-4) * 1000 for t in tool]
    ax.boxplot(data, orientation="horizontal", widths=0.5, showfliers=False,
               medianprops={"color": INK, "linewidth": 2},
               boxprops={"color": INK2}, whiskerprops={"color": INK2}, capprops={"color": INK2})
    hi = max(d.max() for d in data)
    any_timeout = False
    for i, (c, d) in enumerate(zip(tool, data), start=1):
        jitter = (np.arange(len(d)) % 7 - 3) * 0.04
        to = c["timed_out"].to_numpy()
        ax.scatter(d[~to], i + jitter[~to], s=10, color=TOOL, alpha=0.4, zorder=0)
        if to.any():
            any_timeout = True
            ax.scatter(d[to], i + jitter[to], s=40, marker="x", color=INK, linewidths=1.5, zorder=3)
        txt = f"median {d.median():.1f} ms"
        if to.any():
            txt += f" · {to.sum()} timed out"
        ax.text(hi * 3, i, txt, va="center", color=INK2, fontsize=11)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(1, len(runs) + 1), [r["label"] for r in runs])
    ax.set_ylim(len(runs) + 0.5, 0.5)
    ax.set_xlabel("Time per tool call (ms, log scale; sandbox start left out)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"How long a tool call takes", pad=10)
    fig.tight_layout()
    handles = [plt.Line2D([], [], marker="o", color=TOOL, linestyle="", markersize=5)]
    labels = ["One tool call"]
    if any_timeout:
        handles.append(plt.Line2D([], [], marker="x", color=INK, linestyle="", markersize=7))
        labels.append("Tool call that hit the sandbox timeout")
    fig.legend(handles, labels, ncol=len(handles), loc="upper left", bbox_to_anchor=(0.01, 0.0))
    save(fig, out, "tool_latency")


# ---------------------------------------------------------------- miss classes
def fig_miss_classes(runs, out, title=None, name="miss_classes", note=None):
    # Cache ON and OFF, one row each, so rows are labeled with the cache setting.
    order = ["hit", "timing", "cold"]
    colors = {"hit": HIT, "timing": TIMING, "cold": COLD}
    fig, ax = plt.subplots(figsize=(11, 0.7 * len(runs) + 1.8))
    for i, r in enumerate(runs):
        share = r["df"]["cls"].value_counts(normalize=True) * 100
        left = 0.0
        for c in order:
            w = share.get(c, 0.0)
            ax.barh(i, w, left=left, height=0.62, color=colors[c], edgecolor="white", linewidth=2)
            left += w
        ax.text(101.5, i, f"hit {share.get('hit', 0):.1f}%  ·  timing {share.get('timing', 0):.1f}%",
                va="center", color=INK2, fontsize=12)
    workload_separators(ax, runs)
    ax.set_yticks(range(len(runs)), [with_cache(r) for r in runs])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of tool calls (%)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(title or "Hits, timing misses and cold misses among tool calls", pad=12)
    fig.legend([Patch(color=colors[c]) for c in order],
               ["Hit (cache off: would have hit)", "Timing miss", "Cold miss"],
               ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.0))
    if note:
        fig.text(0.01, -0.07, note, fontsize=11, color=INK2, va="top", wrap=True)
    save(fig, out, name)


# ---------------------------------------------------------------- by turn
def fig_by_turn(runs, out, name="by_turn", note=None):
    # Cache ON only: timing misses are real only when the cache is on.
    on =[r for r in runs if r["cache"] == "on"]
    max_turn = int(max(r["df"]["turn"].max() for r in on))
    turns = np.arange(1, max_turn + 1)
    width = 0.8 / len(on)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    total_tim = total_early = 0
    for k, r in enumerate(on):
        df = r["df"]
        n = len(df)
        all_n = df["turn"].value_counts().reindex(turns, fill_value=0)
        tim = df.loc[df["cls"] == "timing", "turn"].value_counts().reindex(turns, fill_value=0)
        total_tim += tim.sum()
        total_early += tim[tim.index == 1].sum()
        x = turns + (k - (len(on) - 1) / 2) * width
        color = WL_COLORS[k % len(WL_COLORS)]
        wl_label = WORKLOADS.get(r["workload"], r["workload"])
        axes[0].bar(x, all_n, width=width, color=grayer(color, 0.35), edgecolor="white", linewidth=2, label=wl_label)
        axes[1].bar(x, tim / n * 100, width=width, color=grayer(color, 0.35), edgecolor="white", linewidth=2)
        for xi, c in zip(x, tim):
            if c:  # the count only: the y axis gives the share, and two lines collide with 3+ bars per turn
                axes[1].text(xi, c / n * 100, f"{c}", ha="center", va="bottom", fontsize=11, color=INK)
    for ax, title in [(axes[0], "All tool calls"), (axes[1], "Timing misses")]:
        ax.set_xticks(turns, [str(t) for t in turns])
        ax.set_xlabel("Turn of the tool call in its rollout")
        ax.set_title(title, fontsize=14)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Tool calls")
    axes[1].set_ylabel("Timing misses, % of the run's tool calls\n(count above each bar)")
    top = axes[1].get_ylim()[1]
    axes[1].set_ylim(0, top * 1.25)
    axes[0].legend(loc="upper right")
    early = total_early / total_tim if total_tim else 0
    fig.suptitle(f"{early:.0%} of timing misses are on turn 1 (a prompt's siblings start together)", x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    if note:
        fig.text(0.01, -0.02, note, fontsize=11, color=INK2, va="top")
    save(fig, out, name)


# ---------------------------------------------------------------- TCP_NODELAY fix
# The n16_* figures use the legacy "n16" dataset.
N16_SETUP = "20 GRPO steps × 8 prompts × 16 rollouts"

def fig_nodelay(runs, out):
    """runs: the n16 SQL runs in the order before fix, after fix, cache off."""
    names = ["Cache on\n(before fix)", "Cache on\n(TCP_NODELAY)", "Cache off"]
    med = [r["df"].loc[r["df"]["cls"] == "cold", "exec_seconds"].median() * 1000 for r in runs]
    tim = [int((r["df"]["cls"] == "timing").sum()) for r in runs]
    colors = [FILLER, FILLER, COLD]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, vals, fmt, title in [
        (axes[0], med, "{:.3g} ms", "Median cold call (ms)"),
        (axes[1], tim, "{}", "Timing misses (count)"),
    ]:
        ax.bar(names, vals, width=0.58, color=colors, edgecolor="white", linewidth=2)
        for x, v in zip(names, vals):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=14)
        ax.set_title(title, fontsize=15)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    fig.suptitle(f"A one-line TVCache fix: {med[0]:.0f} ms → {med[1]:.0f} ms per call, and fewer timing misses",
                 x=0.01, ha="left", fontsize=17, fontweight="bold")
    fig.text(0.01, -0.04, f"SkyRL-SQL, Qwen2.5-1.5B, {N16_SETUP}. "
             "Nagle + delayed ACK added ~40 ms per reply until TCP_NODELAY was set.", fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, out, "n16_tcp_nodelay_fix")

# ---------------------------------------------------------------- sibling timelines
# The n16 group shown before and after the fix. The same task in both runs, with the same first call:
# before the fix it took ~90 ms and 4 siblings sent it while it ran (timing misses; the group also has 5 hits);
# after the fix it took ~6 ms and a sibling that sent it 11 ms later hit. No group after the fix has both a hit
# and a timing miss; its only timing miss (train-154) is a 2 ms call with nothing to compare it to.
N16_TASK = "train-648"

def fig_siblings(run, out, name, window=None, task=None, note=None,
                 title="Siblings send the same first call while its first copy is still running → timing misses"):
    """One GRPO group's timeline: the group of `task` if given, else the group with the most timing misses.
    note: how the run is described under the chart (default: workload and cache setting)."""
    df = run["df"]
    if task:
        uid = df.loc[df["task"].str.split("|").str[-1] == task, "uid"].value_counts().index[0]
    else:
        uid = df[df["cls"] == "timing"]["uid"].value_counts().index[0]
    calls = df[df["uid"] == uid].copy()
    # The calls a sibling repeated: the keys of its timing misses, or of its hits if it has none.
    # Their first copy in the group (the cold call the others waited on or reused) gets its own color.
    shared = set(calls.loc[calls["cls"] == "timing", "key"]) or set(calls.loc[calls["cls"] == "hit", "key"])
    copies = calls[calls["key"].isin(shared) & (calls["cls"] != "hit")].sort_values("t_start")
    filler_idx = set(copies.groupby("key").head(1).index)
    ev = [e for e in run["events"] if e.get("uid") == uid]
    started = {e["rollout"]: e["t"] for e in ev if e["ev"] == "rollout_start"}
    t0 = min(started.values())
    # By first tool call; rollouts without one go last, in the order they started.
    rollouts = sorted(started, key=lambda r: (min(calls.loc[calls["rollout"] == r, "t_start"], default=1e30),
                                              started[r]))

    fig, ax = plt.subplots(figsize=(12, 0.42 * len(rollouts) + 2.0))
    for i, r in enumerate(rollouts):
        for e in ev:
            if e["ev"] == "gen_end" and e["rollout"] == r:
                ax.barh(i, e["t"] - e["t_start"], left=e["t_start"] - t0, height=0.55, color=GEN_LIGHT,
                        edgecolor="white", linewidth=1)
        for idx, c in calls[calls["rollout"] == r].iterrows():
            x = c["t_start"] - t0
            if c["cls"] == "hit":
                ax.plot(x, i, marker="D", markersize=9, color=HIT, markeredgecolor="white", markeredgewidth=1.5)
                continue
            color = FILLER if idx in filler_idx else (TIMING if c["cls"] == "timing" else COLD)
            if c["sandbox_s"] > 0:
                ax.barh(i, c["sandbox_s"], left=x, height=0.55, color=SANDBOX, edgecolor="white", linewidth=1)
                x += c["sandbox_s"]
            ax.barh(i, max(c["exec_seconds"], 0.02), left=x, height=0.55, color=color, edgecolor="white",
                    linewidth=1)
    ax.set_yticks(range(len(rollouts)), [f"Rollout {i + 1}" for i in range(len(rollouts))], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Seconds since the prompt's rollouts started")
    if window:
        ax.set_xlim(*window)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    task = calls["task"].iloc[0].split("|")[-1]
    ax.set_title(title, pad=48, fontsize=16)
    handles = [Patch(color=GEN_LIGHT), Patch(color=FILLER), Patch(color=TIMING), Patch(color=COLD)]
    labels = ["LLM generation", "First copy of a shared call", "Timing miss", "Other cold miss"]
    if (calls["sandbox_s"] > 0).any():
        handles.append(Patch(color=SANDBOX))
        labels.append("Sandbox start")
    # Always listed, so the figures share one legend even when a group has no hit.
    handles.append(plt.Line2D([], [], marker="D", color=HIT, linestyle="", markersize=9))
    labels.append("Cache hit")
    ax.legend(handles, labels, ncol=len(labels), loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=12,
              handlelength=1.2, columnspacing=1.2)
    note = f"{note or with_cache(run)} · task {task} · one GRPO group"
    if window:
        note += f" · zoomed to the first {window[1]:g} s"
    fig.text(0.01, 0.0, note, fontsize=11, color=INK2)
    fig.tight_layout()
    save(fig, out, name)


# ---------------------------------------------------------------- rollout timelines and time budget
# Segments: generation, sandbox start, tool call
# (command only), timed-out tool call, reward test.
SEG_COLORS = {"gen": GEN, "sandbox": SANDBOX, "tool": VIOLET, "timeout": TIMEOUT, "test": TEST}
SEG_NAMES = {"gen": "LLM generation", "sandbox": "Sandbox start", "tool": "Tool call",
             "timeout": "Tool call that timed out", "test": "Reward test"}


def tool_parts(e):
    """(sandbox start, command time, timed out) for one tool event."""
    sb = e.get("sandbox_start_s") or 0.0
    return sb, command_seconds(e["t_end"] - e["t_start"], sb), bool(e.get("uncacheable"))


def test_starts(run) -> dict:
    """Sandbox start inside each reward test, by rollout: the seconds to split off the test's duration.

    A reward test starts a container when its rollout has no live one (it executed no tool call, or its
    last execution raised and closed the sandbox). The score event does not log that start, so it is
    the start reconstructed by the simulator's trace loader (rsched/sim/trace.py: the start lock
    replayed in request order, capped to leave the test its 10th-percentile time). The same seconds
    are left out of reward test time in the run READMEs. Empty for workloads without a cached test (SQL).
    """
    from rsched.sim import load_run as sim_load_run

    out = {}
    for st in sim_load_run(str(run["dir"])).steps:
        for ro in st.rollouts:
            execd = [s for s in ro.segs if s.kind == "tool" and not s.trace_hit]
            test_ran = any(s.kind == "score" and s.key and not s.trace_hit for s in ro.segs)
            if test_ran and not (execd and not execd[-1].error):
                out[ro.id] = ro.sandbox_s
    return out


def run_test_starts(run) -> dict:
    """test_starts(run) for runs with podman sandbox starts; {} otherwise (SQL, the toy folder sandboxes)."""
    if "_test_starts" not in run:
        has_starts = any(e.get("sandbox_start_s") for e in run["events"] if e["ev"] == "tool")
        run["_test_starts"] = test_starts(run) if has_starts else {}
    return run["_test_starts"]


def group_segments(ev, test_start=None):
    """Rollouts, their segments [(kind, start since t0, seconds)] and rewards, for a list of events.
    test_start: rollout -> sandbox start inside its reward test (see test_starts), drawn as sandbox."""
    test_start = test_start or {}
    t0 = min(e["t"] for e in ev if e["ev"] == "rollout_start")
    rolls = sorted({e["rollout"] for e in ev if e["ev"] == "rollout_start"})
    seg = defaultdict(list)
    for e in ev:
        if e["ev"] == "gen_end":
            seg[e["rollout"]].append(("gen", e["t_start"] - t0, e["t"] - e["t_start"]))
        elif e["ev"] == "tool" and e.get("error") is None:
            sb, cmd, to = tool_parts(e)
            x = e["t_start"] - t0
            if sb:
                seg[e["rollout"]].append(("sandbox", x, sb))
            seg[e["rollout"]].append(("timeout" if to else "tool", x + sb, cmd))
        elif e["ev"] == "score":
            x, dur = e["t_start"] - t0, e["t_end"] - e["t_start"]
            sb = min(test_start.get(e["rollout"], 0.0), dur)
            if sb:
                seg[e["rollout"]].append(("sandbox", x, sb))
            seg[e["rollout"]].append(("test", x + sb, dur - sb))
    reward = {e["rollout"]: e.get("reward") for e in ev if e["ev"] == "rollout_end"}
    return rolls, seg, reward


def pick_group(ev):
    """The group with the most timing-miss candidates: the most siblings that call a tool on turn 1."""
    first = defaultdict(set)
    for e in ev:
        if e["ev"] == "tool" and e.get("seq") == 1:
            first[e["uid"]].add(e["rollout"])
    return max(first, key=lambda u: len(first[u]))


def seg_legend(kinds):
    """Legend handles and labels for the segment kinds that are drawn, in SEG_COLORS order."""
    shown = [k for k in SEG_COLORS if k in kinds]
    return [Patch(color=SEG_COLORS[k]) for k in shown], [SEG_NAMES[k] for k in shown]


def group_size(run):
    """Median number of sibling rollouts per prompt."""
    return int(statistics.median(Counter(e["uid"] for e in run["events"] if e["ev"] == "rollout_start").values()))


def fig_timelines(runs, out, title=None):
    # Cache ON: one group per workload, the one where the most siblings call a tool on turn 1.
    on = [r for r in runs if r["cache"] == "on"]
    fig, axes = plt.subplots(len(on), 1, figsize=(13, 3.7 * len(on)), squeeze=False)
    drawn = set()
    for ax, run in zip(axes[:, 0], on):
        ev = run["events"]
        uid = pick_group(ev)
        rolls, seg, reward = group_segments([e for e in ev if e.get("uid") == uid], run_test_starts(run))
        drawn |= {kind for r in rolls for kind, _, _ in seg[r]}
        for i, r in enumerate(rolls):
            for kind, x, w in seg[r]:
                ax.barh(i, max(w, 0.02), left=x, height=0.6, color=SEG_COLORS[kind], edgecolor="white",
                        linewidth=0.8)
            end = max(x + w for _, x, w in seg[r])
            rw = reward.get(r)
            ax.text(end, i, f"  reward {rw:+.0f}" if rw is not None else "", va="center", fontsize=9, color=INK2)
        ax.set_yticks(range(len(rolls)), [f"R{i + 1}" for i in range(len(rolls))], fontsize=10)
        ax.invert_yaxis()
        task = next(e["task"] for e in ev if e.get("uid") == uid).split("|")[-1]
        ax.set_title(f"{run['label']} · task {task}", fontsize=13)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.margins(x=0.08)
    sizes = sorted({group_size(r) for r in on})
    axes[-1, 0].set_xlabel("Seconds since the group's rollouts started "
                           f"(cache on, 1 prompt × {'/'.join(map(str, sizes))} siblings)")
    handles, labels = seg_legend(drawn)
    fig.legend(handles, labels, ncol=len(labels), loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=11)
    fig.suptitle(title or "One GRPO group per workload: where its rollouts spend their time",
                 x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "rollout_timelines")


def fig_budget(runs, out, title=None):
    # Cache ON, every rollout of the run.
    data = []
    for run in [r for r in runs if r["cache"] == "on"]:
        rolls, seg, _ = group_segments(run["events"], run_test_starts(run))
        n = len(rolls)
        tot = {k: sum(w for r in rolls for kk, _, w in seg[r] if kk == k) / n for k in SEG_COLORS}
        data.append((run, tot, n))
    widest = max(sum(tot.values()) for _, tot, _ in data)
    fig, ax = plt.subplots(figsize=(13, 0.75 * len(data) + 1.95))
    for i, (run, tot, _) in enumerate(data):
        left = 0
        total = sum(tot.values())
        for k in SEG_COLORS:
            ax.barh(i, tot[k], left=left, height=0.6, color=SEG_COLORS[k], edgecolor="white", linewidth=2)
            # Label a segment only if it is a real share of the bar and wide enough on the axis to hold text.
            if tot[k] / total > 0.06 and tot[k] / widest > 0.03:
                ax.text(left + tot[k] / 2, i, f"{tot[k] / total:.0%}", ha="center", va="center",
                        fontsize=11, color="white" if k in ("tool", "test") else INK)
            left += tot[k]
        ax.text(left + widest * 0.005, i, f"{total:.1f} s", va="center", fontsize=11, color=INK2)
    ax.set_yticks(range(len(data)), [d[0]["label"] for d in data])
    ax.invert_yaxis()
    counts = sorted({n for *_, n in data})
    ax.set_xlabel(f"Seconds per rollout (mean over {'/'.join(map(str, counts))} rollouts, cache on); "
                  "segments are summed, not wall-clock")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    handles, labels = seg_legend({k for _, tot, _ in data for k in tot if tot[k] > 0})
    ax.set_title(title or "Where a rollout's time goes", pad=10)
    fig.tight_layout()
    # Below the x label, a fixed distance in inches from the bottom of the axes (axes fractions would
    # change with the axes height, which tight_layout sets).
    below = lambda inches: ax.transAxes + ScaledTranslation(0, -inches, fig.dpi_scale_trans)  # noqa: E731
    ax.legend(handles, labels, ncol=len(labels), loc="upper left", bbox_to_anchor=(0, 0),
              bbox_transform=below(0.7), fontsize=11, borderaxespad=0)
    if any(e.get("sandbox_start_s") for run, *_ in data for e in run["events"]):
        ax.text(0, 0, "Sandbox start includes the starts before a reward test in rollouts that executed no tool call "
                      "(not logged; reconstructed as in rsched/sim/trace.py).",
                transform=below(1.05), va="top", fontsize=10.5, color=INK2)
    save(fig, out, "time_budget")


# ---------------------------------------------------------------- timing misses with free container starts
# Each run replayed with the simulator under the default policy (nobody waits) and sandbox="free" (every
# container start costs nothing), as in free_classes. The trace's own classes are not used. One row per run:
#   calls by position       tool calls by position in the rollout (1 = first call) and the reward test,
#                           split into hit / timing / cold (uncacheable calls count as cold)
#   seconds per call        box plot of the command seconds of each timing miss per position (log axis):
#                           what waiting for the running copy instead would save
#   wait, or run it?        one dot per timing miss: x = running it itself (command, plus replaying earlier
#                           hits), y = waiting for the copy already running to become visible; below the
#                           diagonal, waiting is faster. Log axes; waits under 0.05 s (or under half the
#                           fastest call, if lower) are drawn at that floor.
TF_OUTCOMES = [("hit", "hit", HIT), ("timing", "timing miss", TIMING), ("cold", "cold miss", COLD)]
TF_WAIT_FLOOR = 0.05


def timing_free_data(run) -> dict:
    from rsched.sim import Policy, load_run as sim_load_run, simulate

    sim_run = sim_load_run(str(run["dir"]))
    seg = {(ro.id, s.kind, s.seq): s for st in sim_run.steps for ro in st.rollouts for s in ro.segs
           if s.kind in ("tool", "score")}
    calls = [c for c in simulate(sim_run, Policy(), sandbox="free").calls
             if c.kind == "score" or (c.kind == "tool" and c.seq >= 1)]
    positions = sorted({c.seq for c in calls if c.kind == "tool"})
    if any(c.kind == "score" for c in calls):  # SQL has no reward test
        positions.append("test")

    def pos(c):
        return "test" if c.kind == "score" else c.seq

    def outcome(c):
        return c.outcome if c.outcome in ("hit", "timing") else "cold"

    counts = defaultdict(Counter)
    per_call = defaultdict(list)  # position -> command seconds of each timing miss
    for c in calls:
        counts[pos(c)][outcome(c)] += 1
        if c.outcome == "timing":
            per_call[pos(c)].append(seg[(c.rollout, c.kind, c.seq)].cmd_s)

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
    return {"label": f"{run['label']} (cache-{run['cache']} trace)", "positions": positions,
            "counts": counts, "per_call": per_call, "waits": waits}


def _fmt_s(v: float) -> str:
    return f"{v:.0f} s" if v >= 10 else f"{v:.2g} s"


def _tf_per_call(ax, d):
    """Box plot of the command seconds of each timing miss, per position: what waiting for the running copy
    would save. Box: 25th-75th percentile, line: median, whiskers: 1.5 IQR, dots: calls beyond them.
    Log axis (milliseconds to minutes). Left out: calls whose own time is 0 in the trace (they replayed
    earlier hits first, and their own share cannot be split off; 2 on TB medium cache-on). The label above
    each box is its median, with n when there are under 5 timing misses."""
    xs = list(range(len(d["positions"])))
    vals = {p: [v for v in d["per_call"][p] if v > 0] for p in d["positions"]}
    vals = {p: vs for p, vs in vals.items() if vs}
    floor = min(v for vs in vals.values() for v in vs) / 2 if vals else 1e-3
    keys = [p for p in d["positions"] if p in vals]
    ax.boxplot([vals[p] for p in keys], positions=[d["positions"].index(p) for p in keys],
               widths=0.55, patch_artist=True, whis=1.5,
               boxprops={"facecolor": TIMING, "edgecolor": INK2, "linewidth": 1.2},
               medianprops={"color": INK, "linewidth": 2.2},
               whiskerprops={"color": INK2, "linewidth": 1.2}, capprops={"color": INK2, "linewidth": 1.2},
               flierprops={"marker": "o", "markersize": 4, "markerfacecolor": TIMING, "markeredgecolor": "white",
                           "markeredgewidth": 0.6, "alpha": 0.8})
    ax.set_yscale("log")
    lo, hi = floor / 1.5, max(max(vs) for vs in vals.values()) if vals else 1.0
    ax.set_ylim(lo, hi * 8)  # headroom for the labels
    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for p in keys:
        n = len(vals[p])
        label = _fmt_s(float(np.median(vals[p]))) + (f"\nn={n}" if n < 5 else "")  # 1-4 calls: not typical
        ax.text(d["positions"].index(p), 0.97, label, transform=trans, ha="center", va="top", fontsize=12,
                color=INK, linespacing=1.1)
    ax.set_xticks(xs, [str(p) for p in d["positions"]])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_xlabel("tool call position  ·  reward test" if "test" in d["positions"] else "tool call position")
    ax.set_ylabel("command seconds per timing miss")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _tf_stacked(ax, d, table, ylabel, fmt):
    xs = range(len(d["positions"]))
    bottom = [0.0] * len(xs)
    for key, _, color in TF_OUTCOMES:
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


def _tf_scatter(ax, d):
    # Floor: 0.05 s, or lower if a call ran faster than that (SQL queries do).
    lo = min([TF_WAIT_FLOOR] + [own / 2 for _, own, _ in d["waits"] if own > 0])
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


def workload_family(workload: str) -> str:
    """Terminal-Bench easy and medium share one timing_free figure; other workloads get their own."""
    return "tb" if workload.startswith("tb-") else workload


def fig_timing_free(runs, out, name, title=None, model=None):
    data = [timing_free_data(r) for r in runs]
    height = 5.6 * len(data)
    fig, axes = plt.subplots(len(data), 3, figsize=(20, height), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for row, d in zip(axes, data):
        _tf_stacked(row[0], d, d["counts"], "calls", lambda v: f"{v}")
        _tf_per_call(row[1], d)
        _tf_scatter(row[2], d)
        row[0].set_title(f"{d['label']}\ncalls by position", fontsize=15)
        row[1].set_title("seconds per timing miss (label: median)", fontsize=15)
        row[2].set_title("each timing miss: wait, or run it?", fontsize=15)
    # Header in inches, so it sits the same way whatever the number of rows.
    top = 1 - 0.8 / height
    dots = [("tool call (right)", VIOLET)]
    if any("test" in d["positions"] for d in data):
        dots.append(("reward test (right)", TEST))
    fig.legend(handles=[Patch(color=c, label=n) for _, n, c in TF_OUTCOMES]
               + [Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=n) for n, c in dots],
               loc="lower left", bbox_to_anchor=(0.0, top), ncol=5, fontsize=13)
    head = "Free container starts, default policy" + (f" ({model})" if model else "")
    fig.suptitle(f"{head}: {title or 'where timing misses are, and whether waiting beats running'} "
                 "(labels: left, number of timing misses; middle, median seconds of one)",
                 x=0.0, y=1 + 0.45 / height, ha="left", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, out, name)


# ---------------------------------------------------------------- timing misses by position, all workloads
# The first two columns of timing_free, cache-on runs only, all workloads in one panel each. Colors already
# carry the class (hit / timing / cold) in the calls figure, so a workload is told by its slot in the group
# (always SQL, easy, medium) and by a short name under its bar in its WL_COLORS color. The seconds figure
# has only timing misses, so there the box itself takes the workload color, in the same slots.
WL_SHORT = {"sql": "SQL", "tb-easy": "easy", "tb-medium": "med."}


def _position_layout(runs):
    """Positions with at least one timing miss in some run (later tool calls have none), and the ones dropped."""
    data = [timing_free_data(r) for r in runs]
    every = sorted({p for d in data for p in d["positions"] if p != "test"})
    if any("test" in d["positions"] for d in data):
        every.append("test")
    positions = [p for p in every if any(d["counts"][p]["timing"] for d in data)]
    dropped = [p for p in every if p not in positions]
    width = 0.8 / len(runs)
    offs = [(k - (len(runs) - 1) / 2) * width for k in range(len(runs))]
    return data, positions, dropped, width, offs


def _position_axes(ax, positions):
    """Two rows under the axis: the workload names (see _workload_names), then the position."""
    ax.set_xticks(range(len(positions)), [str(p) for p in positions])
    ax.tick_params(axis="x", length=0, pad=19)
    ax.set_xlim(-0.6, len(positions) - 0.4)
    ax.set_xlabel("tool call position  ·  reward test" if "test" in positions else "tool call position")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _workload_names(ax, runs, positions, offs, data):
    """Short workload name under each bar, in the workload's color."""
    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes) + \
        ScaledTranslation(0, -4 / 72, ax.figure.dpi_scale_trans)  # 4 pt under the axis
    for k, (r, d) in enumerate(zip(runs, data)):
        for i, p in enumerate(positions):
            if p in d["positions"]:
                ax.text(i + offs[k], 0, WL_SHORT.get(r["workload"], r["workload"]), transform=trans,
                        ha="center", va="top", fontsize=9, color=WL_COLORS[k % len(WL_COLORS)],
                        fontweight="bold")


POS_W, POS_PLOT_H = 7.5, 4.6  # inches: one by_turn panel's proportions


def _position_header(title, subtitle, handles):
    """Wrapped title and subtitle, and where the subtitle, the legend and the plot start, in inches from the top."""
    title = textwrap.fill(title, 52)
    subtitle = "\n".join(textwrap.fill(par, 88) for par in subtitle.split("\n"))
    sub_at = 0.08 + 0.27 * (title.count("\n") + 1) + 0.08
    leg_at = sub_at + 0.19 * (subtitle.count("\n") + 1) + 0.1
    return title, subtitle, sub_at, leg_at, leg_at + (0.33 if handles else 0)


def _position_fig(title, subtitle, handles, below=None):
    """A figure the size of one by_turn panel, plus a header (wrapped title, subtitle, legend) measured in
    inches, so the plot keeps its size however many lines the header takes. ``below``: start the plot
    this far from the top (at least the header's own height), so figures placed side by side match."""
    title, subtitle, sub_at, leg_at, own = _position_header(title, subtitle, handles)
    below = max(own, below or 0)
    bottom_in, left_in, right_in = 0.95, 1.0, 0.15  # x tick rows and label; y tick labels and label
    height = POS_PLOT_H + below + 0.15 + bottom_in
    fig, ax = plt.subplots(figsize=(POS_W, height))
    fig.subplots_adjust(left=left_in / POS_W, right=1 - right_in / POS_W, bottom=bottom_in / height,
                        top=1 - (below + 0.15) / height)
    y = lambda inches: 1 - inches / height  # noqa: E731
    fig.suptitle(title, x=0.0, y=y(0.08), ha="left", va="top", fontsize=15, fontweight="bold", linespacing=1.15)
    fig.text(0.0, y(sub_at), subtitle, ha="left", va="top", fontsize=10.5, color=INK2, linespacing=1.25)
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, y(leg_at)), ncol=len(handles),
                   fontsize=11, frameon=False, handlelength=1.1, columnspacing=1.0, borderaxespad=0)
    return fig, ax


def fig_position_free(runs, out, model=None):
    on = [r for r in runs if r["cache"] == "on"]
    data, positions, dropped, width, offs = _position_layout(on)
    head = ("Free container starts, default policy, cache on" + (f" ({model})" if model else "") + ". Under the axis: "
            + ", ".join(f"{WL_SHORT.get(r['workload'])} = {WORKLOADS.get(r['workload'], r['workload'])}" for r in on))
    head += "."

    def span(ps):
        return f"{ps[0]}–{ps[-1]}" if len(ps) > 1 else f"{ps[0]}"
    base = head
    if dropped:
        head += f"\nTool calls {span(dropped)} have no timing miss in any run and are not shown."

    # Both headers first: the two figures sit side by side, so the taller header sets both plots' top.
    total = Counter()
    for d in data:
        for p in positions:
            total[p] += d["counts"][p]["timing"] if p in d["positions"] else 0
    n = sum(total.values())
    at = [f"{total[1] / n:.0%} at the first call"] + ([f"{total['test'] / n:.0%} at the reward test"]
                                                        if "test" in total else [])
    calls_head = (f"Of {n} timing misses, " + " and ".join(at), head + "\nNumber of timing misses above each bar.",
                  [Patch(color=c, label=l) for _, l, c in TF_OUTCOMES])
    # Seconds: only positions where some run has 5+ timing misses (a box of 1-2 calls says little).
    sec_positions = [p for p in positions if max(d["counts"][p]["timing"] if p in d["positions"] else 0
                                                 for d in data) >= 5]
    few = [p for p in positions if p not in sec_positions]
    hidden = sorted([p for p in few + dropped if p != "test"])
    hidden_note = (f"\nTool calls {span(hidden)} are not shown: {sum(total[p] for p in few)} timing misses in all"
                   if hidden else "")
    sec_head = ("A first-call timing miss takes milliseconds on SQL and 1-2 s on Terminal-Bench; "
                "a reward-test timing miss, 15-16 s",
                base + hidden_note + ".\nBox: 25th-75th percentile, whiskers: 1.5 IQR; medians (s) along the top. "
                "Left out: calls with no own time in the trace (they replayed earlier hits first).", None)
    below = max(_position_header(*calls_head)[-1], _position_header(*sec_head)[-1])

    # Calls by position, stacked by class.
    fig, ax = _position_fig(*calls_head, below=below)
    for k, d in enumerate(data):
        for i, p in enumerate(positions):
            if p not in d["positions"]:
                continue
            bottom = 0
            for key, _, color in TF_OUTCOMES:
                v = d["counts"][p][key]
                ax.bar(i + offs[k], v, width=width, bottom=bottom, color=color, edgecolor="white", linewidth=1.5)
                bottom += v
            t = d["counts"][p]["timing"]
            if t:
                ax.text(i + offs[k], bottom, f"{t}", ha="center", va="bottom", fontsize=10, color=INK)
    _position_axes(ax, positions)
    _workload_names(ax, on, positions, offs, data)
    ax.set_ylabel("calls")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
    save(fig, out, "by_position_free_calls")

    # Seconds per timing miss, one box per workload and position.
    fig, ax = _position_fig(*sec_head, below=below)
    positions = sec_positions
    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    lo = hi = None
    for k, (r, d) in enumerate(zip(on, data)):
        color = WL_COLORS[k % len(WL_COLORS)]
        # Left out: calls whose own time is 0 in the trace (they replayed earlier hits first).
        vals = {p: [v for v in d["per_call"][p] if v > 0] for p in positions if p in d["positions"]}
        for p in positions:  # timing misses whose own time is unknown, all of them at this slot
            if d["per_call"].get(p) and not vals.get(p):
                ax.text(positions.index(p) + offs[k], 0.975, f"n/a\nn={len(d['per_call'][p])}",
                        transform=trans, ha="center", va="top", fontsize=9, color=INK2, linespacing=1.05)
        keys = [p for p in positions if vals.get(p)]
        if not keys:
            continue
        xs = [positions.index(p) + offs[k] for p in keys]
        ax.boxplot([vals[p] for p in keys], positions=xs, widths=width * 0.8, patch_artist=True, whis=1.5,
                   boxprops={"facecolor": color, "edgecolor": INK2, "linewidth": 1.0},
                   medianprops={"color": INK, "linewidth": 2.0},
                   whiskerprops={"color": INK2, "linewidth": 1.0}, capprops={"color": INK2, "linewidth": 1.0},
                   flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": color,
                               "markeredgecolor": "white", "markeredgewidth": 0.5})
        for x, p in zip(xs, keys):  # medians in a row along the top, clear of the dots
            v = vals[p]
            label = _fmt_s(float(np.median(v)))[:-2] + (f"\nn={len(v)}" if len(v) < 5 else "")  # unit in the title
            ax.text(x, 0.975, label, transform=trans, ha="center", va="top", fontsize=9, color=INK,
                    linespacing=1.05)
            lo = min(v) if lo is None else min(lo, min(v))
            hi = max(v) if hi is None else max(hi, max(v))
    ax.set_yscale("log")
    if lo:
        ax.set_ylim(lo / 2, hi * 12)  # headroom for the row of medians
    _position_axes(ax, positions)
    _workload_names(ax, on, positions, offs, data)
    ax.set_ylabel("command seconds per timing miss")
    save(fig, out, "by_position_free_seconds")


# ---------------------------------------------------------------- concept
def fig_concept(out):
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True)
    rows = ["Rollout 1", "Rollout 2", "Rollout 3"]
    cases = [
        ("With TVCache: siblings run independently", [
            [("gen", 0, 2.0), ("cold", 2.0, 2.0)],
            [("gen", 0, 2.4), ("timing", 2.4, 2.0)],
            [("gen", 0, 4.6), ("hit", 4.6, 0.15)],
        ], "2 executions of the same call; rollout 2 pays the full tool time again"),
        ("Reuse-aware scheduler: rollout 2 waits for K", [
            [("gen", 0, 2.0), ("cold", 2.0, 2.0)],
            [("gen", 0, 2.4), ("wait", 2.4, 1.6), ("hit", 4.0, 0.15)],
            [("gen", 0, 4.6), ("hit", 4.6, 0.15)],
        ], "1 execution; the timing miss becomes a hit and finishes earlier"),
    ]
    colors = {"gen": GEN_LIGHT, "cold": FILLER, "timing": TIMING, "hit": HIT, "wait": "white"}
    for ax, (title, bars, note) in zip(axes, cases):
        for i, row in enumerate(bars):
            for kind, x, w in row:
                ax.barh(i, w, left=x, height=0.55, color=colors[kind],
                        edgecolor=TIMING if kind == "wait" else "white",
                        hatch="///" if kind == "wait" else None, linewidth=1.5)
        ax.axvline(2.0, color=INK2, lw=0.8, ls=(0, (2, 3)))
        ax.axvline(4.0, color=INK2, lw=0.8, ls=(0, (2, 3)))
        ax.set_yticks(range(3), rows)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=14)
        ax.text(1.0, 1.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=11.5,
                color=INK2, style="italic")
        ax.set_xlim(0, 7)
    axes[1].text(2.05, 2.75, "call K issued", fontsize=10, color=INK2, va="top")
    axes[1].text(4.05, 2.75, "K's result cached", fontsize=10, color=INK2, va="top")
    axes[1].text(7, 2.75, "time →", fontsize=11, color=INK2, ha="right", va="top")
    axes[1].set_xticks([])
    handles = [Patch(color=GEN_LIGHT), Patch(color=FILLER), Patch(color=TIMING), Patch(color=HIT),
               Patch(facecolor="white", edgecolor=TIMING, hatch="///")]
    fig.legend(handles, ["LLM generation", "Cold miss (first copy of K)", "Timing miss (K still in flight)",
                         "Cache hit", "Waiting (scheduler)"], ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.06), fontsize=11)
    fig.suptitle("Timing miss: an identical call that misses only because its first copy hasn't finished yet",
                 x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "timing_miss_concept")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="+", choices=[*DATASETS, "concept"])
    ap.add_argument("--out", default=str(ROOT / "midpoint_figures_integration"), help="parent folder; one subfolder per dataset")
    args = ap.parse_args()
    for name in args.what:
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        if name == "concept":
            fig_concept(out)
            print(f"{name}: written to {out}")
            continue
        runs = load_dataset(name)
        titles = TAKEAWAYS.get(name, {})
        fig_time_breakdown(runs, out)
        fig_latency(runs, out)
        fig_miss_classes(runs, out, titles.get("miss_classes", "Hits, timing misses and cold misses among tool calls, "
                                                               "as recorded"))
        fig_by_turn(runs, out)
        free = [free_classes(r) for r in runs]
        fig_miss_classes(free, out, titles.get("miss_classes_free", "Hits, timing misses and cold misses among tool "
                                                                    "calls, with free container starts"),
                         name="miss_classes_free", note=FREE_NOTE)
        fig_by_turn(free, out, name="by_turn_free", note=FREE_NOTE)
        fig_timelines(runs, out, titles.get("rollout_timelines"))
        fig_budget(runs, out, titles.get("time_budget"))
        for run in runs:
            if run["cache"] == "on" and (run["df"]["cls"] == "timing").any():
                fig_siblings(run, out, f"siblings_{run['workload']}")
        families = {}
        for run in runs:  # runs are in WORKLOADS order
            families.setdefault(workload_family(run["workload"]), []).append(run)
        for fam, fam_runs in families.items():
            wl_order = list(dict.fromkeys(r["workload"] for r in fam_runs))  # easy before medium
            fam_runs = sorted(fam_runs, key=lambda r: (wl_order.index(r["workload"]), r["cache"] != "off"))
            fig_timing_free(fam_runs, out, f"timing_free_{fam}", titles.get(f"timing_free_{fam}"), MODELS.get(name))
        fig_position_free(runs, out, MODELS.get(name))
        if name == "full-1.5b":
            # Legacy n16: before and after the TCP_NODELAY fix, on the same task.
            n16 = by_workload(load_dataset("n16"))["sql"]
            fig_nodelay([n16["on"], n16["on-nodelay"], n16["off"]], out)
            fig_siblings(n16["on"], out, "n16_siblings_sql_before_fix", task=N16_TASK,
                         note=f"SkyRL-SQL · cache on, before the TCP_NODELAY fix · {N16_SETUP}")
            fig_siblings(n16["on-nodelay"], out, "n16_siblings_sql_after_fix", task=N16_TASK,
                         note=f"{with_cache(n16['on-nodelay'])} · {N16_SETUP}",
                         title="After the fix the first copy finishes before its siblings ask → the same call hits")
        print(f"{name}: written to {out}")


if __name__ == "__main__":
    main()
