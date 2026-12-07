"""Poster figure: simulated scheduling policies on the full Terminal-Bench runs.

    python scripts/plot_sim.py [--preset final|midpoint] [--out DIR]

Replays the cache-on Terminal-Bench traces with rsched.sim under each policy
and writes fig6_sim_policies.png and the one-column
fig6_sim_policies_column.png. Same colors and fonts as scripts/plot.py.

Presets:

* ``final`` (default): the Qwen2.5-7B runs in results/tbench_full_b4n8_qwen7B.
  Bars: free container starts (every start costs nothing, the main scenario).
  Diamonds: starts queue on the node's start lock, as the runs had them.
  Generations share the GPU (``gpu="shared"``). Writes to
  results/final_figures/simulation.
* ``midpoint``: the Qwen2.5-1.5B runs in results/tbench_full_b4n8, as in the
  midpoint figures. Bars: the start-lock queue model. Diamonds: recorded start
  times. Writes to results/midpoint_figures_integration/simulation.

* Hit-rate panels: the dashed line is the reuse bound (every repeat of a key
  hits); waiting with no bound reaches it by construction.
* Time panel: total rollout time over the 20 steps against default, a paired
  comparison on the same trace. No container model is validated for
  non-default schedules, so read small time effects as within the model's
  error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from plot import GRID, HIT, INK2  # noqa: E402  (also applies rcParams)
from rsched.sim import Policy, load_run, simulate, summarize  # noqa: E402

RUNS = [("tb-easy_cache-on", "TB easy"), ("tb-medium_cache-on", "TB medium")]
LIGHT = "#9cc3ee"  # second workload: lighter hit blue
COLORS = [HIT, LIGHT]

PRESETS = {
    "final": {
        "runs_dir": "tbench_full_b4n8_qwen7B",
        "out": "final_figures/simulation",
        "bars": "free",
        "marks": "queue",
        "gpu": "shared",
        "policies": [
            ("default", "default"),
            ("hold:10", "hold\n≤ 10 s"),
            ("hold:10+test:inf", "+ tests\nno limit"),  # tool calls hold ≤ 10 s, reward tests without a limit
            ("hold:inf", "hold\nno limit"),
            ("scout:30", "scout\n≤ 30 s"),
        ],
        "column_policies": [
            ("default", "default"),
            ("hold:10", "hold\n≤ 10 s"),
            ("hold:10+test:inf", "+ tests\nno limit"),
        ],
        "column_panels": ["tool", "test"],
        "marks_label": "container starts queue on the start lock (as run)",
        "marks_label_short": "starts queue (as run)",
        "title": "Holding reward tests without a limit recovers all their reuse; "
                 "with free container starts total time moves under 1%",
        "subtitle": "Simulated on the full Terminal-Bench traces (Qwen2.5-7B, 4 prompts × 8 rollouts × 20 steps, "
                    "cache on). Bars: free container starts. Generations share the GPU. "
                    "\"+ tests no limit\": tool calls hold ≤ 10 s, reward tests without a limit.",
    },
    "midpoint": {
        "runs_dir": "tbench_full_b4n8",
        "out": "midpoint_figures_integration/simulation",
        "bars": "queue",
        "marks": "fixed",
        "gpu": "fixed",
        "policies": [
            ("default", "default"),
            ("hold:10", "hold\n≤ 10 s"),
            ("hold:inf", "hold until\nfilled"),
            ("scout:30", "scout\n≤ 30 s"),
        ],
        "column_policies": [("default", "default"), ("hold:10", "hold\n≤ 10 s"), ("hold:inf", "hold\nno limit")],
        "column_panels": ["tool"],
        "marks_label": "recorded sandbox start times",
        "marks_label_short": "recorded sandbox times",
        "title": "A short bounded hold recovers most sibling reuse; time effects stay within the model's error",
        "subtitle": "Simulated on the full Terminal-Bench traces (Qwen2.5-1.5B, 4 prompts × 8 rollouts × 20 steps, "
                    "cache on). Bars: sandbox starts queue on the node's start lock",
    },
}


def load(cfg, policies, sandbox) -> dict:
    data = {}
    for folder, label in RUNS:
        run = load_run(str(ROOT / "results" / cfg["runs_dir"] / folder))
        data[label] = [summarize(simulate(run, Policy.parse(p), sandbox=sandbox, gpu=cfg["gpu"])) for p in policies]
    return data


def total_change(rows: list[dict]) -> list[float]:
    return [r["makespan_total"] / rows[0]["makespan_total"] - 1 for r in rows]


HIT_PANELS = {"tool": "Tool-call hit rate", "test": "Reward-test hit rate"}


def draw(axes, pols, data, marks, label_size, ub_lw, panels=("tool", "test")):
    """axes: one hit-rate panel per entry of ``panels``, then the time panel."""
    n = len(pols)
    w = 0.38
    for ax, kind in zip(axes, panels):
        series = [[r[kind]["hit_rate"] for r in rows] for rows in data.values()]
        top = max(max(v for s in series for v in s), *(rows[0][kind]["reuse_bound"] for rows in data.values()))
        for j, (label, rows) in enumerate(data.items()):
            xs = [i + (j - 0.5) * w for i in range(n)]
            vals = series[j]
            ax.bar(xs, vals, w, color=COLORS[j])
            ax.hlines(rows[0][kind]["reuse_bound"], -0.5, n - 0.5, colors=COLORS[j], linestyles=(0, (4, 3)), lw=ub_lw)
            for i, (xi, v) in enumerate(zip(xs, vals)):
                if v < 0.005:
                    continue
                # Bars of about the same height: lift the second label so the two don't run together.
                lift = 0.07 * top if j and abs(v - series[0][i]) < 0.06 * top else 0.0
                ax.text(xi, v + lift, f"{v:.0%}", ha="center", va="bottom", fontsize=label_size, color=INK2)
        ax.set_title(HIT_PANELS[kind])
    ax = axes[-1]
    for j, (label, rows) in enumerate(data.items()):
        xs = [i + (j - 0.5) * w for i in range(n)]
        ax.bar(xs, total_change(rows), w, color=COLORS[j])
        ax.scatter(xs, total_change(marks[label]), marker="D", s=label_size * 3, color=INK2, zorder=5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("Total time vs. default")
    for ax in axes:
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10]))
        ax.set_xticks(range(n), [p for _, p in pols])
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.margins(y=0.16)
        # Only the digits a tick needs: "12%", "2.5%" (a fixed decimals=0 printed a 2.5% tick as "2%").
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v * 100:.6g}%".replace("-", "−")))


def legend_handles(lw):
    return ([Patch(color=HIT), Patch(color=LIGHT), Line2D([], [], color=INK2, ls=(0, (4, 3)), lw=lw),
             Line2D([], [], color=INK2, marker="D", ls="")])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="final")
    ap.add_argument("--out", help="default: results/<the preset's folder>")
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    out = Path(args.out) if args.out else ROOT / "results" / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)

    pols = [p for p, _ in cfg["policies"]]
    data, marks = load(cfg, pols, cfg["bars"]), load(cfg, pols, cfg["marks"])
    fig, axes = plt.subplots(1, 3, figsize=(17 + 4 * (len(pols) - 4), 5.4), gridspec_kw={"wspace": 0.28})
    draw(axes, cfg["policies"], data, marks, label_size=11, ub_lw=1.6)
    axes[0].set_ylabel("share of tool calls")
    axes[1].set_ylabel("share of rollouts")
    axes[2].set_ylabel("change in summed step time")
    fig.legend(legend_handles(1.6), ["TB easy", "TB medium", "reuse bound (every repeated key hits)",
                                     cfg["marks_label"]],
               ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.1), fontsize=13)
    fig.suptitle(cfg["title"], x=0.01, ha="left", fontsize=17, fontweight="bold", y=1.06)
    fig.text(0.01, 0.98, cfg["subtitle"], ha="left", fontsize=12.5, color=INK2)
    fig.savefig(out / "fig6_sim_policies.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}/fig6_sim_policies.png")
    column_figure(cfg, out)


def column_figure(cfg, out: Path) -> None:
    """Narrow version for one 8.2-inch poster column, drawn at print size (fonts are real points)."""
    pols = [p for p, _ in cfg["column_policies"]]
    panels = cfg["column_panels"]
    data, marks = load(cfg, pols, cfg["bars"]), load(cfg, pols, cfg["marks"])
    with plt.rc_context({"font.size": 17, "axes.titlesize": 19, "xtick.labelsize": 15, "ytick.labelsize": 15,
                         "axes.labelsize": 16, "legend.fontsize": 16}):
        if len(panels) == 1:
            fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.5), gridspec_kw={"wspace": 0.42})
            bottom = -0.27
        else:  # three panels do not fit side by side in one column: hit rates on top, time below
            fig = plt.figure(figsize=(8.2, 8.4))
            gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.42)
            axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
            bottom = -0.13
        draw(axes, cfg["column_policies"], data, marks, label_size=13 if len(panels) == 1 else 11, ub_lw=2,
             panels=panels)
        fig.legend(legend_handles(2), ["TB easy", "TB medium", "reuse bound", cfg["marks_label_short"]],
                   ncol=2, loc="lower center", bbox_to_anchor=(0.5, bottom), handlelength=1.6, columnspacing=1.2)
        fig.savefig(out / "fig6_sim_policies_column.png", bbox_inches="tight")
        plt.close(fig)
    print(f"wrote {out}/fig6_sim_policies_column.png")


if __name__ == "__main__":
    main()
