"""Real veRL runs: hit rates of default vs. a policy, against the reuse bound.

    python scripts/plot_real_runs.py \
        --pair "TB easy" results/tbench_full_b4n8_qwen7B/tb-easy_cache-on \
                         results/policy_runs_qwen7B/tb-easy_cache-on_hold10-testinf \
        --pair "TB medium" results/tbench_full_b4n8_qwen7B/tb-medium_cache-on \
                           results/policy_runs_qwen7B/tb-medium_cache-on_hold10-testinf_pool \
        --out results/final_figures/real/real_runs.png

Each --pair is a label, a default run and a policy run. Two panels: tool-call hit
rate and reward-test hit rate. Bars are the recorded hit rates; the dashed tick
over each bar is that run's reuse bound (every repeat of a cacheable key hits).

* Tool hit rate: report.json (hits / tool calls).
* Test hit rate: score events faster than TRACE_HIT_S (served from the cache),
  over all scored rollouts. The same rule the simulator's loader uses.
* Reuse bound: rsched.sim's ``reuse_bound`` (calls - distinct keys), which does
  not depend on the policy the run used.

"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsched.sim import Policy, load_run, simulate, summarize  # noqa: E402
from rsched.sim.trace import TRACE_HIT_S  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e2dc"  # same as scripts/plot.py
HIT, COLD = "#2a78d6", "#b5b3ad"

plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 300,
})


def run_rates(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "report.json")) as fh:
        term = json.load(fh)["terminal"]
    scores = []
    for path in glob.glob(os.path.join(run_dir, "timeline", "*.jsonl")):
        with open(path) as fh:
            for line in fh:
                if '"score"' in line:
                    e = json.loads(line)
                    if e.get("ev") == "score":
                        scores.append(e["t_end"] - e["t_start"] < TRACE_HIT_S)
    bounds = summarize(simulate(load_run(run_dir), Policy.parse("default"), sandbox="fixed"))
    policy = ""
    for path in glob.glob(os.path.join(run_dir, "timeline", "*.jsonl")):
        with open(path) as fh:
            for line in fh:
                if '"rollout_start"' in line:
                    policy = json.loads(line).get("policy", "") or "default"
                    break
        if policy:
            break
    return {
        "policy": policy or "default",
        "tool": term["hit_rate"],
        "test": sum(scores) / len(scores) if scores else 0.0,
        "tool_bound": bounds["tool"]["reuse_bound"],
        "test_bound": bounds["test"]["reuse_bound"],
    }


def plot(groups: list[tuple[str, dict, dict]], out: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    w = 0.36
    for ax, kind, name in ((axes[0], "tool", "Tool-call hit rate"), (axes[1], "test", "Reward-test hit rate")):
        for i, (label, base, pol) in enumerate(groups):
            for j, (r, color) in enumerate(((base, COLD), (pol, HIT))):
                x = i + (j - 0.5) * w
                v = 100 * r[kind]
                ax.bar(x, v, w * 0.92, color=color)
                inside = v > 3  # inside the bar's top, so it never collides with the bound tick
                ax.text(x, v - 0.4 if inside else v + 0.4, f"{v:.1f}%", ha="center", va="top" if inside else "bottom",
                        fontsize=10, color="white" if inside and j else INK)
                b = 100 * r[f"{kind}_bound"]
                ax.plot([x - w * 0.46, x + w * 0.46], [b, b], color=INK2, linestyle=(0, (3, 2)), linewidth=1.4)
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_title(name, fontsize=13, color=INK, loc="left")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    top = max(100 * max(r[k] for g in groups for r in g[1:] for k in ("tool_bound", "test_bound", "tool", "test")), 1)
    for ax in axes:
        ax.set_ylim(0, top * 1.18)
    pol = groups[0][2]["policy"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLD), plt.Rectangle((0, 0), 1, 1, color=HIT),
               plt.Line2D([], [], color=INK2, linestyle=(0, (3, 2)))]
    fig.legend(handles, ["default", pol, "reuse bound of that run"], loc="lower center", ncol=3, fontsize=11)
    if title:
        fig.suptitle(title, fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95 if title else 1))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=3, action="append", metavar=("LABEL", "DEFAULT_RUN", "POLICY_RUN"), required=True)
    ap.add_argument("--out", default="results/final_figures/real/real_runs.png")
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    groups = []
    for label, base, pol in args.pair:
        b, p = run_rates(base), run_rates(pol)
        print(f"{label}: default tool {100*b['tool']:.1f}% test {100*b['test']:.1f}% | "
              f"{p['policy']} tool {100*p['tool']:.1f}% test {100*p['test']:.1f}% | "
              f"bounds tool {100*b['tool_bound']:.1f}/{100*p['tool_bound']:.1f}% "
              f"test {100*b['test_bound']:.1f}/{100*p['test_bound']:.1f}%")
        groups.append((label, b, p))
    plot(groups, args.out, args.title)


if __name__ == "__main__":
    main()
