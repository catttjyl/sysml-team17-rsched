# Final figures (Qwen2.5-7B)

All data figures use the full Qwen2.5-7B runs: [`sql_full_b4n8_qwen7B`](../sql_full_b4n8_qwen7B/README.md) and [`tbench_full_b4n8_qwen7B`](../tbench_full_b4n8_qwen7B/README.md). Each run is 20 GRPO steps × 4 prompts × 8 rollouts (640 rollouts), with the cache on and off. Each figure is a PNG at 300 dpi.

The colors mean the same thing in every figure: blue is a hit, orange is a timing miss, and gray is a cold miss.

Regenerate (`concept/` and `full/` come from `scripts/plot.py`, `simulation/` from `scripts/plot_sim.py`):

```bash
python scripts/plot.py full concept --out results/final_figures
python scripts/plot_sim.py --preset final
```

## Conventions

- **Tool time and reward test time leave out container (sandbox) start.** It is shown as its own segment where a figure shows it.
- **Container starts before a reward test are reconstructed.** A rollout that executed no tool call starts its container when its reward test runs. The `score` event does not log that start, so it is reconstructed the way the simulator does it (`rsched/sim/trace.py`). Those seconds are drawn as sandbox start, not reward test. The run READMEs count them the same way.
- **Two versions of the hit / miss classes.**
  - *As recorded*: the classes from the real runs. In these runs, containers start one at a time on the node's start lock. That queue decides which identical calls overlap, and so which calls are timing misses.
  - *Free container starts* (`*_free`): each run is replayed with the simulator under `sandbox="free"` (every start costs nothing) and the default policy (no rollout waits). The simulator then decides each call's class again. Uncacheable calls count as cold. This takes container starts out for every rollout alike, so these are the classes to compare against simulated policies.
- **With the cache off, "hit" means "would have hit"**: the same key had already finished.

## `concept/`

| Figure | What it shows | How to read it |
|---|---|---|
| `timing_miss_concept` | A sketch with no data: siblings running independently with TVCache, next to a reuse-aware scheduler. | A timing miss is an identical call that misses only because its first copy is still running. Waiting for that copy turns the miss into a hit and saves one execution. |

## `full/`

| Figure | What it shows | How to read it |
|---|---|---|
| `time_breakdown` | Generation vs. tool execution time, one bar per rollout, cache off. Only these two are counted: container start, reward tests and framework gaps are not in the bars or the shares. | Tool execution is 0.3% of generation + tool execution on SkyRL-SQL, 31% on Terminal-Bench easy and 43% on medium. For the whole rollout, reward tests included, see `time_budget`. |
| `tool_latency` | Every tool call on a log scale, cache off, with timed-out calls marked. | A median call takes 1.6 ms on SQL, 0.55 s on TB easy and 1.24 s on TB medium. Each TB run has 1 timed-out call. |
| `miss_classes` | Share of hits, timing misses and cold misses among tool calls, in each of the 6 runs, **as recorded**. | Timing misses are 5–8% of tool calls on Terminal-Bench, against 1–8% hits. On TB medium they are almost all the reuse (7.5% timing vs. 1.0% hits, cache on). SQL has 1.5% (cache on) and 1.8% (cache off) timing misses, but each costs a few milliseconds. |
| `miss_classes_free` | The same, with **free container starts**. | Classes shift most on TB medium: hits rise from 1.0% to 4.8% and timing misses fall from 7.5% to 3.7% (cache on). In the recorded runs, queueing for the start lock made identical first calls overlap. Easy changes by under 1 point, and SQL not at all. |
| `by_turn` | All tool calls and timing misses by turn, cache-on runs, **as recorded**. | **H1:** 96% of timing misses are on turn 1, where a prompt's siblings issue the same call at about the same time. |
| `by_turn_free` | The same, with **free container starts**. | H1 still holds: 86% are on turn 1. A few more are on turn 2 (7–11 per Terminal-Bench run, none on SQL). |
| `by_position_free_calls` | Cache-on runs of all three workloads, with **free container starts** and the default policy: calls by position (tool call 1, 2, ... and the reward test), split into hit / timing / cold. Each position has one bar per workload, always in the order SQL, TB easy, TB medium; the workload is named under its bar, in its color. The number above a bar is its timing misses. Positions with no timing miss in any run (tool calls 4–5) are not shown. The position is the tool call's index in the rollout, not its turn: on SQL, 13 rollouts make their first tool call after a turn without one (none of them is a timing miss). | Of 323 timing misses, 37% are at the first call and 56% at the reward test (TB only: SQL has no cached test). |
| `by_position_free_seconds` | The same runs and positions: a box plot (log axis) of the command seconds of each timing miss, which is what waiting for the running copy would save. Boxes are in the workload colors, in the same slots. Medians along the top. Only tool calls 1–2 and the reward test are shown: tool call 3 has 2 timing misses in all, and 4–5 none. Calls whose own time is 0 in the trace are left out (they replayed earlier hits first; 1 TB medium reward test). The figure has the same height as `by_position_free_calls`, to sit beside it. | A first-call timing miss takes a median 0.0039 s (SQL), 1.2 s (TB easy) or 1.6 s (TB medium). A reward-test timing miss takes 15–16 s. The few second-call timing misses take 5.7–9.8 s. |
| `rollout_timelines` | Real timelines of the 8 siblings of one group per workload (cache on): generation, sandbox start, tool calls and the reward test. | A SQL rollout is almost all generation. A Terminal-Bench rollout is mostly sandbox start, tool calls and the reward test. |
| `time_budget` | Mean seconds per rollout over 640 rollouts (cache on), split into generation, sandbox start, tool calls, timed-out calls and the reward test. | SQL: 5.7 s, 99.6% generation. TB easy: 67.9 s, of which 41% is sandbox start, 34% reward test, 12% tool calls and 13% generation. TB medium: 97.7 s, 43% sandbox start, 27% reward test, 14% tool calls, 13% generation. |
| `siblings_sql`, `siblings_tb-easy`, `siblings_tb-medium` | One real GRPO group over time, the group with the most recorded timing misses: generation, sandbox start, the first copy of a shared call, timing misses, other cold misses and hits. | On SQL, 6 of 8 siblings send the same first call within about 4 ms of each other, while its 8 ms first copy runs; a seventh sends it 0.5 s later and hits. On TB, a call is looked up *before* its container starts. A sibling misses because the first copy (its own container start included) is still in flight at lookup. It then queues for the start lock (up to about 70 s on medium) before it runs the call itself. A scheduler that held it would save both the start and the call. |
| `timing_free_tb`, `timing_free_sql` | With free container starts and the default policy, per run and by position (tool call 1, 2, ... and the reward test). Left: calls split into hit / timing / cold, labeled with the number of timing misses. Middle: a box plot (log axis) of the command seconds of each timing miss, which is what waiting for the running copy would save. Box: 25th–75th percentile; line: median; whiskers: 1.5 IQR; dots: calls beyond them. The label at the top is the median, with n when there are under 5 timing misses. Positions with no timing miss have no box. Right: each timing miss, its wait for the running copy vs. running it itself. | Medians, not means: command times have long tails (e.g. TB medium cache-on first-call timing misses: mean 8.1 s, median 1.6 s). On Terminal-Bench, a first-call timing miss takes a median 0.57–1.6 s, a reward-test timing miss 11–17 s. The reward tests also hold most timing-miss seconds in total (1,248–3,658 s per run, against 55–440 s for tool calls). The few second-call timing misses (5–12 per run) take a median 5.7–9.8 s, except on TB easy cache-off (0.54 s). Left out of the box plot: 2 timing misses on TB medium cache-on whose own time is 0 in the trace (each replayed an earlier hit first, and its own share cannot be separated). For 105–147 of the 132–166 timing misses per run, waiting would be faster than running the call again. On SQL, timing misses are all at the first call and take a median 3.1 ms (cache off) or 3.9 ms (cache on). |

## `simulation/`

| Figure | What it shows | How to read it |
|---|---|---|
| `fig6_sim_policies` | Simulated policies on the TB easy and medium cache-on traces: tool-call and reward-test hit rates (dashed: reuse bound, every repeated key hits), and total time against default. Bars use free container starts, and diamonds use the start-lock queue (as run). Generations share the GPU (`gpu="shared"`). Policies: default, hold ≤ 10 s, hold ≤ 10 s with no limit for reward tests (`hold:10+test:inf`), hold with no limit, and scout ≤ 30 s. | Holding reward tests with no limit raises the reward-test hit rate from 10% / 2% (easy / medium) to the 20% bound. A 10 s hold gets only 12% / 6%, because most tests take longer than 10 s. Tool-call hits reach 12% / 8% with the 10 s hold, against a 13% / 9% bound. With free starts, holds change total time by −0.7% to +0.5%. With the start lock, they save 2–4%, because fewer containers start. Scout costs +4% to +6% with free starts. |
| `fig6_sim_policies_column` | The same for one poster column: default, hold ≤ 10 s, and hold ≤ 10 s with reward tests held without a limit. | As above. |

Limits: no container model is validated for non-default schedules, so read time changes of a few percent as within the model's error. See the Simulator section of the [main README](../../README.md#simulator).

## Not included

- The `n16_*` figures (the TVCache TCP_NODELAY fix) exist only for Qwen2.5-1.5B; see [`midpoint_figures_integration`](../midpoint_figures_integration/README.md).
- The real run with a policy (`results/policy_runs_qwen7B`) is not plotted here.
