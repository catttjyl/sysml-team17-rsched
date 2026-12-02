# Figures

`concept/` has diagrams with no data. `full/` uses the full runs in `results/sql_full_b4n8` and `results/tbench_full_b4n8`: 20 GRPO steps, 4 prompts × 8 rollouts, with the cache on and off. The `n16_*` figures in `full/` use `results/sql_full_n16` (8 prompts × 16 rollouts), the only runs from before the TVCache fix. `simulation/` replays the full Terminal-Bench cache-on runs in the simulator. Tool time counts command execution only; sandbox (container) start is left out or shown on its own.
Regenerate them with `python scripts/plot.py toy full concept` and `python scripts/plot_sim.py`. Each figure is saved as PNG (300 dpi).
The colors mean the same thing in every figure: blue is a hit, orange is a timing miss, and gray is a cold miss.

## `concept/`

| Figure | What it shows | How to read it |
|---|---|---|
| `timing_miss_concept` | A schematic of siblings running independently with TVCache, next to a reuse-aware scheduler. | A timing miss is an identical call that misses only because its first copy is still running. Waiting for that copy turns the miss into a hit and saves one sandbox execution. |

## `full/`

| Figure | What it shows | How to read it |
|---|---|---|
| `miss_classes` | The share of hit, timing-miss and cold-miss calls in each of the 6 runs. | Timing misses are under 0.5% on SQL, but 4 to 8% on Terminal-Bench, as common as hits on easy and almost all reusable calls on medium. |
| `by_turn` | All tool calls and timing misses, grouped by the turn of the call in its rollout, in the 3 cache-on runs. | **H1:** all 89 timing misses are on turn 1, where siblings issue the same call at about the same time. |
| `tool_latency` | Every tool call on a log scale, one row per workload (cache off), with timed-out calls marked. | A Terminal-Bench call takes about 0.55 s, roughly 350× a SQL call (about 1.5 ms). |
| `rollout_timelines` | Real timelines for the 8 siblings of one group per workload (cache on): generation, sandbox start, tool calls and the reward test. | A SQL rollout is almost all generation. A Terminal-Bench rollout is mostly sandbox start and the reward test. |
| `time_budget` | The mean time per rollout over 640 rollouts, split into generation, sandbox start, tool calls, timed-out tool calls and the reward test. | Environment work is about 0% of a SQL rollout and over 90% of a Terminal-Bench rollout. The reward test is about half of it, because `run-tests.sh` installs curl, uv and pytest on every run. |
| `siblings_sql` / `siblings_tb-easy` | One real GRPO group over time: generation, sandbox start, the first copy of a shared call, timing misses, other cold misses, and hits. Full runs, 8 siblings per prompt. | On Terminal-Bench, 7 of 8 siblings issue the same first call while its first copy is still running, so they all miss. On SQL, calls take about 2 ms, so this almost never happens: the whole run has 1 timing miss. |
| `n16_tcp_nodelay_fix` | Median cold-call time and the number of timing misses on SkyRL-SQL: before the fix, after it, and with the cache off. | Adding TCP_NODELAY to TVCache cut each call from 88 ms to 2 ms. The slow calls had also inflated timing misses (7 before the fix, 1 after). |
| `n16_siblings_sql_before_fix` | The same kind of plot for SkyRL-SQL before the TVCache fix, 16 siblings per prompt (task `train-648`). | 4 siblings miss on the same first call. Before the fix each call took about 88 ms instead of 2 ms, which made these collisions more likely. |

## `simulation/`

| Figure | What it shows | How to read it |
|---|---|---|
| `fig6_sim_policies` / `fig6_sim_policies_column` | Simulated policies on the full Terminal-Bench cache-on runs: tool and reward-test hit rate (dashed: reuse bound, every repeated call hits) and total time against default. Bars use the sandbox-lock queue model; diamonds use the recorded sandbox start times. The column version, sized for one poster column, shows default and the two holds. | A 10 s hold gets most of the reuse (tool hits 4.9 → 10.2% on easy, 0 → 5.1% on medium). Its time effect is within ±2% here and inside the model's error. See the Simulator section of the main README. |
