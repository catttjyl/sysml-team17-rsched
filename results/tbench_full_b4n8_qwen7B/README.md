# Full Terminal-Bench runs with Qwen2.5-7B, 4 x 8 x 20

The same runs as [`tbench_full_b4n8`](../tbench_full_b4n8/README.md), with Qwen2.5-7B-Instruct in place of Qwen2.5-1.5B-Instruct. Hit and miss classes are recomputed with free container starts: see [How the classes are counted](#how-the-classes-are-counted).

## Setup

- 1 node, 4x A100 80GB, Qwen2.5-7B-Instruct, GRPO, async rollout, rollout tensor parallel 2
- Terminal-Bench easy (49 tasks) and medium (88 tasks after filtering, 89 before)
- 20 steps, 4 prompts per step, 8 rollouts per prompt (640 rollouts per run)
- Podman sandbox backend, 600 s command timeout (`RSCHED_CMD_TIMEOUT`)
- TVCache with the TCP_NODELAY fix and the worker memory fix
- All other settings are the `launch/run.sh` defaults

| Folder                | Command                                                                                 |
| --------------------- | --------------------------------------------------------------------------------------- |
| `tb-easy_cache-on`    | `WORKLOAD=terminal TERMINAL_DATA=terminal_easy BATCH=4 N=8 STEPS=20 TP=2 launch/run.sh` |
| `tb-easy_cache-off`   | same, plus `CACHE=off`                                                                  |
| `tb-medium_cache-on`  | same as easy, with `TERMINAL_DATA=terminal_medium`                                      |
| `tb-medium_cache-off` | same, plus `CACHE=off`                                                                  |

## Results

|                                        | Easy, cache on   | Easy, cache off  | Medium, cache on | Medium, cache off |
| -------------------------------------- | ---------------- | ---------------- | ---------------- | ----------------- |
| Tasks seen                             | 48               | 48               | 80               | 80                |
| Rollouts with no tool call             | 116              | 113              | 152              | 162               |
| Tool calls                             | 1,455            | 1,452            | 1,288            | 1,239             |
| **Free container starts**              |                  |                  |                  |                   |
| Tool calls: cold / timing / hit        | 1,267 / 73 / 115 | 1,264 / 67 / 121 | 1,178 / 48 / 62  | 1,145 / 41 / 53   |
| Hit rate                               | 7.9%             | 8.3%             | 4.8%             | 4.3%              |
| Upper bound                            | 12.9%            | 12.9%            | 8.5%             | 7.6%              |
| Hits + timing misses on first call     | 139 of 188       | 146 of 188       | 97 of 110        | 83 of 94          |
| Reward tests: cold / timing / hit      | 510 / 64 / 66    | 521 / 65 / 54    | 508 / 118 / 11   | 508 / 125 / 7     |
| Timing-miss seconds, tool / test       | 251 / 1,415      | 55 / 1,248       | 440 / 3,618      | 94 / 3,658        |
| Timing misses where waiting is faster  | 105 of 137       | 125 of 132       | 123 of 166       | 147 of 166        |
| **As recorded**                        |                  |                  |                  |                   |
| Tool calls: cold / timing / hit        | 1,267 / 80 / 108 | 1,264 / 73 / 115 | 1,178 / 97 / 13  | 1,145 / 80 / 14   |
| Median cold call (s)                   | 1.13             | 0.55             | 1.19             | 1.24              |
| Tool time (s)                          | 5,312            | 2,590            | 10,299           | 5,490             |
| Reward test time (s)                   | 14,599           | 9,742            | 16,914           | 17,373            |
| Sandbox start (s)                      | 17,939           | 10,658           | 27,158           | 18,239            |
| - before a tool call (logged)          | 14,331           | 8,272            | 20,684           | 13,404            |
| - before a reward test (reconstructed) | 3,608 (85 tests) | 2,386 (113)      | 6,474 (151)      | 4,835 (162)       |
| Timed-out calls                        | 0                | 1                | 3                | 1                 |
| Generation time (s)                    | 5,614            | 5,663            | 8,126            | 7,165             |
| Mean step time (s)                     | 171              | 143              | 304              | 262               |
| Mean reward                            | 0.041            | 0.038            | 0.003            | 0.002             |

With cache off, "hit" means "would have hit": the same key had already finished.

Hit rate is hits over tool calls. Upper bound adds the timing misses: the hit rate a scheduler could reach by waiting on every one of them. "Waiting is faster" means the identical call already running would finish before this rollout could run the call itself.

Tool time, reward test time and median cold call count command execution only: `t_end - t_start - sandbox_start_s`.

A reward test starts a container when its rollout has none: the rollout executed no tool call (none, or all were hits). The `score` event does not log that start, so it is reconstructed the way the simulator does it (`rsched/sim/trace.py`).

## How the classes are counted

The recorded classes depend on container starts. Starts go one at a time on a node (the podman start lock), so a rollout's first call is delayed by however long it queued. That decides which identical calls overlap, and so which are timing misses and which are hits.

To leave container starts out for every rollout alike, each run is replayed with the simulator (`rsched/sim`) under `sandbox="free"`, where every start costs nothing, and the default policy, where no rollout waits for another. The simulator then decides each call's class again. Uncacheable calls (timeouts, errors) count as cold. The "Free container starts" rows come from this replay; the "As recorded" rows come from the trace.

The free-container classes, by call position, are the bars in [`final_figures/full/timing_free_tb.png`](../final_figures/full/timing_free_tb.png), drawn with the other final figures:

```bash
python scripts/plot.py full --out results/final_figures
```

Medium with cache on has 2 more tool calls in its timeline than in `tool_calls.csv`: they have no call position and are left out here.

## Notes

- **Container starts change the classes on medium.** With free starts, hits go from 13-14 to 53-62 and timing misses from 80-97 to 41-48. In the recorded runs, queueing for the start lock made identical first calls overlap. On easy the classes barely change.
- **Most reuse is still on the first tool call:** 74-88% of hits and timing misses. This mostly fits H1. Unlike with 1.5B, some reuse is on later calls, mostly the second (12-21 hits on easy).
- **The 7B model calls tools more.** It makes 1,239-1,455 tool calls per run, against 546-610 with 1.5B. Between 113 and 162 rollouts still make no tool call. One way this happens: a rollout ends, with reward 0, when the model writes a tool call the parser cannot read (mostly `Invalid \escape` in the JSON).
- **Most reusable seconds are reward tests, and most of those test an untouched container.** Test timing misses are 1,248-3,658 s, against 55-440 s for tool calls. But 40-98 of the 64-125 test timing misses, and most test hits on easy, come from rollouts that made no tool call. Their history is empty, so the test result is fixed for each task: running it once per task would get the same saving without a scheduler. Fixing tool-call parsing would also shrink this.
- **Waiting usually beats running.** For most timing misses (105-147 of 132-166), the identical call already running finishes sooner than running it again.
- **Cache-on runs are slower than cache-off runs, as with 1.5B.** Mean step time is 171 s vs 143 s on easy and 304 s vs 262 s on medium. Commands are slower too: on easy, the median cold call is 1.13 s vs 0.55 s and executed tests take 14,599 s vs 9,742 s.
- **Timeouts no longer dominate tool time.** There are 0-3 timed-out calls (up to 1,802 s on medium with cache on), against most of the tool time with 1.5B.
- **Generation is no longer the small part.** Generation time is 5,614-8,126 s, about 5x the 1.5B runs, and about half the reward test time.
- Rewards are still near zero (0.002-0.041).

## Files in each folder

- `report.json`: summary numbers (tool seconds here include sandbox start; classes are as recorded)
- `tool_calls.csv`: one row per tool call, with its recorded miss class
- `timeline/`: raw events, one file per worker (`tool` events carry `sandbox_start_s`)
- `gpu.csv`: GPU use over time
- `node.txt`: node name, `free -g` and `df -h /tmp` at start
- `tvcache_dump.json`, `tvcache.log`: cache state and server log (cache-on only)
- `train.log`: full training log
