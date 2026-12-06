# Full SkyRL-SQL runs with Qwen2.5-7B, 4 x 8 x 20

The same runs as [`sql_full_b4n8`](../sql_full_b4n8/README.md), with Qwen2.5-7B-Instruct in place of Qwen2.5-1.5B-Instruct. The setup matches the 7B Terminal-Bench runs in [`tbench_full_b4n8_qwen7B`](../tbench_full_b4n8_qwen7B/README.md), and the classes are counted the same way.

## Setup

- 1 node, 4x A100 40GB, Qwen2.5-7B-Instruct, GRPO, async rollout, rollout tensor parallel 2
- SkyRL-SQL train set (653 tasks)
- 20 steps, 4 prompts per step, 8 rollouts per prompt (640 rollouts per run)
- TVCache with the TCP_NODELAY fix
- All other settings are the `launch/run.sh` defaults

| Folder          | Command                                                             |
| --------------- | ------------------------------------------------------------------- |
| `sql_cache-on`  | `WORKLOAD=sql SQL_DATA=sql BATCH=4 N=8 STEPS=20 bash launch/run.sh` |
| `sql_cache-off` | same, plus `CACHE=off`                                              |

## Results

|                                       | Cache on      | Cache off       |
| ------------------------------------- | ------------- | --------------- |
| Tasks seen                            | 80            | 80              |
| Rollouts with no tool call            | 30            | 19              |
| Tool calls                            | 1,037         | 1,231           |
| **Free container starts**             |               |                 |
| Cold / timing / hit                   | 934 / 60 / 43 | 1,074 / 8 / 149 |
| Hit rate                              | 4.1%          | 12.1%           |
| Upper bound                           | 9.9%          | 12.8%           |
| Hits + timing misses on first call    | 69 of 103     | 68 of 157       |
| Timing-miss seconds                   | 6.4           | 0.02            |
| Timing misses where waiting is faster | 55 of 60      | 7 of 8          |
| **As recorded**                       |               |                 |
| Cold / timing / hit                   | 934 / 54 / 49 | 1,074 / 6 / 151 |
| Median cold call (ms)                 | 85            | 1.5             |
| Tool time (s)                         | 76            | 10              |
| Generation time (s)                   | 3,036         | 3,707           |
| Mean step time (s)                    | 27.2          | 35.9            |
| Mean reward                           | 0.294         | 0.295           |

With cache off, "hit" means "would have hit": the same key had already finished.

Hit rate is hits over tool calls. Upper bound adds the timing misses: the hit rate a scheduler could reach by waiting on every one of them.

SQL has no containers, so free container starts change nothing about the runs themselves. The "Free container starts" rows come from replaying each run in the simulator (`sandbox="free"`, default policy), the same as for Terminal-Bench, so the two workloads are counted the same way. They differ a little from the recorded classes because the simulator decides each call's class again. SQL has no reward test call: the reward is not a cached call.

The free-container classes, by call position, are the bars in `figures/timing_free.png`:

```bash
S=results/sql_full_b4n8_qwen7B
python scripts/plot_timing_free.py $S/sql_cache-off $S/sql_cache-on --title "almost all timing misses are at the first call, and they are cheap"
```

## Notes

- **Scheduling can still save almost nothing on SQL.** Tool time is 10-76 s against 3,000-3,700 s of generation, at most 2.5%. All timing misses together are 6.4 s with cache on and 0.02 s with cache off. This fits H2.
- **The 7B model calls tools much more.** It makes 1,037-1,231 tool calls per run, against 224-262 with 1.5B, and only 19-30 rollouts make no tool call.
- **Reuse is no longer only on the first call.** With cache off, 89 of the 157 hits and timing misses are on calls 2-5. Sibling rollouts sometimes run the same sequence of queries. This does not fit H1 as well as the 1.5B runs did. Timing misses are still almost all on the first call: all 60 with cache on, and 6 of 8 with cache off.
- **With cache on, queries are much slower, and hits turn into timing misses.** The median cold call takes 85 ms with cache on and 1.5 ms with cache off. When a query takes 1.5 ms, it has usually finished before a sibling sends the same one, so the sibling hits. At 85 ms the two often overlap, so the sibling has a timing miss. This is why the cache-on run has 43 hits and 60 timing misses against 149 and 8 with cache off. Most of the 85 ms is probably TVCache's own path rather than SQLite, but this is not checked yet.
- **The cache-on run has the shorter step time** (27.2 s vs 35.9 s), unlike Terminal-Bench. Tool time is far too small to explain the gap either way. Generation time is also lower with cache on (3,036 s vs 3,707 s).
- Mean reward is 0.29 in both runs.
- **The cache-off run was run twice.** The first attempt ran out of GPU memory in step 1 on a 40 GB node (nid001049). The second run used the same folder, so the first attempt's 4 timeline files were moved to `sql_cache-off/timeline_crashed_nid001049/`, and `report.json` and `tool_calls.csv` were rebuilt without them.

## Files in each folder

- `report.json`: summary numbers (classes are as recorded)
- `tool_calls.csv`: one row per tool call, with its recorded miss class
- `timeline/`: raw events, one file per worker
- `gpu.csv`: GPU use over time
- `node.txt`: node name, `free -g` and `df -h /tmp` at start
- `tvcache_dump.json`, `tvcache.log`: cache state and server log (cache-on only)
- `train.log`: full training log
