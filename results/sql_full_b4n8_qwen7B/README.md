# Full SkyRL-SQL runs with Qwen2.5-7B, 4 x 8 x 20

The same runs as [`sql_full_b4n8`](../sql_full_b4n8/README.md), with Qwen2.5-7B-Instruct in place of Qwen2.5-1.5B-Instruct. The setup matches the 7B Terminal-Bench runs in [`tbench_full_b4n8_qwen7B`](../tbench_full_b4n8_qwen7B/README.md), and the classes are counted the same way.

## Setup

- 1 node, 4x A100 80GB, Qwen2.5-7B-Instruct, GRPO, async rollout, rollout tensor parallel 2
- SkyRL-SQL train set (653 tasks)
- 20 steps, 4 prompts per step, 8 rollouts per prompt (640 rollouts per run)
- TVCache with the TCP_NODELAY fix
- All other settings are the `launch/run.sh` defaults

| Folder          | Command                                                             |
| --------------- | ------------------------------------------------------------------- |
| `sql_cache-on`  | `WORKLOAD=sql SQL_DATA=sql BATCH=4 N=8 STEPS=20 bash launch/run.sh` |
| `sql_cache-off` | same, plus `CACHE=off`                                              |

## Results

|                                       | Cache on         | Cache off        |
| ------------------------------------- | ---------------- | ---------------- |
| Tasks seen                            | 80               | 80               |
| Rollouts with no tool call            | 15               | 30               |
| Tool calls                            | 1,362            | 1,296            |
| **Free container starts**             |                  |                  |
| Cold / timing / hit                   | 1,183 / 20 / 159 | 1,126 / 23 / 147 |
| Hit rate                              | 11.7%            | 11.3%            |
| Upper bound                           | 13.1%            | 13.1%            |
| Hits + timing misses on first call    | 82 of 179        | 97 of 170        |
| Timing-miss seconds                   | 1.1              | 3.3              |
| Timing misses where waiting is faster | 16 of 20         | 16 of 23         |
| **As recorded**                       |                  |                  |
| Cold / timing / hit                   | 1,183 / 20 / 159 | 1,126 / 23 / 147 |
| Median cold call (ms)                 | 2.0              | 1.6              |
| Tool time (s)                         | 10               | 12               |
| Generation time (s)                   | 3,638            | 4,063            |
| Mean step time (s)                    | 31.3             | 36.9             |
| Mean reward                           | 0.219            | 0.244            |

With cache off, "hit" means "would have hit": the same key had already finished.

Hit rate is hits over tool calls. Upper bound adds the timing misses: the hit rate a scheduler could reach by waiting on every one of them.

SQL has no containers, so free container starts change nothing about the runs themselves. The "Free container starts" rows come from replaying each run in the simulator (`sandbox="free"`, default policy), the same as for Terminal-Bench, so the two workloads are counted the same way. In these runs the replay gives the same classes as the recorded runs. SQL has no reward test call: the reward is not a cached call.

## Notes

- **Scheduling can still save almost nothing on SQL.** Tool time is 10-12 s against 3,600-4,100 s of generation, under 0.4%. All timing misses together are 1.1 s with cache on and 3.3 s with cache off. This fits H2.
- **The cache costs almost nothing per call, so cache on and cache off look alike.** The median cold call takes 2.0 ms with cache on and 1.6 ms with cache off. Hit rates are 11.7% and 11.3%, and the upper bound is 13.1% in both. The 1.5B runs looked the same way (4.2% and 4.5%).
- **The 7B model calls tools much more.** It makes 1,296-1,362 tool calls per run, against 224-262 with 1.5B, and only 15-30 rollouts make no tool call.
- **Reuse is no longer only on the first call.** 97 of 179 hits and timing misses are on calls 2-5 with cache on, and 73 of 170 with cache off. Sibling rollouts sometimes run the same sequence of queries. This does not fit H1 as well as the 1.5B runs did. Timing misses are still all on the first call (20 of 20 with cache on, 23 of 23 with cache off).
- **The cache-on run has the shorter step time** (31.3 s vs 36.9 s). Tool time is far too small to explain the gap. Generation time is also lower with cache on (3,638 s vs 4,063 s), and the two runs ran on different nodes.
- Mean reward is 0.22 with cache on and 0.24 with cache off.

## Files in each folder

- `report.json`: summary numbers (classes are as recorded)
- `tool_calls.csv`: one row per tool call, with its recorded miss class
- `timeline/`: raw events, one file per worker
- `gpu.csv`: GPU use over time
- `node.txt`: node name, `free -g` and `df -h /tmp` at start
- `tvcache_dump.json`, `tvcache.log`: cache state and server log (cache-on only)
- `train.log`: full training log
