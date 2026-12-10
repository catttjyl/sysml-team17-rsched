# Terminal-Bench easy with Qwen2.5-3B, 4 x 8 x 20

The third model size, between the 1.5B runs in [`tbench_full_b4n8`](../tbench_full_b4n8/README.md) and the 7B runs in [`tbench_full_b4n8_qwen7B`](../tbench_full_b4n8_qwen7B/README.md). Easy only, with the cache on and off, plus one run with the `hold:10` policy in the real veRL agent loop.

## Setup

- 1 node, 4x A100 40GB, Qwen2.5-3B-Instruct, GRPO, async rollout, rollout tensor parallel 1, no offload
- Terminal-Bench easy: 52 tasks pass the oracle check (50 train, 2 validation). The 1.5B and 7B runs used 49 (48 seen), so the tasks drawn at each step differ
- 20 steps, 4 prompts per step, 8 rollouts per prompt (640 rollouts per run)
- Podman sandbox backend, 600 s command timeout, `MIN_TMP_GB=120` (the nodes had about 152 GB of free /tmp)
- Code: `feat/verl-policies` (6292e0b) with the empty-history fix in `rsched/workloads/base.py`. Without that fix, a rollout that runs no command raises `IndexError` when its test key is computed, and the step hangs

| Folder                    | Command                                                                                                                   |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `tb-easy_cache-on`        | `MODEL=.../Qwen2.5-3B-Instruct WORKLOAD=terminal TERMINAL_DATA=terminal_easy BATCH=4 N=8 STEPS=20 MIN_TMP_GB=120 launch/run.sh` |
| `tb-easy_cache-off`       | same, plus `CACHE=off`                                                                                                    |
| `tb-easy_cache-on_hold10` | same as cache on, plus `POLICY=hold:10`                                                                                   |

## Results (as recorded)

|                                     | Cache on       | Cache off    | Cache on, hold:10 |
| ----------------------------------- | -------------- | ------------ | ----------------- |
| Tasks seen                          | 50             | 50           | 50                |
| Rollouts with no tool call          | 156            | 166          | 162               |
| Tool calls                          | 1,036          | 1,011        | 967               |
| Tool calls: cold / timing / hit     | 909 / 58 / 69  | 866 / 63 / 0 | 837 / 16 / 114    |
| Hit rate / upper bound              | 6.7% / 12.3%   | - / 6.2%     | 11.8% / 13.4%     |
| Median cold command (s)             | 0.64           | 0.80         | 0.59              |
| Command time (s)                    | 6,224          | 2,611        | 3,155             |
| Sandbox start, incl. queueing (s)   | 9,842          | 10,400       | 8,115             |
| Reward test time (s)                | 14,938         | 15,474       | 15,552            |
| Timed-out commands (600 s)          | 7              | 2            | 2                 |
| Mean / median step time (s)         | 226 / 83       | 164 / 87     | 172 / 84          |
| Mean reward                         | 0.053          | 0.055        | 0.050             |
| hold:10 waits: filled / gave up     |                |              | tools 53 / 16, tests 15 / 78 |

Command time excludes the sandbox start. With cache off, "timing" means another rollout was running the same call; there are no hits.

## Notes

- **Two steps with hung commands make 60% of the cache-on run's time.** One rollout of `mlflow-register` ran `mlflow server` in the foreground three times. A server never exits, so each call waited the full 600 s and that step took 2,081 s. The other hangs are `mlflow server` and `while read` loops on `jsonl-aggregator`. Because these hangs are random, total time between two real runs says little about a policy: compare policies by replaying one trace in the simulator.
- **hold:10 works for tool calls but gives up on tests.** Timing misses fall from 58 to 16 and the hit rate rises from 6.7% to 11.8%. But 78 of the 93 test waits gave up: tests take 12 s (median), longer than 10 s. This is the case for `hold:10+test:inf`.
- **3B sits between 1.5B and 7B in tool use**: 1.58 tool calls per rollout (1.5B: 0.85, 7B: 2.27, cache off). It solves the most rollouts (35, against 7 and 24).

## Simulated system changes

`scripts/simulate_system.py` replays each run under changes to the container start lock and the command timeout, against the recorded lock and default policy (`queue`). Total time change, with a 95% bootstrap interval over steps:

| Config (default policy)              | Cache on                  | Cache off                 |
| ------------------------------------ | ------------------------- | ------------------------- |
| `hold:10+test:inf` (reuse only)      | -2.7% [-7.3%, -1.3%]      | -4.4%                     |
| 4 start slots (`slots:4`)            | -11.0% [-29.1%, -5.5%]    | -17.1%                    |
| warm pool (`prestart`)               | -12.5% [-32.9%, -6.3%]    | -19.1%                    |
| starts free (ceiling for the above)  | -13.1%                    | -20.3%                    |
| 180 s command timeout (`cap:180`)    | -38.3%                    | -26.9%                    |
| warm pool + 180 s timeout            | -50.8%                    | -46.1%                    |

The same table for all 10 Terminal-Bench runs (1.5B, 3B, 7B) is in the branch README. The cap rows assume later turns are unchanged, although the model would have seen a timeout message instead of the output. Their intervals are wide because a few steps carry the saving.

## Files in each folder

As in the 7B runs: `report.json`, `tool_calls.csv`, `timeline/`, `gpu.csv`, `node.txt`, `train.log`, and `tvcache_dump.json`, `tvcache.log` with the cache on.
