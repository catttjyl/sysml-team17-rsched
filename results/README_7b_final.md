# Final real runs: Qwen2.5-7B, `default` vs `hold:10+test:inf`

Two pairs, each with the same environment settings for both policies, so the only difference is the policy.
All runs: 1 node, 4× A100 80 GB, TP 2, 4 prompts × 8 rollouts per step, at most 6 turns, TVCache on.
Run directories are in [`policy_runs_qwen7B/`](policy_runs_qwen7B/).

| Pair | Tasks | Steps | Settings (both runs) | default run | Hold run |
|---|---|---|---|---|---|
| TB easy, 3 epochs | 48 (`terminal_easy48`) | 36 (12 per epoch) | 4 start slots, warm pool, 180 s cmd limit, 30 s idle test stop | `tb-easy_3ep_default_7B` | `tb-easy_3ep_hold-10_test-inf_7B` |
| TB medium | 113 (`terminal_medium`) | 20 (under 1 epoch) | 4 start slots, warm pool, 600 s cmd limit | `tb-medium_default_pool_7B` | `tb-medium_cache-on_hold10-testinf_pool` |

Reward tests stay bounded with `test:inf`: a test is stopped at 180 s (`test_timeout`), and in the easy pair after 30 s without output.

## Results

| Pair | Policy | Tool hit rate (bound) | Timing misses | Test hit rate (bound) | Train time | Reward |
|---|---|---|---|---|---|---|
| Easy, 3 epochs | default | 13.0% (16.7%) | 93 | 15.5% (22.3%) | 59.2 min | 0.069 |
| Easy, 3 epochs | Hold | **16.6%** (17.2%) | **16** | **18.1%** (19.4%) | 62.5 min | 0.071 |
| Medium | default | 2.1% (7.7%) | 75 | 1.9% (17.8%) | 127.5 min | 0.002 |
| Medium | Hold | **4.8%** (8.1%) | **44** | **16.4%** (17.8%) | 98.6 min | 0.008 |

The bound is the reuse available in that run's own trace (calls minus distinct keys). A test counts as a hit when its score comes back in under 1 s.

![Easy, 3 epochs](final_figures/real/real_runs_7b_3ep.png)
![Medium, same settings](final_figures/real/real_runs_7b_medium_matched.png)

### Easy, per epoch

| Policy | Epoch | Tool hit rate | Timing misses | Test hit rate | Mean step (s) | Reward |
|---|---|---|---|---|---|---|
| default | 1 | 2.6% | 73 | 0.5% | 126 | 0.068 |
| default | 2 | 16.1% | 13 | 19.3% | 86 | 0.065 |
| default | 3 | 20.6% | 7 | 26.8% | 58 | 0.076 |
| Hold | 1 | **9.9%** | 12 | **11.7%** | 139 | 0.055 |
| Hold | 2 | 17.9% | 4 | 21.1% | 80 | 0.081 |
| Hold | 3 | 21.2% | 0 | 21.6% | 65 | 0.078 |

## What this shows

- Hold gets close to all the reuse in its trace on easy (16.6% of a 17.2% bound); default gets 13.0% of 16.7%. Timing misses fall from 93 to 16.
- Hold's lead comes from epoch 1, before any task repeats: siblings can only share results if one waits for the other. From epoch 2 both policies hit results cached in earlier epochs, and they end up close.
- Cost on easy: about 5% more training time, same reward. On medium Hold was 23% faster (mean step 285 s vs 372 s), since identical slow tests are run once instead of 8 times. These are single runs on different nodes with different model outputs, so treat the time difference as one data point.
- The warm pool served most container starts on easy (816/859 and 769/868) but few on medium (3/480 and 37/477).

## Reproduce

```bash
python scripts/summarize_runs.py --epoch-steps 12 results/policy_runs_qwen7B/tb-easy_3ep_default_7B results/policy_runs_qwen7B/tb-easy_3ep_hold-10_test-inf_7B
python scripts/summarize_runs.py results/policy_runs_qwen7B/tb-medium_default_pool_7B results/policy_runs_qwen7B/tb-medium_cache-on_hold10-testinf_pool
python scripts/plot_real_runs.py --pair "Easy, 3 epochs" results/policy_runs_qwen7B/tb-easy_3ep_default_7B results/policy_runs_qwen7B/tb-easy_3ep_hold-10_test-inf_7B \
  --out results/final_figures/real/real_runs_7b_3ep.png --title "Qwen2.5-7B, TB easy, 3 epochs (36 steps)"
```

Launch (regular QOS; the runs here used the interactive QOS with the same variables):

```bash
sbatch -A <account> -C "gpu&hbm80g" -t 03:30:00 --export=ALL,MIN_TMP_GB=150,WORKLOAD=terminal,TERMINAL_DATA=terminal_easy48,BATCH=4,N=8,STEPS=36,TP=2,CACHE=tvcache,POLICY=hold:10+test:inf,RSCHED_START_SLOTS=4,RSCHED_PRESTART=1,RSCHED_CMD_TIMEOUT=180,RSCHED_IDLE_TIMEOUT_TEST=30,NAME=tb-easy_3ep_hold-10_test-inf_7B launch/train.sbatch
```

## Notes

- The medium default run replaces the earlier comparison, where the default run had 1 start slot and no warm pool while the Hold run had 4 and the pool.
- Two medium images (`qemu-startup`, `qemu-alpine-ssh`) no longer build as written: Debian removed the bullseye security packages they pin. We built them with the `debian-security` source line removed, so apt installs the same packages from the main bullseye archive.
- The easy Hold run's test hits differ slightly by definition: 18.1% by score time, 18.7% by executed tests (`RSCHED_TRACE_TESTS` events). Tables use score time, as `report.json` does.
