# Final real runs: Qwen2.5-7B, `default` vs `hold:10+test:inf`

Every pair below uses the same code, environment settings and task order in every step, so the only difference is the policy (checked: the 32 rollouts of each step cover the same tasks in both runs).
All runs: 1 Perlmutter node, 4× A100 80 GB, vLLM TP 2, GRPO with 4 prompts × 8 rollouts per step, at most 6 turns, TVCache on.
Run directories are in [`policy_runs_qwen7B/`](policy_runs_qwen7B/).

| Pair | Tasks | Steps | Settings (both runs) | Runs |
|---|---|---|---|---|
| TB easy, 3 epochs (×2) | 48 (`terminal_easy48`) | 36 (12 per epoch) | 4 start slots, warm pool, 180 s cmd limit, 30 s idle test stop | `tb-easy_3ep_{default,hold-10_test-inf}_7B`, same with `_r2` |
| TB medium | 110 (`terminal_medium`: 111 train rows, 1 dropped by veRL as an overlong prompt) | first 16 (under 1 epoch) | 4 start slots, warm pool, 600 s cmd limit | `tb-medium_default_pool_7B`, `tb-medium_hold-10_test-inf_pool_7B` |

Reward tests stay bounded with `test:inf`: a test is stopped at 180 s (`test_timeout`), and in the easy pairs after 30 s without output.

## TB easy, 3 epochs, two pairs

| Pair | Policy | Tool hit rate | Reuse bound | Share of bound | Timing misses | Test hit rate (bound) | Train time | Reward |
|---|---|---|---|---|---|---|---|---|
| 1 | default | 13.0% | 16.7% | 78% | 93 | 15.5% (22.3%) | 59.2 min | 0.069 |
| 1 | Hold | **16.6%** | 17.2% | **97%** | **16** | **18.1%** (19.4%) | 62.5 min | 0.071 |
| 2 | default | 14.4% | 18.4% | 78% | 133 | 12.1% (18.5%) | 66.2 min | 0.066 |
| 2 | Hold | **15.7%** | 16.2% | **97%** | **16** | **19.7%** (20.9%) | 57.0 min | 0.076 |

The reuse bound is the reuse available in that run's own trace (calls minus distinct keys); runs differ because the model's commands differ. A test counts as a hit when its score comes back in under 1 s.

![Easy, 3 epochs, two pairs](final_figures/real/real_runs_7b_3ep.png)

Per epoch (tool hit rate / test hit rate):

| Pair | Policy | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|---|
| 1 | default | 2.6% / 0.5% | 16.1% / 19.3% | 20.6% / 26.8% |
| 1 | Hold | **9.9% / 11.7%** | 17.9% / 21.1% | 21.2% / 21.6% |
| 2 | default | 3.3% / 0.0% | 16.3% / 16.9% | 19.9% / 19.3% |
| 2 | Hold | **9.3% / 13.3%** | 17.8% / 19.5% | 18.9% / 26.3% |

## TB medium, first 16 steps

The Hold run reached the 3 h 30 min interactive limit at step 16 (steps 11 to 13 took 17 to 31 min each), so both runs are compared over steps 1 to 16, where the task sets match.

| Policy | Tool hit rate | Timing misses | Test hit rate | Mean step | Reward |
|---|---|---|---|---|---|
| default | 1.8% (19/1044) | 50 | 2.0% | 396 s | 0.002 |
| Hold | **5.5%** (59/1073) | **17** | **18.8%** | 450 s | 0.002 |

## What this shows

- On easy, Hold gets 97% of the reuse in its trace in both pairs; default gets 78%. Timing misses fall from 93 and 133 to 16.
- Hold's lead comes from epoch 1, before any task repeats: siblings can only share results if one waits for the other. From epoch 2 both policies hit results cached in earlier epochs, and they end up close.
- Training time shows no consistent cost on easy (+5.6% in pair 1, −14% in pair 2), and reward is unchanged.
- On medium, Hold gets 3× the tool hits and 9× the test hits, but steps took 14% longer on average. Medium steps are dominated by a few slow rollouts (the longest steps took 30 min in both runs), so 16 steps do not settle the time difference.
- An earlier medium Hold run (`tb-medium_cache-on_hold10-testinf_pool`, 4.8% tool / 16.4% test hits, 20 steps) trained on a different dataset (89 train rows, filtered by the oracle check, vs 111 here), so its task order differs and it is kept for reference only.
- The medium set here was not filtered by the oracle check (`check_tbench_oracle.py`), so it includes tasks whose reference solution does not pass; this adds rollouts that cannot earn reward but does not change the comparison, since both runs use the same set.
- The warm pool did not work on medium: it predicts each step's tasks from `train.parquet`, but veRL dropped one overlong prompt, so the sampling order differed and no step matched (0/20, 0/17; easy 36/36). Pool starts on medium (3/480, 7/399) were therefore wasted, in both runs equally.

## Reproduce

```bash
python scripts/summarize_runs.py --epoch-steps 12 results/policy_runs_qwen7B/tb-easy_3ep_default_7B results/policy_runs_qwen7B/tb-easy_3ep_hold-10_test-inf_7B
python scripts/summarize_runs.py --epoch-steps 16 results/policy_runs_qwen7B/tb-medium_default_pool_7B results/policy_runs_qwen7B/tb-medium_hold-10_test-inf_pool_7B  # epoch 1 row = steps 1-16
python scripts/plot_real_runs.py --pair "Easy, run 1" results/policy_runs_qwen7B/tb-easy_3ep_default_7B results/policy_runs_qwen7B/tb-easy_3ep_hold-10_test-inf_7B \
  --pair "Easy, run 2" results/policy_runs_qwen7B/tb-easy_3ep_default_7B_r2 results/policy_runs_qwen7B/tb-easy_3ep_hold-10_test-inf_7B_r2 \
  --out results/final_figures/real/real_runs_7b_3ep.png --title "Qwen2.5-7B, TB easy, 3 epochs (36 steps), two pairs"
```

Launch (regular QOS; these runs used the interactive QOS with the same variables):

```bash
sbatch -A <account> -C "gpu&hbm80g" -t 03:30:00 --export=ALL,MIN_TMP_GB=150,WORKLOAD=terminal,TERMINAL_DATA=terminal_easy48,BATCH=4,N=8,STEPS=36,TP=2,CACHE=tvcache,POLICY=hold:10+test:inf,RSCHED_START_SLOTS=4,RSCHED_PRESTART=1,RSCHED_CMD_TIMEOUT=180,RSCHED_IDLE_TIMEOUT_TEST=30,NAME=tb-easy_3ep_hold-10_test-inf_7B launch/train.sbatch
```

## Notes

- Two medium images (`qemu-startup`, `qemu-alpine-ssh`) no longer build as written: Debian removed the bullseye security packages they pin. We built them with the `debian-security` source line removed, so apt installs the same packages from the main bullseye archive.
- Test hits by score time can differ slightly from executed-test counts (pair 1 Hold: 18.1% vs 18.7%). Tables use score time, as `report.json` does.
