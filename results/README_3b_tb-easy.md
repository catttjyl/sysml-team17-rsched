# All runs at a glance: reuse-aware rollout scheduling (Qwen2.5-3B, Terminal-Bench easy)

Ten real GRPO training runs on Perlmutter (not simulations), 2026-12-06.

Every run uses the same setup:
- veRL GRPO, Qwen2.5-3B-Instruct, 1 node with 4x A100
- Terminal-Bench 1 easy tasks; 20 steps × 4 tasks × 8 rollouts = 640 rollouts
- TVCache on, one container per rollout, reward = the task's pytest passes
- the same task order

The runs differ only in the scheduling policy and in which system changes are switched on.

Details per phase:
- [`replay_3b_tb-easy.md`](replay_3b_tb-easy.md): every policy replayed on the same 10 recorded runs, which removes run-to-run noise
- [`phase1_3b_tb-easy/README.md`](phase1_3b_tb-easy/README.md): runs P1–P7
- [`phase2_3b_tb-easy/README.md`](phase2_3b_tb-easy/README.md): runs Q1–Q3

## 1. What each part of a configuration means

**Scheduling policy.** Every run uses exactly one.

| name | setting | what it does |
|---|---|---|
| **Baseline** | `default` | No scheduling: every rollout runs every tool call and test as soon as it is issued. |
| **Hold** | `hold:10+test:inf` | If an identical call is already running in a sibling rollout, wait for its result instead of running it again. Tool calls wait up to 10 s; the final test waits as long as needed. |
| **Scout** | `scout:10` | One rollout per group starts first. The other 7 wait up to 10 s for its first result, then start. |

**System changes.** Each one is either on or off.

| name | setting | what it does | off (default) |
|---|---|---|---|
| **4 parallel starts** | `RSCHED_START_SLOTS=4` | up to 4 containers start at once on a node | 1 at a time |
| **180 s cmd limit** | `RSCHED_CMD_TIMEOUT=180` | a command is stopped after 180 s | 600 s |
| **warm pool** | `RSCHED_PRESTART=1` | containers for the next step's tasks are started during the current step | containers start when first needed |
| **30 s idle test stop** | `RSCHED_IDLE_TIMEOUT_TEST=30` | the final test is stopped after 30 s without any output | tests run until the 180 s test limit |
| **prestaged test tools** | `RSCHED_PRESTAGED_UV=<dir>` | the test skips installing curl and uv (about 10 s); a prebuilt uv of the same version is copied in | the test script installs them every time |

## 2. Which run is which

| run | full configuration | Baseline | Hold | Scout | 4 parallel starts | 180 s cmd limit | warm pool | 30 s idle test stop | prestaged test tools |
|---|---|---|---|---|---|---|---|---|---|
| **P1** | Baseline | ✓ | | | | | | | |
| **P2** | Hold | | ✓ | | | | | | |
| **P3** | Scout | | | ✓ | | | | | |
| **P4** | Baseline + 4 parallel starts | ✓ | | | ✓ | | | | |
| **P5** | Hold + 4 parallel starts | | ✓ | | ✓ | | | | |
| **P6** | Hold + 4 parallel starts + 180 s cmd limit | | ✓ | | ✓ | ✓ | | | |
| **P7** | Hold + 4 parallel starts + 180 s cmd limit + warm pool | | ✓ | | ✓ | ✓ | ✓ | | |
| **Q1** | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop | | ✓ | | ✓ | ✓ | ✓ | ✓ | |
| **Q2** | Hold + 4 parallel starts + 180 s cmd limit + warm pool + prestaged test tools | | ✓ | | ✓ | ✓ | ✓ | | ✓ |
| **Q3** | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop + prestaged test tools | | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ |

## 3. Results

| run | full configuration | tool hit rate | timing misses | test hit rate | total test time (s) | train time (min) | mean step (s) | slowest step (s) | reward |
|---|---|---|---|---|---|---|---|---|---|
| P1 | Baseline | 6.8% | 53 | 10.6% | 11,034 | 53.1 | 154 | 853 | 0.053 |
| P2 | Hold | **11.0%** | 23 | **26.9%** | 8,890 | 38.6 | 110 | 349 | 0.053 |
| P3 | Scout | 9.9% | 34 | 15.8% | 9,718 | 50.0 | 144 | 647 | 0.048 |
| P4 | Baseline + 4 parallel starts | 3.7%\* | 43 | 18.0% | 9,986 | 32.3 | 91 | 326 | 0.036 |
| P5 | Hold + 4 parallel starts | **11.6%** | **6** | 24.4% | 8,669 | 41.4 | 119 | 862 | 0.050 |
| P6 | Hold + 4 parallel starts + 180 s cmd limit | 8.9%\* | 32 | 23.0% | 10,390 | 41.5 | 119 | 316 | 0.045 |
| P7 | Hold + 4 parallel starts + 180 s cmd limit + warm pool | **11.6%** | 9 | 26.4% | 9,543 | 44.0 | 126 | 993 | 0.055 |
| Q1 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop | 12.2% | 8 | 28.9% | 6,126 | **26.2** | **73** | **197** | 0.052 |
| Q2 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + prestaged test tools | 11.1% | 10 | 29.1% | 6,151 | 38.0 | 108 | 440 | 0.050 |
| Q3 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop + prestaged test tools | 12.2% | 10 | 25.3% | **3,569** | 39.4 | 112 | 895 | 0.050 |

Column definitions:
- **tool hit rate**: share of tool calls answered from the cache instead of being run.
- **timing misses**: calls identical to an earlier call that still missed, because the earlier one was still running. Hold is designed to turn these into hits.
- **test hit rate**: share of the 640 final tests answered from the cache.
- **total test time**: seconds spent running tests, summed over all rollouts.
- **train time**: from the first to the last rollout.
- **reward**: mean over all rollouts.

\* Run-to-run noise: rollouts are sampled, so two runs see different commands. P4
made 20% fewer tool calls than P1 and got a lower reward. Differences under ~2
points between single runs should not be read as effects.

More columns (GPU use, test timeouts, setup share, warm-pool use) are in the
per-phase READMEs and in `summary.json`. To rebuild the table, run
`python scripts/summarize_runs.py <run dirs>`.

## 4. Comparisons that isolate one change

| question | compare | result |
|---|---|---|
| Does Hold raise reuse? | P1 (Baseline) vs P2 (Hold) | tool hits 6.8% → 11.0%; test hits 10.6% → 26.9%; timing misses 53 → 23; same reward; train time 53 → 39 min |
| Hold or Scout? | P2 (Hold) vs P3 (Scout) | Hold is better: 11.0% vs 9.9% tool hits, 26.9% vs 15.8% test hits |
| Do 4 parallel starts help Hold? | P2 vs P5 | timing misses 23 → 6; tool hits 11.0% → 11.6% (matches the simulator) |
| Does the warm pool add reuse? | P6 vs P7 | no extra reuse beyond parallel starts. It predicted the next step's tasks in 20/20 steps, and 422/427 container starts used a ready container. |
| Does the 30 s idle test stop help? | P7 vs Q1 | test time −36%; train time 44 → 26 min; slowest step 993 → 197 s; same reuse and reward |
| Do prestaged test tools help? | P7 vs Q2 | test time −36%; setup falls from 48% to 34% of test time; same reuse and reward |
| Both test changes together? | P7 vs Q3 | test time −63% (9,543 → 3,569 s); same reuse and reward |

## 5. Simulator vs real runs

Before these runs we predicted hit rates with our trace-driven simulator (run
locally on CPU, `scripts/simulate_system.py`). The real runs match it:

| configuration | predicted tool hit rate | real tool hit rate | predicted test hit rate | real test hit rate |
|---|---|---|---|---|
| Baseline (P1) | 6.6% | 6.8% | 12.7% | 10.6% |
| Hold (P2) | 9.9% | 11.0% | 24.5% | 26.9% |
| Scout (P3) | 8.6% | 9.9% | 11.9% | 15.8% |
| Hold + 4 parallel starts (P5) | 11.6% | 11.6% | | 24.4% |

## 6. Trace replay: the fair policy comparison

Each recorded run was replayed in the simulator under every policy and system
setting, so within a trace only the policy changes. Full tables are in
[`replay_3b_tb-easy.md`](replay_3b_tb-easy.md). Means over the 10 traces, with
4 parallel starts + warm pool:

| policy | tool hit rate | test hit rate | Hold's gain over Baseline |
|---|---|---|---|
| Baseline | 7.7% | 13.8% | |
| Scout | 9.6% | 15.2% | |
| **Hold** | **11.4%** | **27.3%** | **+3.7 pts tool, +13.5 pts test; higher on 10/10 traces** |
| reuse bound (most any scheduler could get) | 12.2% | | Hold captures about 94% of it |

## 7. Takeaways

1. **Hold is our policy.**
   - It roughly doubles test reuse and raises tool-call reuse by 1.6x over Baseline, with the same reward.
   - All four Hold runs with the full test hold (P2, P5, P6, P7) reach 23–27% test reuse.
2. **System changes support Hold.**
   - 4 parallel starts and the warm pool raise reuse only slightly, by removing timing misses.
   - The 30 s idle test stop and prestaged test tools make each step cheaper without touching reuse.
3. **The remaining slow case is foreground server commands.**
   - Example: `mlflow server` in the task `mlflow-register`.
   - Such a command never exits, so it runs until the 180 s command limit. This makes step 1 slow in P7 and Q3.
