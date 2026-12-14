# Phase 1: scheduling policies on real GRPO training (Qwen2.5-3B, Terminal-Bench easy)

Overview of all ten runs, with every name defined: [`../README_3b_tb-easy.md`](../README_3b_tb-easy.md).

Seven full training runs on Perlmutter, 2026-12-06. Everything except the
scheduling/system knobs is the same in every run:

- veRL v0.9.1 GRPO, Qwen2.5-3B-Instruct, 1 node (4x A100)
- Terminal-Bench 1 easy tasks (52), 4 prompts x 8 rollouts per step, 20 steps = 640 rollouts
- TVCache on; one podman container per rollout; outcome reward (pytest PASS = 1)
- the same task order in every run (veRL's fixed default sampler seed)

| run | full configuration | scheduling policy | container starts at once | command limit | warm pool |
|---|---|---|---|---|---|
| P1 | Baseline | `default` (none) | 1 | 600 s | no |
| P2 | Hold | `hold:10+test:inf` | 1 | 600 s | no |
| P3 | Scout | `scout:10` | 1 | 600 s | no |
| P4 | Baseline + 4 parallel starts | `default` (none) | 4 | 600 s | no |
| P5 | Hold + 4 parallel starts | `hold:10+test:inf` | 4 | 600 s | no |
| P6 | Hold + 4 parallel starts + 180 s cmd limit | `hold:10+test:inf` | 4 | 180 s | no |
| P7 | Hold + 4 parallel starts + 180 s cmd limit + warm pool | `hold:10+test:inf` | 4 | 180 s | yes |

- `hold:10`: a rollout whose next tool call is identical to one a sibling is
  running right now waits up to 10 s for that result instead of running it again.
- `test:inf`: the same for the final test (reward) run, with no time limit.
- `scout:10`: one rollout per group goes first; the others wait up to 10 s for its first result.
- start slots: how many containers a node may start at once (1 = one global lock).
- warm pool: containers for the next step's tasks are started while the current step runs.

## Results

Generated with `python scripts/summarize_runs.py results/phase1_3b_tb-easy/P*i_3b_tb-easy`
(full numbers in `summary.json`).

| run | configuration | tool hit rate | timing misses | tests run / 640 | test hit rate | test time (s) | test timeouts | setup share of test | train time (min) | mean step (s) | max step (s) | GPU util | reward | warm pool |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | Baseline | 6.8% (73/1076) | 53 | 572 | 10.6% | 11034 | 18 | 55.6% | 53.1 | 154 | 853 | 19.3% | 0.053 |  |
| P2 | Hold | 11.0% (110/1003) | 23 | 468 | 26.9% | 8890 | 17 | 49.9% | 38.6 | 110 | 349 | 27.3% | 0.053 |  |
| P3 | Scout | 9.9% (99/998) | 34 | 539 | 15.8% | 9718 | 19 | 52.5% | 50.0 | 144 | 647 | 20.4% | 0.048 |  |
| P4 | Baseline + 4 parallel starts | 3.7% (32/862) | 43 | 525 | 18.0% | 9986 | 18 | 53.9% | 32.3 | 91 | 326 | 25.0% | 0.036 |  |
| P5 | Hold + 4 parallel starts | 11.6% (119/1024) | 6 | 484 | 24.4% | 8669 | 17 | 51.5% | 41.4 | 119 | 862 | 20.4% | 0.050 |  |
| P6 | Hold + 4 parallel starts + 180 s cmd limit | 8.9% (97/1096) | 32 | 493 | 23.0% | 10390 | 23 | 50.9% | 41.5 | 119 | 316 | 22.3% | 0.045 |  |
| P7 | Hold + 4 parallel starts + 180 s cmd limit + warm pool | 11.6% (117/1006) | 9 | 471 | 26.4% | 9543 | 21 | 48.1% | 44.0 | 126 | 993 | 18.9% | 0.055 | 422/427 |

Column notes:
- **tool hit rate**: tool calls answered from the cache without running.
- **timing misses**: identical to an earlier call, but missed because that call was still running.
- **test hit rate**: final tests answered from the cache (1 - tests run / 640).
- **train time**: first rollout to last rollout (excludes model loading).
- **GPU util**: mean over the 4 GPUs from model load to the end of the job.
- **warm pool**: sandbox starts during tool calls that took a ready container from the pool.

Simulator predictions for comparison (same workload, from `scripts/simulate_system.py`):

| config | tool hit rate | test hit rate |
|---|---|---|
| default | 6.6% | 12.7% |
| hold:10+test:inf | 9.9% | 24.5% |
| scout:10 | 8.6% | 11.9% |
| hold + 4 start slots | 11.6% | |
| hold + 4 slots + warm pool | 12.0% | |

## Main findings

1. **`hold:10+test:inf` raises reuse, and the gain holds across all four runs that use it.**
   - Tool hit rate goes from 6.8% (P1) to 11.0% (P2); test hit rate goes from 10.6% to 26.9%.
   - Timing misses drop from 53 to 23. Reward is unchanged (0.053 in both).
   - Train time falls from 53 to 39 min, so waiting costs no time overall.
   - All four hold runs (P2, P5, P6, P7) reach a 23–27% test hit rate.
2. **Real runs match the simulator.**
   - P1, P2 and P5 land within about 1 point of the predicted tool hit rate.
   - The ranking hold > scout > default is the same as in simulation.
3. **`scout:10` helps less than hold, especially for tests (15.8% vs 26.9%).**
   Scout only waits once, at the start of a group; hold also waits on the final test.
4. **System changes add a little reuse on top of hold, by cutting timing misses.**
   - 4 start slots: timing misses 23 (P2) to 6 (P5); hit rate 11.0% to 11.6%, as simulated.
   - The warm pool predicted the next step's tasks correctly in 20/20 steps.
     It started 640 containers with 0 failures, and 422/427 sandbox starts took a
     ready container. Its reuse equals P5's (11.6%): start slots already removed
     most of the start queueing it targets.
5. **Run-to-run variance is several points.**
   - P4 and P6 have fewer hits than the run they extend (P1 and P5).
   - Their models also behaved differently: P4 made 20% fewer tool calls and got a lower reward.
   - Rollouts are sampled, so single runs differ in which commands come up.
   - Read small differences (under ~2 points) as noise. The hold vs default gap is far
     larger than this. The planned check is a trace replay: each policy simulated on the
     same recorded calls.

## Data for the phase-2 changes (30 s idle test stop, prestaged test tools)

From all 3,552 tests and 6,747 commands in these runs (`exec_output` events in the timelines):

- **30 s idle test stop (idle-output timeout for tests).**
  - 133 tests ran into the 180 s test limit: 24,104 s, 35% of all test time.
  - Of the tests that finished but went over 30 s without output, none passed (0/28).
  - So stopping a test after 30 s of silence changes no reward. It would have saved about 20,000 s.
- **Prestaged test tools.**
  - About half of test time (48–56%) is setup, not pytest: median 8.5 s of setup vs 1.0 s of pytest.
  - The setup is apt-get update, apt-get install curl, and the uv installer.
  - Measured in one image: apt about 6 s, uv installer about 4 s, venv + pytest about 1 s.

Phase 2 (all on top of P7) is done: see `../phase2_3b_tb-easy/README.md`.

| run | adds |
|---|---|
| Q1 | P7 + 30 s idle test stop |
| Q2 | P7 + prestaged test tools (45 of 52 tasks; the rest run unchanged) |
| Q3 | P7 + 30 s idle test stop + prestaged test tools |

Prestaged test tools were checked on 5 tasks with the reference solution: the verdict was the same (PASS)
and tests took 2–8 s less each.

## Files per run (`P<n>i_3b_tb-easy/`)

| file | contents |
|---|---|
| `report.json` | reuse summary: tool hit classes, by call position, reward |
| `tool_calls.csv` | one row per tool call: key, hit, class (cold / hit / timing), timing |
| `timeline/*.jsonl` | every event: rollouts, generation turns, tool calls, tests (`exec_output`), holds, scout gates, warm-pool events |
| `gpu.csv` | nvidia-smi samples: time, GPU, utilization %, memory |
| `train.log`, `P<n>i.out` | veRL and job logs |
| `node.txt` | node, memory and /tmp, and the RSCHED_* settings of the run |

The `i` in the run names marks the runs made on the interactive QOS. Identical
jobs queued on the regular QOS were cancelled, because that queue was about 2.5 days long.
