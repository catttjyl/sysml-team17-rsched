# Phase 2: cutting test time on top of the best phase-1 setup (P7)

Overview of all ten runs, with every name defined: [`../README_3b_tb-easy.md`](../README_3b_tb-easy.md).

Same setup as phase 1 (`../phase1_3b_tb-easy/README.md`): real GRPO training on
Perlmutter, Qwen2.5-3B, Terminal-Bench easy, 20 steps × 32 rollouts, same task order.

Every run uses P7's configuration:
- policy `hold:10+test:inf`
- 4 container start slots
- a 180 s command limit
- the warm pool

The runs add:

| run | full configuration | added on top of P7 | setting |
|---|---|---|---|
| P7 | Hold + 4 parallel starts + 180 s cmd limit + warm pool | nothing (phase-1 baseline) | |
| Q1 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop | **30 s idle test stop**: a test is stopped after 30 s without output | `RSCHED_IDLE_TIMEOUT_TEST=30` |
| Q2 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + prestaged test tools | **prestaged test tools**: a prebuilt uv is copied in, so the test skips apt-get, curl and the uv installer | `RSCHED_PRESTAGED_UV=<dir>` |
| Q3 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop + prestaged test tools | both | both |

## Results

| run | configuration | tool hit rate | timing misses | tests run / 640 | test hit rate | test time (s) | test timeouts | setup share of test | train time (min) | mean step (s) | max step (s) | GPU util | reward | warm pool |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P7 | Hold + 4 parallel starts + 180 s cmd limit + warm pool | 11.6% (117/1006) | 9 | 471 | 26.4% | 9543 | 21 | 48.1% | 44.0 | 126 | 993 | 18.9% | 0.055 | 422/427 |
| Q1 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop | 12.2% (121/989) | 8 | 455 | 28.9% | 6126 | 19 | 74.0% | 26.2 | 73 | 197 | 25.8% | 0.052 | 408/415 |
| Q2 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + prestaged test tools | 11.1% (107/968) | 10 | 454 | 29.1% | 6151 | 18 | 33.6% | 38.0 | 108 | 440 | 22.4% | 0.050 | 396/406 |
| Q3 | Hold + 4 parallel starts + 180 s cmd limit + warm pool + 30 s idle test stop + prestaged test tools | 12.2% (130/1062) | 10 | 478 | 25.3% | 3569 | 21 | 62.9% | 39.4 | 112 | 895 | 21.4% | 0.050 | 422/433 |

"test timeouts" counts every test stopped early: in Q1 and Q3 these are idle
stops at 30 s, in P7 and Q2 they are full 180 s timeouts. Column definitions are
in the phase-1 README. Full numbers are in `summary.json`.

Train time without step 1 (see below):

| run | train time, all 20 steps (min) | steps 2–20 (min) | median step (s) | commands that hit the 180 s limit |
|---|---|---|---|---|
| P7 | 42.1 | 25.5 | 64 | 6 |
| Q1 (+ idle test stop) | 24.3 | 21.7 | 62 | 0 |
| Q2 (+ prestaged tools) | 36.0 | 28.7 | 64 | 2 |
| Q3 (+ both) | 37.3 | 22.4 | 67 | 4 |

## Findings

1. **Neither the idle test stop nor prestaged test tools change reuse or reward.**
   - Tool hit rate stays at 11–12%, test hit rate at 25–29%, reward at 0.050–0.055.
   - These are within run-to-run noise of P7.
2. **Each cuts test time by about a third; together they cut it by 63%.**
   - Total test time: 9,543 s (P7), 6,126 s (Q1, idle test stop), 6,151 s (Q2, prestaged tools), 3,569 s (Q3, both).
   - The idle test stop removes the tests that hang until the 180 s limit.
   - Prestaged test tools remove the tool setup in front of every test: setup falls from 48% to 34% of test time.
   - They save different parts of the test, so the savings add up.
3. **The idle test stop removes the test stragglers.**
   - With it, no test waits until 180 s; each hung test is stopped at 30 s.
   - Q1's slowest step is 197 s, against 993 s for P7.
4. **The remaining straggler is long-running commands, not tests.**
   - Step 1 has the task `mlflow-register`, where the model often starts a server
     (`mlflow server ...`, `mlflow ui`) in the foreground. Such a command never exits,
     so it runs until the 180 s command limit, several times in one rollout.
   - That one rollout made step 1 take 993 s in P7 and 895 s in Q3, against 153 s in
     Q1, where the sampled commands happened not to start a server.
   - Without step 1, Q1 and Q3 train 12–15% faster than P7.
   - A fix would be a lower limit for commands that start servers, or an idle limit
     for commands. The idle limit does not work for commands yet: the command
     wrapper buffers output until the command ends.

## Checks

- **30 s idle test stop**
  - Phase-1 data: of the tests that finished but went over 30 s without output, none passed (0/28).
  - Checked in a real container: a silent command is stopped after 30 s, and the container still works afterwards.
- **Prestaged test tools**
  - Applies to 45 of the 52 tasks. The other 7 do not use the standard uv setup, so they run their script unchanged.
  - curl and apt-get update are kept when the tests or the script still need them.
  - On 5 tasks with the reference solution, the original and prestaged scripts both gave PASS, and the prestaged version was 2–8 s faster per test.

Files per run are the same as in phase 1.
