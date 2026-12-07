# Trace replay: every policy on the same recorded rollouts

## Why

Real runs differ in two ways at once: the scheduling policy, and what the model
happens to sample. P4, for example, made 20% fewer tool calls than P1, so it had
fewer repeated calls to reuse. To compare policies fairly, we take each recorded
real run (its rollouts, commands, and command and generation times) and replay it
in our simulator under every policy and system setting. Within one trace,
everything except the policy and system setting is identical.

The replay runs locally on CPU. It uses `scripts/replay_policies.py` on the
10 real runs in `phase1_3b_tb-easy/` and `phase2_3b_tb-easy/` (P1–P7, Q1–Q3).
Raw numbers are in `replay_3b_tb-easy.json`.

**Check that the replay is faithful:** replaying Baseline on P1's own trace gives
6.7% tool hits and 10.6% test hits. The real P1 run had 6.8% and 10.6%.

Names are the same as in [`README_3b_tb-easy.md`](README_3b_tb-easy.md):

| name | policy |
|---|---|
| **Baseline** | `default` |
| **Scout** | `scout:10` |
| **Hold** | `hold:10+test:inf` |

The system settings below are "4 parallel starts" and "warm pool", as defined there.

## Results: mean over the 10 traces [min, max]

| system setting | policy | tool hit rate | timing misses (per trace) | test hit rate | mean step (s) |
|---|---|---|---|---|---|
| 1 start at a time | Baseline | 7.0% [3.4, 8.3] | 51.9 | 13.9% [10.6, 18.4] | 115 |
| 1 start at a time | Scout | 9.2% [5.9, 10.5] | 30.0 | 14.6% [10.3, 20.6] | 117 |
| 1 start at a time | **Hold** | **10.7%** [6.6, 12.2] | 15.3 | **27.3%** [22.0, 36.7] | 112 |
| 4 parallel starts | Baseline | 7.1% [3.6, 8.5] | 50.9 | 13.8% [10.3, 18.9] | 104 |
| 4 parallel starts | Scout | 9.4% [6.0, 10.6] | 28.5 | 14.8% [10.5, 21.6] | 108 |
| 4 parallel starts | **Hold** | **11.3%** [7.2, 13.1] | 8.9 | **27.3%** [22.0, 36.7] | 103 |
| 4 parallel starts + warm pool | Baseline | 7.7% [4.6, 9.2] | 44.9 | 13.8% [10.5, 18.9] | 102 |
| 4 parallel starts + warm pool | Scout | 9.6% [6.5, 10.9] | 25.6 | 15.2% [11.1, 22.8] | 106 |
| 4 parallel starts + warm pool | **Hold** | **11.4%** [7.3, 13.1] | 7.7 | **27.3%** [22.0, 36.7] | 102 |

The most reuse any scheduler could capture (the "reuse bound": every identical
call that comes after the first) averages **12.2%** of tool calls over the 10 traces.

## Paired differences: same trace, only the policy changes

| system setting | Hold − Baseline, tool hits | Hold − Baseline, test hits | Scout − Baseline, tool hits |
|---|---|---|---|
| 1 start at a time | **+3.6 pts** [+2.4, +4.7], Hold higher in **10/10** traces | **+13.4 pts** [+10.6, +18.3] | +2.2 pts [+1.3, +2.7] |
| 4 parallel starts | **+4.2 pts** [+3.3, +4.9], Hold higher in **10/10** | **+13.5 pts** [+10.3, +17.8] | +2.2 pts [+1.3, +3.1] |
| 4 parallel starts + warm pool | **+3.7 pts** [+2.7, +4.6], Hold higher in **10/10** | **+13.5 pts** [+10.9, +17.8] | +1.9 pts [+1.2, +2.6] |

System settings under Hold, same trace:

| change | tool hits | higher in |
|---|---|---|
| 1 start at a time → 4 parallel starts | +0.6 pts [0.0, +2.0] | 6/10 traces, equal in the rest |
| 4 parallel starts → + warm pool | +0.1 pts [0.0, +0.4] | 5/10 traces, equal in the rest |

## Per trace (4 parallel starts + warm pool): tool hit rate / test hit rate

| trace | Baseline | Scout | Hold | reuse bound (tool) |
|---|---|---|---|---|
| P1 | 8.2% / 10.5% | 9.9% / 11.1% | 11.3% / 22.0% | 11.7% |
| P2 | 8.9% / 14.8% | 10.9% / 15.9% | 12.7% / 26.9% | 13.3% |
| P3 | 9.2% / 15.9% | 10.9% / 15.8% | 13.1% / 29.7% | 13.3% |
| P4 | 4.6% / 18.9% | 6.5% / 22.8% | 7.3% / 36.7% | 8.7% |
| P5 | 8.2% / 11.4% | 10.0% / 12.8% | 11.7% / 24.4% | 12.2% |
| P6 | 6.8% / 12.0% | 9.5% / 13.0% | 10.8% / 23.0% | 11.8% |
| P7 | 8.5% / 12.7% | 9.7% / 13.9% | 11.6% / 26.7% | 12.5% |
| Q1 | 7.8% / 14.2% | 9.9% / 14.4% | 12.2% / 28.9% | 13.0% |
| Q2 | 7.4% / 13.8% | 9.2% / 16.4% | 11.1% / 29.4% | 12.1% |
| Q3 | 7.6% / 13.8% | 9.9% / 16.2% | 12.2% / 25.3% | 13.2% |

## Takeaways

1. **Hold beats Baseline on every trace (10/10), under every system setting.**
   - Tool hits: +3.6 to +4.2 points. Test hits: about +13.5 points, roughly double.
   - The gain does not come from luck in what the model sampled.
2. **Hold captures almost all reusable calls.**
   - With 4 parallel starts and the warm pool, Hold reaches 11.4%, against a
     reuse bound of 12.2%: about 94% of what any scheduler could get.
   - Baseline gets about 63% of the bound.
3. **Scout is in between.** It gains about +2 points on tool hits but almost nothing
   on tests, because it does not wait on the final test.
4. **System settings matter little for reuse once Hold is on.**
   - 4 parallel starts add +0.6 points and the warm pool another +0.1, by removing
     the last timing misses (15.3 → 8.9 → 7.7 per trace).
   - Their main value is time (mean step 112 → 102 s), not reuse.
5. **The policy ranking is the same with or without production-style starts.**
   - Hold > Scout > Baseline holds with 1 start at a time, with 4 parallel starts,
     and with the warm pool.
   - So the real-run comparison (Baseline and Scout without the warm pool, Hold
     with it) does not change the conclusion.
