# Reuse-aware rollout scheduling for cached agentic RL

CS5470 Final Project, Team 17: Yixuan Yang, Youlun Jiang, Alexander Joos, Yu Zhang

Final poster: [PDF on Google Drive](https://drive.google.com/file/d/1VCaRZH_5OSRkg8Px_kRgQYfcIFsk1tXJ/view?usp=sharing)

## Overview

In agentic RL, each rollout calls tools: shell commands, SQL queries, and a reward test at the end. TVCache [1] caches tool results so a repeated call can return a stored result instead of running again. But a result can only be reused once it has finished.

GRPO samples 8 sibling rollouts per prompt. Siblings start together and often send the same call at almost the same time, so they all miss the cache and each runs the call itself. We call this a **timing miss**: a repeated call that misses only because its first copy is still running. The cache knows about reuse, but veRL's scheduler does not.

This project measures how much reuse is lost this way and builds a reuse-aware scheduler in veRL that wins it back without slowing training.

## Main results

- On Terminal-Bench, timing misses are about as common as hits. On TB medium, 18% of reward tests miss only on timing, against 1.7% that hit.
- Timing misses cluster at the first tool call, where siblings start together, and at the reward test, where many siblings end with the same command history.
- The best policy, `hold:10+test:inf`, lets a tool call wait up to 10 s for a sibling's identical call and lets a reward test wait without a limit.
- In real Qwen2.5-7B training on TB easy over 3 epochs, it reaches 97% of the available reuse in both run pairs, against 78% for veRL's default. Timing misses fall from 93 and 133 to 16.
- Training time shows no consistent cost (+5.6% and -14% in the two pairs), and reward is unchanged.
- On SkyRL-SQL a tool call takes 1.5 ms, 370 to 800 times faster than a Terminal-Bench call (0.55 to 1.24 s), so there is nothing for a scheduler to win.

## Method

### System

veRL GRPO with vLLM for generation and TVCache for tool calls, on one Perlmutter node with 4 A100 GPUs. Every generation, tool call and reward test is logged with its timing and cache key.

| Workload | Tool | State | Sandbox | Cache key |
|---|---|---|---|---|
| SkyRL-SQL (653 tasks) | `execute_sql(sql)` | read-only database | path to the `.sqlite` file | the current query |
| Terminal-Bench 1 easy and medium | `bash(command)` | mutating | one container per rollout | the full command history |

On Terminal-Bench the reward test also goes through the cache, keyed by the rollout's full command history.

### Classifying every call

| Class | Meaning | Recoverable |
|---|---|---|
| Hit | an identical call already finished | already saved |
| Cold | first time this call is seen | no |
| Timing | an identical call is still running | yes, by waiting |

The reuse bound is (hits + timing misses) / calls: what a perfect scheduler could reach.

### Policies

| Policy | What it does |
|---|---|
| `default` | veRL as is |
| `hold:<s>` | If a sibling is running the same call, wait up to `<s>` seconds for its result |
| `hold:<a>+test:<b>` | Tool calls wait up to `<a>` seconds, reward tests up to `<b>` seconds |
| `scout:<s>` | One rollout per group runs ahead; siblings start after its first result or after `<s>` seconds |
| `group` | All siblings of a prompt go to the same vLLM replica |
| `hold:est` | Wait only if the sibling's copy should finish before this rollout could run the call itself (simulator only) |
| `oracle` | Every timing miss becomes a free hit (ceiling, simulator only) |

### Simulator

`rsched/sim/` replays a recorded run event by event under another policy, with no GPU. At each tool call or test, a finished key is a hit, a key a sibling is still running is where the policy decides whether to wait, and anything else runs with its recorded time. A hit returns the same result the rollout would have computed, so the rest of the run is unchanged. Container starts are either free (warm containers) or serialized one at a time (the start lock our cluster originally had). Replaying the default policy reproduces the recorded hit rates and the mean step time within 1%.

We used the simulator to compare policies on the same traces, then ran the best one in real veRL training.

## Results

### Where reuse is lost

Qwen2.5-7B, 20 steps x 4 prompts x 8 rollouts. Paired values are tool call / reward test.

| Task | Median call | Share of rollout time | Hit | Timing | Reuse bound |
|---|---|---|---|---|---|
| SkyRL-SQL | 1.5 ms | 0.4% / none | 11.7% / none | 1.5% / none | 13.1% / none |
| TB easy | 550 ms | 21% / 56% | 7.9% / 10% | 5% / 10% | 13% / 20% |
| TB medium | 1240 ms | 24% / 46% | 4.8% / 1.7% | 3.7% / 18% | 8.5% / 20% |

### Simulator: every policy we tried

Simulated on the 7B TB traces, easy / medium. Hits in %. Time is the change in total training time against default, with warm containers or with the start lock.

| Policy | Tool hits | Test hits | Time, warm | Time, lock | Verdict |
|---|---|---|---|---|---|
| default | 7.8 / 4.8 | 10.3 / 1.7 | 0 / 0 | 0 / 0 | baseline |
| hold:5 | 11.5 / 7.2 | 10.6 / 2.2 | +0.2 / -0.5 | -1.5 / -1.6 | misses tests |
| hold:10 | 12.4 / 7.6 | 12.3 / 6.3 | +0.5 / -0.3 | -1.9 / -2.1 | misses tests |
| hold:inf | 12.9 / 8.5 | 20.3 / 20.3 | +0.4 / -0.7 | -3.4 / -3.6 | can wait on a hung call |
| **hold:10+test:inf** | **12.4 / 7.6** | **20.3 / 20.3** | **+0.4 / -0.7** | **-2.8 / -3.0** | **best** |
| hold:est+test:inf | 10.7 / 6.2 | 20.3 / 20.3 | 0.0 / -0.7 | -3.5 / -3.3 | needs estimates |
| scout:30 | 10.7 / 6.5 | 11.1 / 7.5 | +6.3 / +4.2 | -0.6 / +0.9 | slower |
| group | 7.9 / 4.8 | 10.3 / 1.7 | +0.1 / 0.0 | +0.2 / +0.1 | no effect |
| oracle | 12.9 / 8.5 | 20.3 / 20.3 | 0.0 / -0.8 | -2.5 / -3.0 | ceiling |

Short holds catch tool calls but give up on reward tests, which take about 15 s. Holding tests without a limit recovers all of their reuse. Tool calls keep a 10 s limit because a command can hang until its timeout.

### Real training runs, Qwen2.5-7B

Each pair uses the same code, settings and task order, so the only difference is the policy. TB easy over 3 epochs (36 steps), run twice.

| Pair | Policy | Tool hit rate | Share of reuse bound | Timing misses | Test hit rate | Train time | Reward |
|---|---|---|---|---|---|---|---|
| 1 | default | 13.0% | 78% | 93 | 15.5% | 59.2 min | 0.069 |
| 1 | hold:10+test:inf | 16.6% | 97% | 16 | 18.1% | 62.5 min | 0.071 |
| 2 | default | 14.4% | 78% | 133 | 12.1% | 66.2 min | 0.066 |
| 2 | hold:10+test:inf | 15.7% | 97% | 16 | 19.7% | 57.0 min | 0.076 |

<p align="center"><img src="results/final_figures/real/real_runs_7b_3ep.png" alt="Real 7B runs" width="600"></p>

Hold's lead is largest in the first epoch, before any task repeats: siblings can only share a result if one waits for the other. On TB medium (first 16 steps), Hold gets 5.5% vs 1.8% tool hits and 18.8% vs 2.0% test hits. Details: [`results/README_7b_final.md`](results/README_7b_final.md).

### Real training runs, Qwen2.5-3B

Seven runs on TB easy with the same task order, varying the policy and the container settings. Hold wins in every run (test hits 23% to 27% vs 11% to 18%) with similar reward, and the ranking hold, scout, default matches the simulator. Details: [`results/README_3b_tb-easy.md`](results/README_3b_tb-easy.md).

### Takeaways

1. Reuse in GRPO is lost mostly to timing, not to missing results.
2. Most reusable seconds are in reward tests, so a scheduler has to wait on tests, not only on tool calls.
3. Waiting costs little time because veRL keeps generating for other rollouts, but it also saves little time once container starts are cheap. The gain is fewer duplicate executions.

## Repository layout

| Path | Contents |
|---|---|
| `rsched/agent_loop.py` | the veRL agent loop with TVCache, registered in `configs/agent_loops.yaml` |
| `rsched/sched.py` | scheduling policies |
| `rsched/workloads/` | SQL and Terminal-Bench tools, sandboxes and rewards |
| `rsched/pool.py` | warm container pool |
| `rsched/timeline.py` | per-event JSONL logging |
| `rsched/analysis/` | hit rates, miss classes and the reuse bound |
| `rsched/sim/` | the simulator |
| `scripts/` | data preparation, simulation, plotting and summaries |
| `launch/` | install, data and job scripts for Perlmutter |
| `results/` | all runs, figures and result READMEs |

## Running it on Perlmutter

```bash
git clone https://github.com/catttjyl/sysml-team17-rsched.git && cd sysml-team17-rsched
bash launch/install.sh        # login node, once (about 20 min)
bash launch/data.sh           # login node: model, toy SQL databases, built-in terminal tasks

# interactive
salloc -N 1 -C gpu -q interactive -t 01:00:00 --gpus-per-node=4 -A <account>
WORKLOAD=sql bash launch/run.sh
WORKLOAD=terminal CACHE=off bash launch/run.sh

# batch, with the best policy
sbatch -A <account> --export=ALL,WORKLOAD=terminal,TERMINAL_DATA=terminal_easy,BATCH=4,N=8,STEPS=20,TP=2,POLICY=hold:10+test:inf launch/train.sbatch
```

Each run writes `$PSCRATCH/rsched/runs/<name>/` with `timeline/*.jsonl`, `tool_calls.csv`, `report.json`, `gpu.csv`, `train.log`, and the cache log and call graph when the cache is on.

Options on `run.sh`: `MODEL`, `STEPS`, `BATCH`, `N`, `MAX_TURNS`, `PROMPT_LEN`, `RESP_LEN`, `TP`, `NGPUS`, `OFFLOAD`, `NAME`, `CACHE`, `POLICY`. Extra arguments go to veRL as Hydra overrides.

### Data

SkyRL-SQL:

```bash
FULL_SQL=1 bash launch/data.sh   # about 50 GB
```

Terminal-Bench (easy shown; replace with `medium` for the medium set):

```bash
mkdir -p ~/.config/containers
echo 'unqualified-search-registries = ["docker.io"]' > ~/.config/containers/registries.conf

source launch/env.sh
FULL_TBENCH=1 bash launch/data.sh
python scripts/tbench_images.py build --tasks $RSCHED_DATA/terminal_easy/tasks.json

# compute node: keep tasks whose tests fail before and pass after the reference solution
python scripts/tbench_images.py load --tasks $RSCHED_DATA/terminal_easy/tasks.json --allow-missing
python scripts/check_tbench_oracle.py --tasks $RSCHED_DATA/terminal_easy/tasks.json
python -m rsched.data.prepare_terminal_bench --tasks-dir $RSCHED_DATA/terminal_bench1/src/original-tasks \
  --difficulty easy --out $RSCHED_DATA/terminal_easy --only $RSCHED_DATA/terminal_easy/oracle_status.json
python scripts/tbench_images.py clean
```

Two runs are comparable only if they use the same `train.parquet`, which sets the task order. `node.txt` records its hash.

### Container settings for Terminal-Bench

| Variable | Default | What it does |
|---|---|---|
| `RSCHED_CMD_TIMEOUT` | 600 | Per-command limit in seconds |
| `RSCHED_START_SLOTS` | 1 | Containers that may start at once |
| `RSCHED_PRESTART` | 0 | 1 starts the next step's containers during the current step |
| `RSCHED_IDLE_TIMEOUT_TEST` | 0 | Stop a reward test after this many seconds without output |
| `RSCHED_PRESTAGED_UV` | unset | Directory with a prebuilt `uv`, so tests skip their tool setup |

### Simulator

```bash
python scripts/simulate.py results/tbench_full_b4n8_qwen7B/tb-easy_cache-on \
  --policies default hold:10 hold:10+test:inf hold:inf scout:30 oracle --sandbox free --gpu shared
python scripts/validate_sim.py
```

### Tests

```bash
TVCACHE_BIN=$TVCACHE_BIN pytest -q tests/
```

Starts a real TVCache server and drives the agent loop with scripted model turns. Simulator and policy tests run on CPU.

## Versions

veRL v0.9.1 (torch 2.11 with CUDA 13.0, vLLM 0.24), tvcache-rust and tvclient from `main`. `launch/install.sh` builds TVCache with TCP_NODELAY set, which removes about 40 ms from every cache request.

## Reference

[1] A. Vijaya Kumar, B. Kataria, B. Oh, E. Manzoor, R. Singh. TVCache: A Stateful Tool-Value Cache for Post-Training LLM Agents. ICML 2026. arXiv:2602.10986
