# reuse-sched: veRL + TVCache pipeline (Team 17)

Pipeline for _Reuse-aware rollout scheduling for cached agentic RL_. It runs veRL GRPO with tool calls served through **TVCache**, logs every call, and adds reuse-aware scheduling policies to the agent loop.

| workload | tool | state | sandbox | cache key |
|---|---|---|---|---|
| `sql` (SkyRL-SQL-653, plus a toy set) | `execute_sql(sql)` | read-only DB, stateless | path to the `.sqlite` file | the current query |
| `terminal` (Terminal-Bench 1 easy, medium) | `bash(command)` | mutating | one container per rollout, forked from snapshots | the full command history |

**Final poster:** [`poster/final_poster.pdf`](poster/final_poster.pdf). Final 7B results: [`results/README_7b_final.md`](results/README_7b_final.md).

Pinned versions: **veRL v0.9.1** (torch 2.11+cu130, vLLM 0.24), tvcache-rust `main`, tvclient `main`.

## Progress

Done

- Pipeline runs on Perlmutter (1 node, 4x A100) for SkyRL-SQL and Terminal-Bench easy and medium, cache on and off.
- Fixed a TVCache bug that added about 85 ms per call (TCP_NODELAY not set). `install.sh` applies the fix.
- Measurement runs at 4 prompts x 8 rollouts x 20 steps (640 rollouts, the TVCache paper's setup):
  - Qwen2.5-1.5B: `results/sql_full_b4n8/`, `results/tbench_full_b4n8/`
  - Qwen2.5-7B (TP=2): `results/sql_full_b4n8_qwen7B/`, `results/tbench_full_b4n8_qwen7B/`
- Container start is left out of tool time everywhere. Hits and timing misses are also recounted with free container starts.
- Simulator (`rsched/sim/`): replays traces under hold, scout, group and oracle policies, with a GPU model and three container models.
- Policies in veRL (`rsched/sched.py`, `POLICY=...`). Real 7B run with `hold:10+test:inf` on TB easy: `results/policy_runs_qwen7B/`.
- Final figures: `results/final_figures/`.

Findings

- **H1 holds.** 96% of timing misses are on the first tool call (88% with free starts).
- **H2 holds.** A SQL call takes about 2 ms, so there is nothing to save on SQL. A Terminal-Bench call takes 0.5 to 1.2 s, and tool time is 31% (easy) and 43% (medium) of generation plus tool time.
- **Most reusable seconds on Terminal-Bench are reward tests**, not tool calls.
- **Best policy: `hold:10+test:inf`.** Tool calls wait up to 10 s for a sibling's copy, reward tests wait with no limit. In the simulator it gets almost all the reuse `hold:inf` gets, and avoids waiting out 600 s timeouts. Total time changes by -0.7% to +0.5% with free starts.
- **Real veRL run (7B, TB easy) matches the simulator.** Tool hit rate 7.4% to 12.0% (simulated 9.4%), test hit rate 9.8% to 18.9% (simulated 20.3%).
- **Hold raises reuse but does not cut time once container start is excluded.** Time savings in the queued-start model come from fewer container starts.
- **Over 3 epochs (7B, TB easy, two pairs with the same settings and task order), Hold gets 97% of the reuse in its trace; default gets 78%.** Hold's lead is in epoch 1, before tasks repeat; later epochs reuse earlier ones under both policies. No consistent time cost, same reward. See [`results/README_7b_final.md`](results/README_7b_final.md).

Next

- Medium runs long enough to settle step time (the matched Hold run stopped at step 16).
- Streamed output for tool commands, so the idle limit works for commands too.
- Report the TCP_NODELAY fix upstream.

Known limits

- TVCache port is fixed at 7878, so one cache run per node.
- Container forks keep files, the working directory and exported variables, but not running processes.
- Multi-service Terminal-Bench tasks are skipped.
- SQL uses native function calling instead of SkyRL's `<sql>` tags. Reward: -1 with no `<solution>`, 0 wrong, 1 correct.
- Policy state is per agent-loop worker, so siblings must land in the same worker (true for 4 prompts x 8 rollouts on 4 workers).
- Real policy runs: 7B on TB easy (two 3-epoch pairs) and medium (`results/policy_runs_qwen7B/`), and ten 3B runs on TB easy (`results/phase1_3b_tb-easy/`, `results/phase2_3b_tb-easy/`).

## How it fits together

```
veRL main_ppo (GRPO) ── AgentLoopWorker (Ray) ── TVCacheToolAgentLoop   (one per rollout)
                                                  ├─ generation → vLLM                  (logged: gen_start/gen_end)
                                                  ├─ tool call → sched (policy wait) → tvclient.lookup_or_execute(history)
                                                  │              ├─ hit  → cached value
                                                  │              └─ miss → fork deepest cached sandbox, run suffix, insert
                                                  └─ end → workload.score() (terminal: test also goes through the cache)
TVCache server (Rust, :7878, same node)    nvidia-smi sampler → gpu.csv
```

- `rsched/agent_loop.py`: the agent loop, registered in `configs/agent_loops.yaml`.
- `rsched/sched.py`: scheduling policies.
- `rsched/workloads/{sql,terminal}.py`: tool calls, sandboxes and rewards.
- `rsched/timeline.py`: JSONL events, one file per worker.
- `rsched/analysis/timeline_report.py`: hit rate, miss classes and the upper bound.
- `rsched/sim/`: the simulator.
- `RSCHED_CACHE=off` runs without the cache but still logs keys.

## Perlmutter quick start

```bash
git clone https://github.com/catttjyl/sysml-team17-rsched.git && cd sysml-team17-rsched
bash launch/install.sh        # login node, once (~20 min)
bash launch/data.sh           # login node: model, toy SQL DBs, built-in terminal tasks

# interactive
salloc -N 1 -C gpu -q interactive -t 01:00:00 --gpus-per-node=4 -A <account>
WORKLOAD=sql bash launch/run.sh
WORKLOAD=terminal CACHE=off bash launch/run.sh

# batch, full setup
sbatch -A <account> --export=ALL,WORKLOAD=terminal,TERMINAL_DATA=terminal_easy,BATCH=4,N=8,STEPS=20,TP=2 launch/train.sbatch
```

Each run writes `$PSCRATCH/rsched/runs/<name>/`: `timeline/*.jsonl`, `tool_calls.csv`, `report.json`, `gpu.csv`, `train.log`, and `tvcache.log` / `tvcache_dump.json` with the cache on.

Options on `run.sh`: `MODEL`, `STEPS`, `BATCH`, `N`, `MAX_TURNS`, `PROMPT_LEN`/`RESP_LEN`, `TP`, `NGPUS`, `OFFLOAD`, `NAME`, `CACHE`, `POLICY`. Extra arguments go to veRL as Hydra overrides.

- `OFFLOAD=1` keeps FSDP weights and optimizer state in CPU memory. On Perlmutter `/tmp` is in memory too, and Terminal-Bench exits if `/tmp` has less than `MIN_TMP_GB` (100) GB free. `train.sbatch` then resubmits on another node, up to `MAX_RESUBMITS` (3) times.
- For a short test, add `-q debug -t 00:30:00` to `sbatch`.

## SkyRL-SQL data

```bash
FULL_SQL=1 bash launch/data.sh   # login node, about 50 GB
sbatch -A <account> --export=ALL,WORKLOAD=sql,SQL_DATA=sql,BATCH=4,N=8,STEPS=20,NAME=sql_cache-on launch/train.sbatch
```

## Terminal-Bench data

Easy has 59 tasks and medium 113 after skipping multi-service tasks. Rewards are training signals only, not Terminal-Bench scores.

```bash
# once: make Docker Hub the default registry
mkdir -p ~/.config/containers
echo 'unqualified-search-registries = ["docker.io"]' > ~/.config/containers/registries.conf

source launch/env.sh
FULL_TBENCH=1 bash launch/data.sh                                                   # login node
python scripts/tbench_images.py build --tasks $RSCHED_DATA/terminal_easy/tasks.json  # login node, tmux

# compute node: keep tasks whose tests fail before and pass after the reference solution
python scripts/tbench_images.py load --tasks $RSCHED_DATA/terminal_easy/tasks.json --allow-missing
python scripts/check_tbench_oracle.py --tasks $RSCHED_DATA/terminal_easy/tasks.json
python -m rsched.data.prepare_terminal_bench --tasks-dir $RSCHED_DATA/terminal_bench1/src/original-tasks \
  --difficulty easy --out $RSCHED_DATA/terminal_easy --only $RSCHED_DATA/terminal_easy/oracle_status.json
python scripts/tbench_images.py clean
```

Replace `easy` with `medium` for the medium set. `RSCHED_CMD_TIMEOUT` sets the per-command limit (600 s).

Two runs compare only if they use the same `train.parquet`: its rows (after the oracle filter, and after veRL drops prompts over `PROMPT_LEN` tokens) set the task order of every step. `node.txt` records the file's hash; check that it matches before comparing runs. If an image no longer builds (two medium QEMU tasks pin Debian bullseye security packages that were removed), see `results/README_7b_final.md`.

## Scheduling policies

| `POLICY` | What it does |
|---|---|
| `default` | veRL as is |
| `hold:<s>` | If a sibling is already running the same call (same key), wait up to `<s>` s, then look it up. A call waits at most once. `hold:inf` has no limit. |
| `hold:<a>+test:<b>` | Tool calls wait up to `<a>` s, reward tests up to `<b>` s. |
| `scout:<s>` | One rollout per group starts first. Siblings start after its first call or test finishes, or after `<s>` s. |
| `hold:est` (simulator only) | Waits only if the sibling's copy should finish before this rollout could run the call itself, using estimated command times. |

```bash
sbatch -A <account> --export=ALL,WORKLOAD=terminal,TERMINAL_DATA=terminal_easy,BATCH=4,N=8,STEPS=20,TP=2,POLICY=hold:10+test:inf launch/train.sbatch
```

Policies are off with `CACHE=off`. Waits are logged as `t_hold`, `hold_wait_s` and `hold` on `tool` and `score` events, and tool time leaves them out.

## Environment settings (Terminal-Bench)

These change the sandbox, not the scheduling policy. They apply under every policy and are logged to `node.txt`. Defaults match the earlier runs.

| Variable | Default | What it does |
|---|---|---|
| `RSCHED_CMD_TIMEOUT` | 600 | Per-command limit (s). A timed-out call is never cached. |
| `RSCHED_START_SLOTS` | 1 | Containers that may start at once (1: one node-wide lock). |
| `RSCHED_PRESTART` | 0 | 1: warm pool. The next step's containers start during the current step (`rsched/pool.py`). |
| `RSCHED_IDLE_TIMEOUT_TEST` | 0 | Stop a reward test after this many seconds without output (0: off). |
| `RSCHED_IDLE_TIMEOUT_CMD` | 0 | The same for tool commands. Their output is buffered until the command ends, so this does not work yet. |
| `RSCHED_PRESTAGED_UV` | unset | Directory with `uv`/`uvx`: tests skip apt-get and the uv installer (about 10 s each). |
| `RSCHED_TRACE_TESTS` | 0 | 1: time the setup part of `run-tests.sh` separately from pytest. |

Simulated effect on total time, default policy, against the recorded start lock (`scripts/simulate_system.py`). Reuse alone (`hold:10+test:inf`) is −1.8% to −4.4% on the same runs.

| Run (default policy)   | 4 start slots | warm pool | 180 s timeout | 300 s timeout | pool + 180 s |
| ---------------------- | ------------- | --------- | ------------- | ------------- | ------------ |
| 7B easy, cache on      | −20.5%        | −23.6%    | −2.5%         | +0.0%         | −26.1%       |
| 7B easy, cache off     | −11.7%        | −14.1%    | −15.9%        | −11.4%        | −30.0%       |
| 7B medium, cache on    | −14.0%        | −16.6%    | −26.2%        | −17.0%        | −42.1%       |
| 7B medium, cache off   | −9.8%         | −11.8%    | −25.3%        | −16.3%        | −37.1%       |

The timeout columns cut commands and assume later turns are unchanged. A 180 s limit cuts every 600 s hang and at most 1 normal command per easy run, but up to 5 on medium (`pip install torch`, a kernel build).

Real runs with these settings (Qwen2.5-3B, TB easy, same task order): [`results/README_3b_tb-easy.md`](results/README_3b_tb-easy.md). Every policy replayed on those 10 traces: [`results/replay_3b_tb-easy.md`](results/replay_3b_tb-easy.md). `hold:10+test:inf` beats `default` on all 10 traces (+3.7 points tool hits, +13.5 points test hits) with the same reward.

Final 7B runs, each pair with the same settings and task order (TB easy over 3 epochs, run twice; TB medium over 16 steps): [`results/README_7b_final.md`](results/README_7b_final.md). On easy, Hold gets 97% of the reuse in its trace in both pairs (default 78%), with its lead in epoch 1. On medium it gets 5.5% vs 1.8% tool hits and 18.8% vs 2.0% test hits.

## Simulator

`rsched/sim/` replays recorded timelines under other policies, with no GPU.

```bash
python scripts/simulate.py results/tbench_full_b4n8_qwen7B/tb-easy_cache-on \
  --policies default hold:10 hold:10+test:inf hold:inf scout:30 oracle [--sandbox free|queue|fixed] [--gpu fixed|shared]
python scripts/validate_sim.py
python scripts/plot_sim.py --preset final
```

- **Container models.** `free` (default): every start costs nothing, as with a warm pool. `queue`: starts wait on the node-wide start lock, as in our runs. `fixed`: each rollout pays its recorded start time.
- **GPU model.** `fixed` keeps recorded generation times. `shared` slows generations under load, using a speed curve fitted per run and veRL's replica routing.
- **The reward test is a cached call too**, keyed by the full history. Rollouts with no tool call share it.
- **`oracle`** is a ceiling: every timing miss becomes a free hit.
- **Bounds.** Reuse bound = every repeat of a key hits. `hold:inf` reaches it by construction, so what matters is what waiting costs.
- **Total time** is a paired comparison on the same trace, with a 95% bootstrap interval over steps. A few 600 s timeouts can dominate it.

Validation: in-sample replay matches recorded hit rates exactly (`fixed`) or within 0.6 points (`queue`), and the mean step time within 1%. Predicting a cache-on run from a cache-off run gets hit rates the right size but 20-25% low on easy.

## Miss classes

For a call that missed at time _t_ with key _K_:

- **cold**: no earlier call with _K_.
- **timing**: an earlier call with _K_ was issued but had not finished by _t_. Scheduling can recover this.
- **late**: an earlier call with _K_ had finished, yet this call missed.

Upper bound = (hits + timing) / calls.

## Tests

```bash
TVCACHE_BIN=$TVCACHE_BIN pytest -q tests/
```

Starts a real TVCache server and drives the agent loop with scripted LLM turns. Simulator and policy tests run on CPU.
