#!/usr/bin/env bash
# Launch one veRL GRPO run with TVCache on the CURRENT GPU node.
# Use inside `salloc` (interactive) or via launch/train.sbatch.
#
#   WORKLOAD=sql      CACHE=tvcache bash launch/run.sh
#   WORKLOAD=terminal CACHE=off     bash launch/run.sh
#   WORKLOAD=sql SQL_DATA=sql STEPS=50 bash launch/run.sh     # real SkyRL-SQL data
#   WORKLOAD=terminal TERMINAL_DATA=terminal_easy bash launch/run.sh  # Terminal-Bench 1 containers
#   bash launch/run.sh trainer.total_training_steps=2         # extra hydra overrides pass through
#
# Outputs in $RSCHED_RUNS/<name>/: timeline/*.jsonl (per-call trace), gpu.csv
# (nvidia-smi samples), tvcache.log, tvcache_dump.json, report.json, train.log.
set -euo pipefail
source "$(dirname "$0")/env.sh"

WORKLOAD="${WORKLOAD:-sql}"            # sql | terminal
CACHE="${CACHE:-tvcache}"              # tvcache | off
POLICY="${POLICY:-default}"            # default | hold:<s> | scout:<s> | scout:<a>+hold:<b> (rsched/sched.py)
MODEL="${MODEL:-$RSCHED_DATA/models/Qwen2.5-7B-Instruct}"  # earlier runs: Qwen2.5-1.5B-Instruct
SQL_DATA="${SQL_DATA:-sql_toy}"        # sql_toy (bring-up) | sql (SkyRL-SQL-653)
TERMINAL_DATA="${TERMINAL_DATA:-terminal}"  # terminal (built-in) | terminal_easy | terminal_medium
NGPUS="${NGPUS:-4}"
STEPS="${STEPS:-5}"
BATCH="${BATCH:-8}"                    # prompts per step
N="${N:-4}"                            # rollouts per prompt (GRPO group size)
MAX_TURNS="${MAX_TURNS:-6}"
PROMPT_LEN="${PROMPT_LEN:-4096}"
RESP_LEN="${RESP_LEN:-4096}"
TP="${TP:-1}"
OFFLOAD="${OFFLOAD:-0}"                # 1: keep FSDP params + optimizer state in CPU RAM (saves GPU memory, slower update)
MIN_TMP_GB="${MIN_TMP_GB:-300}"        # Terminal-Bench containers: refuse to start with less free /tmp
NAME="${NAME:-${WORKLOAD}-${CACHE}-${POLICY//[:+]/_}-$(date +%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"

RUN_DIR="$RSCHED_RUNS/$NAME"
mkdir -p "$RUN_DIR"
echo "run dir: $RUN_DIR"

case "$WORKLOAD" in
  sql)
    DATA_DIR="$RSCHED_DATA/$SQL_DATA"
    TOOLS="$RSCHED_HOME/configs/sql_tools.yaml" ;;
  terminal)
    DATA_DIR="$RSCHED_DATA/$TERMINAL_DATA"
    if [ -f "$DATA_DIR/tasks.json" ]; then  # Terminal-Bench 1: run in containers
      export RSCHED_TERMINAL_TASKS="$DATA_DIR/tasks.json"
      export RSCHED_SANDBOX_BACKEND=podman
      export RSCHED_CMD_TIMEOUT="${RSCHED_CMD_TIMEOUT:-600}"  # per-command limit (s); 180 cuts only hung commands on easy
      export RSCHED_START_SLOTS="${RSCHED_START_SLOTS:-1}"    # container starts at once (1: one node-wide flock)
      export RSCHED_TRACE_TESTS="${RSCHED_TRACE_TESTS:-0}"    # 1: time run-tests.sh setup vs pytest (exec_output events)
      export RSCHED_PRESTART="${RSCHED_PRESTART:-0}"          # 1: warm pool, next step's containers start early (rsched/pool.py)
      export RSCHED_IDLE_TIMEOUT_CMD="${RSCHED_IDLE_TIMEOUT_CMD:-0}"    # s without output before a command is stopped (0: off)
      export RSCHED_IDLE_TIMEOUT_TEST="${RSCHED_IDLE_TIMEOUT_TEST:-0}"  # same for run-tests.sh
      export RSCHED_PRESTAGED_UV="${RSCHED_PRESTAGED_UV:-}"   # dir with uv/uvx: tests skip apt-get + the uv installer
    fi
    TOOLS="$RSCHED_HOME/configs/terminal_tools.yaml" ;;
  *) echo "unknown WORKLOAD=$WORKLOAD"; exit 1 ;;
esac

case "$OFFLOAD" in
  1) OFFLOAD_BOOL=True ;;
  0) OFFLOAD_BOOL=False ;;
  *) echo "OFFLOAD must be 0 or 1, got $OFFLOAD"; exit 1 ;;
esac

# --- node check: /tmp is memory-backed, so it shares RAM with OFFLOAD=1 ------
{ echo "node: $(hostname)"; free -g; df -h /tmp
  echo "RSCHED_CMD_TIMEOUT=${RSCHED_CMD_TIMEOUT:-} RSCHED_START_SLOTS=${RSCHED_START_SLOTS:-}" \
       "RSCHED_PRESTART=${RSCHED_PRESTART:-} RSCHED_TRACE_TESTS=${RSCHED_TRACE_TESTS:-}" \
       "RSCHED_IDLE_TIMEOUT_CMD=${RSCHED_IDLE_TIMEOUT_CMD:-} RSCHED_IDLE_TIMEOUT_TEST=${RSCHED_IDLE_TIMEOUT_TEST:-}" \
       "RSCHED_PRESTAGED_UV=${RSCHED_PRESTAGED_UV:-}"
  # runs compare only on the same dataset: its rows set veRL's task order
  echo "data: $DATA_DIR train.parquet sha256=$(sha256sum "$DATA_DIR/train.parquet" | cut -c1-16)"; } | tee "$RUN_DIR/node.txt"
if [ "${RSCHED_SANDBOX_BACKEND:-}" = podman ]; then
  tmp_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
  if [ "$tmp_gb" -lt "$MIN_TMP_GB" ]; then
    # exit code 3: train.sbatch resubmits the job without this node
    echo "/tmp has ${tmp_gb} GB free on $(hostname), need ${MIN_TMP_GB} (set MIN_TMP_GB to change)"; exit 3
  fi
fi

# --- env read by rsched inside Ray workers (inherited from this shell) -------
# Import rsched from this checkout, not from wherever the venv's editable install points.
export PYTHONPATH="$RSCHED_HOME${PYTHONPATH:+:$PYTHONPATH}"
export RSCHED_CACHE="$CACHE"
export RSCHED_POLICY="$POLICY"
python3 -c "import sys; sys.path.insert(0, '$RSCHED_HOME'); from rsched.sched import Policy; Policy.parse('$POLICY')" || exit 1
export RSCHED_TIMELINE_DIR="$RUN_DIR/timeline"
export RSCHED_SQL_DB_ROOT="$RSCHED_DATA/sql_db"
export RSCHED_SANDBOX_ROOT="${TMPDIR:-/tmp}/rsched-sbx-${SLURM_JOB_ID:-$$}"
export TVCACHE_HOST=127.0.0.1 TVCACHE_PORT=7878
export TOKENIZERS_PARALLELISM=false
export RAY_DEDUP_LOGS=0
export VERL_LOGGING_LEVEL="${VERL_LOGGING_LEVEL:-WARN}"

PIDS=()
cleanup() {
  if [ "$CACHE" = tvcache ] && [ -n "${TVC_PID:-}" ]; then
    python "$RSCHED_HOME/scripts/dump_tvcache.py" "$RUN_DIR/tvcache_dump.json" || true
  fi
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  rm -rf "$RSCHED_SANDBOX_ROOT"
  if [ "${RSCHED_SANDBOX_BACKEND:-}" = podman ]; then
    python "$RSCHED_HOME/scripts/tbench_images.py" clean || true
  fi
  python -m rsched.analysis.timeline_report "$RSCHED_TIMELINE_DIR" --csv "$RUN_DIR/tool_calls.csv" \
    > "$RUN_DIR/report.json" 2>/dev/null && cat "$RUN_DIR/report.json" || true
}
trap cleanup EXIT

# --- Terminal-Bench 1 images (node-local, so every job loads them) ------------
if [ "${RSCHED_SANDBOX_BACKEND:-}" = podman ]; then
  python "$RSCHED_HOME/scripts/tbench_images.py" load --tasks "$RSCHED_TERMINAL_TASKS"
fi

# --- TVCache server (same node; single port, so one run per node) ------------
if [ "$CACHE" = tvcache ]; then
  if (exec 3<>/dev/tcp/127.0.0.1/7878) 2>/dev/null; then
    echo "port 7878 already in use on $(hostname) -- another run?"; exit 1
  fi
  RUST_LOG=info "$TVCACHE_BIN" --eviction-policy=none > "$RUN_DIR/tvcache.log" 2>&1 &
  TVC_PID=$!; PIDS+=("$TVC_PID")
  for _ in $(seq 50); do (exec 3<>/dev/tcp/127.0.0.1/7878) 2>/dev/null && break; sleep 0.2; done
  echo "tvcache up (pid $TVC_PID)"
fi

# --- GPU utilization sampler (for idle-time accounting) ----------------------
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits \
  -lms 500 > "$RUN_DIR/gpu.csv" &
PIDS+=("$!")

# --- warm container pool (RSCHED_PRESTART=1) ---------------------------------
if [ "${RSCHED_PRESTART:-0}" != 0 ]; then
  python -m rsched.pool --train "$DATA_DIR/train.parquet" --batch "$BATCH" --n "$N" --steps "$STEPS" \
    --model "$MODEL" --max-prompt-len "$PROMPT_LEN" --tools "$TOOLS" > "$RUN_DIR/pool.log" 2>&1 &
  PIDS+=("$!")
fi

# --- veRL --------------------------------------------------------------------
cd "$RSCHED_SRC/verl"
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$DATA_DIR/train.parquet" \
  data.val_files="$DATA_DIR/validation.parquet" \
  data.train_batch_size="$BATCH" \
  data.max_prompt_length="$PROMPT_LEN" \
  data.max_response_length="$RESP_LEN" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$(( (PROMPT_LEN + RESP_LEN) * 2 )) \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload="$OFFLOAD_BOOL" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OFFLOAD_BOOL" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP" \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.n="$N" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_user_turns="$MAX_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOLS" \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$RSCHED_HOME/configs/agent_loops.yaml" \
  actor_rollout_ref.rollout.agent.num_workers=4 \
  trainer.critic_warmup=0 \
  trainer.logger='["console"]' \
  trainer.project_name=rsched \
  trainer.experiment_name="$NAME" \
  trainer.default_local_dir="$RUN_DIR/ckpt" \
  trainer.n_gpus_per_node="$NGPUS" \
  trainer.nnodes=1 \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=-1 \
  trainer.total_training_steps="$STEPS" \
  trainer.total_epochs=100 \
  ray_kwargs.ray_init.num_cpus=64 \
  ray_kwargs.ray_init.runtime_env.py_executable="$RSCHED_VENV/bin/python3" \
  "$@" 2>&1 | tee "$RUN_DIR/train.log"
