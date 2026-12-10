#!/bin/bash
# Run the phase-1 jobs on the interactive QOS, at most 2 at a time (the QOS limit).
# Usage (on a Perlmutter login node): nohup setsid bash interactive_runs.sh > ~/rsched-lucien/logs/interactive_runs.log 2>&1 &
cd ~/rsched-lucien
mkdir -p logs
export MODEL=/pscratch/sd/y/yz3387/rsched/data/models/Qwen2.5-3B-Instruct
export WORKLOAD=terminal TERMINAL_DATA=terminal_easy BATCH=4 N=8 STEPS=20 MIN_TMP_GB=120 CACHE=tvcache RSCHED_TRACE_TESTS=1

one() {  # id "VAR=val VAR=val"
  local id=$1 cfg=$2 exclude="" try rc
  for try in 1 2 3; do
    echo "$(date '+%F %T') start $id try $try ${exclude:+exclude=$exclude}"
    env $cfg NAME="${id}i_3b_tb-easy" salloc -A m4999 -C gpu -q interactive -N 1 --gpus-per-node=4 \
      -t 02:30:00 -J "rsched3b-${id}i" ${exclude:+--exclude=$exclude} \
      srun -N 1 -n 1 -c 128 --gpus-per-node=4 bash -c 'echo node=$SLURMD_NODENAME; bash launch/run.sh' \
      > "logs/${id}i.out" 2>&1
    rc=$?
    echo "$(date '+%F %T') end $id rc=$rc"
    [ "$rc" -ne 3 ] && return
    node=$(grep -m1 '^node=' "logs/${id}i.out" | cut -d= -f2)  # /tmp too small: try another node
    exclude="${exclude:+$exclude,}$node"
  done
}
export -f one

printf '%s\n' \
  "P2|POLICY=hold:10+test:inf RSCHED_START_SLOTS=1 RSCHED_CMD_TIMEOUT=600" \
  "P1|POLICY=default RSCHED_START_SLOTS=1 RSCHED_CMD_TIMEOUT=600" \
  "P5|POLICY=hold:10+test:inf RSCHED_START_SLOTS=4 RSCHED_CMD_TIMEOUT=600" \
  "P7|POLICY=hold:10+test:inf RSCHED_START_SLOTS=4 RSCHED_CMD_TIMEOUT=180 RSCHED_PRESTART=1" \
  "P3|POLICY=scout:10 RSCHED_START_SLOTS=1 RSCHED_CMD_TIMEOUT=600" \
  "P4|POLICY=default RSCHED_START_SLOTS=4 RSCHED_CMD_TIMEOUT=600" \
  "P6|POLICY=hold:10+test:inf RSCHED_START_SLOTS=4 RSCHED_CMD_TIMEOUT=180" |
  xargs -P 2 -I{} bash -c 'line="{}"; one "${line%%|*}" "${line#*|}"'
echo "$(date '+%F %T') all done"
