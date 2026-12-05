#!/bin/bash
# Batch version of launch/run.sh. Submit from the repo root:
#   sbatch -A <account> launch/train.sbatch                          # sql + tvcache
#   sbatch -A <account> --export=ALL,WORKLOAD=terminal,CACHE=off launch/train.sbatch
# Runs on the regular queue for 4 h. For a short bring-up: -q debug -t 00:30:00
# 80 GB A100s: add  -C "gpu&hbm80g". This does not promise a big enough /tmp:
# run.sh checks free /tmp (MIN_TMP_GB, 100) for Terminal-Bench and exits early;
# this script then submits the job again without that node, up to MAX_RESUBMITS (3) times.
# The node, free -g and df -h /tmp go to logs/rsched-<jobid>.out and <run dir>/node.txt.
#SBATCH -J rsched
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
rc=0
bash launch/run.sh "$@" || rc=$?

# run.sh exits 3 when /tmp on this node is too small. Submit the same sbatch
# command again, excluding this node and the ones excluded before. The retry
# state travels in the environment, so the command must export ALL (the default).
if [ "$rc" -eq 3 ]; then
  tries="${RSCHED_RESUBMITS:-0}"
  line="${RSCHED_SUBMIT_LINE:-$(sacct -j "$SLURM_JOB_ID" -X -n -P -o SubmitLine 2>/dev/null | head -1)}"
  exclude="${RSCHED_EXCLUDE:+$RSCHED_EXCLUDE,}$SLURMD_NODENAME"
  if [ "$tries" -ge "${MAX_RESUBMITS:-3}" ]; then
    echo "not resubmitting: already resubmitted $tries times (MAX_RESUBMITS)"
  elif [ -z "$line" ]; then
    echo "not resubmitting: could not read this job's sbatch command from sacct"
  elif [[ "$line" == *--export* && "$line" != *--export=ALL* ]]; then
    echo "not resubmitting: --export without ALL would drop the retry count"
  else
    read -ra argv <<< "$line"  # split on spaces: arguments that contain spaces are not kept
    export RSCHED_RESUBMITS=$((tries + 1)) RSCHED_SUBMIT_LINE="$line" RSCHED_EXCLUDE="$exclude"
    echo "resubmitting (retry $RSCHED_RESUBMITS of ${MAX_RESUBMITS:-3}), excluding $exclude: $line"
    sbatch --exclude="$exclude" "${argv[@]:1}"
  fi
fi
exit "$rc"
