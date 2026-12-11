#!/usr/bin/env bash
# Launch the fault sweep across the GPUs of one nlp node.
#
# There is no SLURM on the MURGe-lab workstations, so this is just N background
# processes, one pinned per GPU, each taking a disjoint slice of the grid. The
# cells are independent, so this is a clean N-times speedup.
#
#   bash scripts/run_sweep.sh 0,1,2,3            # use GPUs 0-3
#   bash scripts/run_sweep.sh 1 --n-bits 1 10    # one GPU, extra args passed through
#
# Logs: results/sweep_gpu<N>.log. Resume by re-running: finished cells are skipped.

set -euo pipefail

GPUS="${1:-0}"
shift || true
EXTRA=("$@")

IFS=',' read -ra GPU_LIST <<< "${GPUS}"
N=${#GPU_LIST[@]}

MODEL="${FLIPGUARD_MODEL:-Qwen/Qwen3.5-9B}"
OUTDIR="${FLIPGUARD_OUTDIR:-results}"
LOGDIR="${FLIPGUARD_LOGDIR:-runs}"
PRESET="${FLIPGUARD_PRESET:-main}"

mkdir -p "${OUTDIR}"

if [ -z "${HF_HOME:-}" ]; then
  echo "WARNING: HF_HOME is unset. A 19GB download may go to your small AFS home."
  echo "         source /nas-ssd2/\$USER/flipguard_env.sh first."
  sleep 3
fi

echo "model   ${MODEL}"
echo "GPUs    ${GPU_LIST[*]}  (${N} shards)"
echo "outdir  ${OUTDIR}"

# Each shard writes its OWN cells file, so concurrent processes never interleave
# lines in one file. analyze.py reads them together.
for i in "${!GPU_LIST[@]}"; do
  GPU="${GPU_LIST[$i]}"
  LOG="${OUTDIR}/sweep_gpu${GPU}.log"
  echo "  shard ${i}/${N} -> GPU ${GPU}  (log: ${LOG})"
  CUDA_VISIBLE_DEVICES="${GPU}" nohup python src/run_experiments.py \
      --exp sweep \
      --model "${MODEL}" \
      --preset "${PRESET}" \
      --device-map none \
      --shard "${i}" --num-shards "${N}" \
      --outdir "${OUTDIR}/shard${i}" \
      --logdir "${LOGDIR}" \
      "${EXTRA[@]}" \
      > "${LOG}" 2>&1 &
  sleep 5   # stagger, so they do not all touch the HF cache at once
done

echo
echo "Launched ${N} shards. Watch with:"
echo "    tail -f ${OUTDIR}/sweep_gpu*.log"
echo "    nvidia-smi"
echo
echo "When they finish:"
echo "    cat ${OUTDIR}/shard*/cells.jsonl > ${OUTDIR}/cells.jsonl"
echo "    python src/analyze.py ${OUTDIR}/cells.jsonl --logdir ${LOGDIR}"
echo
echo "These run under nohup, so they survive logout. If you use tmux instead,"
echo "remember AFS tokens expire: keep code and outputs on /nas-ssd2."
wait
