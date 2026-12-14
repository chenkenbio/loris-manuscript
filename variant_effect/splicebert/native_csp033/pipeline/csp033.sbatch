#!/bin/bash
# csp033 -- SpliceBERT-analysis GTEx x5 on OpenSplice, native 900/300 geometry (randi).
#
# Submit from the experiment folder (logs/ is relative to it):
#   gate (no array):  sbatch pipeline/csp033.sbatch
#   full run:         sbatch --array=0-3%2 pipeline/csp033.sbatch
# Array tasks: 0-1 = SNV shard 0/1 (start first), 2-3 = deletion shard 0/1. %2 keeps <= 2 GPUs.
#SBATCH --job-name=sbert
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=4
#SBATCH --qos=nonpreemptible
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm.%x.%A_%a.out

set -euo pipefail
PY="$HOME/opt/miniforge3.202511/envs/torch/bin/python"
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
SCORER="$(cd "$(dirname "$SELF")" && pwd)/score_native.py"  # release copy: the scorer next to this script (was $PWD/pipeline/)

echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-gate}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch; assert torch.cuda.is_available(); print('cuda ok', torch.cuda.get_device_name(0))"

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  for subset in snv indel; do
    "$PY" "$SCORER" --subset "$subset" --shard 0 --limit 2000 --gate
  done
else
  t="$SLURM_ARRAY_TASK_ID"
  subsets=(snv snv indel indel)
  "$PY" "$SCORER" --subset "${subsets[$t]}" --shard $((t % 2)) --n-shards 2
fi
echo "[$(date '+%F %T')] done in ${SECONDS}s"
