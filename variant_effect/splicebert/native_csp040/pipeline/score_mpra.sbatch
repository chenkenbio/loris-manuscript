#!/bin/bash
# csp040 -- MPRA scoring with the native 900/300 scorer (pipeline/score_native.py, randi GPU).
#
# Arms (raw HF weights in models/, loaded into the repo class):
#   base = mlm-mrna-ft        SpliceBERT.SpliceAI-GTEx.<y>.pt   parity vs init/<...>.ckpt.pt
#   ft   = mlm-mrna-lncrna-ft csp040.<y>.pt (export_raw.py)    parity vs runs/seed<y>/best.pt
# The OpenSplice base arm is NOT re-scored: csp033 preds/ (same scorer) are reused read-only;
# the base gate below proves the copied scorer reproduces them.
#
# Submit from the experiment folder (logs/ is relative to it); <= 4 csp040 jobs in total:
#   gate (no array):  sbatch --export=ALL,ARM=base pipeline/score_mpra.sbatch   (or ARM=ft)
#       OpenSplice snv + indel (shard 0/2, 2,000 random rows = csp033's gate rows) + MFASS
#       (2,000 rows), --gate (parity) -> preds/gate/<table>/<subset>/
#   full:             sbatch --array=0-5%4 pipeline/score_mpra.sbatch
#       0-1 ft OpenSplice SNV shard 0/1, 2-3 ft OpenSplice deletion shard 0/1,
#       4 ft MFASS, 5 base MFASS -> preds/<table>/<subset>/shard<i>/
#SBATCH --job-name=csp040
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=4
#SBATCH --qos=nonpreemptible
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm-%x-mpra-%A_%a.out

set -euo pipefail
PY="$HOME/opt/miniforge3.202511/envs/torch/bin/python"
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
SCORER="$(cd "$(dirname "$SELF")" && pwd)/score_native.py"  # release copy: the scorer next to this script (was $PWD/pipeline/)

arm_args() {   # arm_args <base|ft> -> scorer flags of that arm
  case "$1" in
    base) echo "--member-pattern SpliceBERT.SpliceAI-GTEx.{y}.pt --out-prefix splicebert.mlm-mrna-ft --adapter-pattern init/SpliceBERT.SpliceAI-GTEx.{y}.ckpt.pt" ;;
    ft)   echo "--member-pattern csp040.{y}.pt --out-prefix splicebert.mlm-mrna-lncrna-ft --adapter-pattern runs/seed{y}/best.pt" ;;
    *)    echo "unknown arm: $1" >&2; exit 2 ;;
  esac
}

echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-gate} ARM=${ARM:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch; assert torch.cuda.is_available(); print('cuda ok', torch.cuda.get_device_name(0))"
md5sum models/*.pt

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  read -ra A <<< "$(arm_args "${ARM:?set ARM=base|ft for the gate job}")"
  [[ ${#A[@]} -gt 0 ]] || exit 2
  for subset in snv indel; do
    "$PY" "$SCORER" --table opensplice --subset "$subset" --shard 0 --limit 2000 --gate "${A[@]}"
  done
  "$PY" "$SCORER" --table mfass --subset snv --n-shards 1 --limit 2000 --gate "${A[@]}"
else
  RUNS=("ft opensplice snv 0 2" "ft opensplice snv 1 2" "ft opensplice indel 0 2"
        "ft opensplice indel 1 2" "ft mfass snv 0 1" "base mfass snv 0 1")
  read -r arm table subset shard n_shards <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
  read -ra A <<< "$(arm_args "$arm")"
  [[ ${#A[@]} -gt 0 ]] || exit 2
  "$PY" "$SCORER" --table "$table" --subset "$subset" --shard "$shard" --n-shards "$n_shards" "${A[@]}"
fi
echo "[$(date '+%F %T')] done in ${SECONDS}s"
