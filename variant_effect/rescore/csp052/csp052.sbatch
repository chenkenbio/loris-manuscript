#!/usr/bin/env bash
# csp052: one exact-site (--site-halfwidth 0) re-score task of tasks.opensplice.tsv per array
# element (task id = SLURM_ARRAY_TASK_ID). The task's args = the stored ±3 run's logged CLI with
# --site-halfwidth 0, --out-tsv redirected under $W/scores/<set>/exact.csp052/ and --refined =
# the csp052-corrected OpenSplice table (build_rescore_manifest.py, build_tasks.py).
# Never overwrites: a task whose outputs all exist is skipped.
#
# Submit from $W/rescore (randi), one queue group at a time, <= 4 nodes in total:
#   sbatch --array=0-7%4 csp052.sbatch        # e.g. order 1 (SpliceAI): task ids from the file
#
#SBATCH --job-name=csp052
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
set -euo pipefail
START=$SECONDS
# release copy: code = this repository, three levels above this script (sbatch runs a spool
# copy, so its path comes from Slurm); C (analysis repo) stays the cwd and the data root
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
C=$HOME/Documents/cisplice/cisplice
TASKS=${TASKS:-$CODE_DIR/variant_effect/rescore/csp052/tasks.opensplice.tsv}
SMV=$CODE_DIR/variant_effect/scorer/score_mpra_variants.py
ID=${SLURM_ARRAY_TASK_ID:?array task id}
declare -A PY=([torch]=$HOME/opt/miniforge3.202511/envs/torch/bin/python
               [alphagenome]=$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python
               [splicetransformer]=$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python)
export ALPHAGENOME_WEIGHTS=/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors
export PYTHONPATH=$CODE_DIR OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore

LINE=$(awk -F'\t' -v id="$ID" 'NR > 1 && $1 == id' "$TASKS")
[[ -n $LINE ]] || { echo "task $ID not in $TASKS" >&2; exit 2; }
IFS=$'\t' read -r TASK ORDER GROUP SET ENV NEXP OUTS ARGS <<< "$LINE"
IFS=',' read -r -a OUTA <<< "$OUTS"
all=1; for o in "${OUTA[@]}"; do [[ -s $o ]] || all=0; done
if (( all )); then echo "skip task $TASK: all ${#OUTA[@]} outputs exist"; exit 0; fi
for o in "${OUTA[@]}"; do [[ -e $o ]] && { echo "refusing: partial output exists $o" >&2; exit 3; }; done
mkdir -p "$(dirname "${OUTA[0]}")"
LOG="${OUTA[0]%.tsv}.task$TASK.$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
cd "$C"
echo "date=$(date -Is) host=$(hostname) cwd=$PWD slurm=${SLURM_ARRAY_JOB_ID:-local}_$ID"
echo "task=$TASK order=$ORDER group=$GROUP set=$SET env=$ENV n_expected<=$NEXP outs=${#OUTA[@]}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
eval "set -- $ARGS"   # args were shell-quoted with shlex.join
CK=(); grab=0; for x in "$@"; do
  [[ $x == --ckpt ]] && { grab=1; continue; }; [[ $x == --* ]] && grab=0; (( grab )) && CK+=("$x"); done
md5sum "$SMV" "${CK[@]}"
echo "CLI: ${PY[$ENV]} $SMV $ARGS"
"${PY[$ENV]}" "$SMV" "$@"
for o in "${OUTA[@]}"; do
  n=$(( $(wc -l < "$o") - 1 )); echo "rows $n  $o"
  (( n > 0 && n <= NEXP )) || { echo "row count $n outside (0, $NEXP] for $o" >&2; exit 4; }
done
echo "=== DONE task $TASK ($GROUP $SET) elapsed=$((SECONDS - START))s ==="
