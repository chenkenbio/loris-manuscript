#!/usr/bin/env bash
# csp052: small-set exact (--site-halfwidth 0) re-score. One array element = one (set, group)
# bundle of tasks.small.tsv (task id = SLURM_ARRAY_TASK_ID); its member rows run in sequence,
# each with the stored ±3 run's logged CLI (scorer + args; build_tasks_small.py).
# Never overwrites: a member whose output exists is skipped.
#
# Submit from $W/rescore (randi), <= 4 nodes in total:
#   sbatch --array=0-37%4 csp052.small.sbatch
#
#SBATCH --job-name=csp052
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
set -euo pipefail
START=$SECONDS
# release copy: code = this repository, three levels above this script (sbatch runs a spool
# copy, so its path comes from Slurm); C (analysis repo) stays the cwd and the data root
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
C=$HOME/Documents/cisplice/cisplice
TASKS=${TASKS:-$CODE_DIR/variant_effect/rescore/csp052/tasks.small.tsv}
ID=${SLURM_ARRAY_TASK_ID:?array task id}
declare -A PY=([torch]=$HOME/opt/miniforge3.202511/envs/torch/bin/python
               [alphagenome]=$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python
               [splicetransformer]=$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python)
export ALPHAGENOME_WEIGHTS=/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors
export PYTHONPATH=$CODE_DIR OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_ARRAY_JOB_ID:-local}_$ID tasks=$TASKS"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

fail=0; n=0
while IFS=$'\t' read -r TASK SET GROUP MEMBER ENV CWD NEXP OUT SCORER ARGS; do
  [[ $TASK == "$ID" ]] || continue
  n=$((n + 1))
  [[ $SCORER == /* ]] || SCORER="$CODE_DIR/$SCORER"   # release copy: repo-relative scorer
  if [[ -s $OUT ]]; then echo "skip $MEMBER: exists $OUT"; continue; fi
  [[ -e $OUT ]] && { echo "refusing: empty output exists $OUT" >&2; fail=1; continue; }
  mkdir -p "$(dirname "$OUT")"
  LOG="${OUT%.tsv}.task$TASK.$(date +%Y%m%d_%H%M%S).log"
  (
    [[ $CWD != - && -d $CWD ]] && cd "$CWD" || cd "$C"
    t=$SECONDS
    echo "date=$(date -Is) host=$(hostname) cwd=$PWD slurm=${SLURM_ARRAY_JOB_ID:-local}_$ID"
    echo "task=$TASK set=$SET group=$GROUP member=$MEMBER env=$ENV n_expected=$NEXP"
    eval "set -- $ARGS"
    CK=(); grab=0; for x in "$@"; do
      [[ $x == --ckpt ]] && { grab=1; continue; }; [[ $x == --* ]] && grab=0; (( grab )) && CK+=("$x"); done
    md5sum "$SCORER" "${CK[@]}"
    echo "CLI: ${PY[$ENV]} $SCORER $ARGS"
    "${PY[$ENV]}" "$SCORER" "$@"
    rows=$(( $(wc -l < "$OUT") - 1 )); echo "rows $rows  $OUT"
    (( rows == NEXP )) || { echo "row count $rows != $NEXP for $OUT" >&2; exit 4; }
    echo "=== DONE $MEMBER elapsed=$((SECONDS - t))s ==="
  ) > >(tee -a "$LOG") 2>&1 || { echo "FAILED $MEMBER (see $LOG)" >&2; fail=1; }
done < <(tail -n +2 "$TASKS")
(( n > 0 )) || { echo "task $ID not in $TASKS" >&2; exit 2; }
echo "=== BUNDLE $ID: $n members, fail=$fail, elapsed=$((SECONDS - START))s ==="
exit $fail
