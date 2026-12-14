#!/usr/bin/env bash
# csp059: exact-site REF / ALT re-score (supp_logit_scale). One array element = one bundle of
# tasks.tsv (task id = SLURM_ARRAY_TASK_ID); its calls run in sequence (build_tasks.py).
# Never overwrites: a call whose outputs all exist is skipped, a partial output set is refused.
# Logs: <first output>.task<ID>.<ts>.log beside the outputs + logs/slurm-*.out here.
#
# Submit from this folder on randi, <= 4 GPUs in total (wave 0 = tasks 0-3, wave 1 = 4-26,
# wave 2 = 27-29, FAS arms outside the FT pairs: sbatch --qos=priority --array=27-29%3 csp059.sbatch):
#   sbatch --array=0-3%4 csp059.sbatch
# Release copy: the Pangolin tasks need PANGOLIN_ROOT (a Pangolin checkout) in the submit env.
#
#SBATCH --job-name=csp059
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
set -euo pipefail
START=$SECONDS
# release copy: code = this repository, two levels above this script (sbatch runs a spool copy,
# so its path comes from Slurm); C (analysis repo) stays the cwd
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
C=$HOME/Documents/cisplice/cisplice
TASKS=${TASKS:-$CODE_DIR/variant_effect/fas_csp059/tasks.tsv}
ID=${SLURM_ARRAY_TASK_ID:?array task id}
declare -A PY=([torch]=$HOME/opt/miniforge3.202511/envs/torch/bin/python
               [alphagenome]=$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python
               [splicetransformer]=$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python)
export ALPHAGENOME_WEIGHTS=/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch/weights/model_all_folds.safetensors
export PYTHONPATH=$CODE_DIR OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
echo "date=$(date -Is) host=$(hostname) cwd=$PWD slurm=${SLURM_ARRAY_JOB_ID:-local}_$ID tasks=$TASKS"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

fail=0; n=0
while IFS=$'\t' read -r TASK WAVE SET GROUP ENV NEXP OUTS SCRIPT ARGS; do
  [[ $TASK == "$ID" ]] || continue
  n=$((n + 1))
  [[ $SCRIPT == /* ]] || SCRIPT="$CODE_DIR/$SCRIPT"   # release copy: repo-relative script
  IFS=',' read -r -a OUTA <<< "$OUTS"
  have=0; for o in "${OUTA[@]}"; do [[ -s $o ]] && have=$((have + 1)); done
  if (( have == ${#OUTA[@]} )); then echo "skip $SET/$GROUP: all $have outputs exist"; continue; fi
  if (( have > 0 )); then echo "refusing $SET/$GROUP: $have/${#OUTA[@]} outputs exist" >&2
    fail=1; continue; fi
  mkdir -p "$(dirname "${OUTA[0]}")"
  LOG="${OUTA[0]%.tsv}.task$TASK.$(date +%Y%m%d_%H%M%S).log"
  (
    cd "$C"
    t=$SECONDS
    echo "date=$(date -Is) host=$(hostname) cwd=$PWD slurm=${SLURM_ARRAY_JOB_ID:-local}_$ID"
    echo "task=$TASK wave=$WAVE set=$SET group=$GROUP env=$ENV n_expected=$NEXP outs=${#OUTA[@]}"
    eval "set -- $ARGS"
    md5sum "$SCRIPT"
    echo "CLI: ${PY[$ENV]} $SCRIPT $ARGS"
    "${PY[$ENV]}" "$SCRIPT" "$@"
    for o in "${OUTA[@]}"; do
      rows=$(( $(wc -l < "$o") - 1 )); echo "rows $rows  $o"
      (( rows == NEXP )) || { echo "row count $rows != $NEXP for $o" >&2; exit 4; }
    done
    echo "=== DONE $SET/$GROUP elapsed=$((SECONDS - t))s ==="
  ) > >(tee -a "$LOG") 2>&1 || { echo "FAILED $SET/$GROUP (see $LOG)" >&2; fail=1; }
done < <(tail -n +2 "$TASKS")
(( n > 0 )) || { echo "task $ID not in $TASKS" >&2; exit 2; }
echo "=== BUNDLE $ID: $n calls, fail=$fail, elapsed=$((SECONDS - START))s ==="
exit $fail
