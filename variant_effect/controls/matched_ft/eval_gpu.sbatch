#!/usr/bin/env bash
# csp060 rigorous_test -- randi GPU MPRA eval array. Task i runs line i+1 of $TASKS
# (make_eval_tasks.sh -> tasks/eval_tasks.gpu.tsv):
#   mpra <dataset> <family...>   -> run_mpra_eval.sh <dataset> <family...>
#                                   (m1 link, one scoring pass of m2..m5, 5-member ens, evaluate_mpra.py)
# Leading KEY=VALUE tokens on a line are exported first (smoke: LIMIT=2000 mpra mfass novmrnaFT).
# Copy of v1 ../pipeline/eval_gpu.sbatch (mpra branch only): randi torch env for both python roles
# (randi base lacks sklearn), GRCh38 staged to node-local disk, WORKERS=4, batch 64 / 16 (MFASS).
#
# Submit from the repo root on randi, after the train array $T (priority QOS: <= 2 running in total):
#   R=$PWD/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test
#   bash $R/pipeline/make_eval_tasks.sh
#   sbatch --dependency=afterok:$T --array=0-2%2 --export=ALL,TASKS=$R/tasks/eval_tasks.gpu.tsv \
#          $R/pipeline/eval_gpu.sbatch
#
# Author: Ken Chen (chenkenbio@gmail.com)
#
#SBATCH --job-name=csp060
#SBATCH --partition=gpuq
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/logs/slurm-%x-%A_%a.out

set -euo pipefail
START=$SECONDS

# release copy: code = this repository, three levels above this script (sbatch runs a spool copy,
# so its path comes from Slurm); the run folder RDIR stays in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
RDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test"
TASKS="${TASKS:?set TASKS=<task file>}"
TID="${SLURM_ARRAY_TASK_ID:-0}"
LINE="$(sed -n "$((TID + 1))p" "$TASKS")"
[[ -n "$LINE" ]] || { echo "no line $((TID + 1)) in $TASKS" >&2; exit 2; }

mkdir -p "$RDIR/logs"
LOG="$RDIR/logs/eval_gpu.${SLURM_ARRAY_JOB_ID:-local}_${TID}.$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$LOG") 2>&1
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} array=${SLURM_ARRAY_JOB_ID:-NA}_${TID}"
echo "tasks=$TASKS line=$((TID + 1)): $LINE"

read -ra TOK <<< "$LINE"
while [[ "${TOK[0]}" =~ ^[A-Z_]+= ]]; do export "${TOK[0]}"; echo "env ${TOK[0]}"; TOK=("${TOK[@]:1}"); done

export TORCH_PY="${TORCH_PY:-$HOME/opt/miniforge3.202511/envs/torch/bin/python}"
export BASE_PY="${BASE_PY:-$TORCH_PY}"
export WORKERS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/mpl-csp060-${SLURM_JOB_ID:-local}"
cd "$RDIR"

LOCAL="${SLURM_TMPDIR:-/tmp/$USER-${SLURM_JOB_ID:-x}}"
mkdir -p "$LOCAL"
trap 'rm -f "$LOCAL"/csp060.*.genome.fa.h5 2>/dev/null || true' EXIT

case "${TOK[0]}" in
  mpra)
    [[ ${#TOK[@]} -ge 2 ]] || { echo "usage: mpra <dataset> [family...]" >&2; exit 2; }
    export G38="$LOCAL/csp060.GRCh38.genome.fa.h5"
    cp "$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5" "$G38"
    echo "staged G38=$G38"; df -h "$LOCAL" | tail -1
    RDIR="$RDIR" WORK_DIR="$WORK_DIR" bash "$CODE_DIR/variant_effect/controls/matched_ft/run_mpra_eval.sh" "${TOK[@]:1}"
    ;;
  *) echo "unknown task kind: ${TOK[0]}" >&2; exit 2 ;;
esac

echo "=== DONE task=$TID '$LINE' $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
