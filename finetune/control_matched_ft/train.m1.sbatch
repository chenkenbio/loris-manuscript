#!/usr/bin/env bash
# csp060 -- fine-tune published SpliceAI m1 on NOVEL mRNA vs NOVEL lncRNA: the genes on chr3/5/7/9,
# SpliceAI's held-out chromosomes (never trained on), window-matched, 1 seed per branch.
#
#   array 0 -> novmrna : data/gtex.chr3579.GRCh37.bed.gz    (3,011 train genes / 47,465 windows)
#   array 1 -> novlnc  : data/lncrna.chr3579.GRCh37.bed.gz  (5,639 train genes / 46,369 windows)
#
# Validation (same for both branches, every epoch): 400 reserved genes of EACH chr3579 BED
# (split-seed 0): mrna = 5,332 windows, lncrna = 3,221 windows. The train arm holds out the same
# 400 genes (train_num_val_genes defaults to --num-val-genes, same seed). --select-per-arm with no
# --patience-on -> best.{mrna,lncrna,gmean}.pt; patience resets when any selector improves.
# Test chromosome = chr1 only: finetune_chr1test.py sets splice_bed.TEST_CHROMS = ("chr1",)
# (the BEDs hold no chr1 rows, so the pool is the whole BED).
#
# Recipe == csp001 / csp057: init spliceai_m1.init.pt, max_epochs 20, patience 5, lr 1e-4, wd 1e-4,
# cosine, eff-batch 64 (micro 8 x accum 8), AMP fp16, window/flank 5000, seed 0.
#
# PREREQUISITES on randi: rsync this repository ($CODE_DIR) + the run folder (incl. data/; $WORK_DIR);
# spliceai-pangolin_FT/init/spliceai_m1.init.pt present (git-ignored).
#
# Submit (from the repo root on randi; <= 2 GPUs):
#   V=analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT
#   S=$(sbatch --parsable --job-name=csp060 --time=00:30:00 --export=ALL,SMOKE=1 $V/pipeline/train.sbatch)
#   T=$(sbatch --parsable --dependency=afterok:$S $V/pipeline/train.sbatch)
#
#SBATCH --job-name=csp060
#SBATCH --array=0-1%2
#SBATCH --partition=gpuq
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/logs/slurm-%x-%A_%a.out

set -euo pipefail
START=$SECONDS

# --- run matrix ---------------------------------------------------------------
BRANCHES=(novmrna novlnc)
TRAIN_BEDS=(gtex.chr3579.GRCh37.bed.gz lncrna.chr3579.GRCh37.bed.gz)
TID="${SLURM_ARRAY_TASK_ID:-0}"
BR="${BRANCHES[$TID]}"

# --- paths (env-overridable) --------------------------------------------------
# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
CHR1TEST="$CODE_DIR/finetune/control_matched_ft/finetune_chr1test.py"
TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"            # csp001 dir: read init/ only
VDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"
INIT_CKPT="${INIT_CKPT:-$FT_DIR/init/spliceai_m1.init.pt}"
SMOKE="${SMOKE:-}"
OUT_DIR="${OUT_DIR:-$VDIR/results${SMOKE:+/smoke}/$BR}"

BED="$VDIR/data/${TRAIN_BEDS[$TID]}"
MRNA_BED="$VDIR/data/gtex.chr3579.GRCh37.bed.gz"
LNC_BED="$VDIR/data/lncrna.chr3579.GRCh37.bed.gz"
GENOME="${GENOME:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"

# --- recipe (== csp001 / csp057) ----------------------------------------------
MAX_EPOCHS="${MAX_EPOCHS:-20}"
MAX_STEPS="${MAX_STEPS:-${SMOKE:+20}}"   # smoke: 20 opt steps, full val (window counts checked)
PATIENCE="${PATIENCE:-5}"
WINDOW="${WINDOW:-5000}"
FLANK="${FLANK:-5000}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-64}"
MICRO_BATCH="${MICRO_BATCH:-8}"
NUM_VAL_GENES="${NUM_VAL_GENES:-400}"
SPLIT_SEED="${SPLIT_SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-4}"       # randi cap: <= 4 CPUs per GPU
SEED="${SEED:-0}"

mkdir -p "$OUT_DIR" "$VDIR/logs"

export PATH="$TORCH_BIN:$PATH"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl-csp060-${SLURM_JOB_ID:-local}"

cd "$CODE_DIR"
LOG="$VDIR/logs/train.${BR}${SMOKE:+.smoke}.${SLURM_JOB_ID:-local}.$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$LOG") 2>&1
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} array=${TID} cwd=$PWD"
echo "cmd=$0 $* commit=$(git -C "$CODE_DIR" rev-parse --short HEAD 2>/dev/null || echo NA)"
echo "task=$TID -> branch=$BR smoke=${SMOKE:-0}"
echo "init=$INIT_CKPT"
echo "train bed=$BED (holds out the same $NUM_VAL_GENES val genes)"
echo "val: mrna=$MRNA_BED lncrna=$LNC_BED"
echo "out_dir=$OUT_DIR log=$LOG"
echo "recipe: max_epochs=$MAX_EPOCHS max_steps=${MAX_STEPS:-none} patience=$PATIENCE (any selector) lr=$LR wd=$WEIGHT_DECAY eff_batch=$EFFECTIVE_BATCH micro=$MICRO_BATCH num_val_genes=$NUM_VAL_GENES"

for f in "$INIT_CKPT" "$BED" "$BED.tbi" "$MRNA_BED" "$MRNA_BED.tbi" "$LNC_BED" "$LNC_BED.tbi"; do
  [[ -s "$f" ]] || { echo "missing input: $f" >&2; exit 2; }
done
[[ -e "$GENOME" ]] || { echo "missing genome: $GENOME" >&2; exit 2; }
md5sum "$INIT_CKPT" "$BED" "$MRNA_BED" "$LNC_BED" "$CHR1TEST"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import tabix, loris_core; print('loris_core', loris_core.__version__, 'pytabix OK')"

# --- stage the genome to node-local SSD --------------------------------------
# ONE synchronous cp BEFORE any DataLoader worker forks (race-free), as in csp001.
LOCAL="${SLURM_TMPDIR:-/tmp/$USER-${SLURM_JOB_ID:-x}}"
mkdir -p "$LOCAL"
trap 'rm -f "$LOCAL/genome.fa.h5" 2>/dev/null || true' EXIT
echo "staging genome -> $LOCAL/genome.fa.h5"; cp "$GENOME" "$LOCAL/genome.fa.h5"
df -h "$LOCAL" | tail -1

EXTRA=()
[[ -n "$MAX_STEPS" ]] && EXTRA+=(--max-steps "$MAX_STEPS")

echo "=== RUN start $(date '+%F %T') ==="
python "$CHR1TEST" \
    --init-ckpt "$INIT_CKPT" \
    --bed "$BED" --genome-h5 "$LOCAL/genome.fa.h5" \
    --val-bed "$MRNA_BED" --val-genome-h5 "$LOCAL/genome.fa.h5" \
    --val-bed "$LNC_BED" --val-genome-h5 "$LOCAL/genome.fa.h5" \
    --val-name mrna lncrna --select-per-arm \
    --window "$WINDOW" --flank "$FLANK" \
    --num-val-genes "$NUM_VAL_GENES" --split-seed "$SPLIT_SEED" \
    --max-epochs "$MAX_EPOCHS" --patience "$PATIENCE" \
    --lr "$LR" --weight-decay "$WEIGHT_DECAY" \
    --effective-batch "$EFFECTIVE_BATCH" --micro-batch "$MICRO_BATCH" \
    --num-workers "$NUM_WORKERS" --seed "$SEED" \
    "${EXTRA[@]}" \
    --out-dir "$OUT_DIR"

echo "=== DONE task=$TID $BR $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
