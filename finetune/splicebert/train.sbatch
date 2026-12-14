#!/usr/bin/env bash
# csp040 -- SpliceBERT mlm-mrna-lncrna-ft: lncRNA FT warm-started from the 5 SpliceBERT-analysis
# SpliceAI-GTEx models (MLM -> mRNA -> lncRNA), native 900/300 geometry.
#
# Copy of ../pipeline/train.sbatch (csp002) with only init + geometry changed:
#   * task i -> seed s = 2020+i, warm-started from init/SpliceBERT.SpliceAI-GTEx.<s>.ckpt.pt
#     (GTEx member s with its TRAINED head; re-wrapped at flanking_size 300 by
#     finetune/splicebert/rewrap_splicebert.py, from cisplice-manuscript/figures/fig2_accuracy/);
#   * --window 300 --flank 300: 900-nt input, central 300 read out (train_splicebert.py
#     logits[:, 301:601]);
#   * --samples-per-epoch 654284 = csp002's real train windows/epoch (1024/0, 1000 val genes;
#     10,224 steps/epoch, checked against csp002 best.pt opt_step), so steps/epoch, the
#     cosine length and wall time match csp002 (300-nt windows: 2,207,028 per full pass).
# Recipe otherwise identical: AdamW lr 1e-4 wd 1e-4, cosine, AMP fp16, eff. batch 64
# (micro 32), <= 20 epochs, patience 5, top1l objective, split seed 0 / 1000 val genes.
#
# Submit from the experiment folder (logs/ is relative to it):
#   smoke:  sbatch --array=0 --time=00:30:00 --export=ALL,MAX_STEPS=20,NUM_VAL_GENES=40 pipeline/train.sbatch
#   full:   sbatch --array=0-4%4 pipeline/train.sbatch      (<= 4 concurrent csp040 jobs)
# Smoke runs write runs/smoke.seed<s>/ (never the full-run dir).
#
#SBATCH --job-name=csp040
#SBATCH --array=0-4%4
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --mail-type=END,FAIL,REQUEUE

set -euo pipefail
START=$SECONDS

# --- run matrix: task i -> seed 2020+i ---------------------------------------
TID="${SLURM_ARRAY_TASK_ID:-0}"
SEED=$(( 2020 + TID ))

# --- paths (env-overridable) --------------------------------------------------
# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
EXP_DIR="$WORK_DIR/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft"
INIT_CKPT="${INIT_CKPT:-$EXP_DIR/init/SpliceBERT.SpliceAI-GTEx.${SEED}.ckpt.pt}"

BED_DIR="${BED_DIR:-$WORK_DIR/data/spliceai-data}"
BED="${BED:-$BED_DIR/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz}"
GENOME="${GENOME:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"

# --- recipe (env-overridable; frozen across the 5 seeds on purpose) -----------
MAX_EPOCHS="${MAX_EPOCHS:-20}"
MAX_STEPS="${MAX_STEPS:-}"            # set (e.g. 20) only for a smoke run
PATIENCE="${PATIENCE:-5}"
WINDOW="${WINDOW:-300}"
FLANK="${FLANK:-300}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-654284}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-64}"
MICRO_BATCH="${MICRO_BATCH:-32}"      # SpliceBERT is small (6 layers, 512 hidden)
NUM_VAL_GENES="${NUM_VAL_GENES:-1000}"
SPLIT_SEED="${SPLIT_SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-4}"       # randi cap: <= 4 CPUs per GPU

if [[ -n "$MAX_STEPS" ]]; then
  OUT_DIR="$EXP_DIR/runs/smoke.seed${SEED}"
else
  OUT_DIR="$EXP_DIR/runs/seed${SEED}"
fi
mkdir -p "$OUT_DIR" "$EXP_DIR/logs"

export PATH="$TORCH_BIN:$PATH"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="/tmp/mpl-csp040-${SLURM_JOB_ID:-local}"

cd "$CODE_DIR"
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} array=${TID} cwd=$PWD"
echo "task=$TID -> seed=$SEED"
echo "init=$INIT_CKPT"
echo "bed=$BED out_dir=$OUT_DIR"
echo "recipe: max_epochs=$MAX_EPOCHS max_steps=${MAX_STEPS:-none} patience=$PATIENCE window=$WINDOW flank=$FLANK samples_per_epoch=$SAMPLES_PER_EPOCH lr=$LR wd=$WEIGHT_DECAY eff_batch=$EFFECTIVE_BATCH micro=$MICRO_BATCH val_genes=$NUM_VAL_GENES"

[[ -s "$INIT_CKPT" ]] || { echo "missing init ckpt: $INIT_CKPT" >&2; exit 2; }
[[ -s "$BED" ]] || { echo "missing lncRNA bed: $BED" >&2; exit 2; }
[[ -e "$GENOME" ]] || { echo "missing genome: $GENOME" >&2; exit 2; }
md5sum "$INIT_CKPT" "$BED"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import tabix, transformers, loris_core; print('loris_core', loris_core.__version__, 'transformers', transformers.__version__, 'pytabix OK')"

# --- stage the genome to node-local SSD --------------------------------------
# ONE synchronous cp BEFORE any DataLoader worker forks (race-free); the on-the-fly
# BED path is I/O-bound on random windowed GenomeH5 reads, so this matters on GPFS.
LOCAL="${SLURM_TMPDIR:-/tmp/$USER-${SLURM_JOB_ID:-x}}"
mkdir -p "$LOCAL"
trap 'rm -f "$LOCAL/genome.fa.h5" 2>/dev/null || true' EXIT
echo "staging genome -> $LOCAL/genome.fa.h5"; cp "$GENOME" "$LOCAL/genome.fa.h5"
df -h "$LOCAL" | tail -1

# --- optional smoke cap -------------------------------------------------------
EXTRA=()
[[ -n "$MAX_STEPS" ]] && EXTRA+=(--max-steps "$MAX_STEPS")

LOG="$OUT_DIR/run.${SLURM_JOB_ID:-local}.$(date '+%Y%m%d-%H%M%S').log"
echo "=== RUN start $(date '+%F %T') log=$LOG ==="
python -m loris_core.train.finetune \
    --init-ckpt "$INIT_CKPT" \
    --bed "$BED" \
    --genome-h5 "$LOCAL/genome.fa.h5" \
    --window "$WINDOW" --flank "$FLANK" \
    --samples-per-epoch "$SAMPLES_PER_EPOCH" \
    --num-val-genes "$NUM_VAL_GENES" --split-seed "$SPLIT_SEED" \
    --max-epochs "$MAX_EPOCHS" --patience "$PATIENCE" \
    --lr "$LR" --weight-decay "$WEIGHT_DECAY" \
    --effective-batch "$EFFECTIVE_BATCH" --micro-batch "$MICRO_BATCH" \
    --num-workers "$NUM_WORKERS" --seed "$SEED" \
    "${EXTRA[@]}" \
    --out-dir "$OUT_DIR" \
    2>&1 | tee "$LOG"

echo "=== DONE task=$TID seed=$SEED $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
