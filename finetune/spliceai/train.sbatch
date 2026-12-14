#!/usr/bin/env bash
# csp001 -- fine-tune published SpliceAI & Pangolin on lncRNA vs mRNA splice sites.
#
# 34-run array = 17 warm-started models x 2 training arms, identical recipe:
#   models (member % 17):  spliceai m1..m5  +  pangolin r1t0..r3t6  (12)
#   arms   (arm = id / 17): 0-16 = lncrna (GENCODE v50lift37)   [tasks 0..16]
#                           17-33 = mrna   (GTEx, coding control)[tasks 17..33]
# Each run warm-starts from init/<...>.init.pt and fine-tunes the shared vanilla
# SpliceAI 3-class head; best epoch = max held-out avg top-1L donor/acceptor
# accuracy (K=n_pos per class), patience 5. Data is loaded ON-THE-FLY from a tabix
# bed.gz + genome HDF5 (no HDF5 build) -- see loris_core.datasets.splice_bed.
#
# PREREQUISITES on the cluster (sync + env):
#   rsync this repository to $CODE_DIR and the analysis data tree (BEDs, init/) to $WORK_DIR
#   $TORCH_BIN/pip install pytabix   (loris_core is imported from $CODE_DIR via PYTHONPATH)
#   init/*.init.pt built once locally (pipeline/convert_{spliceai_official,pangolin}.py)
#   and synced, OR rebuilt on the cluster.
#
# Submit the whole matrix (throttled to 4 concurrent GPUs):
#   sbatch pipeline/train.sbatch
# One run (e.g. pangolin r1t0 on lncrna = task 5):
#   sbatch --array=5 pipeline/train.sbatch
# Pre-flight smoke on the same node/config (minutes, tiny val, 20 opt steps):
#   sbatch --job-name=csp001smk --time=00:30:00 \
#          --export=ALL,MAX_STEPS=20,NUM_VAL_GENES=40 --array=0,17 pipeline/train.sbatch
#
#SBATCH --job-name=csp001
#SBATCH --array=0-33%4
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=analysis/spliceai-pangolin_FT/logs/slurm-%x-%A_%a.out
#SBATCH --mail-type=END,FAIL,REQUEUE

set -euo pipefail
START=$SECONDS

# --- run matrix ---------------------------------------------------------------
FAMILY=(spliceai spliceai spliceai spliceai spliceai \
        pangolin pangolin pangolin pangolin \
        pangolin pangolin pangolin pangolin \
        pangolin pangolin pangolin pangolin)
MEMBER=(m1 m2 m3 m4 m5 \
        r1t0 r1t2 r1t4 r1t6 \
        r2t0 r2t2 r2t4 r2t6 \
        r3t0 r3t2 r3t4 r3t6)
ARMS=(lncrna mrna)
NMEM=17

TID="${SLURM_ARRAY_TASK_ID:-0}"
MI=$(( TID % NMEM ))
AI=$(( TID / NMEM ))
FAM="${FAMILY[$MI]}"
MEM="${MEMBER[$MI]}"
ARM="${ARMS[$AI]}"
# init filename inserts an underscore before the pangolin 't' head index (r1t0 -> r1_t0).
INIT_NAME="${FAM}_${MEM//t/_t}.init.pt"

# --- paths (env-overridable) --------------------------------------------------
# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
EXP_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"
INIT_CKPT="${INIT_CKPT:-$EXP_DIR/init/$INIT_NAME}"
OUT_DIR="$EXP_DIR/${FAM}.ss-class.FT/${ARM}/${MEM}"

BED_DIR="${BED_DIR:-$WORK_DIR/data/spliceai-data}"
declare -A ARM_BED=(
  [lncrna]="$BED_DIR/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
  [mrna]="$BED_DIR/gtex_dataset.GRCh37.bed.gz"
)
BED="${ARM_BED[$ARM]}"
GENOME="${GENOME:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"

# --- recipe (env-overridable; frozen across the 34 runs on purpose) -----------
MAX_EPOCHS="${MAX_EPOCHS:-20}"
MAX_STEPS="${MAX_STEPS:-}"            # set (e.g. 20) only for a smoke run
PATIENCE="${PATIENCE:-5}"
WINDOW="${WINDOW:-5000}"
FLANK="${FLANK:-5000}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-64}"
MICRO_BATCH="${MICRO_BATCH:-8}"
NUM_VAL_GENES="${NUM_VAL_GENES:-1000}"
SPLIT_SEED="${SPLIT_SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-4}"       # randi cap: <= 4 CPUs per GPU
SEED="${SEED:-0}"

mkdir -p "$OUT_DIR" "$EXP_DIR/logs"

export PATH="$TORCH_BIN:$PATH"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl-csp001-${SLURM_JOB_ID:-local}"

cd "$CODE_DIR"
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} array=${TID}"
echo "task=$TID -> family=$FAM member=$MEM arm=$ARM"
echo "init=$INIT_CKPT"
echo "bed=$BED out_dir=$OUT_DIR"
echo "recipe: max_epochs=$MAX_EPOCHS max_steps=${MAX_STEPS:-none} patience=$PATIENCE lr=$LR wd=$WEIGHT_DECAY eff_batch=$EFFECTIVE_BATCH micro=$MICRO_BATCH"

[[ -s "$INIT_CKPT" ]] || { echo "missing init ckpt: $INIT_CKPT" >&2; exit 2; }
[[ -s "$BED" ]] || { echo "missing arm bed: $BED" >&2; exit 2; }
[[ -e "$GENOME" ]] || { echo "missing genome: $GENOME" >&2; exit 2; }

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import tabix, loris_core; print('loris_core', loris_core.__version__, 'pytabix OK')"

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

LOG="$EXP_DIR/logs/train.${ARM}.${FAM}_${MEM}.${SLURM_JOB_ID:-local}.$(date '+%Y%m%d-%H%M%S').log"
echo "=== RUN start $(date '+%F %T') ==="
python -m loris_core.train.finetune \
    --init-ckpt "$INIT_CKPT" \
    --bed "$BED" \
    --genome-h5 "$LOCAL/genome.fa.h5" \
    --window "$WINDOW" --flank "$FLANK" \
    --num-val-genes "$NUM_VAL_GENES" --split-seed "$SPLIT_SEED" \
    --max-epochs "$MAX_EPOCHS" --patience "$PATIENCE" \
    --lr "$LR" --weight-decay "$WEIGHT_DECAY" \
    --effective-batch "$EFFECTIVE_BATCH" --micro-batch "$MICRO_BATCH" \
    --num-workers "$NUM_WORKERS" --seed "$SEED" \
    "${EXTRA[@]}" \
    --out-dir "$OUT_DIR" \
    2>&1 | tee "$LOG"

echo "=== DONE task=$TID $FAM/$MEM/$ARM $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
