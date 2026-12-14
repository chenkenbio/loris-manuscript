#!/usr/bin/env bash
# csp060 rigorous_test -- members m2..m5 of the two v1 novel arms (window-matched chr3/5/7/9),
# so both arms become 5-member ensembles (m1 = the v1 runs in ../results/<branch>/).
#
#   task i (0..7) -> branch = BRANCHES[i / 4], member = m{2 + i % 4}
#     0..3 : novmrna m2..m5   train BED ../data/gtex.chr3579.GRCh37.bed.gz    (47,465 windows)
#     4..7 : novlnc  m2..m5   train BED ../data/lncrna.chr3579.GRCh37.bed.gz  (46,369 windows)
#
# Recipe == v1 ../pipeline/train.sbatch, unchanged except the init: member k starts from the
# published SpliceAI mk (spliceai-pangolin_FT/init/spliceai_m{k}.init.pt), as csp001 / csp057 do.
# Same seed 0, split-seed 0, 400 val genes per BED (val mrna 5,332 / lncrna 3,221 windows),
# --select-per-arm (no --patience-on) -> best.{mrna,lncrna,gmean}.pt, chr1 test patch.
#
# PREREQUISITES on randi: rsync this rigorous_test/ folder (the v1 folder + data/ are there).
#
# Submit (from the repo root on randi; priority QOS <= 2 running jobs in total):
#   V=analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT
#   sbatch $V/rigorous_test/pipeline/train.sbatch
# Check task 0's log for the 47,465 / 5,332 / 3,221 window counts; cancel the array if they differ.
#
#SBATCH --job-name=csp060
#SBATCH --array=0-7%2
#SBATCH --partition=gpuq
#SBATCH --qos=priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/logs/slurm-%x-%A_%a.out

set -euo pipefail
START=$SECONDS

# --- run matrix ---------------------------------------------------------------
BRANCHES=(novmrna novlnc)
TRAIN_BEDS=(gtex.chr3579.GRCh37.bed.gz lncrna.chr3579.GRCh37.bed.gz)
TID="${SLURM_ARRAY_TASK_ID:-0}"
BI=$((TID / 4))
BR="${BRANCHES[$BI]}"
MEM="m$((2 + TID % 4))"

# --- paths (env-overridable) --------------------------------------------------
# code = this repository, three levels above this script (sbatch runs a spool copy of the script,
# so its path comes from Slurm); inits, BEDs and run dirs stay in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
CHR1TEST="$CODE_DIR/finetune/control_matched_ft/finetune_chr1test.py"
TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}"
FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"            # csp001 dir: read init/ only
VDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"   # v1: read-only
RDIR="$VDIR/rigorous_test"
INIT_CKPT="${INIT_CKPT:-$FT_DIR/init/spliceai_${MEM}.init.pt}"
OUT_DIR="${OUT_DIR:-$RDIR/results/$BR/$MEM}"

BED="$VDIR/data/${TRAIN_BEDS[$BI]}"
MRNA_BED="$VDIR/data/gtex.chr3579.GRCh37.bed.gz"
LNC_BED="$VDIR/data/lncrna.chr3579.GRCh37.bed.gz"
GENOME="${GENOME:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"

# --- recipe (== v1 / csp001 / csp057) -----------------------------------------
MAX_EPOCHS="${MAX_EPOCHS:-20}"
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

mkdir -p "$OUT_DIR" "$RDIR/logs"

export PATH="$TORCH_BIN:$PATH"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl-csp060-${SLURM_JOB_ID:-local}"

cd "$CODE_DIR"
LOG="$RDIR/logs/train.${BR}.${MEM}.${SLURM_JOB_ID:-local}.$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$LOG") 2>&1
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} array=${TID} cwd=$PWD"
echo "cmd=$0 $* commit=$(git -C "$CODE_DIR" rev-parse --short HEAD 2>/dev/null || echo NA)"
echo "task=$TID -> branch=$BR member=$MEM"
echo "init=$INIT_CKPT"
echo "train bed=$BED (holds out the same $NUM_VAL_GENES val genes)"
echo "val: mrna=$MRNA_BED lncrna=$LNC_BED"
echo "out_dir=$OUT_DIR log=$LOG"
echo "recipe: max_epochs=$MAX_EPOCHS patience=$PATIENCE (any selector) lr=$LR wd=$WEIGHT_DECAY eff_batch=$EFFECTIVE_BATCH micro=$MICRO_BATCH num_val_genes=$NUM_VAL_GENES seed=$SEED"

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
    --out-dir "$OUT_DIR"

echo "=== DONE task=$TID $BR $MEM $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
