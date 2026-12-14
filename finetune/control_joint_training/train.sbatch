#!/usr/bin/env bash
# joint-base -- ONE array task = one from-scratch SpliceAI-10k seed trained jointly on
# spliceai-gtex (mRNA) + GENCODE v50lift37 lncRNA, validated per domain every epoch
# (approx-AP selection, per-arm + gmean), then every saved checkpoint scored on both
# domains' test splits. Submitted by pipeline/submit.sh (do not sbatch by hand):
#   sbatch --array=0-4%3 pipeline/train.sbatch            (task i -> seed i)
# Smoke: env MAX_STEPS / NUM_VAL_GENES / LIMIT_WINDOWS (+ RUN_TAG=joint-base.smoke).
# Recipe env (defaults = the joint-base command):
#   PY_BIN       python bin dir (default randi torch env; lab0: $HOME/opt/miniforge3/envs/torch/bin)
#   TRAIN_ARMS   "mrna lncrna" (default, joint) | "mrna" (lncRNA becomes a validation-only arm)
#   INIT_PREFIX  data/<INIT_PREFIX>.s<seed>.pt (default spliceai.scratch.init)
#   RECIPE_ARGS  extra finetune flags, appended last (argparse last-wins overrides the defaults)
#   TEST_ARGS    extra eval_test.py flags (e.g. --selected-only)
#   CODE_DIR     this repository (default: two levels above this script, path from Slurm)
#   WORK_DIR     analysis tree holding dev/cisplice-bases/{data,runs} and the BEDs (data only)
#   SPLIT_SEED   train/val split seed (default 0); literal "seed" -> the array seed (per-seed split)
# Local (no Slurm): pipeline/run_local.sh sets SLURM_ARRAY_TASK_ID per seed (see there).
# Everything (stdout+stderr) is tee'd to runs/<RUN_TAG>.s<seed>/job.log.
#SBATCH --job-name=joint-base
#SBATCH --array=0-4%3
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=runs/slurm/%x-%A_%a.out
set -euo pipefail
START=$SECONDS

# sbatch runs a spool copy of the script, so its path comes from Slurm
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
BASE_DIR="$WORK_DIR/dev/cisplice-bases"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
RUN_TAG="${RUN_TAG:-joint-base}"
RUN="$RUN_TAG.s$SEED"
RUN_DIR="$BASE_DIR/runs/$RUN"
INIT_CKPT="$BASE_DIR/data/${INIT_PREFIX:-spliceai.scratch.init}.s$SEED.pt"
TRAIN_ARMS="${TRAIN_ARMS:-mrna lncrna}"
read -r -a RECIPE <<< "${RECIPE_ARGS:-}"
read -r -a TEST_EXTRA <<< "${TEST_ARGS:-}"
MRNA_BED="$WORK_DIR/data/spliceai-data/gtex_dataset.GRCh37.bed.gz"
LNC_BED="$WORK_DIR/data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
GENOME="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"

# smoke knobs (empty = full run)
MAX_STEPS="${MAX_STEPS:-}"
NUM_VAL_GENES="${NUM_VAL_GENES:-1000}"
SPLIT_SEED="${SPLIT_SEED:-0}"
[[ "$SPLIT_SEED" == seed ]] && SPLIT_SEED="$SEED"
LIMIT_WINDOWS="${LIMIT_WINDOWS:-}"

mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/job.log") 2>&1
cd "$BASE_DIR"

export PATH="${PY_BIN:-$HOME/opt/miniforge3.202511/envs/torch/bin}:$PATH"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) date=$(date '+%F %T') job=${SLURM_ARRAY_JOB_ID:-NA}_${SEED} run=$RUN cwd=$PWD"
echo "init=$INIT_CKPT max_steps=${MAX_STEPS:-none} num_val_genes=$NUM_VAL_GENES split_seed=$SPLIT_SEED limit_windows=${LIMIT_WINDOWS:-none}"
echo "train_arms=$TRAIN_ARMS recipe_args=${RECIPE[*]:-none} test_args=${TEST_EXTRA[*]:-none} python=$(command -v python)"
for f in "$INIT_CKPT" "$MRNA_BED" "$MRNA_BED.tbi" "$LNC_BED" "$LNC_BED.tbi" "$GENOME"; do
    [[ -s "$f" ]] || { echo "missing: $f" >&2; exit 2; }
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch, tabix, loris_core; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'loris_core', loris_core.__file__)"

# --- stage genome to node-local SSD (one synchronous copy before workers fork) ---
LOCAL="${SLURM_TMPDIR:-/tmp/$USER-${SLURM_JOB_ID:-x}}"
mkdir -p "$LOCAL"
trap 'rm -f "$LOCAL/genome.fa.h5" 2>/dev/null || true' EXIT
cp "$GENOME" "$LOCAL/genome.fa.h5"
echo "staged genome -> $LOCAL ($(du -sh "$LOCAL/genome.fa.h5" | cut -f1))"

TRAIN_EXTRA=(); EVAL_EXTRA=()
[[ -n "$MAX_STEPS" ]] && TRAIN_EXTRA+=(--max-steps "$MAX_STEPS")
[[ -n "$LIMIT_WINDOWS" ]] && EVAL_EXTRA+=(--limit-windows "$LIMIT_WINDOWS")
case "$TRAIN_ARMS" in   # joint: both BEDs train (own val splits); mrna: lncRNA is validation-only
  "mrna lncrna") ARMS=(--bed "$MRNA_BED" --genome-h5 "$LOCAL/genome.fa.h5"
                       --bed "$LNC_BED" --genome-h5 "$LOCAL/genome.fa.h5") ;;
  mrna)          ARMS=(--bed "$MRNA_BED" --genome-h5 "$LOCAL/genome.fa.h5"
                       --val-bed "$MRNA_BED" --val-genome-h5 "$LOCAL/genome.fa.h5"
                       --val-bed "$LNC_BED" --val-genome-h5 "$LOCAL/genome.fa.h5") ;;
  *) echo "unknown TRAIN_ARMS=$TRAIN_ARMS" >&2; exit 2 ;;
esac

echo "=== TRAIN start $(date '+%F %T') ==="
python -m loris_core.train.finetune \
    --init-ckpt "$INIT_CKPT" \
    "${ARMS[@]}" \
    --val-name mrna lncrna --select-per-arm --objective approx_ap --ckpt-prefix "$RUN" \
    --window 5000 --flank 5000 --num-val-genes "$NUM_VAL_GENES" --split-seed "$SPLIT_SEED" \
    --max-epochs 20 --patience 5 --lr 1e-3 --weight-decay 1e-4 \
    --effective-batch 64 --micro-batch 32 --amp-dtype bfloat16 \
    --num-workers 4 --seed "$SEED" "${TRAIN_EXTRA[@]}" \
    --out-dir "$RUN_DIR" "${RECIPE[@]}"

echo "=== TEST start $(date '+%F %T') ==="
python "$CODE_DIR/finetune/control_joint_training/eval_test.py" --run-dir "$RUN_DIR" \
    --bed "$MRNA_BED" --bed "$LNC_BED" --name mrna lncrna \
    --genome-h5 "$LOCAL/genome.fa.h5" --num-val-genes "$NUM_VAL_GENES" --split-seed 0 \
    --micro-batch 32 --num-workers 4 "${EVAL_EXTRA[@]}" "${TEST_EXTRA[@]}"

echo "=== DONE $RUN $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
