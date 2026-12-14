#!/usr/bin/env bash
# csp026 -- fine-tune SpliceTransformer (SpT) on GENCODE v50 (GRCh38) lncRNA splice sites.
#
# 8-task array = 2 arms x 4 LRs (config/runs.tsv), single seed 0:
#   frozen  encoders frozen (published recipe): conv1/conv2/attention/heads train (6.47M)
#   full    encoders unfrozen (all 17.1M)
#   lr      {1e-5, 3e-5, 1e-4, 3e-4}
# Encoder BatchNorm stays in eval mode in both arms (SpliceTransformerForSpliceSite.train).
# Recipe = loris_core.train.finetune unmodified: native SpT geometry W=1000 / flank 4000,
# AdamW wd 1e-4 + cosine, effective batch 64, 64,000 windows (1,000 steps) per epoch,
# <= 15 epochs, early stop on exact mean donor/acceptor AP on lncRNA val (patience 4).
#
# PREREQUISITES on randi (plan Verification 5):
#   rsync this repository ($CODE_DIR), analysis/sptransformer_ft/init/*.init.pt and the v50 lncRNA
#   BED + .tbi ($WORK_DIR); GRCh38 genome H5 under ~/db/gencode/GRCh38/
#   $TORCH_BIN = randi splicetransformer env (torch 2.4.1+cu121, sinkhorn-transformer 0.11.4,
#   axial-positional-embedding 0.3.12 = lab0's versions; + pytabix/pysam/scikit-learn pip-added
#   2026-10-08). The default randi torch env lacks the attention libraries.
#   Run pipeline/profile.sbatch first (A100 micro-batch profile + lab0 logit cross-check).
#
# Submit FROM the run root so the Slurm stdout lands beside the runs:
#   cd ~/Documents/cisplice/cisplice/analysis/sptransformer_ft/csp026.sptransformer_lncRNA_FT
#   sbatch ../pipeline/train.sbatch                  # all 8
#   sbatch --array=2 ../pipeline/train.sbatch        # one run (frozen, lr 1e-4)
# Pre-flight smoke (20 opt steps, tiny val):
#   sbatch --time=00:30:00 --array=0,4 --export=ALL,MAX_STEPS=20,NUM_VAL_GENES=40,RUN_SUFFIX=.smoke \
#          ../pipeline/train.sbatch
# csp045 (plain LoRA vs full FT; config/runs.csp045.tsv). RUNS_TSV / RUN_ROOT select another run
# matrix / experiment dir; MRNA_BED adds the GTEx mRNA val arm as a monitor only (same lncRNA val
# genes via --val-bed; selection + patience stay on lncRNA: --select-per-arm --patience-on lncrna,
# so the selected checkpoint is best.lncrna.pt). Submit from $RUN_ROOT:
#   cd ~/Documents/cisplice/cisplice/analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full
#   sbatch --job-name=csp045 --array=0-5%3 --time=2-00:00:00 \
#          --export=ALL,RUN_ROOT=$PWD,RUNS_TSV=$PWD/../config/runs.csp045.tsv,MRNA_BED=$HOME/Documents/cisplice/cisplice/data/spliceai-data/hg38/gtex_primary_dataset.GRCh38.bed.gz \
#          ../pipeline/train.sbatch
#
#SBATCH --job-name=csp026
#SBATCH --array=0-7%4
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00              # <= 15 epochs: frozen ~14 h, full ~17 h (A100 fp32)
#SBATCH --output=runs/slurm-%x-%A_%a.out
#SBATCH --mail-type=END,FAIL,REQUEUE

set -euo pipefail
START=$SECONDS

# --- paths (env-overridable) --------------------------------------------------
# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
# so its path comes from Slurm); inits, BEDs, run matrices and run dirs stay in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
TORCH_BIN="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/splicetransformer/bin}"  # torch 2.4.1 + sinkhorn 0.11.4
EXP_DIR="$WORK_DIR/analysis/sptransformer_ft"
BED="${BED:-$WORK_DIR/data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz}"
GENOME="${GENOME:-$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5}"
MRNA_BED="${MRNA_BED:-}"                  # set -> + GTEx mRNA val arm (monitor only; csp045)

# --- run matrix: task -> (arm, lr) from $RUNS_TSV (default config/runs.tsv) ----
RUNS_TSV="${RUNS_TSV:-$EXP_DIR/config/runs.tsv}"
TID="${SLURM_ARRAY_TASK_ID:-0}"
read -r _ ARM LR < <(awk -F'\t' -v t="$TID" 'NR > 1 && $1 == t' "$RUNS_TSV")
[[ -n "${ARM:-}" ]] || { echo "task $TID not in $RUNS_TSV" >&2; exit 2; }
INIT_CKPT="$EXP_DIR/init/sptransformer.$ARM.init.pt"
RUN_ROOT="${RUN_ROOT:-$EXP_DIR/csp026.sptransformer_lncRNA_FT}"
OUT_DIR="$RUN_ROOT/runs/${ARM}.lr${LR}${RUN_SUFFIX:-}"

# --- recipe (env-overridable; fixed across the 8 runs on purpose) -------------
MAX_EPOCHS="${MAX_EPOCHS:-15}"
MAX_STEPS="${MAX_STEPS:-}"                # set (e.g. 20) only for a smoke run
PATIENCE="${PATIENCE:-4}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-64000}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-64}"
MICRO_BATCH="${MICRO_BATCH:-8}"           # A100 fp32 profile: frozen 23.3 w/s @8 = @16; full 17.6 w/s @8 (17 GB)
AMP="${AMP:-fp32}"                        # fp32: SpT's sinkhorn attention cannot run under autocast
NUM_VAL_GENES="${NUM_VAL_GENES:-1000}"
NUM_WORKERS="${NUM_WORKERS:-4}"           # randi A100 fair share: 4 CPUs per GPU

mkdir -p "$OUT_DIR"
if [[ -s "$OUT_DIR/summary.json" && "${FORCE:-0}" != 1 ]]; then
  echo "skip: $OUT_DIR/summary.json exists (FORCE=1 to rerun)"; exit 0
fi
LOG="$OUT_DIR/sbatch.${SLURM_ARRAY_JOB_ID:-local}_${TID}.$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$LOG") 2>&1

export PATH="$TORCH_BIN:$PATH"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl-csp026-${SLURM_JOB_ID:-local}"

cd "$CODE_DIR"
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} array=${SLURM_ARRAY_JOB_ID:-NA}_${TID}"
echo "task=$TID -> arm=$ARM lr=$LR init=$INIT_CKPT runs_tsv=$RUNS_TSV"
echo "bed=$BED mrna_val=${MRNA_BED:-none} genome=$GENOME out_dir=$OUT_DIR"
echo "recipe: max_epochs=$MAX_EPOCHS max_steps=${MAX_STEPS:-none} patience=$PATIENCE samples/epoch=$SAMPLES_PER_EPOCH eff_batch=$EFFECTIVE_BATCH micro=$MICRO_BATCH amp=$AMP"

[[ -s "$INIT_CKPT" ]] || { echo "missing init ckpt: $INIT_CKPT" >&2; exit 2; }
[[ -s "$BED" && -s "$BED.tbi" ]] || { echo "missing lncRNA bed/.tbi: $BED" >&2; exit 2; }
[[ -e "$GENOME" ]] || { echo "missing genome: $GENOME" >&2; exit 2; }
[[ -z "$MRNA_BED" || ( -s "$MRNA_BED" && -s "$MRNA_BED.tbi" ) ]] || { echo "missing mRNA bed/.tbi: $MRNA_BED" >&2; exit 2; }

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import sinkhorn_transformer, axial_positional_embedding, tabix, pysam, sklearn, loris_core; print('deps OK; loris_core', loris_core.__file__)"

# --- stage the genome to node-local disk --------------------------------------
# ONE synchronous cp BEFORE any DataLoader worker forks (race-free); the on-the-fly
# BED path does random windowed GenomeH5 reads, which are slow on GPFS.
LOCAL="${SLURM_TMPDIR:-/tmp/$USER-${SLURM_JOB_ID:-x}}"
mkdir -p "$LOCAL"
trap 'rm -f "$LOCAL/genome.fa.h5" 2>/dev/null || true' EXIT
echo "staging genome -> $LOCAL/genome.fa.h5"; cp "$GENOME" "$LOCAL/genome.fa.h5"
df -h "$LOCAL" | tail -1

EXTRA=()
[[ -n "$MAX_STEPS" ]] && EXTRA+=(--max-steps "$MAX_STEPS")
if [[ "$AMP" == bf16 ]]; then EXTRA+=(--amp-dtype bfloat16); else EXTRA+=(--no-amp); fi
if [[ -n "$MRNA_BED" ]]; then
  EXTRA+=(--val-bed "$BED" --val-genome-h5 "$LOCAL/genome.fa.h5"
          --val-bed "$MRNA_BED" --val-genome-h5 "$LOCAL/genome.fa.h5"
          --val-name lncrna mrna --select-per-arm --patience-on lncrna)
fi
echo "extra finetune args: ${EXTRA[*]:-none}"

echo "=== RUN start $(date '+%F %T') ==="
python -m loris_core.train.finetune \
    --init-ckpt "$INIT_CKPT" \
    --bed "$BED" \
    --genome-h5 "$LOCAL/genome.fa.h5" \
    --window 1000 --flank 4000 \
    --num-val-genes "$NUM_VAL_GENES" --split-seed 0 \
    --objective auprc --patience "$PATIENCE" \
    --samples-per-epoch "$SAMPLES_PER_EPOCH" --max-epochs "$MAX_EPOCHS" \
    --lr "$LR" --weight-decay 1e-4 \
    --effective-batch "$EFFECTIVE_BATCH" --micro-batch "$MICRO_BATCH" --val-batch 16 \
    --num-workers "$NUM_WORKERS" --seed 0 \
    "${EXTRA[@]}" \
    --out-dir "$OUT_DIR"

echo "=== DONE task=$TID arm=$ARM lr=$LR $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
