#!/usr/bin/env bash
# csp045 -- setup + pre-flight on one randi A100, before the training array:
#   1. pytest finetune/sptransformer/test_sptransformer.py (splicetransformer env; LoRA tests included)
#   2. convert_sptransformer.py --arms lora -> init/sptransformer.lora.init.pt (skipped if
#      present; round trip + logits == published model)
#   3. profile_microbatch.py (fp32) -> pilot/profile.tsv: lora @ 8, full @ 8
# $SPT_ROOT (upstream SpliceTransformer clone) gives the published weights to step 2 and to the
# real-weight tests of step 1. Stops at the first failing step. The two 20-step smokes
# (trainable counts, real-data peak VRAM, speed with the mRNA val arm) then go through train.sbatch:
#   cd ~/Documents/cisplice/cisplice/analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full
#   jid=$(sbatch --parsable ../pipeline/preflight.sbatch)
#   sbatch --dependency=afterok:$jid --job-name=csp045 --array=0,3 --time=01:00:00 \
#          --export=ALL,RUN_ROOT=$PWD,RUNS_TSV=$PWD/../config/runs.csp045.tsv,MRNA_BED=$HOME/Documents/cisplice/cisplice/data/spliceai-data/hg38/gtex_primary_dataset.GRCh38.bed.gz,MAX_STEPS=20,NUM_VAL_GENES=40,RUN_SUFFIX=.smoke \
#          ../pipeline/train.sbatch
#
#SBATCH --job-name=csp045
#SBATCH --partition=gpuq
#SBATCH --qos=nonpreemptible
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=pilot/slurm-%x-%j.preflight.out

set -euo pipefail
START=$SECONDS
# code = this repository, two levels above this script (sbatch runs a spool copy of the script,
# so its path comes from Slurm); inits and run dirs stay in the analysis tree WORK_DIR
SELF="$(scontrol show job "${SLURM_JOB_ID:-none}" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)" || true
[[ -f "$SELF" ]] || SELF="${BASH_SOURCE[0]}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$SELF")/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
PY="${TORCH_BIN:-$HOME/opt/miniforge3.202511/envs/splicetransformer/bin}/python"
EXP_DIR="$WORK_DIR/analysis/sptransformer_ft"
RUN_ROOT="${RUN_ROOT:-$EXP_DIR/csp045.sptransformer_lncRNA_LoRA-full}"
OUT="$RUN_ROOT/pilot"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore
export MPLCONFIGDIR="/tmp/mpl-csp045-${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/preflight.${SLURM_JOB_ID:-local}.$(date '+%Y%m%d-%H%M%S').log") 2>&1
cd "$CODE_DIR"
echo "date=$(date -Is) host=$(hostname) slurm=${SLURM_JOB_ID:-NA} cwd=$PWD run_root=$RUN_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -c "import torch, sinkhorn_transformer, pytest, loris_core; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'pytest', pytest.__version__)"

echo "=== [1 pytest] $(date '+%F %T') ==="
"$PY" -m pytest -q finetune/sptransformer/test_sptransformer.py

echo "=== [2 lora init] $(date '+%F %T') ==="
LORA_INIT="$EXP_DIR/init/sptransformer.lora.init.pt"
if [[ -s "$LORA_INIT" ]]; then
  echo "skip: $LORA_INIT exists"
else
  "$PY" "$CODE_DIR/finetune/sptransformer/convert_sptransformer.py" --arms lora --out-dir "$EXP_DIR/init" \
      2>&1 | tee "$EXP_DIR/init/convert.lora.$(date '+%Y%m%d-%H%M%S').log"
fi

echo "=== [3 profile] $(date '+%F %T') ==="
for arm in lora full; do
  "$PY" "$CODE_DIR/finetune/sptransformer/profile_microbatch.py" --init-ckpt "$EXP_DIR/init/sptransformer.$arm.init.pt" \
      --arm "$arm" --micro-batch 8 --out-tsv "$OUT/profile.tsv"
done
column -t "$OUT/profile.tsv"

echo "=== ALL PASSED $(date '+%F %T') elapsed=$((SECONDS - START))s ==="
