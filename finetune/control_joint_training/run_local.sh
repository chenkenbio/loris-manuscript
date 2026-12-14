#!/usr/bin/env bash
# Run a Slurm array script locally (lab0, no Slurm): one seed after another on one GPU.
#   RUN_TAG=<tag> SEEDS="0 1 2 3 4" [GPU=0] [LANE=a] [recipe env: see train.sbatch] \
#       setsid nohup bash finetune/control_joint_training/run_local.sh finetune/control_joint_training/train.sbatch > /dev/null 2>&1 &
# 1. refuse existing runs/<RUN_TAG>.s<seed>/ dirs (all seeds checked before starting)
# 2. record git commit + uncommitted diff stat + the recipe env in runs/submit.log
# 3. per seed: SLURM_ARRAY_TASK_ID=<seed> CUDA_VISIBLE_DEVICES=$GPU bash <sbatch>
#    (its own tee -> runs/<RUN_TAG>.s<seed>/job.log); stop at the first failing seed
# Runner log (timestamps, per-seed exit codes): runs/<RUN_TAG>.local[.<LANE>].<YYYYmmdd-HHMMSS>.log
# (LANE: set a distinct one per concurrent runner sharing the GPU, e.g. seeds "0 2 4" / "1 3")
set -euo pipefail
SBATCH="$(realpath "${1:?usage: run_local.sh <array sbatch script>}")"
# code = this repository; run dirs stay in the analysis tree WORK_DIR
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BASE_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}/dev/cisplice-bases"
RUN_TAG="${RUN_TAG:?set RUN_TAG}"
SEEDS=(${SEEDS:-0 1 2 3 4})
GPU="${GPU:-0}"
cd "$BASE_DIR"

for s in "${SEEDS[@]}"; do
    [[ -e "runs/$RUN_TAG.s$s" ]] && { echo "runs/$RUN_TAG.s$s exists -- refusing to overwrite" >&2; exit 2; }
done
mkdir -p runs
LOG="runs/$RUN_TAG.local${LANE:+.$LANE}.$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$LOG") 2>&1

COMMIT=$(git -C "$CODE_DIR" rev-parse --short HEAD)
{
    echo "=== $(date '+%F %T') local run_tag=$RUN_TAG seeds=${SEEDS[*]} host=$(hostname) gpu=$GPU commit=$COMMIT sbatch=$SBATCH log=$LOG"
    echo "--- env: TRAIN_ARMS=${TRAIN_ARMS:-} INIT_PREFIX=${INIT_PREFIX:-} PY_BIN=${PY_BIN:-} RECIPE_ARGS=${RECIPE_ARGS:-} TEST_ARGS=${TEST_ARGS:-} MAX_STEPS=${MAX_STEPS:-} NUM_VAL_GENES=${NUM_VAL_GENES:-} SPLIT_SEED=${SPLIT_SEED:-} LIMIT_WINDOWS=${LIMIT_WINDOWS:-} LANE=${LANE:-}"
    echo "--- uncommitted diff stat (loris_core/ + finetune/control_joint_training/):"
    git -C "$CODE_DIR" diff --stat HEAD -- loris_core finetune/control_joint_training || true
    git -C "$CODE_DIR" status --porcelain -- loris_core finetune/control_joint_training | grep '^??' || true
} >> runs/submit.log
echo "$(date '+%F %T') start run_tag=$RUN_TAG seeds=${SEEDS[*]} gpu=$GPU pid=$$ cwd=$PWD"

for s in "${SEEDS[@]}"; do
    echo "$(date '+%F %T') >>> seed $s"
    mkdir -p "runs/$RUN_TAG.s$s"; echo "local:$(hostname):pid$$" > "runs/$RUN_TAG.s$s/job_id"
    # per-seed genome staging dir on /tmp (tmpfs), removed by the sbatch EXIT trap
    rc=0
    RUN_TAG="$RUN_TAG" SLURM_ARRAY_TASK_ID="$s" CUDA_VISIBLE_DEVICES="$GPU" \
        SLURM_TMPDIR="/tmp/$USER-local-$RUN_TAG.s$s" bash "$SBATCH" > /dev/null 2>&1 || rc=$?
    rmdir "/tmp/$USER-local-$RUN_TAG.s$s" 2>/dev/null || true
    echo "$(date '+%F %T') <<< seed $s exit=$rc (log: runs/$RUN_TAG.s$s/job.log)"
    [[ $rc -eq 0 ]] || { echo "seed $s failed -- stopping" >&2; exit "$rc"; }
done
echo "$(date '+%F %T') all seeds done: ${SEEDS[*]}"
