#!/usr/bin/env bash
# Submit joint-base (5 seeds, array 0-4%3) to randi.
#   bash finetune/control_joint_training/submit.sh             full run  -> runs/joint-base.s{0..4}/
#   SMOKE=1 bash finetune/control_joint_training/submit.sh     smoke     -> runs/joint-base.smoke.s0/ (20 steps, 30 min)
# 1. record git commit + diff stat of this repository (runs/submit.log)
# 2. additive rsync (this repository's loris_core/ + finetune/control_joint_training/ -> R_CODE;
#    dev/cisplice-bases/data/ + BEDs/.tbi -> the analysis tree R_WORK; randi /ess purge)
# 3. preflight on the login node (imports, new finetune flags, data/init files)
# 4. refuse existing run dirs (local or remote)
# 5. sbatch --parsable; job id -> runs/submit.log
set -euo pipefail
REMOTE="${REMOTE:-randi}"
# code = this repository; inits, BEDs and run dirs stay in the analysis tree (WORK_DIR / R_WORK)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
BASE_DIR="$WORK_DIR/dev/cisplice-bases"
R_CODE="${R_CODE:-~/Documents/loris-manuscript}"   # remote checkout of this repository (~ expands on $REMOTE)
R_WORK='~/Documents/cisplice/cisplice'
R_BASE="$R_WORK/dev/cisplice-bases"
R_HERE="$R_CODE/finetune/control_joint_training"
BEDS=(gtex_dataset.GRCh37.bed.gz gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz)

if [[ -n "${SMOKE:-}" ]]; then
    RUN_TAG=joint-base.smoke; SEEDS=(0)
    SB_ARGS=(--array=0 --time=00:30:00
             --export=ALL,RUN_TAG=$RUN_TAG,MAX_STEPS=20,NUM_VAL_GENES=40,LIMIT_WINDOWS=200)
else
    RUN_TAG=joint-base; SEEDS=(0 1 2 3 4)
    SB_ARGS=(--array=0-4%3 --export=ALL,RUN_TAG=$RUN_TAG)
fi
RUNS=(); for s in "${SEEDS[@]}"; do RUNS+=("runs/$RUN_TAG.s$s"); done

cd "$BASE_DIR"
for r in "${RUNS[@]}"; do
    [[ -e "$r" ]] && { echo "$r exists locally -- refusing to overwrite" >&2; exit 2; }
done
ssh "$REMOTE" "for r in ${RUNS[*]}; do [[ -e $R_BASE/\$r ]] && { echo \"\$r exists on $REMOTE\" >&2; exit 2; }; done; true"

mkdir -p runs
COMMIT=$(git -C "$CODE_DIR" rev-parse --short HEAD)
{
    echo "=== $(date '+%F %T') submit run_tag=$RUN_TAG seeds=${SEEDS[*]} commit=$COMMIT smoke=${SMOKE:-0}"
    echo "--- uncommitted diff stat (loris_core/ + finetune/control_joint_training/):"
    git -C "$CODE_DIR" diff --stat HEAD -- loris_core finetune/control_joint_training || true
    git -C "$CODE_DIR" status --porcelain -- loris_core finetune/control_joint_training | grep '^??' || true
} >> runs/submit.log

RS=(rsync -a --exclude __pycache__ --exclude '*.pyc')
ssh "$REMOTE" "mkdir -p $R_CODE/loris_core $R_HERE $R_BASE/data $R_BASE/runs/slurm $R_WORK/data/spliceai-data"
"${RS[@]}" "$CODE_DIR/loris_core/" "$REMOTE:$R_CODE/loris_core/"
"${RS[@]}" "$HERE/" "$REMOTE:$R_HERE/"
"${RS[@]}" "$BASE_DIR/data/" "$REMOTE:$R_BASE/data/"
for f in "${BEDS[@]}"; do
    "${RS[@]}" -L "$WORK_DIR/data/spliceai-data/$f" "$WORK_DIR/data/spliceai-data/$f.tbi" \
        "$REMOTE:$R_WORK/data/spliceai-data/"
done
"${RS[@]}" runs/submit.log "$REMOTE:$R_BASE/runs/"

ssh "$REMOTE" "set -e; export PATH=\$HOME/opt/miniforge3.202511/envs/torch/bin:\$PATH PYTHONPATH=$R_CODE
  cd $R_BASE
  python -c 'import tabix, loris_core' >/dev/null
  python -m loris_core.train.finetune --help | grep -q -- --ckpt-prefix
  python $R_HERE/eval_test.py --help >/dev/null
  for f in data/spliceai.scratch.init.s{0..4}.pt \$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5 \
           $(printf "$R_WORK/data/spliceai-data/%s " "${BEDS[@]}" "${BEDS[@]/%/.tbi}"); do
      [[ -s \$f ]] || { echo \"missing on $REMOTE: \$f\" >&2; exit 3; }
  done
  echo preflight OK"

# randi's sbatch can report "Socket timed out" yet still queue the job -> check squeue, don't resubmit
JOB=$(ssh "$REMOTE" "cd $R_BASE && sbatch --parsable ${SB_ARGS[*]} $R_HERE/train.sbatch") || {
    echo "sbatch failed -- it may still have queued; check before re-running:" >&2
    ssh "$REMOTE" "squeue -u \$USER -n joint-base"; exit 4; }
echo "$(date '+%F %T') submitted run_tag=$RUN_TAG job=$JOB (${SB_ARGS[*]})" | tee -a runs/submit.log
for r in "${RUNS[@]}"; do mkdir -p "$r"; echo "$JOB" > "$r/job_id"; done
"${RS[@]}" runs/submit.log "$REMOTE:$R_BASE/runs/"
