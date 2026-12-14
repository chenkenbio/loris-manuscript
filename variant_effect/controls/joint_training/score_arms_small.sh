#!/usr/bin/env bash
# csp055 Stage 2: exact-site (--site-halfwidth 0) scores of joint training on
# the small MPRA sets, the csp049/csp052 small-set replay (csp049.exact_site_readout/run_score.sh
# ARGS, copied from the stored runs' CLI lines). Members and checkpoints = score_arms.sh's.
# (release copy: the csp055 mRNA-FT arm spliceai.mrna.m1-5 and its frozen-release skill scorer
#  for the Vex-seq SNVs are dropped, not in the manuscript)
#
# Datasets (default: all, in this order):
#   mfass        27,733 MFASS SNVs, GRCh38 (eval_mfass)
#   mfass_g37    csp043 full set: the 91 GRCh38-excluded SNVs + 50 controls, GRCh37
#   vexseq_snv   1,971 Vex-seq SNVs / MNVs; joint-base through score_mpra_variants.py
#                (as extended_fig_joint_base/score_all.sh)
#   vexseq_del   75 Vex-seq deletions (eval_vexseq_del)
#   vexseq_g2    csp043 full set: 50 SNVs + 75 deletions + 9 insertions + 1 twin (insertion path)
#   mapsy        5,698 MaPSy (CAGI5) rows, GRCh37
# Out: data/scores/small_exact/<dataset>/preds/<member>.tsv + jointbase.ens.tsv;
#      logs in .../logs/ + data/scores/logs/score_arms_small.<ts>.log
#
# Usage (lab0 GPU, torch env):  bash score_arms_small.sh [dataset ...]
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
C="$HOME/Documents/cisplice/cisplice"  # analysis repo (data: tables, checkpoints)
F="$C/analysis/spliceai-pangolin_FT"
DATA="$HOME/Documents/cisplice/cisplice-data/data"
FIG="$HERE/../fig2_mfass_vexseq_mapsy"
PY="$HOME/opt/miniforge3/envs/torch/bin/python"
SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
INS_PY="$CODE_DIR/variant_effect/scorer/score_mpra_insertions.py"
G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
G37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
DSETS=("$@"); [[ ${#DSETS[@]} -gt 0 ]] || DSETS=(mfass mfass_g37 vexseq_snv vexseq_del vexseq_g2 mapsy)

BASES="$C/dev/cisplice-bases/runs"
JOINT=(joint-base.s0.ep09 joint-base.s1.ep07 joint-base.s2.ep11 joint-base.s3.ep07 joint-base.s4.ep11)
JOINT_CK=("$BASES/joint-base.s0/joint-base.s0.09.0.9098-0.6907.pt"
          "$BASES/joint-base.s1/joint-base.s1.07.0.9076-0.6857.pt"
          "$BASES/joint-base.s2/joint-base.s2.11.0.9069-0.6935.pt"
          "$BASES/joint-base.s3/joint-base.s3.07.0.9101-0.6940.pt"
          "$BASES/joint-base.s4/joint-base.s4.11.0.9099-0.6880.pt")

mkdir -p "$HERE/data/scores/logs"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$HERE/data/scores/logs/score_arms_small.$TS.log") 2>&1
START=$SECONDS
echo "date=$(date -Is) host=$(hostname) cwd=$PWD here=$HERE"
echo "cmd=$0 $* | DSETS=[${DSETS[*]}] BATCH=$BATCH WORKERS=$WORKERS"
"$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'
md5sum "$SCORE_PY" "$INS_PY" "${JOINT_CK[@]}"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore

for ds in "${DSETS[@]}"; do
  t0=$SECONDS; echo; echo "### $ds  $(date '+%F %T')"
  KEY=variant_id; SCORER=mpra
  case "$ds" in
    mfass)      KEY=id; ARGS=(--refined "$DATA/benchmark-MPRA/mfass.refined.GRCh38.tsv"
                              --genome-h5 "$G38" --key-col id --pos-col pos_hg38 --snv-filter-col "") ;;
    mfass_g37)  KEY=id; ARGS=(--refined "$FIG/data/scores/full_set/inputs/mfass.grch37.tsv"
                              --genome-h5 "$G37" --key-col id --pos-col pos_hg19 --snv-filter-col "") ;;
    vexseq_snv) KEY=variant_key
                ARGS=(--refined "$F/performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv"
                      --genome-h5 "$G38" --key-col variant_key --pos-col pos_hg38 --snv-filter-col "") ;;
    vexseq_del) KEY=ID; ARGS=(--refined "$F/mpra-eval/eval_vexseq_del/inputs/vexseq.deletions.tsv"
                              --genome-h5 "$G38" --key-col ID --pos-col pos_hg38 --snv-filter-col "") ;;
    vexseq_g2)  SCORER=ins; KEY=ID
                ARGS=(--refined "$FIG/data/scores/full_set/inputs/vexseq.g2.tsv" --genome-h5 "$G38"
                      --key-col ID --pos-col pos_hg38 --snv-filter-col "") ;;
    mapsy)      KEY=variant_key; ARGS=(--refined "$DATA/MaPSy/mapsy.hg19.tsv" --genome-h5 "$G37"
                                       --key-col variant_key --pos-col pos --snv-filter-col "") ;;
    *) echo "unknown dataset: $ds" >&2; exit 2 ;;
  esac
  OUT="$HERE/data/scores/small_exact/$ds"; mkdir -p "$OUT/preds" "$OUT/logs"
  outs() { local n; for n in "$@"; do echo "$OUT/preds/$n.tsv"; done; }
  mapfile -t O_JOINT < <(outs "${JOINT[@]}")
  HW=(--site-halfwidth 0 --batch-size "$BATCH" --num-workers "$WORKERS")
  case "$SCORER" in
    mpra) "$PY" "$SCORE_PY" --ckpt "${JOINT_CK[@]}" --out-tsv \
            "${O_JOINT[@]}" "${ARGS[@]}" "${HW[@]}" > "$OUT/logs/score.$TS.log" 2>&1 ;;
    ins)  "$PY" "$INS_PY" --scorer loris_core --ckpt "${JOINT_CK[@]}" \
            --out-tsv "${O_JOINT[@]}" "${ARGS[@]}" "${HW[@]}" \
            > "$OUT/logs/score.$TS.log" 2>&1 ;;
  esac
  grep -h "provenance" "$OUT"/logs/score.*$TS.log || true
  "$PY" "$ENS_PY" --in-tsv "${O_JOINT[@]}" --out-tsv "$OUT/preds/jointbase.ens.tsv" --key-col "$KEY"
  wc -l "$OUT/preds/jointbase.ens.tsv"
  echo "    [$ds] done in $((SECONDS - t0))s"
done
echo "=== DONE csp055 score_arms_small elapsed=$((SECONDS - START))s ==="
