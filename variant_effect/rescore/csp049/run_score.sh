#!/usr/bin/env bash
# csp049: re-score one MPRA dataset with SpliceAI base m1-5 + SpliceAI-LORIS (lncrnaFT) m1-5
# through the shared csp001 scorer, changing only the site read-out (--site-halfwidth).
#
# Usage (lab0 GPU, env torch):
#   bash run_score.sh <dataset> exact        dataset: see the case block
#   BATCH=16 bash run_score.sh opensplice_del exact
# arm exact = --site-halfwidth 0 (OpenSplice's rule: the single canonical base, ALT = 0 when the
#   deletion removes it). Release copy: the only arm (the pm3 = ±3 and exact.boundary arms of the
#   csp049 ablation are not shipped).
# Every other flag = the run that produced the stored ±3 preds (its log's "CLI:" line).
# Out: scores/<dataset>/<arm>[.<TAG>]/preds/<member>.tsv (+ .ens member means),
#      scores/<dataset>/<arm>[.<TAG>]/logs/ (scorer log + this driver's log).
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail
DS="${1:?dataset}"; ARM="${2:?arm (exact)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
F="$(cd "$HERE/.." && pwd)"                                   # spliceai-pangolin_FT
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"         # release copy: this repository (code)
DATA="$HOME/Documents/cisplice/cisplice-data/data"
PY="$HOME/opt/miniforge3/envs/torch/bin/python"
SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
G37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"

case "$ARM" in
  exact) HW=0 ;;   # release copy: exact arm only (pm3 / exact.boundary removed)
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac

# members: spliceai.base.m1-5 (published SpliceAI) + spliceai.lncrnaFT.m1-5 (SpliceAI-LORIS)
NAMES=(); CKPTS=()
for m in 1 2 3 4 5; do NAMES+=(spliceai.base.m$m); CKPTS+=("$F/init/spliceai_m$m.init.pt"); done
for m in 1 2 3 4 5; do
  NAMES+=(spliceai.lncrnaFT.m$m); CKPTS+=("$F/spliceai.ss-class.FT/lncrna/m$m/best.pt")
done

# per-dataset scorer arguments (copied from the stored runs' CLI lines); SCORER = mpra (the
# shared scorer), ins (csp043's insertion wrapper around it) or skill (frozen-release scorer)
MANU="$HOME/Documents/cisplice/cisplice-manuscript/figures"
FIG="$MANU/fig2_mfass_vexseq_mapsy"
INS_PY="$CODE_DIR/variant_effect/scorer/score_mpra_insertions.py"
SKILL_PY="$CODE_DIR/variant_effect/scorer/loris_spliceai_series/scripts/score_variants.py"
KEY=variant_id; SCORER=mpra
case "$DS" in
  opensplice_snv)
    ARGS=(--refined "$DATA/benchmark-MPRA/opensplice.refined.GRCh38.tsv" --genome-h5 "$G38"
          --key-col variant_id --pos-col position --snv-filter-col mut_type --subset snv) ;;
  opensplice_del)
    ARGS=(--refined "$DATA/benchmark-MPRA/opensplice.refined.GRCh38.tsv" --genome-h5 "$G38"
          --key-col variant_id --pos-col position --snv-filter-col mut_type --subset indel) ;;
  mfass)        # 27,733 SNVs, GRCh38 (eval_mfass)
    KEY=id; ARGS=(--refined "$DATA/benchmark-MPRA/mfass.refined.GRCh38.tsv" --genome-h5 "$G38"
                  --key-col id --pos-col pos_hg38 --snv-filter-col "") ;;
  mfass_g37)    # csp043 full set: the 91 GRCh38-excluded SNVs + 50 controls, GRCh37
    KEY=id; ARGS=(--refined "$FIG/data/scores/full_set/inputs/mfass.grch37.tsv" --genome-h5 "$G37"
                  --key-col id --pos-col pos_hg19 --snv-filter-col "") ;;
  vexseq_snv)   # 1,971 SNVs / MNVs, frozen-release scorer, one handle per member
    SCORER=skill; KEY=variant_key
    ARGS=(--refined "$F/performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv"
          --genome-h5 "$G38" --key-col variant_key --pos-col pos_hg38 --snv-filter-col "") ;;
  vexseq_del)   # 75 deletions (eval_vexseq_del)
    KEY=ID; ARGS=(--refined "$F/mpra-eval/eval_vexseq_del/inputs/vexseq.deletions.tsv"
                  --genome-h5 "$G38" --key-col ID --pos-col pos_hg38 --snv-filter-col "") ;;
  vexseq_g2)    # csp043 full set: 50 SNVs + 75 deletions + 9 insertions + 1 twin, insertion path
    SCORER=ins; KEY=ID
    ARGS=(--refined "$FIG/data/scores/full_set/inputs/vexseq.g2.tsv" --genome-h5 "$G38"
          --key-col ID --pos-col pos_hg38 --snv-filter-col "") ;;
  mapsy)        # 5,698 MaPSy (CAGI5) rows, GRCh37 (mapsy_benchmark/run_scoring.sh)
    KEY=variant_key; ARGS=(--refined "$DATA/MaPSy/mapsy.hg19.tsv" --genome-h5 "$G37"
                           --key-col variant_key --pos-col pos --snv-filter-col "") ;;
  fas_del)      # 124 FAS exon 6 1 / 3 nt deletions (extended_fig_del1v3_fas/score.sh)
    ARGS=(--refined "$MANU/extended_fig_del1v3_fas/data/scores/inputs/fas_del1v3.tsv"
          --genome-h5 "$G38" --key-col variant_id --pos-col pos_hg38 --snv-filter-col "") ;;
  *) echo "unknown dataset: $DS" >&2; exit 2 ;;
esac
[[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")

OUT="$HERE/scores/$DS/$ARM${TAG:+.$TAG}"
mkdir -p "$OUT/preds" "$OUT/logs"
exec > >(tee -a "$OUT/logs/run_score.$(date +%Y%m%d_%H%M%S).log") 2>&1
START=$SECONDS
echo "date=$(date -Is) host=$(hostname) cwd=$PWD dataset=$DS arm=$ARM halfwidth=$HW out=$OUT"
echo "cmd=$0 $* LIMIT=${LIMIT:-} BATCH=$BATCH WORKERS=$WORKERS"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
md5sum "$SCORE_PY" "$INS_PY" "$SKILL_PY" "${CKPTS[@]}"

OUTS=(); for n in "${NAMES[@]}"; do OUTS+=("$OUT/preds/$n.tsv"); done
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
case "$SCORER" in
  mpra) "$PY" "$SCORE_PY" --ckpt "${CKPTS[@]}" --out-tsv "${OUTS[@]}" "${ARGS[@]}" \
          --site-halfwidth "$HW" --batch-size "$BATCH" --num-workers "$WORKERS" ;;
  ins) "$PY" "$INS_PY" --scorer loris_core --ckpt "${CKPTS[@]}" --out-tsv "${OUTS[@]}" "${ARGS[@]}" \
         --site-halfwidth "$HW" --batch-size "$BATCH" --num-workers "$WORKERS" ;;
  skill)  # handle spliceai.{base,lncrna}.mN -> member file spliceai.{base,lncrnaFT}.mN
    for i in "${!NAMES[@]}"; do
      h="${NAMES[$i]/lncrnaFT/lncrna}"
      "$PY" "$SKILL_PY" --handle "$h" --out-tsv "${OUTS[$i]}" "${ARGS[@]}" \
        --site-halfwidth "$HW" --batch-size "$BATCH" --num-workers "$WORKERS" --device cuda
    done ;;
esac

for fam in spliceai.base spliceai.lncrnaFT; do
  "$PY" "$ENS_PY" --in-tsv "$OUT"/preds/$fam.m{1,2,3,4,5}.tsv \
    --out-tsv "$OUT/preds/$fam.ens.tsv" --key-col "$KEY"
done
echo "=== DONE $DS/$ARM elapsed=$((SECONDS - START))s ==="
