#!/usr/bin/env bash
# csp056: exact-site (--site-halfwidth 0) OpenSplice deletions of the SpliceBERT GTEx single net
# gtex.2020 with the v1 lab scorer (pipeline/score_mpra_variants.py, window 1024) -- the
# scorer of eval_opensplice.v1/preds_indel/gtex.2020.tsv, which fig1 deletions.EXTRA_PREDS
# ["splicebert.base.gtex2020"] reads. Not csp052's native 900/300 gtex.2020 (a different scorer:
# r = 0.84 vs the v1 file on deletions, 2026-11-18), so this weight is re-scored here.
# All 283,761 rows of csp052's GNAO1_e2-fixed table -> preds_indel/gtex.2020.tsv (+ logs/).
#
# Usage (lab0 GPU, torch env, from anywhere):
#   bash score_exact.sh                    # full run (~22 min)
#   LIMIT=500 bash score_exact.sh          # smoke -> smoke_hw0/ (release copy: no HW=3 smoke)
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
C="$HOME/Documents/cisplice/cisplice"  # analysis repo (data: checkpoint, table)
PY="$HOME/opt/miniforge3/envs/torch/bin/python"
SCORE_PY="$CODE_DIR/variant_effect/splicebert/score_mpra_variants.py"
CKPT="$C/analysis/splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt"
G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
OS_REFINED="$C/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/inputs/opensplice.refined.GRCh38.csp052.tsv"
HW=0  # release copy: exact site only (no HW=3 smoke)
OUT="$HERE/preds_indel"
[[ -n "${LIMIT:-}" ]] && OUT="$HERE/smoke_hw$HW"
[[ -z "${LIMIT:-}" && "$HW" != 0 ]] && { echo "full runs are exact only (HW=0)" >&2; exit 2; }
if [[ -s "$OUT/gtex.2020.tsv" ]]; then echo "skip $OUT/gtex.2020.tsv (exists)"; exit 0; fi
mkdir -p "$OUT" "$HERE/logs"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$HERE/logs/score_exact${LIMIT:+.smoke}.$TS.log") 2>&1
START=$SECONDS
echo "=== csp056 SpliceBERT gtex.2020 exact deletions: date=$(date -Is) host=$(hostname) cwd=$PWD"
echo "cmd=$0 $* | LIMIT=${LIMIT:-all} HW=$HW out=$OUT"
md5sum "$SCORE_PY" "$CKPT" "$OS_REFINED"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore
cd "$C"
"$PY" "$SCORE_PY" --ckpt "$CKPT" --refined "$OS_REFINED" --genome-h5 "$G38" --subset indel \
  --site-halfwidth "$HW" --out-tsv "$OUT/gtex.2020.tsv" ${LIMIT:+--limit "$LIMIT"}
echo "=== DONE csp056 SpliceBERT gtex.2020 elapsed=$((SECONDS - START))s ==="
