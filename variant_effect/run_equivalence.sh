#!/usr/bin/env bash
# Equivalence check of one benchmark's stored predictions: score a fixed sample with
# score_variants.py (run_scores.sh) and compare each arm with the stored columns.
#
# Usage:  bash variant_effect/run_equivalence.sh <dataset> [arm ...]
#   default arms: every arm whose stored scores are kept (MaPSy: not SpliceTransformer /
#   SpliceBERT; MFASS: none, every arm is re-scored on GRCh37 by run_scores.sh)
#
# Outputs in $OUT/<dataset>/ (default runs/equivalence): keys.txt (made once), <arm>.tsv.gz +
# .log (scored only if missing, so a re-run only re-compares), <arm>.json, <arm>.flagged.tsv.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/opt/miniforge3/envs/torch/bin/python}
OUT=${OUT:-$REPO/runs/equivalence}
ARMS=(spliceai.base spliceai.loris pangolin.base pangolin.loris alphagenome.base alphagenome.loris
      splicebert.base splicebert.loris sptransformer.base sptransformer.loris)

[[ $# -ge 1 ]] || { sed -n '2,11p' "$0"; exit 1; }
ds=$1; shift
table=$REPO/data/predictions/$ds.tsv.gz
if [[ $# -gt 0 ]]; then
    arms=("$@")
else
    case $ds in
        mapsy) arms=(spliceai.base spliceai.loris pangolin.base pangolin.loris alphagenome.base alphagenome.loris) ;;
        mfass) echo "MFASS: every arm is re-scored (run_scores.sh mfass all)"; exit 0 ;;
        *) arms=("${ARMS[@]}") ;;
    esac
fi

mkdir -p "$OUT/$ds"
keys=$OUT/$ds/keys.txt
[[ -s $keys ]] || "$PY" "$REPO/variant_effect/check_equivalence.py" sample --dataset "$ds" \
    --table "$table" --out "$keys"
for arm in "${arms[@]}"; do
    [[ -s $OUT/$ds/$arm.tsv.gz ]] || OUT=$OUT bash "$REPO/variant_effect/run_scores.sh" "$ds" "$arm" --keys "$keys"
    "$PY" "$REPO/variant_effect/check_equivalence.py" compare --dataset "$ds" --table "$table" \
        --arm "$arm" --new "$OUT/$ds/$arm.tsv.gz" --out "$OUT/$ds/$arm"
done
