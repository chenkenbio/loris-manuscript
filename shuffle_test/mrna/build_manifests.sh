#!/usr/bin/env bash
# csh010 -- build the canonical length-uniform coding cohort + per-margin manifests.
#   1. build_length_uniform_manifest.py  -> manifests/{manifest.master,bins}.tsv, provenance.txt
#   2. margin-sweep/scripts/make_margin_manifests.py -> manifests/manifest.margin{M}.tsv
# Both steps are deterministic (seed 0); the master md5 is recorded in provenance.txt.
#
# Usage:  bash scripts/build_manifests.sh
# Env knobs: MARGINS="3 5 10 20 30" SEED=0 GTF=... ORF_H5=...
set -euo pipefail

HERE="$PWD"                                                    # canonical-cohort/ (run from there)
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/mrna/
PY_BASE="$HOME/opt/miniforge3/bin/python"

MARGINS="${MARGINS:-3 5 10 20 30}"; SEED="${SEED:-0}"
GTF="${GTF:-$HOME/db/gencode/GRCh37/v50lift37/gencode.v50lift37.annotation.gtf}"
ORF_H5="${ORF_H5:-$HOME/Documents/cisplice/cisplice-data/data/ORF/gencode.v50lift37.ORF.GRCh37.h5}"

cd "$HERE"
mkdir -p manifests
TS="$(date +%Y%m%d_%H%M%S)"
LOG="manifests/build.$TS.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== csh010 manifests @ $TS ==="
echo "host=$(hostname) cwd=$(pwd) margins=[$MARGINS] seed=$SEED"
echo "gtf=$GTF"; echo "orf_h5=$ORF_H5"
t0=$SECONDS

echo; echo "--- [1/2] length-uniform master manifest ---"
"$PY_BASE" "$CODE/build_length_uniform_manifest.py" \
    --gtf "$GTF" --orf-h5 "$ORF_H5" --out-dir manifests \
    --margins $MARGINS --min-shuffle-codons 10 --seed "$SEED"

echo; echo "--- [2/2] per-margin manifests ---"
"$PY_BASE" "$CODE/make_margin_manifests.py" \
    --master manifests/manifest.master.tsv --orf-h5 "$ORF_H5" --out-dir manifests \
    --margins $MARGINS --min-shuffle-codons 10
md5sum manifests/manifest.*.tsv

echo; echo "=== done in $((SECONDS - t0)) s; log: $HERE/$LOG ==="
