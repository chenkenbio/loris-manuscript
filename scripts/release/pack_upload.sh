#!/usr/bin/env bash
# =============================================================================
# Pack the finished data/ and model_weights/ folders into the flat files of the Zenodo upload:
#
#   upload/data.tar.gz                      data/<every file in data/SHA256SUMS> + SHA256SUMS
#   upload/model_weights.<model>.tar.gz     model_weights/{README.md,SHA256SUMS,<model>/...}
#   upload/SHA256SUMS                       sha256 of the tarballs (-> loris-splicing registry.py)
#
# upload/ is written next to the real data/ folder (data/ is a symlink to ../loris-zenodo/data,
# so the default is ../loris-zenodo/upload/).
#
# Only files listed in each folder's SHA256SUMS are packed (build logs stay out). The tarballs
# are byte-reproducible: sorted names, fixed mtime/owner/mode, `gzip -n`. Each tarball is
# unpacked again and checked with `sha256sum -c` before it is kept. Run after
# collect_release.sh has passed. Extracting every model tarball into one folder rebuilds
# model_weights/ exactly (`sha256sum -c --ignore-missing SHA256SUMS` for a single model).
#
# NOTE: the deposited Zenodo tarballs (10.5281/zenodo.25136445) were not packed by this script but
# in ../loris-zenodo/scripts/: data.tar.gz (data/<part>/) was laid out by organize_data_parts.sh and
# then packed with tar, and the combined model_weights.tar.gz (4 models + LICENSES/, no
# AlphaGenome-LORIS) by stage_model_weights.sh. This script writes the earlier layout (one tarball
# per model, as listed above), which was not deposited.
#
# Usage:  bash scripts/release/pack_upload.sh          (OUT=... to change the output folder)
# Log:    upload/logs/pack.<timestamp>.log
#
# Author: Ken Chen (chenkenbio@gmail.com)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${OUT:-$(cd -P "$ROOT/data/.." && pwd)/upload}"
MODELS=(spliceai-loris pangolin-loris alphagenome-loris splicebert-loris sptransformer-loris)
MTIME="2026-12-01 00:00:00Z"   # fixed: keeps the tarball sha256 stable across rebuilds

TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT/logs"
LOG="$OUT/logs/pack.$TS.log"
exec > >(tee -a "$LOG") 2>&1
START=$SECONDS
echo "=== LORIS release: pack the Zenodo upload ==="
echo "date    : $(date -Iseconds)"
echo "command : $0 $*"
echo "cwd     : $PWD"
echo "host    : $(hostname)"
echo "repo    : $ROOT (git $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo none))"
echo "out     : $OUT"

for d in data model_weights; do
    (cd "$ROOT/$d" && sha256sum -c --quiet SHA256SUMS) || { echo "FAILED: $d/SHA256SUMS"; exit 1; }
done
echo "inputs  : data/ and model_weights/ pass sha256sum -c"

# pack <tarball> <file list (paths relative to ROOT)>
pack() {
    local tarball="$1" list="$2" tmp chk
    tmp="$(mktemp "$OUT/.tmp.XXXXXX")"
    LC_ALL=C sort -o "$list" "$list"
    tar --format=gnu --mtime="$MTIME" --owner=0 --group=0 --numeric-owner \
        --mode='u+rwX,go+rX,go-w' -C "$ROOT" -cf - --files-from="$list" | gzip -n -9 > "$tmp"
    chk="$(mktemp -d "$OUT/.chk.XXXXXX")"
    tar -xzf "$tmp" -C "$chk"
    local dir
    dir="$(head -1 "$list" | cut -d/ -f1)"
    (cd "$chk/$dir" && sha256sum -c --quiet --ignore-missing SHA256SUMS)
    [ "$(cd "$chk" && find . -type f | wc -l)" -eq "$(wc -l < "$list")" ]
    rm -rf "$chk"
    mv "$tmp" "$OUT/$tarball"
    echo "  $tarball: $(wc -l < "$list") files, $(du -h "$OUT/$tarball" | cut -f1)"
}

LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT
{ echo data/SHA256SUMS; awk '{print "data/" $2}' "$ROOT/data/SHA256SUMS"; } > "$LIST"
pack data.tar.gz "$LIST"
for m in "${MODELS[@]}"; do
    { echo model_weights/SHA256SUMS; echo model_weights/README.md
      awk -v m="$m/" 'index($2, m) == 1 {print "model_weights/" $2}' "$ROOT/model_weights/SHA256SUMS"
    } | sort -u > "$LIST"
    [ "$(wc -l < "$LIST")" -gt 2 ] || { echo "FAILED: no files of $m in model_weights/SHA256SUMS"; exit 1; }
    pack "model_weights.$m.tar.gz" "$LIST"
done

(cd "$OUT" && sha256sum data.tar.gz model_weights.*.tar.gz > SHA256SUMS && cat SHA256SUMS)
echo "done in $((SECONDS - START)) s; log: $LOG"
