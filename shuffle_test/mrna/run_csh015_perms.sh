#!/usr/bin/env bash
# csh015 -- stop-codon-free chunk orders on the plain exon span (lab0 CPU, base env).
# 1. Writes <OUT>/manifest.margin<M>.plain.tsv from manifests/manifest.margin<M>.tsv: the kept
#    rows in the same order (so exon_index and the seeds match csh012 / csh013), with
#    cds_region_start = the old codon-aligned region_start and the skill's plain_region span
#    (region_start = M, region_len = 3 * floor((L - 2M) / 3), n_shuffle_codons = region_len / 3).
# 2. One stopfree_plain_perms.py per exon (kept-row index 0..N-1), k = 1-9, NSHUF reps, no ±1
#    rows. Writes <OUT>/perms/<i>.tsv, then <OUT>/perms.tsv.gz (all rows, exon order) and a
#    check summary; the driver output is tee'd to <OUT>/perms/run.<ts>.log. An existing
#    perms.tsv.gz is never overwritten.
# Score with it (scripts/run_local.sh, scripts/run_csh010_randi.sh):
#   MANIFEST=<OUT>/manifest.margin20.plain.tsv SCORE_EXTRA="--no-frame --perm-table <OUT>/perms.tsv.gz"
#
# csh017 "p3nt" (3 nt margin, leftover held in place; replicates < NSHUF/2 cut blocks from the
# left, the rest from the right; stopfree_plain_perms.py --anchor-split):
#   MARGIN=3 ANCHOR_SPLIT=1 OUT=csh017.stopfree_plain_p3nt bash scripts/run_csh015_perms.sh
#
# Usage (from canonical-cohort/):  bash scripts/run_csh015_perms.sh
# Env knobs: MARGIN=20 NSHUF=10 SEED=0 NPROC=32 OUT=csh015.stopfree_plain ANCHOR_SPLIT= (1 = on)
#            PY_BASE=$HOME/opt/miniforge3/bin/python (randi: $HOME/opt/miniforge3.202511/bin/python)
set -euo pipefail

HERE="$PWD"                                                    # canonical-cohort/ (run from there)
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/mrna/ (= scripts/)
REPO_ROOT="$(cd "$CODE/../.." && pwd)"                         # this repo (vendored loris_core)

PY_BASE="${PY_BASE:-$HOME/opt/miniforge3/bin/python}"
GENOME_H5="${GENOME_H5:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"
MARGIN="${MARGIN:-20}"; NSHUF="${NSHUF:-10}"; SEED="${SEED:-0}"; NPROC="${NPROC:-32}"
OUT="${OUT:-csh015.stopfree_plain}"
ANCHOR_SPLIT="${ANCHOR_SPLIT:-}"
SPLIT_FLAG=""; case "$ANCHOR_SPLIT" in ""|0) ;; *) SPLIT_FLAG="--anchor-split" ;; esac
SRC_MANIFEST="manifests/manifest.margin$MARGIN.tsv"
MANIFEST="$OUT/manifest.margin$MARGIN.plain.tsv"

cd "$HERE"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"     # so `import loris_core._io._genome` resolves (vendored)
if [ -e "$OUT/perms.tsv.gz" ]; then
    echo "skip: $OUT/perms.tsv.gz exists"; exit 0
fi
mkdir -p "$OUT/perms"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$OUT/perms/run.$TS.log") 2>&1
echo "=== csh015 perms @ $(date -Iseconds) ==="
echo "host=$(hostname) cwd=$(pwd) src_manifest=$SRC_MANIFEST margin=$MARGIN nshuf=$NSHUF seed=$SEED nproc=$NPROC"
echo "anchor_split=${ANCHOR_SPLIT:-off} (${SPLIT_FLAG:-no flag}) py=$PY_BASE"
echo "genome_h5=$GENOME_H5"; echo "code=$CODE"
t0=$SECONDS

# plain-span manifest (kept rows, same order; the skill's plain_region rule = loris.shuffle)
"$PY_BASE" - "$SRC_MANIFEST" "$MANIFEST" "$MARGIN" <<'EOF'
import sys
import polars as pl
src, dst, margin = sys.argv[1], sys.argv[2], int(sys.argv[3])
from loris.shuffle import plain_region
kept = pl.read_csv(src, separator="\t").filter(pl.col("status") == "kept")
regs = [plain_region(int(n), margin) for n in kept["exon_len"]]
assert all(r.status == "kept" for r in regs), "an exon is too short for the plain span"
out = kept.with_columns(
    pl.col("region_start").alias("cds_region_start"),
    pl.Series("region_start", [r.region_start for r in regs]),
    pl.Series("region_len", [r.region_len for r in regs]),
    pl.Series("n_shuffle_codons", [r.n_shuffle_codons for r in regs]),
)
assert (out["region_len"] == 3 * ((out["exon_len"] - 2 * margin) // 3)).all()
out.write_csv(dst, separator="\t")
print(f"wrote {dst}: {out.height} kept exons; region_len min {out['region_len'].min()}; "
      f"span starts {out['region_start'].unique().to_list()}")
EOF
N=$("$PY_BASE" -c "import sys, polars as pl; print(pl.read_csv(sys.argv[1], separator='\t')
    .filter(pl.col('status') == 'kept').height)" "$MANIFEST")
[ "$N" -gt 0 ] || { echo "no kept exons in $MANIFEST" >&2; exit 1; }

seq 0 $((N - 1)) | xargs -P "$NPROC" -I{} "$PY_BASE" "$CODE/stopfree_plain_perms.py" \
    --manifest "$MANIFEST" --exon-index {} --genome-h5 "$GENOME_H5" \
    --n-shuffles "$NSHUF" --seed "$SEED" $SPLIT_FLAG -o "$OUT/perms/{}.tsv"

# concatenate in exon order (per-exon files are kept)
{ head -n 1 "$OUT/perms/0.tsv"; for i in $(seq 0 $((N - 1))); do tail -n +2 "$OUT/perms/$i.tsv"; done; } \
    | gzip -c > "$OUT/perms.tsv.gz"
echo "sampled in $((SECONDS - t0)) s -> $OUT/perms.tsv.gz"

echo; echo "--- checks ---"
"$PY_BASE" - "$OUT/perms.tsv.gz" "$N" "$NSHUF" "$SPLIT_FLAG" <<'EOF'
import sys
import polars as pl
path, n, nshuf, split = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), bool(sys.argv[4])
t = pl.read_csv(path, separator="\t", columns=[
    "exon_id", "k", "codon_offset", "inframe_stops", "offframe_stops_orig",
    "offframe_stops_shuf", "accept_rate", "n_fixed", "n_chunks", "grid_offset"])
expect = n * 9 * nshuf
print(f"rows {t.height} (expect {expect}); exons {t['exon_id'].n_unique()}; "
      f"in-frame stops max {t['inframe_stops'].max()}; codon_offset {t['codon_offset'].unique().to_list()}")
assert t.height == expect and t["exon_id"].n_unique() == n and t["inframe_stops"].max() == 0
assert (t["codon_offset"] == 0).all()
if split:  # --anchor-split: sub-span a multiple of k, nshuf // 2 left-anchored per (exon, k)
    s = pl.read_csv(path, separator="\t", columns=["exon_id", "k", "span_start", "span_end", "anchor"])
    assert ((s["span_end"] - s["span_start"]) % s["k"] == 0).all(), "sub-span not a multiple of k"
    per = s.group_by("exon_id", "k").agg((pl.col("anchor") == "left").sum().alias("n_left"))
    assert (per["n_left"] == nshuf // 2).all(), "left / right split is not nshuf // 2"
    print(f"anchor split ok: (span_end - span_start) % k == 0 on all rows; "
          f"{nshuf // 2} left / {nshuf - nshuf // 2} right per (exon, k)")
with pl.Config(tbl_rows=-1, tbl_cols=-1):
    print("grid_offset mix (exons):")
    print(t.unique("exon_id").group_by("grid_offset").len().sort("grid_offset"))
    print(t.group_by("k").agg(
        pl.len().alias("n"), pl.col("accept_rate").min().alias("acc_min"),
        pl.col("accept_rate").mean().round(3).alias("acc_mean"),
        pl.col("n_fixed").mean().round(2).alias("fixed_mean"),
        pl.col("n_fixed").max().alias("fixed_max"),
        (pl.col("n_fixed") / pl.col("n_chunks")).max().round(4).alias("fixed_frac_max"),
        (pl.col("offframe_stops_shuf") - pl.col("offframe_stops_orig")).mean().round(2)
        .alias("offframe_gain_mean"),
    ).sort("k"))
EOF
echo "=== csh015 perms done in $((SECONDS - t0)) s @ $(date -Iseconds) ==="
