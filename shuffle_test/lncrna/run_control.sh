#!/usr/bin/env bash
# ±3 readout removed 2026-11-19 (the scorer reads the exact site only); reproduce at cisplice backup 2f189c3.
# csh016: lncRNA negative control of the Fig. 1d exon-body shuffle (SpliceAI base, m1).
#   pool     skill build_lncrna_exon_set.py: internal, constitutive (ASS-excluded), basic
#            lncRNA exons of GENCODE v50lift37 (GRCh37), all primary chroms, 100 <= L < 5000,
#            plain span [20, 20 + 3 floor((L - 40) / 3)), CPC2 gene label
#            -> cohort/pool.manifest.tsv (every examined exon)
#            flag_pool.py: kept exons with no CDS (v50lift37 annotation) on either strand
#            -> cohort/pool.tsv
#   screen   reference P of every pool exon (scorer, --n-shuffles 0)
#            -> scores/screen/tracks/shuffle_scores.parquet
#   select   select_cohort.py: donor P > 0.449 and acceptor P > 0.648 (q10 of csh015, same
#            weight), length-uniform <= PER_BIN per 100-nt bin, seed 0
#            -> cohort/{manifest,cpc2free.exons,thresholds,bins}.tsv
#   shuffle  unconstrained seeded k = 1-9 shuffles, 10 reps, seed 0, margin 20, --no-frame
#            -> scores/shuffle/m20.spliceai_base/{tracks/shuffle_scores.parquet,metrics/}
#   check    rows per exon, shuffle-run reference P = screen P
# Scorer / builder / analyzer = the codon-shuffle skill's scripts, called read-only.
#
# Usage (lab0 GPU; torch env for the scorer, base env otherwise; from the run folder, which holds data/):
#   SMOKE=1 bash run_control.sh        # 5 pool exons -> data/smoke/ (shuffles the pool itself)
#   bash run_control.sh                # full run -> data/{cohort,scores}/
#   STEPS="select shuffle check" bash run_control.sh   # resume from a step
# Log: data/logs/run_control[.smoke].<ts>.log (the scorer also writes <parquet>.log).
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail

HERE="$PWD"                                                    # run folder (supp_lncRNA-shuffle-control/): data/
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/lncrna/
LORIS_REPO="$(cd "$CODE/../.." && pwd)"                        # this repo (vendored loris_core)
ANALYSIS_REPO="$HOME/Documents/cisplice/cisplice"              # data input (CODING) only
PY="$HOME/opt/miniforge3/envs/torch/bin/python"
PY_BASE="$HOME/opt/miniforge3/bin/python"
SKILL="$LORIS_REPO/shuffle_test/scripts"                       # = the skill's scripts/
LNC_GTF="$HOME/db/gencode/annotations/GRCh37/gencode.v50lift37.long_noncoding_RNAs.gtf.gz"
ANN_GTF="$HOME/db/gencode/annotations/GRCh37/gencode.v50lift37.annotation.gtf.gz"
GENOME37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
CPC2="$HOME/Documents/cisplice/cisplice-data/data/lncRNA-review/cpc2_codingfree/cpc2_removed_genes.tsv"
CODING="$ANALYSIS_REPO/analysis/shuffle-test/canonical-cohort/csh015.stopfree_plain/m20.spliceai_series/tracks/shuffle_scores.parquet"
HANDLE="spliceai.base.m1"
CHROMS="$(echo chr{1..22} chrX chrY | tr ' ' ',')"
PER_BIN="${PER_BIN:-200}"
N_SHUF=10
# max |reference P (shuffle run) - screen P|: the scorer runs fp16 autocast with cudnn
# autotuning, so the same window scored alone (screen) or in a 91-row batch differs by a
# ~4e-3 logit error, i.e. up to ~1e-3 in P near P = 0.5 (smoke: 9.8e-4 at P = 0.50); a
# wrong window would differ by orders of magnitude more
TOL="${TOL:-5e-3}"

SMOKE="${SMOKE:-}"
STEPS="${STEPS:-pool screen select shuffle check}"
OUT="$HERE/data"; N_POOL=0
if [[ -n "$SMOKE" ]]; then OUT="$HERE/data/smoke"; N_POOL=5; fi
COH="$OUT/cohort"; SCREEN="$OUT/scores/screen"; RUN="$OUT/scores/shuffle/m20.spliceai_base"
LOGS="$HERE/data/logs"
mkdir -p "$COH" "$SCREEN/tracks" "$RUN/tracks" "$LOGS"
TS=$(date +%Y%m%d_%H%M%S)
exec > >(tee -a "$LOGS/run_control${SMOKE:+.smoke}.$TS.log") 2>&1
START=$SECONDS
echo "=== csh016 lncRNA shuffle control: $(date -Is) host=$(hostname) ==="
echo "cmd=$0 $* SMOKE=$SMOKE STEPS=$STEPS PER_BIN=$PER_BIN TOL=$TOL out=$OUT"
echo "torch_py=$PY ($("$PY" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'))"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
for f in "$SKILL/build_lncrna_exon_set.py" "$SKILL/run_shuffle_test.py" \
         "$SKILL/analyze_shuffle.py" "$LNC_GTF" "$ANN_GTF" "$GENOME37" "$CPC2" "$CODING"; do
  [[ -s "$f" ]] || { echo "missing: $f" >&2; exit 2; }
done
echo "--- sha256 (inputs, scripts)"
sha256sum "$LNC_GTF" "$CPC2" "$SKILL/build_lncrna_exon_set.py" "$SKILL/run_shuffle_test.py" \
  "$CODE/flag_pool.py" "$CODE/select_cohort.py"

export PYTHONPATH="$LORIS_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd "$LORIS_REPO"

# score <manifest> <n_shuffles> <out parquet>: the skill scorer, SpliceAI base m1 only
score() {
  "$PY" "$SKILL/run_shuffle_test.py" --handle "$HANDLE" --manifest "$1" --margin 20 \
    --genome-h5 "$GENOME37" --no-frame --n-shuffles "$2" --seed 0 --per-member \
    --device cuda -o "$3"
}

for step in $STEPS; do
  t0=$SECONDS
  echo; echo "### $step  $(date '+%T')"
  case "$step" in
    pool)
      "$PY_BASE" "$SKILL/build_lncrna_exon_set.py" --gtf "$LNC_GTF" --genome-h5 "$GENOME37" \
        --cpc2 "$CPC2" --chroms "$CHROMS" --min-exon-len 100 --max-exon-len 4999 \
        -n "$N_POOL" --margin 20 --min-region-len 30 --seed 0 -o "$COH/pool.manifest.tsv"
      "$PY_BASE" "$CODE/flag_pool.py" --manifest "$COH/pool.manifest.tsv" --gtf "$ANN_GTF" \
        --out "$COH/pool.tsv" ;;
    screen)
      score "$COH/pool.tsv" 0 "$SCREEN/tracks/shuffle_scores.parquet" ;;
    select)
      "$PY_BASE" "$CODE/select_cohort.py" --pool "$COH/pool.tsv" \
        --screen "$SCREEN/tracks/shuffle_scores.parquet" --coding "$CODING" \
        --member "$HANDLE" --per-bin "$PER_BIN" --seed 0 --outdir "$COH" ;;
    shuffle)
      man="$COH/manifest.tsv"
      [[ -n "$SMOKE" ]] && man="$COH/pool.tsv"  # smoke: shuffle the 5 pool exons, screened or not
      score "$man" "$N_SHUF" "$RUN/tracks/shuffle_scores.parquet"
      "$PY_BASE" "$SKILL/analyze_shuffle.py" --scores "$RUN/tracks/shuffle_scores.parquet" \
        --out-dir "$RUN/metrics" --level member ;;
    check)
      man="$COH/manifest.tsv"; [[ -n "$SMOKE" ]] && man="$COH/pool.tsv"
      "$PY_BASE" - "$man" "$SCREEN/tracks/shuffle_scores.parquet" \
        "$RUN/tracks/shuffle_scores.parquet" "$HANDLE" "$N_SHUF" "$TOL" <<'PY'
import sys
import polars as pl
man, screen, shuf, member, n_shuf, tol = sys.argv[1:]
n_rows = 1 + 9 * int(n_shuf)
ids = pl.read_csv(man, separator="\t", columns=["exon_id"])["exon_id"]
scr = pl.read_parquet(screen).filter(pl.col("member") == member)
assert scr.height == scr["exon_id"].n_unique() and (scr["mode"] == "original").all(), \
    "screen: not 1 original row per exon"
print(f"screen: {scr.height} exons x 1 original row ({member})")
d = pl.read_parquet(shuf)
for m, g in d.group_by("member"):
    per = g.group_by("exon_id").len()
    assert set(per["exon_id"]) == set(ids), (m, per.height, ids.len())
    assert (per["len"] == n_rows).all(), (m, per["len"].unique().to_list())
    print(f"shuffle: member {m[0]}: {per.height} exons x {n_rows} rows")
o = d.filter((pl.col("member") == member) & (pl.col("mode") == "original")).join(
    scr.select("exon_id", "donor_score", "acceptor_score"), on="exon_id", suffix="_screen")
assert o.height == ids.len()
for s in ("donor", "acceptor"):
    diff = (o[f"{s}_score"] - o[f"{s}_score_screen"]).abs().max()
    print(f"reference P, shuffle run vs screen ({s}): max |d| = {diff:.3g} (tol {tol})")
    assert diff <= float(tol), (s, diff)
print("check PASS")
PY
      ;;
    *) echo "unknown step: $step" >&2; exit 2 ;;
  esac
  echo "=== $step done in $((SECONDS - t0))s ==="
done
grep -h "placement check" "$SCREEN/tracks/shuffle_scores.log" "$RUN/tracks/shuffle_scores.log" \
  2>/dev/null || true
echo "=== DONE csh016 run_control elapsed=$((SECONDS - START))s ==="
