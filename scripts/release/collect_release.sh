#!/usr/bin/env bash
# =============================================================================
# Build the DATA part of the LORIS manuscript release (the Zenodo `data/` folder, git-ignored;
# `data/` and `model_weights/` are symlinks to ../loris-zenodo/{data,model_weights}):
#
#   data/exons/        block-shuffle cohorts (mRNA 591, lncRNA 571), margin-sweep spans,
#                      length-matched exon sets of the 3-nt periodicity comparison
#   data/shuffle/      stop-free chunk orders + block-shuffle scores (base, LORIS, controls, lncRNA,
#                      margin sweep)
#   data/predictions/  exact-site ΔP of 5 benchmarks x 10 arms + per-site ΔP, the SpliceAI control
#                      arms, and the member-mean REF / ALT site probabilities
#   data/accuracy/     test-chromosome splice-site accuracy of SpliceAI / SpliceAI-LORIS
#   data/periodicity/  3-nt periodicity change of the OpenSplice exonic 1-nt deletions
#   data/lcl/          LCL427 rare-variant benchmark rows + the RNA-seq accessions
#   <folder>/fidelity.tsv  every figure / table number recomputed from these files vs the figures
#
# model_weights/ is curated outside this build (../loris-zenodo/scripts/strip_model_weights.sh on
# the output of collect_weights.py): it is only verified here (sha256sum -c).
#
# Sources are read-only; nothing is rescored here (re-scored cells: runs/score_variants/, if present).
#   1. wave 1: independent collect steps, in parallel (xargs -P, one log per step)
#   2. wave 2: steps that read predictions/<benchmark>.tsv.gz (controls, REF / ALT)
#   3. compute checks: the released compute code, run on data/, vs the figures' plot data
#   4. READMEs, fidelity merge, doc + stale checks, weights sha256 (check_release.py)
#   5. data/SHA256SUMS
# Every step checks itself and fails loudly. No file is deleted: a stale file from an older build
# fails the check (remove it by hand).
#
# Usage:  bash scripts/release/collect_release.sh     (PY=..., NPROC=... to override)
# Log:    data/logs/collect.<timestamp>.log, step logs beside it
#
# Author: Ken Chen (chenkenbio@gmail.com)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATA="$ROOT/data"
MW="$ROOT/model_weights"
RUNS="$ROOT/runs/release_checks"   # scratch outputs of the compute checks (not deposited)
PY="${PY:-$HOME/opt/miniforge3/bin/python}"
NPROC="${NPROC:-16}"
# public inputs of periodicity/run_all.sh (GRCh37 / GRCh38 genome HDF5: periodicity/fasta_to_h5.py)
GENOME37="${GENOME37:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"
GENOME38="${GENOME38:-$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5}"
GTF37="${GTF37:-$HOME/db/gencode/annotations/GRCh37/gencode.v50lift37.annotation.gtf.gz}"
GTF38="${GTF38:-$HOME/db/gencode/annotations/GRCh38/gencode.v50.primary_assembly.annotation.gtf.gz}"
BENCHMARKS=(opensplice vexseq fas mapsy mfass)

TS="$(date +%Y%m%d_%H%M%S)"
FID="$DATA/logs/fidelity.$TS"
mkdir -p "$DATA/logs" "$FID" "$RUNS"
LOG="$DATA/logs/collect.$TS.log"
exec > >(tee -a "$LOG") 2>&1
START=$SECONDS
STAMP="$DATA/logs/.start.$TS"
touch "$STAMP"
echo "=== LORIS release: data ==="
echo "date    : $(date -Iseconds)"
echo "command : $0 $*"
echo "cwd     : $PWD"
echo "host    : $(hostname)"
echo "repo    : $ROOT (git $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo none))"
echo "data    : $DATA -> $(readlink -f "$DATA")"
echo "weights : $MW -> $(readlink -f "$MW")"
echo "python  : $PY ($("$PY" -c 'import sys, polars, torch; print(sys.version.split()[0], "polars", polars.__version__, "torch", torch.__version__)'))"
echo "log     : $LOG"
# `loris` = the loris-splicing package: installed, or its source tree (LORIS_SRC, default ../loris-splicing/src)
if ! "$PY" -c "import loris" 2> /dev/null; then
    export PYTHONPATH="${LORIS_SRC:-$ROOT/../loris-splicing/src}${PYTHONPATH:+:$PYTHONPATH}"
fi
echo "loris   : $("$PY" -c 'import loris; print(loris.__version__, loris.__file__)')"

# --- 1 + 2. collect steps (one python call each; log: data/logs/<step>.<ts>.log) ---------------
# line = <step name> <script> <args...>
wave1() {
    for s in shuffle_cohorts periodicity perms; do echo "exons.$s collect_exons.py --step $s --data-dir $DATA"; done
    for b in "${BENCHMARKS[@]}"; do
        echo "predictions.$b collect_predictions.py --benchmark $b --data-dir $DATA --fidelity-dir $FID"
    done
    for s in mrna mrna_controls lncrna margin_sweep; do
        echo "shuffle.$s collect_shuffle.py --step $s --data-dir $DATA --fidelity-dir $FID"
    done
    echo "accuracy collect_accuracy.py --data-dir $DATA --fidelity-dir $FID"
    echo "lcl collect_lcl.py --data-dir $DATA --fidelity-dir $FID"
    echo "periodicity collect_periodicity.py --data-dir $DATA --fidelity-dir $FID"
}
wave2() {
    for b in "${BENCHMARKS[@]}"; do
        echo "controls.$b collect_controls.py --benchmark $b --data-dir $DATA --fidelity-dir $FID"
        echo "refalt.$b collect_refalt.py --benchmark $b --data-dir $DATA --fidelity-dir $FID"
    done
}
run_step() {
    read -r name script args <<< "$1"
    local log="$DATA/logs/$name.$TS.log" t0=$SECONDS
    # shellcheck disable=SC2086
    if (cd "$HERE" && "$PY" "$HERE/$script" $args) > "$log" 2>&1; then
        echo "  [$(date '+%T')] $name: OK ($((SECONDS - t0)) s)"
    else
        echo "  [$(date '+%T')] $name: FAILED, see $log"; tail -5 "$log" | sed 's/^/      /'
        exit 255
    fi
}
export -f run_step
export PY HERE TS DATA
echo; echo "[$(date '+%F %T')] 1. collect, wave 1 ($(wave1 | wc -l) steps, -P $NPROC)"
wave1 | xargs -P "$NPROC" -I{} bash -c 'run_step "$1"' _ {}
echo; echo "[$(date '+%F %T')] 2. collect, wave 2 ($(wave2 | wc -l) steps: read predictions/)"
wave2 | xargs -P "$NPROC" -I{} bash -c 'run_step "$1"' _ {}

# --- 3. compute checks: released compute code on data/ vs the figures (parallel blocks) --------
check_shuffle() {
    bash "$ROOT/shuffle_test/metrics/run_all.sh" "$DATA" 8
    "$PY" "$HERE/check_compute_shuffle.py" --fidelity-dir "$FID"
}
check_lcl() {
    "$PY" "$HERE/check_compute_lcl.py" --data-dir "$DATA" --work-dir "$RUNS/lcl" --fidelity-dir "$FID"
}
check_accuracy() {   # only with a finished compute_accuracy.py run (needs the 25 GB npz files)
    local d="$ROOT/runs/splice_site_accuracy/compute"
    if [[ -d "$d" ]]; then
        "$PY" "$HERE/check_compute_accuracy.py" --compute-dir "$d" --data-dir "$DATA" --fidelity-dir "$FID"
    else
        echo "no compute_accuracy.py run in $d: skipped (the deposit tables are still gated by collect_accuracy)"
    fi
}
check_controls() {
    local out="$RUNS/matched_ft"
    "$PY" "$ROOT/variant_effect/controls/matched_ft/compute_controls.py" --data-dir "$DATA" --out-dir "$out"
    "$PY" "$ROOT/variant_effect/controls/matched_ft/table_five_datasets_tex.py" --set v6_controls \
        --tables-dir "$out" --out-dir "$out"
    "$PY" "$HERE/check_compute_controls.py" --compute-dir "$out" --fidelity-dir "$FID"
}
check_opensplice() {   # deletion_bias/ + periodicity/ (public genomes and GTFs above)
    local out="$RUNS/compute-opensplice"
    DATA="$DATA" OUT="$out/deletion_bias" PY="$PY" bash "$ROOT/deletion_bias/run_all.sh"
    DATA="$DATA" OUT="$out/periodicity" PY="$PY" GENOME37="$GENOME37" GENOME38="$GENOME38" \
        GTF37="$GTF37" GTF38="$GTF38" bash "$ROOT/periodicity/run_all.sh"
    "$PY" "$HERE/check_compute_opensplice.py" --data-dir "$DATA" --runs-dir "$out" --fidelity-dir "$FID"
}
check_logit() {
    local d sp pids=()
    for d in "${BENCHMARKS[@]}"; do for sp in prob logit; do
        "$PY" "$ROOT/variant_effect/metrics/supp_logit_scale/compute_logit.py" --dataset "$d" --space "$sp" \
            --data-dir "$DATA" --out-root "$RUNS/supp_logit_scale" > /dev/null & pids+=($!)
    done; done
    for p in "${pids[@]}"; do wait "$p"; done
    "$PY" "$HERE/check_compute_logit.py" --compute-dir "$RUNS/supp_logit_scale" --fidelity-dir "$FID"
}
echo; echo "[$(date '+%F %T')] 3. compute checks"
# the OpenSplice frames derived from predictions/ (exact_inputs.use_release_data), built once here
# so the parallel blocks below only read them
"$PY" "$ROOT/variant_effect/metrics/exact_inputs.py" --data-dir "$DATA" > "$DATA/logs/exact_inputs.$TS.log" 2>&1 \
    || { echo "  exact_inputs: FAILED, see $DATA/logs/exact_inputs.$TS.log"; exit 1; }
blocks=(shuffle lcl accuracy controls opensplice logit)
declare -A pid
for b in "${blocks[@]}"; do
    (cd "$ROOT" || exit 1; "check_$b") > "$DATA/logs/check_compute_$b.$TS.log" 2>&1 & pid[$b]=$!
done
n_fail=0
for b in "${blocks[@]}"; do
    if wait "${pid[$b]}"; then echo "  [$(date '+%T')] check_compute_$b: OK"
    else echo "  [$(date '+%T')] check_compute_$b: FAILED, see $DATA/logs/check_compute_$b.$TS.log"; n_fail=$((n_fail + 1)); fi
done
[[ $n_fail -eq 0 ]] || exit 1

# --- 4. README, fidelity merge, doc + stale checks, weights sha256 -----------------------------
echo; echo "[$(date '+%F %T')] 4. README + checks"
cp "$HERE/templates/data.README.md" "$DATA/README.md"
# Apache-2.0 licence of the Vex-seq / MaPSy / MFASS source repository (verbatim, gagneurlab/MMSplice_paper@89e9885)
cp "$HERE/templates/LICENSE.MMSplice_paper.txt" "$DATA/predictions/LICENSE.MMSplice_paper.txt"
"$PY" "$HERE/check_release.py" --data-dir "$DATA" --weights-dir "$MW" --fidelity-dir "$FID" \
    --since "$STAMP" > "$DATA/logs/check_release.$TS.log" 2>&1 \
    || { echo "  check_release: FAILED, see $DATA/logs/check_release.$TS.log"; tail -8 "$DATA/logs/check_release.$TS.log"; exit 1; }
grep -E "fidelity|PASS|stale|docs|weights" "$DATA/logs/check_release.$TS.log" | sed 's/^.*\] /  /' | grep -v '^ *[│┌└╞╡┆]' | tail -14

# --- 5. data/SHA256SUMS (logs/ excluded), verified -------------------------------------------
echo; echo "[$(date '+%F %T')] 5. SHA256SUMS"
(cd "$DATA" && find . -type f ! -name SHA256SUMS ! -path './logs/*' -printf '%P\n' | LC_ALL=C sort \
    | xargs -d '\n' sha256sum > SHA256SUMS && sha256sum -c --quiet SHA256SUMS \
    && echo "  data/SHA256SUMS: $(wc -l < SHA256SUMS) files, sha256sum -c OK, $(du -shL --exclude=logs . | cut -f1)")
rm -f "$STAMP"
echo; echo "=== DONE elapsed=$((SECONDS - START))s ==="
