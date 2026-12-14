#!/usr/bin/env bash
# Run every block-shuffle metric compute on the release data/, in dependency order.
# Outputs go to runs/shuffle_metrics/<step>/ (the scripts' default OUT), each job's log beside
# its outputs (<name>.<timestamp>.log). Verify with scripts/release/check_compute_shuffle.py.
#
# Usage: bash shuffle_test/metrics/run_all.sh [DATA_DIR (default: <repo>/data)] [JOBS (default 8)]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
DATA=$(realpath "${1:-$ROOT/data}")
JOBS=${2:-8}
OUT=$ROOT/runs/shuffle_metrics
PY=${PY:-$HOME/opt/miniforge3/bin/python}
TS=$(date +%Y%m%d_%H%M%S)
export HERE DATA OUT PY TS POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-8}
echo "$(date '+%F %T') cmd: $0 $*"
echo "cwd: $PWD; data: $DATA; out: $OUT; jobs: $JOBS"
t0=$SECONDS

job() {  # job <outsubdir> <logname> <script> <args...>: one compute, log in OUT/<outsubdir>/
    local dir=$OUT/$1 log=$OUT/$1/$2.$TS.log
    mkdir -p "$dir"
    if "$PY" "$HERE/$3" "${@:4}" > "$log" 2>&1; then
        echo "$(date '+%T') ok   $3 ${*:4}"
    else
        echo "$(date '+%T') FAIL $3 ${*:4} (log: $log)"; return 1
    fi
}
export -f job
stage() {  # stage <name>: run the job lines on stdin (whitespace-separated args), JOBS at a time
    echo "$(date '+%F %T') == $1"
    xargs -P "$JOBS" -L 1 bash -c 'job "$@"' _
}

BASE="spliceai.base pangolin.base alphagenome.S16384 splicebert.base sptransformer"
LORIS="spliceai.lncrna pangolin.lncrna alphagenome.base.S16384 alphagenome.lncrna.S16384
       splicebert.lncrna sptransformer.lncrna"
CONTROLS="spliceai.novmrnaFT spliceai.novlncFT jointbase"
# ED Fig. 2 / ED Fig. 5 folder tag -> arm(s)
declare -A TAG_BASE=([spliceai]=spliceai.base [pangolin]=pangolin.base
    [alphagenome]=alphagenome.S16384 [splicebert]=splicebert.base [sptransformer]=sptransformer)
declare -A TAG_PAIR=([spliceai]=spliceai.base,spliceai.lncrna [pangolin]=pangolin.base,pangolin.lncrna
    [alphagenome]=alphagenome.base.S16384,alphagenome.lncrna.S16384
    [splicebert]=splicebert.base,splicebert.lncrna [sptransformer]=sptransformer,sptransformer.lncrna)

# 1. pooled R scores + bootstrap draws per arm (Fig. 1d, 2b, 2c), the paired summary, ladders
for a in $BASE $LORIS $CONTROLS; do
    echo "compute_shuffle_bias $a compute_shuffle_bias.py --arm $a --data-dir $DATA"
done | stage "pooled R per arm"
for t in "${!TAG_BASE[@]}"; do
    echo "ladder/$t ladder ladder.py --arms ${TAG_BASE[$t]} --outdir $OUT/ladder/$t --data-dir $DATA"
    echo "ft_ladder/$t ft_ladder ft_ladder.py --arms ${TAG_PAIR[$t]} --outdir $OUT/ft_ladder/$t --data-dir $DATA"
done | stage "ladders"
job summary summarize summarize_shuffle_bias.py

# 2. mRNA vs lncRNA R_PD/PP (Fig. 1g), needs step 1
for a in $BASE; do
    echo "compute_rshuffle $a compute_rshuffle_models.py --arm $a --data-dir $DATA"
done | stage "R_PD/PP mRNA vs lncRNA"

# 3. frame-ratio variants (SF2), needs steps 1-2
{
    for a in $BASE; do
        for s in mrna lncrna; do
            echo "compute_readingframe_bias $a.$s compute_readingframe_bias.py --arm $a --set $s --data-dir $DATA"
        done
    done
    for a in $LORIS; do  # the lncRNA cohort scored the base models only
        echo "compute_readingframe_bias $a.mrna compute_readingframe_bias.py --arm $a --set mrna --data-dir $DATA"
    done
} | stage "frame-ratio variants"

# 4. margin sweep (SF3), needs step 2 (margin-3 gate)
for c in mrna lncrna; do
    for m in 1 3 10 20 50; do
        echo "compute_margin_sweep $c.m$m compute_margin_sweep.py --cohort $c --margin $m --data-dir $DATA"
    done
done | stage "margin sweep"
for v in raw abs; do
    echo "margin_sweep_k/$v margin_sweep_k margin_sweep_k.py --value $v --outdir $OUT/margin_sweep_k/$v --data-dir $DATA"
done | stage "margin sweep per k"

# 5. codon-position composition of the shuffled spans (ED Fig. 2a; sequence only, GRCh37)
{
    for k in 0 1 2 3 4 5 6 7 8 9; do
        echo "codon_pwm k$k compute_shuffle_codon_pwm.py --k $k --data-dir $DATA"
    done
    for k in 1 2 3 4 5 6 7 8 9; do
        echo "codon_pwm k$k.unconstrained compute_shuffle_codon_pwm.py --k $k --unconstrained --data-dir $DATA"
    done
} | stage "codon composition"
job codon_pwm_table/all codon_pwm_table codon_pwm_table.py --outdir "$OUT/codon_pwm_table/all"
job codon_pwm_table/stopfree codon_pwm_table codon_pwm_table.py --stop-free-only \
    --outdir "$OUT/codon_pwm_table/stopfree"

echo "$(date '+%F %T') done in $((SECONDS - t0)) s; outputs in $OUT"
