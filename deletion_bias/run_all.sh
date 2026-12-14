#!/usr/bin/env bash
# =============================================================================
# R_del of every released OpenSplice arm (+ the Fig. 2c control arms, if released) and the
# Fig. 1a / 1b / ED Fig. 1 tables, on the release data/.
#
#   1. exact_inputs.py --data-dir: build the release-derived frames once (runs/exact_inputs_release)
#   2. compute_del1v3_bias.py --keep-ties: measured + 10 arms x exon body (all | stop-gain-free);
#      control arms (controls.opensplice.tsv.gz): exon body only (as csp060 part_rdel)
#   3. rdel_bars.py: bars (+ --no-stop), rdel_models (+ --no-stop), model_bars
#
# Usage:  bash deletion_bias/run_all.sh        (OUT=<dir> DATA=<dir> JOBS=<n> PY=<python> to override)
# Log:    $OUT/run_all.<timestamp>.log; one log per job beside its outputs
#
# Author: Ken Chen (chenkenbio@gmail.com)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DATA="${DATA:-$ROOT/data}"
OUT="${OUT:-$ROOT/runs/deletion_bias}"
PY="${PY:-$HOME/opt/miniforge3/bin/python}"
JOBS="${JOBS:-8}"
DEL1V3="$OUT/compute_del1v3.ties.exact"
ARMS=(spliceai.base.ens spliceai.lncrna.ens pangolin.base.ens12 pangolin.lncrna.ens12
      ag.base.S16384 ag.decFT.lr5e-4.S16384 splicebert.base.ens splicebert.lncrna.ens
      spt.base spt.fullFT.lr1e-4)
CONTROLS=(spliceai.novmrnaFT.ens spliceai.novlncFT.ens jointbase.ens)

mkdir -p "$OUT"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$OUT/run_all.$TS.log") 2>&1
START=$SECONDS
echo "date: $(date -Iseconds) | cmd: $0 $* | cwd: $PWD | host: $(hostname)"
echo "data: $DATA | out: $OUT | python: $PY | jobs: $JOBS"

echo "[$(date '+%T')] 1. release frames"
"$PY" "$ROOT/variant_effect/metrics/exact_inputs.py" --data-dir "$DATA"

echo "[$(date '+%T')] 2. compute_del1v3_bias (exon body, centre ties kept)"
del1v3_jobs() {
    for m in measured "${ARMS[@]}"; do
        echo "--model $m --region exonbody --keep-ties"
        echo "--model $m --region exonbody --no-stop --keep-ties"
    done
    if [[ -f "$DATA/predictions/controls.opensplice.tsv.gz" ]]; then
        for m in "${CONTROLS[@]}"; do echo "--model $m --region exonbody --keep-ties"; done
    else
        echo "controls.opensplice.tsv.gz absent: control arms skipped" >&2
    fi
}
del1v3_jobs | xargs -P "$JOBS" -L 1 "$PY" "$HERE/compute_del1v3_bias.py" --data-dir "$DATA" --outdir "$DEL1V3" \
    > "$OUT/compute_del1v3.$TS.log" 2>&1
echo "  done ($(del1v3_jobs 2>/dev/null | wc -l) jobs; log $OUT/compute_del1v3.$TS.log)"

echo "[$(date '+%T')] 3. rdel_bars"
R="$OUT/rdel_bars"
printf '%s\n' "--table bars --outdir $R/bars" "--table bars --no-stop --outdir $R/bars_nostop" \
    "--table rdel_models --outdir $R/rdel_models" "--table rdel_models --no-stop --outdir $R/rdel_models_nostop" \
    "--table model_bars --outdir $R/model_bars" |
    xargs -P "$JOBS" -L 1 "$PY" "$HERE/rdel_bars.py" --data-dir "$DATA" --del1v3-dir "$DEL1V3" \
    > "$OUT/rdel_bars.$TS.log" 2>&1
echo "[$(date '+%T')] done in $((SECONDS - START)) s"
