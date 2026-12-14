#!/usr/bin/env bash
# =============================================================================
# 3-nt periodicity compute (Fig. 1e, 1f, 2e, 2g, ED Fig. 3, Supp. Fig. 4) on the release data/
# plus the public genomes / GENCODE GTFs.
#
#   fig1_pwm          compute_site_pwm (mRNA, lncRNA) -> compute_periodicity --length 90;
#                     compute_periodicity_exon --whole (mRNA, lncRNA) -> compute_periodicity_exon_match
#                     --whole; length_score (data/exons/periodicity_matched.tsv)
#   fig1_codon_phase  compute_junction_phase --dataset gencode_v50
#   fig2              compute_per_exon (spliceai, pangolin) -> scatter_wilcoxon (spliceai, eps 0);
#                     compute_periodicity_exon --whole -> compute_periodicity_variant del1 (all exons)
#                     -> exon_rho
#
# Inputs (env): GENOME37 / GENOME38 = GRCh37 / GRCh38 primary assembly as HDF5 (fasta_to_h5.py),
#               GTF37 = gencode.v50lift37.annotation.gtf.gz, GTF38 = gencode.v50.primary_assembly
#               .annotation.gtf.gz; DATA (default <repo>/data), OUT (default <repo>/runs/periodicity),
#               PY (python with polars, h5py, scipy, statsmodels)
# Usage:  GENOME37=... GENOME38=... GTF37=... GTF38=... bash periodicity/run_all.sh
# Log:    $OUT/run_all.<timestamp>.log; one log per job in $OUT/logs/ (+ each script's own log)
#
# Author: Ken Chen (chenkenbio@gmail.com)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DATA="${DATA:-$ROOT/data}"
OUT="${OUT:-$ROOT/runs/periodicity}"
PY="${PY:-$HOME/opt/miniforge3/bin/python}"
: "${GENOME37:?set GENOME37 = GRCh37 genome HDF5}" "${GENOME38:?set GENOME38 = GRCh38 genome HDF5}"
: "${GTF37:?set GTF37 = gencode.v50lift37.annotation.gtf.gz}" "${GTF38:?set GTF38 = gencode.v50.primary_assembly.annotation.gtf.gz}"
F1="$OUT/fig1_pwm"; CP="$OUT/fig1_codon_phase"; F2="$OUT/fig2_exon_gain_and_bias"

mkdir -p "$OUT/logs"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$OUT/run_all.$TS.log") 2>&1
START=$SECONDS
echo "date: $(date -Iseconds) | cmd: $0 $* | cwd: $PWD | host: $(hostname)"
echo "data: $DATA | out: $OUT | python: $PY"
echo "genomes: $GENOME37 $GENOME38 | gtf: $GTF37 $GTF38"

PIDS=()
job() {  # job <name> <script> [args...]: run in the background, log in $OUT/logs/<name>.<ts>.log
    local name=$1; shift
    echo "[$(date '+%T')] start $name"
    ( t0=$SECONDS; "$PY" "$@" > "$OUT/logs/$name.$TS.log" 2>&1 \
        && echo "[$(date '+%T')] done  $name ($((SECONDS - t0)) s)" \
        || { echo "[$(date '+%T')] FAILED $name (log $OUT/logs/$name.$TS.log)"; exit 1; } ) &
    PIDS+=($!)
}
wait_all() {  # wait for every job started since the last call; stop on any failure
    local fail=0
    for p in "${PIDS[@]}"; do wait "$p" || fail=1; done
    PIDS=()
    (( fail == 0 )) || { echo "stopping: a job failed"; exit 1; }
}

echo "[$(date '+%T')] release frames"
"$PY" "$ROOT/variant_effect/metrics/exact_inputs.py" --data-dir "$DATA"

# ---- independent first wave --------------------------------------------------
for bt in mrna lncrna; do
    job "site_pwm.$bt" "$HERE/fig1_pwm/compute_site_pwm.py" --biotype "$bt" --outdir "$F1/compute" \
        --gtf "$GTF37" --genome "$GENOME37"
    job "periodicity_exon.$bt" "$HERE/fig1_pwm/compute_periodicity_exon.py" --biotype "$bt" --whole \
        --outdir "$F1/compute" --gtf "$GTF37" --genome "$GENOME37"
done
job junction_phase "$HERE/fig1_codon_phase/compute_junction_phase.py" --dataset gencode_v50 \
    --outdir "$CP/compute" --gtf "$GTF38"
job length_score "$HERE/fig1_pwm/length_score.py" --src "$DATA/exons/periodicity_matched.tsv" \
    --outdir "$F1/length_score"
for fam in spliceai pangolin; do
    job "per_exon.$fam" "$HERE/fig2_exon_gain_and_bias/compute_per_exon.py" --family "$fam" \
        --data-dir "$DATA" --outdir "$F2/compute.exact"
done
wait_all

# ---- second wave (needs the first) --------------------------------------------
for bt in mrna lncrna; do
    job "periodicity_w90.$bt" "$HERE/fig1_pwm/compute_periodicity.py" --biotype "$bt" --length 90 \
        --src "$F1/compute" --outdir "$F1/compute" --gtf "$GTF37" --genome "$GENOME37"
done
job exon_match "$HERE/fig1_pwm/compute_periodicity_exon_match.py" --whole --src "$F1/compute" \
    --outdir "$F1/compute"
job opensplice_exon "$HERE/fig2_exon_gain_and_bias/compute_periodicity_exon.py" --whole \
    --genome "$GENOME38" --genome37 "$GENOME37" --fig1-dir "$F1/compute" --data-dir "$DATA" \
    --outdir "$F2/compute.exact.whole"
job scatter_wilcoxon "$HERE/fig2_exon_gain_and_bias/scatter_wilcoxon.py" --family spliceai \
    --epsilon 0 --compute-dir "$F2/compute.exact" --outdir "$F2/scatter_spliceai_eps0"
wait_all

# ---- third wave ---------------------------------------------------------------
job variants_del1 "$HERE/fig2_exon_gain_and_bias/compute_periodicity_variant.py" --group del1 \
    --n-per-group 32155 --top-frac 1.0 --whole --genome "$GENOME38" --data-dir "$DATA" \
    --periodicity "$F2/compute.exact.whole/opensplice.periodicity.exon.tsv" \
    --outdir "$F2/variants.exact.whole"
wait_all
job exon_rho "$HERE/fig2_exon_gain_and_bias/exon_rho.py" \
    --variants "$F2/variants.exact.whole/variants.del1.n32155.tsv" --outdir "$F2/exon_rho"
wait_all
echo "[$(date '+%T')] done in $((SECONDS - START)) s"
