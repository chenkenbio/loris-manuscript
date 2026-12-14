#!/usr/bin/env bash
# csp060 -- chromosome-filtered training / test BEDs (lab0; outputs synced to randi with the run folder).
#
#   data/{gtex,lncrna}.chr3579.GRCh37.bed.gz   train pool + 400 reserved val genes (SpliceAI held-out chr3/5/7/9)
#   data/{gtex,lncrna}.chr1.GRCh37.bed.gz      test: the chr1 paralog-0 genes (unpatched `--split test`)
#   data/split_counts.tsv                      genes / windows / sites per BED x split (count_splits.py)
#
# Source BEDs (read-only): gtex_dataset.GRCh37 (SpliceAI's own) and gencode_v50lift37_lncrna_dataset.GRCh37.
# All paralog flags are kept; header lines (`#...`) pass through.
#
# Usage: bash finetune/control_matched_ft/make_beds.sh
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail
START=$SECONDS
# code = this repository; source BEDs and the csp060 run folder stay in the analysis tree WORK_DIR
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
VDIR="$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT"
SD="$WORK_DIR/data/spliceai-data"
OUT="$VDIR/data"
TORCH_PY="${TORCH_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
mkdir -p "$OUT" "$VDIR/logs"
exec > >(tee -a "$VDIR/logs/make_beds.$(date '+%Y%m%d-%H%M%S').log") 2>&1
echo "date=$(date -Is) host=$(hostname) cwd=$PWD cmd=$0 $*"

declare -A SRC=([gtex]="$SD/gtex_dataset.GRCh37.bed.gz"
                [lncrna]="$SD/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz")
md5sum "${SRC[@]}"

for arm in gtex lncrna; do
  for sel in chr3579 chr1; do
    case "$sel" in
      chr3579) keep="chr3 chr5 chr7 chr9" ;;
      chr1)    keep="chr1" ;;
    esac
    dst="$OUT/$arm.$sel.GRCh37.bed.gz"
    zcat "${SRC[$arm]}" \
      | awk -v keep="$keep" 'BEGIN{n=split(keep,a," "); for(i=1;i<=n;i++) k[a[i]]=1}
                             /^#/ || ($1 in k)' \
      | bgzip -c > "$dst"
    tabix -f -p bed "$dst"
    printf '%s\t%s rows\t%s\n' "$(basename "$dst")" "$(zcat "$dst" | grep -vc '^#')" \
           "$(zcat "$dst" | grep -v '^#' | cut -f1 | sort -u | tr '\n' ' ')"
  done
done

PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" "$TORCH_PY" "$HERE/count_splits.py" \
    --data-dir "$OUT" --out "$OUT/split_counts.tsv"
echo "=== DONE make_beds elapsed=$((SECONDS - START))s ==="
