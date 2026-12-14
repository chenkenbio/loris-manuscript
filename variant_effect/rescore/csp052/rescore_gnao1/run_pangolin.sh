#!/usr/bin/env bash
# csp052: re-score GNAO1_e2 with the official Pangolin-v2 scorer (tsplice's; release copy:
# variant_effect/pangolin_base/score_opensplice_pangolin_official.py, Pangolin from $PANGOLIN_ROOT),
# replaying the logged deletion CLI (--window 1024 --batch-size 128 --check) on prepped subsets:
#   gnao1_e2.fixed.deletions  the new rows (exon_end/donor_site = the fixed donor)
#   control_BRCA2_e5.deletions reproduction check vs the stored deletion bundle
#   gnao1_e2.{fixed,old}.snv   which exon the stored SNV half used (del_len = 0 added)
set -euo pipefail
START=$SECONDS
X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$X/../../.." && pwd)}"  # release copy: this repository (scorer, loris_core)
PY="$HOME/opt/miniforge3/envs/torch/bin/python"
PANGOLIN_ROOT="${PANGOLIN_ROOT:?set PANGOLIN_ROOT=<Pangolin repository checkout>}"
export PYTHONPATH="$CODE_DIR"
LOG="$X/rescore_gnao1/logs/run_pangolin.$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD CLI: $0 $*"
for t in gnao1_e2.fixed.deletions control_BRCA2_e5.deletions gnao1_e2.fixed.snv gnao1_e2.old.snv; do
  "$PY" "$CODE_DIR/variant_effect/pangolin_base/score_opensplice_pangolin_official.py" --prepped "$X/inputs/pangolin_prepped.$t.tsv" \
    --genome "$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5" \
    --pangolin-dir "$PANGOLIN_ROOT" --check --num-shards 1 --shard 0 \
    --window 1024 --batch-size 128 --out "$X/rescore_gnao1/pangolin_base/$t.tsv"
done
echo "[$(date '+%F %T')] done; elapsed $((SECONDS - START)) s"
