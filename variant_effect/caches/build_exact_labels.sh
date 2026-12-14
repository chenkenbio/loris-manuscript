#!/usr/bin/env bash
# csp052: exact-input label tables on the GNAO1_e2-fixed OpenSplice table, by replaying the
# stored runs' logged CLIs (mpra-eval/eval_opensplice_del/inputs/{partition,frame}_*.log,
# fig1_1nt3nt_deletions/run_all.sh "stop gain") with new --table / --src / --out:
#   caches/del_inputs/opensplice.mpra.partitioned.parquet  partition skill, --mode mpra
#   caches/del_inputs/deletion_frame.parquet              pipeline/assign_deletion_frame.py
#   caches/stop_gain/stop_gain.tsv                         fig1_1nt3nt_deletions/stop_gain.py
# (release copy: the code is this repository's: metrics/partition/loris_partition_variants/ and
#  the copies assign_deletion_frame.py, stop_gain.py in this folder)
# The live skill's deletion rule changed on 2026-11-05, so the partition replay goes to
# caches/labels_replay/ and patch_exact_partitioned.py keeps the stored table with only the
# GNAO1_e2 rows patched (legacy rule for their `partition` label).
# then check_exact_labels.py: every non-GNAO1_e2 row equals the stored table.
set -euo pipefail
START=$SECONDS
X="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$X/../.." && pwd)}"  # release copy: this repository (code)
C="$HOME/Documents/cisplice/cisplice"
BASE_PY="$HOME/opt/miniforge3/bin/python"
TORCH_PY="$HOME/opt/miniforge3/envs/torch/bin/python"
FIXED="$X/../inputs/opensplice.refined.GRCh38.csp052.tsv"
OUT="$X/caches/del_inputs"
mkdir -p "$OUT" "$X/caches/stop_gain" "$X/caches/labels_replay" "$X/logs"
LOG="$X/logs/build_exact_labels.$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD CLI: $0 $*"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"  # loris_core (assign_deletion_frame.py)
cd "$C"   # the stored runs' cwd
"$BASE_PY" "$CODE_DIR/variant_effect/metrics/partition/loris_partition_variants/scripts/partition_variants.py" \
  --table "$FIXED" --mode mpra --var-len-col del_len \
  --out "$X/caches/labels_replay/opensplice.mpra.partitioned.parquet"
"$BASE_PY" "$X/patch_exact_partitioned.py" --replay "$X/caches/labels_replay/opensplice.mpra.partitioned.parquet" \
  --out "$OUT/opensplice.mpra.partitioned.parquet"
"$TORCH_PY" "$X/assign_deletion_frame.py" \
  --partitioned "$OUT/opensplice.mpra.partitioned.parquet" --out "$OUT/deletion_frame.parquet"
"$BASE_PY" "$X/stop_gain.py" --src "$OUT" --out "$X/caches/stop_gain/stop_gain.tsv"
"$BASE_PY" "$X/check_exact_labels.py"
echo "[$(date '+%F %T')] done; elapsed $((SECONDS - START)) s"
