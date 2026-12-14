#!/usr/bin/env bash
# csp052: re-score the 777 GNAO1_e2 rows with the SpliceBERT native 900/300 scorers
# (csp033 base GTEx, csp040 mlm-mrna-lncrna-ft), replaying the logged CLIs with
# --refined = the GNAO1_e2 subset (control = BRCA2_e5, identical in both tables: lab0 reproduces the stored randi scores; fixed = the new GNAO1_e2 rows). The old-table GNAO1_e2 rows cannot be replayed: the csp040 motif gate rejects the no-GT donor..
# Vendored verbatim scorer copies (vendor/SOURCE.md) so their logs/ stay inside this folder.
# Release copy: the bundled scorers variant_effect/splicebert/native_csp0{33,40}/pipeline/.
set -euo pipefail
START=$SECONDS
X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$X/../../.." && pwd)}"  # release copy: this repository (scorers, loris_core)
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
# SpliceBERT experiment folders: models/ holds the weights and the SpliceBERT authors' flash-attention
# model file splicebert_model.py (imported by the native scorers); as run: the analysis repo's
# analysis/splicebert_ft
SB="${SPLICEBERT_FT_DIR:?set SPLICEBERT_FT_DIR to the splicebert_ft folder (csp033 / csp040 models/)}"
PY="$HOME/opt/miniforge3/envs/torch/bin/python"
LOG="$X/rescore_gnao1/logs/run_splicebert.$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "[$(date '+%F %T')] host=$(hostname) cwd=$PWD CLI: $0 $*"
for tab in control fixed; do
  REF="$X/inputs/$([[ $tab == control ]] && echo control_BRCA2_e5 || echo gnao1_e2.fixed).tsv"
  for sub in snv indel; do
    OUT="$X/rescore_gnao1/splicebert_base/$tab/$sub"
    "$PY" "$CODE_DIR/variant_effect/splicebert/native_csp033/pipeline/score_native.py" --subset "$sub" --shard 0 --n-shards 1 \
      --refined "$REF" --model-dir "$SB/csp033.gtex_native_opensplice/models" \
      --base-model "$SB/csp033.gtex_native_opensplice/models/SpliceBERT.1024nt" --out-dir "$OUT"
    OUT="$X/rescore_gnao1/splicebert_lncrna/$tab/$sub"
    "$PY" "$CODE_DIR/variant_effect/splicebert/native_csp040/pipeline/score_native.py" --table opensplice --subset "$sub" \
      --shard 0 --n-shards 1 --member-pattern 'csp040.{y}.pt' --out-prefix splicebert.mlm-mrna-lncrna-ft \
      --adapter-pattern 'runs/seed{y}/best.pt' --refined "$REF" \
      --model-dir "$SB/csp040.mlm-mrna-lncrna-ft/models" \
      --base-model "$SB/csp040.mlm-mrna-lncrna-ft/models/SpliceBERT.1024nt" --out-dir "$OUT"
  done
done
echo "[$(date '+%F %T')] done; elapsed $((SECONDS - START)) s"
