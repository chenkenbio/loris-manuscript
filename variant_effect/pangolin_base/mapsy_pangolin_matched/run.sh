#!/usr/bin/env bash
# =============================================================================
# MaPSy -- Pangolin-paper-matched evaluation (Zeng & Li 2022, "MFASS and MaPSy evaluation").
#   1. score   raw per-member site probabilities, fp32, GPU   -> raw/<member>.tsv
#              SpliceAI lncRNA-FT m1..5 + base m1..5; Pangolin v1 (5 reps x 4 tissues) and
#              v2 (3 x 4). Exact-site and +-3-max reads of both channels, ref and alt.
#   2. aggregate  ours / exact / paper protocols              -> preds/<model>.<protocol>.tsv
#   3. gate    'ours' (fp32) vs the main benchmark's fp16 preds (r >= 0.999, max|d| <= 0.01)
#   4. check   paper Pangolin site scores vs the official compute_score (CPU, 3 variants)
#   5. eval    ../scripts/eval_mapsy.py (1000 exon-bootstrap reps) -> eval/, eval/ladder.{md,tsv}
# Release copy: code from this repository (CODE_DIR: scripts/ here, metrics/helpers/eval_mapsy.py),
# Pangolin from $PANGOLIN_ROOT; REPO / MAIN stay the data paths of the analysis-repo run.
# Usage: bash run.sh            (FORCE=1 to rescore existing raw/ outputs)
# Run after the main AG scoring finishes (shared GPU).
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="$(cd "$HERE/.." && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
cd "$HERE"
PY_TORCH="$HOME/opt/miniforge3/envs/torch/bin/python"
PY_BASE="$HOME/opt/miniforge3/bin/python"
export PYTHONPATH="$CODE_DIR" PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

CSP001="$REPO/analysis/spliceai-pangolin_FT"
LNC_CKPTS=("$CSP001"/spliceai.ss-class.FT/lncrna/m{1..5}/best.pt)
BASE_CKPTS=("$CSP001"/init/spliceai_m{1..5}.init.pt)
PANGOLIN_ROOT="${PANGOLIN_ROOT:?set PANGOLIN_ROOT=<Pangolin repository checkout>}"  # was $REPO/related-works/Pangolin
MAPSY="$REPO/data/MaPSy/mapsy.hg19.tsv"
GENOME37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa"

mkdir -p logs raw preds qc eval
exec > >(tee -a "logs/run.$(date '+%Y%m%d-%H%M%S').log") 2>&1
START=$SECONDS
echo "date=$(date -Is) host=$(hostname) cwd=$HERE command: $0 $*"
echo "torch_py=$PY_TORCH ($("$PY_TORCH" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'))"
for f in "${LNC_CKPTS[@]}" "${BASE_CKPTS[@]}" "$MAPSY" "$GENOME37" "$GENOME37.h5"; do
  [[ -s "$f" ]] || { echo "missing: $f" >&2; exit 2; }
done
COMMON=(--refined "$MAPSY" --genome-h5 "$GENOME37.h5" --key-col variant_key --pos-col pos
        --out-dir raw --num-workers 4)
done_or_force() { [[ -s "$1" && "${FORCE:-0}" != 1 ]] && echo "skip: $1 exists (FORCE=1 to rescore)"; }

echo; echo "### [1/5] score raw site probabilities (fp32)  $(date '+%T')"
done_or_force raw/spliceai.base.m5.tsv || "$PY_TORCH" scripts/score_site_probs.py --family spliceai \
  --ckpt "${LNC_CKPTS[@]}" "${BASE_CKPTS[@]}" \
  --name spliceai.lncrna.m{1..5} spliceai.base.m{1..5} "${COMMON[@]}" --batch-size 32
for v in v1 v2; do
  done_or_force "raw/pangolin.$v.t6r3.tsv" || "$PY_TORCH" scripts/score_site_probs.py --family pangolin \
    --pangolin-root "$PANGOLIN_ROOT" --pangolin-version "$v" --prefix "pangolin.$v" \
    "${COMMON[@]}" --batch-size 24
done
echo "scorer QC (expect ref_mismatch=0 donor_oow=0 acc_oow=0):"
grep -h "provenance" logs/score_site_probs.*.log | tail -3

echo; echo "### [2/5] aggregate protocols  $(date '+%T')"
"$PY_BASE" scripts/aggregate_protocols.py --raw-dir raw --out-dir preds

echo; echo "### [3/5] consistency gate: ours (fp32) vs main benchmark (fp16)  $(date '+%T')"
"$PY_BASE" scripts/compare_smoke.py --key-col variant_key --out qc/gate_ours_vs_main.tsv \
  --pair "spliceai.lncrna.ens=preds/spliceai.lncrna.ens.ours.tsv,$MAIN/preds/spliceai.lncrna.ens.tsv" \
  --pair "spliceai.base.ens=preds/spliceai.base.ens.ours.tsv,$MAIN/preds/spliceai.base.ens.tsv" \
  --pair "pangolin.v2.ens=preds/pangolin.v2.ens.ours.tsv,$MAIN/preds/members/pangolin.published.ens.tsv"

echo; echo "### [4/5] paper Pangolin score vs official compute_score (CPU)  $(date '+%T')"
CUDA_VISIBLE_DEVICES="" "$PY_TORCH" scripts/check_pangolin_official.py --table "$MAPSY" \
  --fasta "$GENOME37" --pangolin-root "$PANGOLIN_ROOT" --preds-dir preds \
  --out qc/official_compute_score.tsv

echo; echo "### [5/5] eval  $(date '+%T')"
PREDS=()
for m in spliceai.lncrna.ens spliceai.base.ens pangolin.v1.ens pangolin.v2.ens; do
  for p in ours exact paper; do PREDS+=(--pred "$m.$p=preds/$m.$p.tsv"); done
done
MEMBERS=()
for fam in lncrna base; do
  for i in 1 2 3 4 5; do
    MEMBERS+=(--member "spliceai.$fam.paper.m$i=preds/members/spliceai.$fam.paper.m$i.tsv")
  done
done
"$PY_BASE" "$CODE_DIR/variant_effect/metrics/helpers/eval_mapsy.py" --table "$MAPSY" "${PREDS[@]}" "${MEMBERS[@]}" \
  --ref-model spliceai.lncrna.ens.paper --n-boot 1000 --seed 0 --min-exon-n 5 --out eval
"$PY_BASE" scripts/ladder_table.py --metrics eval/metrics.tsv --out-prefix eval/ladder
echo "=== DONE elapsed=$((SECONDS - START))s ==="
