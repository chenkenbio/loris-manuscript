#!/usr/bin/env bash
# csh020: csh018 (the "p3nt" lncRNA control, run_control_randi.sh P3NT=1) re-scored at the exact
# site on lab0 (scored 2026-11-19 with --site-halfwidth 0; the scorer now reads the exact site
# only and the flag is gone): the same 571 exons (data/cohort/manifest.margin3.plain.tsv),
# seeds, --anchor-split shuffles, --no-frame, 10 reps, and member per model ->
# data/scores/csh020.shuffle_p3nt_exact/m3.<suffix>/{tracks/shuffle_scores.parquet,metrics/}.
# csh018 stays read-only. Changes vs run_control_randi.sh: exact-site readout, ROOT, lab0 paths
# (every model in the torch env; SpliceTransformer through csh019's spt_python.sh, which
# micro-batches its forwards for the 16 GB GPU). SpliceAI2 keeps csh018's NSHARD=3 row shards:
# the scorer's exon index restarts per shard and seeds the shuffles, so the shards (then merge)
# are what reproduce csh018's SpliceAI2 sequences.
#   spliceai2 (3 shards + merge)  pangolin  alphagenome  splicebert  spliceai  sptransformer
#
# Usage (lab0, from the run folder, which holds data/):
#   for m in spliceai splicebert pangolin sptransformer alphagenome; do bash run_control_exact.sh $m; done
#   for s in 0 1 2; do NSHARD=3 SHARD=$s bash run_control_exact.sh spliceai2; done
#   NSHARD=3 bash run_control_exact.sh spliceai2 merge
# Log: m3.<suffix>/run.<ts>.log or shards/<i>/run.<ts>.log, merge.<ts>.log (+ the scorer's <parquet>.log)
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail

MODEL="${1:?usage: bash run_control_exact.sh <spliceai2|pangolin|alphagenome|splicebert|sptransformer|spliceai> [score|merge]}"
HERE="$PWD"                                                    # run folder (supp_lncRNA-shuffle-control/): data/
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/lncrna/
LORIS_REPO="$(cd "$CODE/../.." && pwd)"                        # this repo (vendored loris_core)
ANALYSIS_REPO="$HOME/Documents/cisplice/cisplice"              # data inputs (checkpoints) only
SKILL="$LORIS_REPO/shuffle_test/scripts"                       # = the skill's scripts/
GENOME37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
ID=csh020; MARGIN=3; MAN="$HERE/data/cohort/manifest.margin3.plain.tsv"
ROOT="$HERE/data/scores/csh020.shuffle_p3nt_exact"; EXTRA=(--anchor-split)
TORCH="$HOME/opt/miniforge3/envs/torch/bin/python"
ANALYZE_PY="${ANALYZE_PY:-$HOME/opt/miniforge3/bin/python}"
# third-party clones come from the environment; as run: AG_ROOT=/data1/Documents/from_github/alphagenome-pytorch
# SPLICEAI2_ROOT=/data1/Documents/from_github/SpliceAI2 PANGOLIN_ROOT=$ANALYSIS_REPO/related-works/Pangolin
# SPT_ROOT=~/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer
AG_ROOT="${AG_ROOT:-}"; SPLICEAI2_ROOT="${SPLICEAI2_ROOT:-}"; PANGOLIN_ROOT="${PANGOLIN_ROOT:-}"; SPT_ROOT="${SPT_ROOT:-}"
SPT_PY="$LORIS_REPO/shuffle_test/mrna/csh019/spt_python.sh"

case "$MODEL" in
  spliceai2)  # one checkpoint -> member spliceai2.base.m01 (the adapter drops the .ens)
    py="$TORCH"; suffix=spliceai2_base
    args=(--spliceai2 spliceai2.base.ens --spliceai2-root "$SPLICEAI2_ROOT"
          --spliceai2-ckpt /data0/db/SpliceAI2_models/spliceai2_multispecies_13M_01/model.ckpt
          --spliceai2-micro-batch "${SAI2_MB:-4}") ;;
  pangolin)   # genuine published Pangolin, 12 nets (the figures read pangolin.base::t0r1)
    py="$TORCH"; suffix=pangolin_base
    args=(--pangolin-orig pangolin.base.ens --pangolin-root "$PANGOLIN_ROOT") ;;
  alphagenome)
    py="$TORCH"; suffix=alphagenome_S16384
    args=(--alphagenome alphagenome.S16384 --alphagenome-root "$AG_ROOT"
          --alphagenome-weights "${AG_ROOT:+$AG_ROOT/weights/model_all_folds.safetensors}"
          --alphagenome-length 16384 --alphagenome-micro-batch 8) ;;
  splicebert)  # base only
    py="$TORCH"; suffix=splicebert
    args=(--splicebert-ckpt "splicebert.base.gtex2020=$ANALYSIS_REPO/analysis/splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt"
          --splicebert-micro-batch 64) ;;
  spliceai)  # spliceai.base.m1
    py="$TORCH"; suffix=spliceai_base; args=(--handle spliceai.base.m1) ;;
  sptransformer)
    py="$SPT_PY"; suffix=sptransformer
    args=(--sptransformer sptransformer --sptransformer-root "$SPT_ROOT") ;;
  *) echo "unknown model: $MODEL" >&2; exit 2 ;;
esac
PY="${PY:-$py}"
ACTION="${2:-score}"  # score | merge (NSHARD runs: concatenate the shards, then analyze)
RUN="$ROOT/m$MARGIN.$suffix"
OUT="$RUN/tracks/shuffle_scores.parquet"
if [[ -e "$OUT" ]]; then echo "skip $RUN (parquet exists)"; exit 0; fi
for f in "$SKILL/run_shuffle_test.py" "$SKILL/analyze_shuffle.py" "$GENOME37" "$MAN"; do
  [[ -s "$f" ]] || { echo "missing: $f" >&2; exit 2; }
done
LOG_DIR="$RUN"; man="$MAN"; out="$OUT"
if [[ -n "${NSHARD:-}" && "$ACTION" == score ]]; then
  # row shard SHARD of NSHARD -> shards/<SHARD>/ (csh018's split: same rows per shard)
  LOG_DIR="$RUN/shards/${SHARD:?SHARD is needed with NSHARD}"
  man="$LOG_DIR/manifest.tsv"; out="$LOG_DIR/tracks/shuffle_scores.parquet"
  if [[ -e "$out" ]]; then echo "skip $LOG_DIR (parquet exists)"; exit 0; fi
  mkdir -p "$LOG_DIR/tracks"
  n=$(( $(wc -l < "$MAN") - 1 )); per=$(( (n + NSHARD - 1) / NSHARD ))
  { head -1 "$MAN"; tail -n +2 "$MAN" | sed -n "$((SHARD * per + 1)),$(((SHARD + 1) * per))p"; } > "$man"
fi
mkdir -p "$RUN/tracks"
TS=$(date +%Y%m%d_%H%M%S)
exec > >(tee -a "$LOG_DIR/${ACTION/score/run}.$TS.log") 2>&1
START=$SECONDS
echo "=== $ID $MODEL $ACTION (lab0): $(date -Is) host=$(hostname) ==="
echo "cmd=$0 $* cwd=$(pwd) run=$RUN NSHARD=${NSHARD:-} SHARD=${SHARD:-} manifest=$man"
echo "--- sha256 (scorer, manifest)"
sha256sum "$SKILL/run_shuffle_test.py" "$SKILL/analyze_shuffle.py" "$MAN"

export PYTHONPATH="$LORIS_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd "$LORIS_REPO"

if [[ "$ACTION" == score ]]; then
  echo "py=$PY ($("$TORCH" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'))"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  echo; echo "### shuffle  $(date '+%T')"
  "$PY" "$SKILL/run_shuffle_test.py" "${args[@]}" --manifest "$man" --margin "$MARGIN" "${EXTRA[@]}" \
    --genome-h5 "$GENOME37" --no-frame --n-shuffles 10 --seed 0 --per-member \
    --device cuda -o "$out"
  if [[ -n "${NSHARD:-}" ]]; then  # a shard: analyze after the merge
    grep -h "placement check" "${out%.parquet}.log" || true
    echo "=== DONE $ID $MODEL shard $SHARD elapsed=$((SECONDS - START))s ==="; exit 0
  fi
elif [[ "$ACTION" == merge ]]; then
  echo; echo "### merge  $(date '+%T')"
  "$ANALYZE_PY" - "$RUN" "${NSHARD:?NSHARD is needed to merge}" <<'PY'
import sys
from pathlib import Path
import polars as pl
run, n = Path(sys.argv[1]), int(sys.argv[2])
paths = [run / "shards" / str(i) / "tracks" / "shuffle_scores.parquet" for i in range(n)]
missing = [str(p) for p in paths if not p.exists()]
assert not missing, f"missing shards: {missing}"
d = pl.concat([pl.read_parquet(p) for p in paths])
o = d.filter((pl.col("mode") == "original") & (pl.col("member") == "ensemble_mean"))
print(f"merged {n} shards: {d['exon_id'].n_unique()} exons, {d.height} rows; placement check "
      f"(merged): median original donor={o['donor_score'].median():.3f} "
      f"acceptor={o['acceptor_score'].median():.3f}")
d.write_parquet(run / "tracks" / "shuffle_scores.parquet")
PY
else
  echo "unknown action: $ACTION (score | merge)" >&2; exit 2
fi
echo; echo "### analyze  $(date '+%T')"
"$ANALYZE_PY" "$SKILL/analyze_shuffle.py" --scores "$OUT" --out-dir "$RUN/metrics" --level member
grep -h "placement check" "$RUN/tracks/shuffle_scores.log" 2>/dev/null || true
echo "=== DONE $ID $MODEL $ACTION elapsed=$((SECONDS - START))s ==="
