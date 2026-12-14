#!/usr/bin/env bash
# csp060 rigorous_test -- exact-site scores of the two novel arms (m1..m5 + 5-member mean) on the
# manuscript's small headline sets. lab0 GPU, minutes per set.
#
# Dataset block = csp057 pipeline/score_small.sh (itself a replay of the manuscript's
# extended_fig_training_arms/score_arms_small.sh: same scorers, tables, ARGS, batch), except FAS:
#   mfass_g37    csp043 full set: the 91 GRCh38-excluded MFASS SNVs + 50 controls, GRCh37
#   vexseq_snv   1,971 Vex-seq SNVs / MNVs, shared scorer
#   vexseq_del   75 Vex-seq deletions
#   vexseq_g2    csp043 full set: 50 SNVs + 75 deletions + 9 insertions + 1 twin (insertion path)
#   mapsy        5,698 MaPSy (CAGI5) rows, GRCh37
#   fas          FAS exon 6 library (7,918 rows): REF / ALT at the 2 annotated sites, the csp059 FAS
#                arguments (supp_logit_scale/csp059.refalt_exact tasks.tsv, wave 2 spliceai.mrnaFT:
#                score_mpra_insertions.py --scorer loris_core, inputs/fas.refined.GRCh38.tsv, exact).
#                The manuscript's ±50 nt score_fas.py is retired (2026-11-20); compute_fas.load_arm
#                reads these member files.
# MFASS GRCh38 (27,733) and OpenSplice SNVs + deletions come from randi (run_mpra_eval.sh).
# All 10 members are scored here (m1 included: the v1 run had no small-set member files).
# Out: scores/<ds>/preds/spliceai.<fam>.<m>.tsv + spliceai.<fam>.ens.tsv (no ens file for fas:
#      the reader averages REF / ALT per site over the members).
#
# Usage (lab0, torch env):  bash pipeline/score_small.sh [dataset ...]
# Idempotent: a dataset whose outputs exist is skipped unless FORCE=1.
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail
START=$SECONDS

CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"  # release copy: this repository (code)
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
RDIR="${RDIR:-$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test}"
source "$CODE_DIR/finetune/control_matched_ft/rigorous_test/models.sh"
FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"
TORCH_PY="${TORCH_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
DATA="$HOME/Documents/cisplice/cisplice-data/data"
MS="$HOME/Documents/cisplice/cisplice-manuscript/figures"
FIG="$MS/fig2_mfass_vexseq_mapsy"
FAS_IN="$MS/supp_logit_scale/csp059.refalt_exact/inputs/fas.refined.GRCh38.tsv"
SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
INS_PY="$CODE_DIR/variant_effect/scorer/score_mpra_insertions.py"
G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
G37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
DSETS=("$@"); [[ ${#DSETS[@]} -gt 0 ]] || DSETS=(mfass_g37 vexseq_snv vexseq_del vexseq_g2 mapsy fas)

ROOT="$RDIR/scores"
mkdir -p "$ROOT/logs"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$ROOT/logs/score_small.$TS.log") 2>&1
echo "date=$(date -Is) host=$(hostname) cwd=$PWD cmd=$0 $*"
echo "DSETS=[${DSETS[*]}] FAMS=[${FAMILIES[*]}] BATCH=$BATCH WORKERS=$WORKERS"
"$TORCH_PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'
CK=(); NAMES=()
for fam in "${FAMILIES[@]}"; do for m in "${MEMBERS[@]}"; do
  ck="$(ckpt_of "$fam" "$m")"; [[ -s "$ck" ]] || { echo "missing checkpoint: $ck" >&2; exit 2; }
  CK+=("$ck"); NAMES+=("spliceai.$fam.$m")
done; done
md5sum "$SCORE_PY" "$INS_PY" "$ENS_PY" "$FAS_IN" "${CK[@]}"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore

for ds in "${DSETS[@]}"; do
  t0=$SECONDS; echo; echo "### $ds  $(date '+%F %T')"
  OUT="$ROOT/$ds"; mkdir -p "$OUT/preds" "$OUT/logs"
  SCORER="$SCORE_PY"; PRE=(); ENS=1
  case "$ds" in
    mfass_g37)  KEY=id; ARGS=(--refined "$FIG/data/scores/full_set/inputs/mfass.grch37.tsv"
                              --genome-h5 "$G37" --key-col id --pos-col pos_hg19 --snv-filter-col "") ;;
    vexseq_snv) KEY=variant_key
                ARGS=(--refined "$FT_DIR/performance-by-variant-type/results/vexseq/normalized_snv_scoring.tsv"
                      --genome-h5 "$G38" --key-col variant_key --pos-col pos_hg38 --snv-filter-col "") ;;
    vexseq_del) KEY=ID; ARGS=(--refined "$FT_DIR/mpra-eval/eval_vexseq_del/inputs/vexseq.deletions.tsv"
                              --genome-h5 "$G38" --key-col ID --pos-col pos_hg38 --snv-filter-col "") ;;
    vexseq_g2)  KEY=ID; SCORER="$INS_PY"; PRE=(--scorer loris_core)
                ARGS=(--refined "$FIG/data/scores/full_set/inputs/vexseq.g2.tsv" --genome-h5 "$G38"
                      --key-col ID --pos-col pos_hg38 --snv-filter-col "") ;;
    mapsy)      KEY=variant_key; ARGS=(--refined "$DATA/MaPSy/mapsy.hg19.tsv" --genome-h5 "$G37"
                                       --key-col variant_key --pos-col pos --snv-filter-col "") ;;
    fas)        KEY=variant_id; SCORER="$INS_PY"; PRE=(--scorer loris_core); ENS=0
                ARGS=(--refined "$FAS_IN" --genome-h5 "$G38" --key-col variant_id --pos-col pos_hg38
                      --snv-filter-col "" --subset all) ;;
    *) echo "unknown dataset: $ds" >&2; exit 2 ;;
  esac
  have_all() {
    local n; for n in "${NAMES[@]}"; do [[ -s "$OUT/preds/$n.tsv" ]] || return 1; done
    if [[ $ENS == 1 ]]; then
      local f; for f in "${FAMILIES[@]}"; do [[ -s "$OUT/preds/spliceai.$f.ens.tsv" ]] || return 1; done
    fi
  }
  if [[ -z "${FORCE:-}" ]] && have_all; then
    echo "  have every output; skip (FORCE=1 to re-score)"; continue
  fi
  OT=(); for n in "${NAMES[@]}"; do OT+=("$OUT/preds/$n.tsv"); done
  "$TORCH_PY" "$SCORER" "${PRE[@]}" --ckpt "${CK[@]}" --out-tsv "${OT[@]}" "${ARGS[@]}" \
      --site-halfwidth 0 --batch-size "$BATCH" --num-workers "$WORKERS" > "$OUT/logs/score.$TS.log" 2>&1
  grep -h "provenance" "$OUT/logs/score.$TS.log" || true
  if [[ $ENS == 1 ]]; then
    for fam in "${FAMILIES[@]}"; do
      "$TORCH_PY" "$ENS_PY" --in-tsv "$OUT"/preds/spliceai."$fam".m[1-5].tsv \
          --out-tsv "$OUT/preds/spliceai.$fam.ens.tsv" --key-col "$KEY"
    done
  fi
  wc -l "$OUT"/preds/spliceai.*.tsv | tail -1
  echo "    [$ds] done in $((SECONDS - t0))s"
done
echo "=== DONE csp060 rigorous_test score_small elapsed=$((SECONDS - START))s ==="
