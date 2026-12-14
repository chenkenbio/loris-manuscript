#!/usr/bin/env bash
# csp060 rigorous_test -- MPRA variant-effect eval at the EXACT site readout (--site-halfwidth 0)
# of the two novel arms (novmrnaFT, novlncFT), m1..m5 + 5-member ensemble, full sets.
#
# Copy of csp057 pipeline/run_mpra_eval.sh (scorer, ARGS, batch, ensemble, eval unchanged):
#   (0) m1 = a relative symlink to the v1 file (../mpra-eval/eval_<ds>/preds/<V1_M1>.tsv; same
#       checkpoint, same scorer, same ARGS), so only m2..m5 are scored;
#   (a) one-pass score of every missing member ckpt (GPU, torch env, shared csp001 scorer)
#   (b) 5-member mean ensemble per family -> spliceai.<family>.ens.tsv (member preds kept)
#   (c) eval every member + ensemble with the loris_evaluate_variant_effects_mpra skill into
#       ONE shared eval dir per dataset
# Comparators are not scored here: compute_rigorous.py reads the manuscript's exact inputs.
#
# Usage:
#   bash run_mpra_eval.sh <opensplice_snv|opensplice_del|mfass> [family...]   # default: both arms
#   LIMIT=2000 bash run_mpra_eval.sh mfass novmrnaFT                           # smoke -> limit2000/
# Idempotent: member TSVs present are not re-scored, evals present not re-run, unless FORCE=1.
# Env knobs: DO_SCORE / DO_ENS / DO_EVAL = 1|0; FORCE; LIMIT; BATCH; WORKERS.
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail
START=$SECONDS

DS="${1:?usage: run_mpra_eval.sh <opensplice_snv|opensplice_del|mfass> [family...]}"; shift
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"  # release copy: this repository (code)
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
RDIR="${RDIR:-$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test}"
source "$CODE_DIR/finetune/control_matched_ft/rigorous_test/models.sh"
FT_DIR="$WORK_DIR/analysis/spliceai-pangolin_FT"
TORCH_PY="${TORCH_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
BASE_PY="${BASE_PY:-$HOME/opt/miniforge3/bin/python}"
SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
EVAL_PY="$CODE_DIR/variant_effect/controls/matched_ft/evaluate_mpra.py"  # copy of the skill's script
G38="${G38:-$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5}"
OS_REFINED="$FT_DIR/csp049.exact_site_readout/inputs/opensplice.refined.GRCh38.csp052.tsv"
BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"

case "$DS" in
  opensplice_snv|opensplice_del)
    KEY=variant_id; REFINED="$OS_REFINED"; EVAL_DS=opensplice; EVAL_ARGS=()
    SUB=snv; [[ "$DS" == opensplice_del ]] && SUB=indel
    SCORE_ARGS=(--key-col variant_id --pos-col position --snv-filter-col mut_type --subset "$SUB") ;;
  mfass)
    KEY=id; REFINED="$WORK_DIR/data/benchmark-MPRA/mfass.refined.GRCh38.tsv"; EVAL_DS=mfass
    EVAL_ARGS=(--pos-label-col strong_lof); BATCH="${BATCH_MFASS:-16}"
    SCORE_ARGS=(--key-col id --pos-col pos_hg38 --snv-filter-col "") ;;
  *) echo "unknown dataset: $DS" >&2; exit 2 ;;
esac

if [[ $# -gt 0 ]]; then FAMS=("$@"); else FAMS=("${FAMILIES[@]}"); fi
OUT="${OUT:-$RDIR/mpra-eval${LIMIT:+/limit$LIMIT}/eval_$DS}"
PREDS="$OUT/preds"; EVAL_DIR="$OUT/eval"
mkdir -p "$PREDS" "$EVAL_DIR" "$OUT/logs"
exec > >(tee -a "$OUT/logs/run_mpra_eval.$(date '+%Y%m%d-%H%M%S')${SLURM_JOB_ID:+.$SLURM_JOB_ID}.log") 2>&1

LIMIT_ARG=(); [[ -n "${LIMIT:-}" ]] && LIMIT_ARG=(--limit "$LIMIT")
echo "date=$(date -Is) host=$(hostname) cwd=$PWD cmd=$0 $DS $*"
echo "families=${FAMS[*]} out=$OUT refined=$REFINED halfwidth=0 batch=$BATCH limit=${LIMIT:-none}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
md5sum "$SCORE_PY" "$ENS_PY" "$EVAL_PY" "$REFINED"

# --- (0) m1 -> the v1 file (full sets only; a LIMIT smoke scores m1 itself) ---------------
if [[ -z "${LIMIT:-}" ]]; then
  for fam in "${FAMS[@]}"; do
    rel="../../../../mpra-eval/eval_$DS/preds/${V1_M1[$fam]}.tsv"   # from $PREDS
    [[ -s "$PREDS/$rel" ]] || { echo "missing v1 m1 file: $PREDS/$rel" >&2; exit 2; }
    ln -sfn "$rel" "$PREDS/spliceai.$fam.m1.tsv"
    echo "m1 link: spliceai.$fam.m1.tsv -> $rel ($(md5sum < "$PREDS/$rel" | cut -c1-12))"
  done
fi

# --- (a) one-pass score of every missing member -----------------------------------
if [[ "${DO_SCORE:-1}" == 1 ]]; then
  CK=(); OT=()
  for fam in "${FAMS[@]}"; do for m in "${MEMBERS[@]}"; do
    ck="$(ckpt_of "$fam" "$m")"; out="$PREDS/spliceai.$fam.$m.tsv"
    [[ -s "$ck" ]] || { echo "  SKIP $fam/$m: missing $ck" >&2; continue; }
    [[ -L "$out" ]] && continue   # m1 link
    if [[ -n "${FORCE:-}" || ! -s "$out" ]]; then CK+=("$ck"); OT+=("$out"); fi
  done; done
  if [[ ${#CK[@]} -gt 0 ]]; then
    echo ">>> score ${#CK[@]} models in one pass ($(date '+%T'))"; md5sum "${CK[@]}"
    PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$TORCH_PY" "$SCORE_PY" \
        --ckpt "${CK[@]}" --out-tsv "${OT[@]}" --refined "$REFINED" --genome-h5 "$G38" \
        "${SCORE_ARGS[@]}" --site-halfwidth 0 --batch-size "$BATCH" --num-workers "$WORKERS" \
        "${LIMIT_ARG[@]}"
  else
    echo "all member TSVs present; skipping scoring (FORCE=1 to re-score)"
  fi
fi

# --- (b) 5-member mean ensemble per family ------------------------------------------
if [[ "${DO_ENS:-1}" == 1 ]]; then
  for fam in "${FAMS[@]}"; do
    ins=(); for m in "${MEMBERS[@]}"; do ins+=("$PREDS/spliceai.$fam.$m.tsv"); done
    ok=1; for f in "${ins[@]}"; do [[ -s "$f" ]] || ok=0; done
    if [[ $ok == 1 ]]; then
      "$BASE_PY" "$ENS_PY" --in-tsv "${ins[@]}" --key-col "$KEY" --out-tsv "$PREDS/spliceai.$fam.ens.tsv"
    else
      echo "  ens $fam: skipped (members missing)" >&2
    fi
  done
fi

# --- (c) evaluate into the shared per-dataset dir -------------------------------------
eval_one() {  # eval_one <model-name> <pred-tsv>
  local name="$1" pred="$2"
  [[ -s "$pred" ]] || { echo "  SKIP eval $name: missing $pred" >&2; return 0; }
  if [[ -z "${FORCE:-}" && -s "$EVAL_DIR/regression/$name.regression_summary.tsv" \
        && "$pred" -ot "$EVAL_DIR/regression/$name.regression_summary.tsv" ]]; then
    echo "  have eval $name"; return 0
  fi
  echo ">>> eval [$name] ($(date '+%T'))"
  "$BASE_PY" "$EVAL_PY" --dataset "$EVAL_DS" --predictions "$pred" \
      --score-col score --score-sign inclusion "${EVAL_ARGS[@]}" \
      --model-name "$name" --refined "$REFINED" --out "$EVAL_DIR" --no-plots
}
if [[ "${DO_EVAL:-1}" == 1 ]]; then
  for fam in "${FAMS[@]}"; do
    for m in "${MEMBERS[@]}" ens; do eval_one "spliceai.$fam.$m" "$PREDS/spliceai.$fam.$m.tsv"; done
  done
fi

echo "=== done $DS in $((SECONDS - START))s -> $EVAL_DIR/{regression,classification}_results.md ==="
