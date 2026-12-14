#!/usr/bin/env bash
# csp055: GPU scoring of the SpliceAI arm that lacks exact-site scores:
#   jointbase       joint training (mRNA+lncRNA), the 5 gmean-selected seeds of
#                   extended_fig_joint_base/score_all.sh (dev/cisplice-bases/runs/joint-base.s*)
# (release copy: the csp055 mRNA-FT arm spliceai.mrna.m1-5 is dropped, not in the manuscript;
#  its matched successor is ../matched_ft/, csp060)
# SpliceAI base + LORIS already have them (csp049/csp052 exact.csp052). FAS: csp059 wave 2
# (supp_logit_scale/csp059.refalt_exact, exact site; 2026-11-20). The former ``fas`` job (±50-nt
# max-Δ tracks via score_fas_arms.py) is retired: archived/pm50_readout/.
#
# Jobs (run in the order given; default: opensplice_snv opensplice_del):
#   opensplice_snv   OpenSplice SNVs, exact site (--site-halfwidth 0)
#   opensplice_del   OpenSplice 1/3/6/21 nt deletions, exact site
#                    Both replay csp052's SpliceAI shard CLI (score_mpra_variants.py, the
#                    GNAO1_e2-fixed refined table, --site-halfwidth 0), all 5 members in one pass
#                    -> data/scores/opensplice_exact/<sub>/preds/<member>.tsv + <arm>.ens.tsv
#
# Usage (lab0 GPU, torch env):
#   bash score_arms.sh [job ...]
#   LIMIT=500 bash score_arms.sh opensplice_del      # smoke -> .../<sub>.smoke/
# Logs: <out>/logs/ (scorer) + data/scores/logs/score_arms.<ts>.log (this driver)
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../../.." && pwd)}"  # release copy: this repository (code)
C="$HOME/Documents/cisplice/cisplice"  # analysis repo (data: tables, checkpoints)
F="$C/analysis/spliceai-pangolin_FT"
W="$F/csp049.exact_site_readout"
PY="$HOME/opt/miniforge3/envs/torch/bin/python"
SCORE_PY="$CODE_DIR/variant_effect/scorer/score_mpra_variants.py"
ENS_PY="$CODE_DIR/variant_effect/scorer/ensemble_predictions.py"
G38="$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
OS_REFINED="$W/inputs/opensplice.refined.GRCh38.csp052.tsv"  # csp052: GNAO1_e2 donor fixed
BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-8}"
JOBS=("$@"); [[ ${#JOBS[@]} -gt 0 ]] || JOBS=(opensplice_snv opensplice_del)

# members: joint-base.<seed>.<epoch> (score_all.sh names)
BASES="$C/dev/cisplice-bases/runs"
NAMES=(); CKPTS=()
NAMES+=(joint-base.s0.ep09 joint-base.s1.ep07 joint-base.s2.ep11 joint-base.s3.ep07
        joint-base.s4.ep11)
CKPTS+=("$BASES/joint-base.s0/joint-base.s0.09.0.9098-0.6907.pt"
        "$BASES/joint-base.s1/joint-base.s1.07.0.9076-0.6857.pt"
        "$BASES/joint-base.s2/joint-base.s2.11.0.9069-0.6935.pt"
        "$BASES/joint-base.s3/joint-base.s3.07.0.9101-0.6940.pt"
        "$BASES/joint-base.s4/joint-base.s4.11.0.9099-0.6880.pt")

mkdir -p "$HERE/data/scores/logs"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$HERE/data/scores/logs/score_arms${LIMIT:+.smoke}.$TS.log") 2>&1
START=$SECONDS
echo "date=$(date -Is) host=$(hostname) cwd=$PWD here=$HERE"
echo "cmd=$0 $* | JOBS=[${JOBS[*]}] LIMIT=${LIMIT:-all} BATCH=$BATCH WORKERS=$WORKERS"
"$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'
md5sum "$SCORE_PY" "$OS_REFINED" "${CKPTS[@]}"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore

for job in "${JOBS[@]}"; do
  t0=$SECONDS; echo; echo "### $job  $(date '+%F %T')"
  case "$job" in
    opensplice_snv|opensplice_del)
      sub=snv; [[ "$job" == opensplice_del ]] && sub=indel
      OUT="$HERE/data/scores/opensplice_exact/${job#opensplice_}${LIMIT:+.smoke}"
      mkdir -p "$OUT/preds" "$OUT/logs"
      O=(); for n in "${NAMES[@]}"; do O+=("$OUT/preds/$n.tsv"); done
      "$PY" "$SCORE_PY" --ckpt "${CKPTS[@]}" --out-tsv "${O[@]}" --refined "$OS_REFINED" \
        --genome-h5 "$G38" --key-col variant_id --pos-col position --snv-filter-col mut_type \
        --subset "$sub" --site-halfwidth 0 --batch-size "$BATCH" --num-workers "$WORKERS" \
        ${LIMIT:+--limit "$LIMIT"} > "$OUT/logs/score.$TS.log" 2>&1
      grep -h "provenance" "$OUT/logs/score.$TS.log"
      "$PY" "$ENS_PY" --in-tsv "${O[@]}" --out-tsv "$OUT/preds/jointbase.ens.tsv" \
        --key-col variant_id ;;
    *) echo "unknown job: $job" >&2; exit 2 ;;
  esac
  echo "    [$job] done in $((SECONDS - t0))s"
done
echo "=== DONE csp055 score_arms elapsed=$((SECONDS - START))s ==="
