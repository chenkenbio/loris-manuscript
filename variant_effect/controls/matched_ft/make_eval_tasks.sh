#!/usr/bin/env bash
# csp060 rigorous_test -- write tasks/eval_tasks.gpu.tsv for eval_gpu.sbatch: one line per MPRA set
# (longest first), both novel arms in one scoring pass (8 members m2..m5; m1 = v1 link).
#   bash analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/pipeline/make_eval_tasks.sh
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"  # release copy: this repository (code)
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"  # analysis tree (data only: run folder, tables, checkpoints)
RDIR="${RDIR:-$WORK_DIR/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test}"
source "$CODE_DIR/finetune/control_matched_ft/rigorous_test/models.sh"
mkdir -p "$RDIR/tasks"
for ds in opensplice_del opensplice_snv mfass; do echo "mpra $ds ${FAMILIES[*]}"; done \
  > "$RDIR/tasks/eval_tasks.gpu.tsv"
echo "date=$(date -Is) host=$(hostname)"; cat "$RDIR/tasks/eval_tasks.gpu.tsv"
