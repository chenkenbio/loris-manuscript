#!/usr/bin/env bash
# csh019 / csh020 / csp056 lab0 GPU queue (2026-11-18): one job after another, SpliceAI2 last.
# Every step skips outputs that already exist (the scripts it calls do), so a crash resumes by
# re-running this file. A failed step is logged and the queue moves on; a full deletion run
# only starts after its HW-3 smoke reproduced the stored +/-3 file (check_scores.py del --ref).
#   1  csh019 lane 4   SpliceAI series + genuine Pangolin, SpliceBERT pair, joint, lncbase
#   2  csp056          lncRNA-only s0-s4 exact deletions (extended_fig_lncRNA-only/score_exact.sh)
#                      -- removed in the release copy (the lncRNA-only arm is not released)
#   3  csp056          SpliceBERT gtex.2020 v1-scorer exact deletions (splicebert_ft/csp056.../score_exact.sh
#                      = ../../../variant_effect/splicebert/csp056/score_exact.sh)
#   4  csh019 lane 3, lane 2   SpT pair, AG pair (+ check vs csh017)
#   5  csh020          5 non-SpliceAI2 lncRNA-control models (supp_lncRNA-shuffle-control/run_control_exact.sh
#                      = ../../lncrna/run_control_exact.sh)
#   6  SpliceAI2       csh019 lane 1; csh020 spliceai2 (3 shards + merge); csp056 sai2.base.m01 deletions
#                      (the deletions, spliceai2_ft/.../score_sai2_exact.sh, removed in the release copy)
# Usage (lab0, from anywhere): nohup bash queue_exact.sh > /dev/null 2>&1 &
#   STEPS="4 5" bash queue_exact.sh      # a subset, in the order given
# Log: queue_exact.<ts>.log in the csh019 run folder (each step also logs beside its outputs).
# Release copy: code from this repo, run folders (data) still in the analysis repos; no HW-3
# smoke gates (the release deletion scorers read the exact site only).
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -uo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # this repo's shuffle_test/mrna/csh019/
LORIS_REPO="$(cd "$CODE/../../.." && pwd)"                       # this repo
C="$HOME/Documents/cisplice/cisplice"                            # analysis repo: data only
CANON="$C/analysis/shuffle-test/canonical-cohort"
HERE="$CANON/csh019.stopfree_plain_p3nt_exact"                   # csh019 folder
FIG="$HOME/Documents/cisplice/cisplice-manuscript/figures"
CTRL="$FIG/supp_lncRNA-shuffle-control"
CTRL_SH="$LORIS_REPO/shuffle_test/lncrna/run_control_exact.sh"   # run in $CTRL (reads data/ there)
SB="$LORIS_REPO/variant_effect/splicebert/csp056"                # score_exact.sh writes beside itself
PYB="$HOME/opt/miniforge3/bin/python"
CHECK="$PYB $CODE/check_scores.py"
STEPS="${STEPS:-1 3 4 5 6}"
TS="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$HERE/queue_exact.$TS.log") 2>&1
echo "=== csh019 queue @ $(date -Iseconds) host=$(hostname) cwd=$(pwd) steps=[$STEPS] ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
FAILED=()
run() {  # run <label> <cmd ...>: time + log one step, never abort the queue
  local label="$1" t0=$SECONDS; shift
  echo; echo ">>> [$label] $(date '+%F %T') $*"
  if "$@"; then echo "    [$label] OK in $((SECONDS - t0)) s"; return 0; fi
  echo "!!! [$label] FAILED after $((SECONDS - t0)) s"; FAILED+=("$label"); return 1
}
lane() { (cd "$CANON" && bash "$CODE/run_lane.sh" "$1"); }
ctrl() { (cd "$CTRL" && "$@"); }  # run a command in the csh020 folder
check_csh019() { (cd "$CANON" && $CHECK shuffle --new "$HERE" --old csh017.stopfree_plain_p3nt "$@"); }
check_csh020() { $CHECK shuffle --new "$CTRL/data/scores/csh020.shuffle_p3nt_exact" \
                   --old "$CTRL/data/scores/csh018.shuffle_p3nt"; }

for step in $STEPS; do
  case "$step" in
    1) run "csh019 lane 4" lane 4 ;;
    # 2) csp056 lncRNA-only deletions: removed in the release copy (arm not released)
    3) # release copy: no HW-3 smoke gate (the release score_exact.sh reads the exact site only)
       run "csp056 splicebert full" bash "$SB/score_exact.sh" \
         && run "csp056 splicebert check" $CHECK del --pred "$SB/preds_indel/gtex.2020.tsv" \
              --n-rows 283761 --log "$(ls -t "$SB"/logs/score_exact.2*.log | head -1)" ;;
    4) run "csh019 lane 3" lane 3; run "csh019 lane 2" lane 2
       run "csh019 check (lanes 2-4)" check_csh019 ;;
    5) for m in spliceai splicebert pangolin sptransformer alphagenome; do
         run "csh020 $m" ctrl bash "$CTRL_SH" "$m"
       done
       run "csh020 check (5 models)" check_csh020 ;;
    6) run "csh019 lane 1" lane 1
       run "csh019 check (all lanes)" check_csh019 --arm-members
       for s in 0 1 2; do run "csh020 spliceai2 shard $s" ctrl env NSHARD=3 SHARD=$s bash "$CTRL_SH" spliceai2; done
       run "csh020 spliceai2 merge" ctrl env NSHARD=3 bash "$CTRL_SH" spliceai2 merge
       run "csh020 check (6 models)" check_csh020
       # csp056 sai2.base.m01 deletions (score_sai2_exact.sh): removed in the release copy
       ;;
    *) echo "unknown step $step"; FAILED+=("step $step") ;;
  esac
done
echo; echo "=== csh019 queue done @ $(date -Iseconds); failed: [${FAILED[*]:-none}] ==="
