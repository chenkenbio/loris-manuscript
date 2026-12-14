#!/usr/bin/env bash
# csh019 "p3nt exact" -- csh017 re-scored at the exact site on lab0 (scored 2026-11-18 with
# --site-halfwidth 0; since 2026-11-19 the scorer reads the exact site only and the flag is gone).
# Copy of csh017's run_lane.sh with three changes: exact-site readout, RUNS = this
# folder (manifest + perms read from csh017, read-only), lab0 env / tool paths (every model in the
# torch env: lab0's alphagenome env is the JAX API client, its splicetransformer env a CPU torch 1.10).
# Lanes / groups are csh017's (scripts/run_csh010_randi.sh; the groups of a lane run in sequence):
#   1  spliceai2                              m3.spliceai2_base  (internal use only, licence)
#   2  alphagenome_ft alphagenome             m3.alphagenome_ft_S16384, m3.alphagenome_S16384
#   3  sptransformer sptransformer_fullft     m3.sptransformer, m3.sptransformer_fullft
#   4  spliceai_series splicebert, then ckpt  m3.spliceai_series (+ genuine Pangolin), m3.splicebert,
#      joint_base, ckpt lncbase               m3.joint_base (csp038 s0), m3.lncbase (csp040 s0)
# Each group logs to <run>/run.<ts>.log (+ the scorer's <parquet>.log); an existing parquet is
# skipped, never overwritten.
# Usage (lab0, from canonical-cohort/): bash csh019.stopfree_plain_p3nt_exact/run_lane.sh <1-4>
# Pre-flight overrides: P3NT_RUNS P3NT_MANIFEST P3NT_PERMS NSHUF AG_MB SAI2_MB (4) SB_MB SPT_MB (8)
set -euo pipefail
LANE="${1:?usage: run_lane.sh <1-4>}"
HERE="$PWD"                                                    # canonical-cohort/ (run from there)
REPO="$(cd "$HERE/../../.." && pwd)"                           # analysis repo: data inputs only
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/mrna/csh019/
PY="$HOME/opt/miniforge3/envs/torch/bin/python"               # torch 2.7.1+cu128 (sm_120)
SRC=csh017.stopfree_plain_p3nt                                # manifest + perms (read-only)
ROOT=csh019.stopfree_plain_p3nt_exact
cd "$HERE"
export MARGIN=3 SMOKE=0 ANALYZE_LEVEL=member NSHUF="${NSHUF:-10}"
export RUNS="${P3NT_RUNS:-$ROOT}" MANIFEST="${P3NT_MANIFEST:-$SRC/manifest.margin3.plain.tsv}"
export SCORE_EXTRA="--no-frame --perm-table ${P3NT_PERMS:-$SRC/perms.tsv.gz}"
export AG_PY="$PY" AGFT_PY="$PY" SB_PY="$PY" SAI2_PY="$PY" PANG_PY="$PY"
export SPT_PY="$CODE/spt_python.sh"                           # SpT: micro-batched forwards (SPT_MB)
export SAI2_MB="${SAI2_MB:-4}"                                # 8 OOMs on 16 GB (pre-flight)
# third-party clones come from the environment (AG_ROOT SAI2_ROOT SPT_ROOT PANGOLIN_ROOT); as run:
# AG_ROOT=/data1/Documents/from_github/alphagenome-pytorch SAI2_ROOT=/data1/Documents/from_github/SpliceAI2
# SPT_ROOT=~/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer PANGOLIN_ROOT=$REPO/related-works/Pangolin
export SAI2_CKPT=/data0/db/SpliceAI2_models/spliceai2_multispecies_13M_01/model.ckpt
export SB_FT="$REPO/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/ckpt_flank0/csp040.seed2020.flank0.ckpt.pt"
export SB_FT_NAME=splicebert.mlm-mrna-lncrna-ft.seed2020
export ANALYZE_PY="$HOME/opt/miniforge3/bin/python"           # polars 1.x
export SPTFT_CKPT="$HERE/csh015.stopfree_plain/m20.sptransformer_fullft/ckpt/spt.fullFT.lr1e-4.upstream.pt"
echo "=== csh019 lane $LANE @ $(date -Iseconds) host=$(hostname) cwd=$(pwd) ==="
echo "runs=$RUNS manifest=$MANIFEST nshuf=$NSHUF score_extra=$SCORE_EXTRA py=$PY"
echo "ag_mb=${AG_MB:-default} sai2_mb=${SAI2_MB:-default} sb_mb=${SB_MB:-default}"
D="$CODE/../run_csh010_randi.sh"
case "$LANE" in
  1) MODELS=spliceai2 bash "$D" ;;
  2) MODELS="alphagenome_ft alphagenome" bash "$D" ;;
  3) MODELS="sptransformer sptransformer_fullft" bash "$D" ;;
  4) MODELS="spliceai_series splicebert" bash "$D"
     CKPT_SPEC="joint-base.s0.ep09=$REPO/dev/cisplice-bases/runs/joint-base.s0/joint-base.s0.09.0.9098-0.6907.pt" \
       MODELS=ckpt CKPT_GROUP=joint_base bash "$D"
     CKPT_SPEC="lncbase.s0=$REPO/dev/hypothesis-2/runs/s0/b0/best.lncrna.pt" \
       MODELS=ckpt CKPT_GROUP=lncbase bash "$D" ;;
  *) echo "unknown lane $LANE" >&2; exit 2 ;;
esac
echo "=== csh019 lane $LANE done @ $(date -Iseconds) ==="
