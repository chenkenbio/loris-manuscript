#!/usr/bin/env bash
# csp033: per-member splice-site predictions on the held-out TEST chromosomes (1, 3, 5, 7, 9;
# paralog = 0; gene-disjoint split num_val_genes=1000, seed 0) for the Fig. 2 accuracy panels:
#   arms     base   = SpliceAI published x5 (init/spliceai_m{1..5}.init.pt)
#            lncrna = FRESP, csp001 SpliceAI lncRNA-FT x5 (spliceai.ss-class.FT/lncrna/m*/best.pt)
#   (release copy: base = $INIT_DIR/spliceai_m<k>.init.pt, the published SpliceAI converted by
#    finetune/spliceai/convert_spliceai_official.py; lncrna = SpliceAI-LORIS,
#    model_weights/spliceai-loris/spliceai-loris.m<k>.pt; the mRNA-FT arm is not released)
#   testsets mrna   = SpliceAI-GTEx (gtex_dataset.GRCh37.bed.gz)
#            lncrna = GENCODE v50 lncRNA (gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz)
# Same predictor as the analysis repo's csp001 run_eval.sh (lab0, env torch):
# predict_to_npz.py (release copy: this folder's), with --per-member, so the 5 members share one
# dataset pass and the ensemble is recovered downstream as the member mean.
# Smoke gate: LIMIT_WINDOWS=200 bash score_test.sh  (writes runs/splice_site_accuracy/smoke/ instead).
# Arms: ARMS="base lncrna" (default) / ARMS=lncrna bash score_test.sh  (only these are checked,
# hashed and scored).
# Inputs (env; README "Inputs" says how to build them): BED_DIR (required) = folder of the two test
# BEDs (finetune/data_prep/), INIT_DIR (required for the base arm) = folder of the converted published
# SpliceAI checkpoints (finetune/spliceai/convert_spliceai_official.py); overrides: G37 = GRCh37
# genome HDF5 (loris_core/datasets/encode_genome.py), WEIGHTS = model_weights/ (SpliceAI-LORIS),
# PY = python with CUDA torch.
#
# Usage (lab0 GPU, ~30-40 min, ~24 GB of npz):
#   BED_DIR=<beds> INIT_DIR=<init> bash splice_site_accuracy/score_test.sh
# Out (runs/splice_site_accuracy/npz/): spliceai.<arm>.<testset>.npz = y_true (N,) int8, y_prob
#   (N, 5, 3) float16, members (5,); ../logs/ (this driver's timestamped log + one log per run)
# Expect N = 79,949,996 (mrna) / 327,899,999 (lncrna) positions; donor / acceptor =
#   22,003 / 22,345 (mrna), 37,035 / 37,885 (lncrna) -- as dev/cisplice-bases test_metrics.tsv.
#
# Author: Ken Chen (chenkenbio@gmail.com)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "$HERE/.." && pwd)"  # release copy: the repository (vendored loris_core package)
PY="${PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
PREDICT_PY="$HERE/predict_to_npz.py"
GENOME37="${G37:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"
BED_DIR="${BED_DIR:?set BED_DIR = folder of the two test BEDs (see README, Inputs)}"
INIT_DIR="${INIT_DIR:-}"  # required for the base arm (checked below)
W="${WEIGHTS:-$CODE_DIR/model_weights}"
RUNS="$CODE_DIR/runs/splice_site_accuracy"
declare -A TEST_BED=(
  [mrna]="$BED_DIR/gtex_dataset.GRCh37.bed.gz"
  [lncrna]="$BED_DIR/gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz"
)

LIMIT_ARG=(); OUT="$RUNS/npz"
if [[ -n "${LIMIT_WINDOWS:-}" ]]; then
  LIMIT_ARG=(--limit-windows "$LIMIT_WINDOWS"); OUT="$RUNS/smoke"
fi
LOGS="$RUNS/logs"
mkdir -p "$OUT" "$LOGS"
TS=$(date +%Y%m%d_%H%M%S)
exec > >(tee -a "$LOGS/score_test.$TS.log") 2>&1
START=$SECONDS
echo "date=$(date -Is) host=$(hostname) cwd=$CODE_DIR out=$OUT"
ARMS="${ARMS:-base lncrna}"
echo "cmd=$0 $* LIMIT_WINDOWS=${LIMIT_WINDOWS:-} ARMS=$ARMS"
echo "torch_py=$PY ($("$PY" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'))"

# arm -> 5 member checkpoints
declare -A CKPTS
CKPTS[base]="$(printf "$INIT_DIR/spliceai_m%d.init.pt " 1 2 3 4 5)"
CKPTS[lncrna]="$(printf "$W/spliceai-loris/spliceai-loris.m%d.pt " 1 2 3 4 5)"
SEL=()  # the selected arms' checkpoints
for arm in $ARMS; do
  [[ -n "${CKPTS[$arm]:-}" ]] || { echo "unknown arm: $arm" >&2; exit 2; }
  [[ $arm != base || -n "$INIT_DIR" ]] || { echo "set INIT_DIR for the base arm (see README, Inputs)" >&2; exit 2; }
  # shellcheck disable=SC2206  # CKPTS[arm] is a space-separated path list
  SEL+=(${CKPTS[$arm]})
done
for f in "$PREDICT_PY" "$GENOME37" "${TEST_BED[@]}" "${SEL[@]}"; do
  [[ -s "$f" ]] || { echo "missing: $f" >&2; exit 2; }
done
md5sum "$PREDICT_PY" "${SEL[@]}"

export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd "$CODE_DIR"

for testset in mrna lncrna; do
  for arm in $ARMS; do
    name="spliceai.$arm.$testset"
    echo; echo "### $name  $(date '+%T')"
    # shellcheck disable=SC2086  # CKPTS[arm] is a space-separated path list
    "$PY" "$PREDICT_PY" --ckpt ${CKPTS[$arm]} --per-member \
      --bed "${TEST_BED[$testset]}" --genome-h5 "$GENOME37" --out-npz "$OUT/$name.npz" \
      --split test --num-val-genes 1000 --split-seed 0 --num-workers 8 "${LIMIT_ARG[@]}" \
      2>&1 | tee "$LOGS/$name.$TS.log"
  done
done

echo; echo "### positions per npz (expect N / donor / acceptor as in the header)"
grep -h "wrote" "$LOGS"/spliceai.*."$TS".log
ls -lh "$OUT"/*.npz
echo "=== DONE csp033 elapsed=$((SECONDS - START))s ==="
