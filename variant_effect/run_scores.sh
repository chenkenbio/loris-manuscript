#!/usr/bin/env bash
# Exact-site predictions of the benchmarks x model arms with variant_effect/score_variants.py.
#
# Usage:  bash variant_effect/run_scores.sh <dataset|all> <arm|all> [extra score_variants.py args]
#   bash variant_effect/run_scores.sh mfass all                          # every arm, one benchmark
#   OUT=runs/equivalence bash variant_effect/run_scores.sh opensplice spliceai.base --keys k.txt
#
# One score_variants.py call per (dataset, arm): input data/predictions/<dataset>.tsv.gz, output
# $OUT/<dataset>/<arm>.tsv.gz + .log. Genome per benchmark: OpenSplice / Vex-seq / FAS GRCh38,
# MaPSy / MFASS GRCh37. SpliceBERT geometry per benchmark (as the manuscript's scores):
# site-centred 900 nt for OpenSplice / MFASS, variant-centred 1,024 nt for Vex-seq / MaPSy / FAS.
# LORIS weights come from model_weights/; the base models are the published weights converted to
# loris_core checkpoints in $BASE_WEIGHTS (built with finetune/*/convert_*.py; README "Weights")
# and the upstream Pangolin repository ($PANGOLIN_ROOT). Both are needed only by the base arms.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/opt/miniforge3/envs/torch/bin/python}
OUT=${OUT:-$REPO/runs/score_variants}
W=${WEIGHTS:-$REPO/model_weights}
B=${BASE_WEIGHTS:-}             # base-arm checkpoints (no default)
PANGOLIN_ROOT=${PANGOLIN_ROOT:-}  # Pangolin repository checkout (no default)
G38=${G38:-$HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5}
G37=${G37:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}

DATASETS=(opensplice vexseq fas mapsy mfass)
ARMS=(spliceai.base spliceai.loris pangolin.base pangolin.loris alphagenome.base alphagenome.loris
      splicebert.base splicebert.loris sptransformer.base sptransformer.loris)

genome() {
    case $1 in
        opensplice|vexseq|fas) echo "$G38" ;;
        mapsy|mfass) echo "$G37" ;;
        *) echo "unknown dataset $1" >&2; return 1 ;;
    esac
}

sb_geometry() {
    case $1 in
        opensplice|mfass) echo site ;;
        *) echo variant ;;
    esac
}

model_args() {  # <arm> <dataset> -> --model ... --ckpt ...
    case $1 in
        spliceai.base) echo --model spliceai --ckpt "$B"/spliceai_m{1..5}.init.pt ;;
        spliceai.loris) echo --model spliceai --ckpt "$W"/spliceai-loris/spliceai-loris.m{1..5}.pt ;;
        pangolin.base) echo --model pangolin_base --ckpt "$PANGOLIN_ROOT" ;;
        pangolin.loris) echo --model pangolin --ckpt "$W"/pangolin-loris/pangolin-loris.r{1,2,3}t{0,2,4,6}.pt ;;
        alphagenome.base) echo --model alphagenome --ckpt "$B"/ag.head.S16384.F4096.fp32.init.pt ;;
        alphagenome.loris) echo --model alphagenome --ckpt "$W"/alphagenome-loris/alphagenome-loris.pt ;;
        splicebert.base) echo --model splicebert --geometry "$(sb_geometry "$2")" \
            --ckpt "$B"/SpliceBERT.SpliceAI-GTEx.{2020..2024}.ckpt.pt ;;
        splicebert.loris) echo --model splicebert --geometry "$(sb_geometry "$2")" \
            --ckpt "$W"/splicebert-loris/splicebert-loris.seed{2020..2024}.pt ;;
        sptransformer.base) echo --model sptransformer --ckpt "$B"/sptransformer.frozen.init.pt ;;
        sptransformer.loris) echo --model sptransformer --ckpt "$W"/sptransformer-loris/sptransformer-loris.pt ;;
        *) echo "unknown arm $1" >&2; return 1 ;;
    esac
}

need_env() {  # <arm>: the base arms read $BASE_WEIGHTS / $PANGOLIN_ROOT
    case $1 in
        pangolin.base) [[ -n $PANGOLIN_ROOT ]] || { echo "$1: set PANGOLIN_ROOT=<Pangolin repository checkout>" >&2; return 1; } ;;
        *.base) [[ -n $B ]] || { echo "$1: set BASE_WEIGHTS=<folder of converted base checkpoints>" >&2; return 1; } ;;
    esac
}

[[ $# -ge 2 ]] || { sed -n '2,14p' "$0"; exit 1; }
ds_sel=$1; arm_sel=$2; shift 2
[[ $ds_sel == all ]] && datasets=("${DATASETS[@]}") || datasets=("$ds_sel")
[[ $arm_sel == all ]] && arms=("${ARMS[@]}") || arms=("$arm_sel")
for arm in "${arms[@]}"; do need_env "$arm"; done

for ds in "${datasets[@]}"; do
    for arm in "${arms[@]}"; do
        # shellcheck disable=SC2046  # model_args returns several words on purpose
        "$PY" "$REPO/variant_effect/score_variants.py" --table "$REPO/data/predictions/$ds.tsv.gz" \
            --genome "$(genome "$ds")" $(model_args "$arm" "$ds") --out "$OUT/$ds/$arm.tsv.gz" "$@"
    done
done
