#!/usr/bin/env bash
# ±3 readout removed 2026-11-19: runs scored before then (csh010-csh018) read max P within ±3 nt; the scorer now reads the exact site only. Reproduce ±3 at cisplice backup 2f189c3.
# csh010 -- randi half of the canonical-cohort codon-shuffle probe (MARGIN, default 3;
# the figures use 20):
#   runs/m<MARGIN>.sptransformer        SpliceTransformer (single ckpt, flank 4000)
#   runs/m<MARGIN>.alphagenome_S16384   AlphaGenome splice_sites head, context S = 16384
#   runs/m<MARGIN>.spliceai2_base       SpliceAI2 base, single weight m01 (MODELS=spliceai2;
#                                       S = 196,608, strict fp32; internal use only, licence)
#   runs/m<MARGIN>.pangolin_base        genuine published Pangolin, all 12 nets (MODELS=pangolin;
#                                       the figures use member pangolin.base::t0r1)
#   runs/m<MARGIN>.alphagenome_ft_S16384  AlphaGenome base vs lncRNA-FT as two loris_core checkpoint
#                                       arms (MODELS=alphagenome_ft, --ag-ckpt): base
#                                       init/ag.head.S16384.F4096.fp32.init.pt, FT csp027
#                                       dec.lr5e-4.S16384/best.lncrna.fp32.pt (as extended_fig_alphagenome_ft)
#   runs/m<MARGIN>.splicebert           SpliceBERT base vs lncRNA-FT as two loris_core checkpoint arms
#                                       (MODELS=splicebert, --splicebert-ckpt): base = mRNA (SpliceAI-GTEx)
#                                       seed 2020, FT = csp002 seed2020/best.pt; two site-centred
#                                       1,024-nt crops (±512 nt context; lab0 GPU, ~10 min)
#   runs/m<MARGIN>.sptransformer_ft     SpliceTransformer lncRNA-FT (MODELS=sptransformer_ft): csp026
#                                       frozen.lr3e-4/best.pt converted to the upstream layout by
#                                       scripts/convert_spt_ckpt.py (SPTFT_CKPT=<converted .pt>, required)
#   runs/m<MARGIN>.sptransformer_fullft SpliceTransformer lncRNA-FT, csp045 full FT lr 1e-4
#                                       (MODELS=sptransformer_fullft; full.lr1e-4/best.lncrna.pt,
#                                       converted the same way; the manuscript pair since 2026-11-03)
#   runs/m<MARGIN>.spliceai_series      SpliceAI-series handles (MODELS=spliceai_series; HANDLES as
#                                       run_local.sh) + genuine Pangolin at MARGIN=3 (as run_local.sh)
#   runs/m<MARGIN>.<CKPT_GROUP>         one raw SpliceAI checkpoint arm (MODELS=ckpt, --ckpt
#                                       "$CKPT_SPEC" = NAME=PATH; e.g. csp038 joint base / csp040
#                                       lncRNA-only seed 0, as extended_fig_{joint_base,lncRNA-only}/score_all.sh)
# Same scorer flags as the local SpliceAI-series runs (scripts/run_local.sh). A smoke on
# smoke/manifest.smoke.margin<MARGIN>.tsv (m3: 3 shortest + 3 longest exons; m20: the same 6
# + 5 margin-flush exons) runs first so an OOM on the ~5 kb exons fails the job within
# minutes (set SMOKE=0 to skip it). Saved predictions are never overwritten (a run
# whose parquet exists is skipped). Analysis runs here (pure polars); plots are made locally
# after `rsync randi:.../canonical-cohort/runs/ ./runs/`.
#
# Usage (randi, from canonical-cohort/):
#   sbatch -p gpuq --qos=nonpreemptible --gres=gpu:1 --cpus-per-gpu=4 --mem 64G -t 04:00:00 \
#       -J csh010 -o runs/csh010.%j.slurm.out --wrap 'bash scripts/run_csh010_randi.sh'
#   (figure margin: --export=ALL,MARGIN=20,SMOKE=0)
#   csh012 (both ±1 shifts, 20 reps): --export=ALL,MARGIN=20,NSHUF=20,RUNS=csh012.both_shifts
#   SpliceAI2 (A100 pinned, ~2 h): -p gpuq --gres=gpu:nvidia_a100-pcie-40gb:1 -t 06:00:00 \
#       --export=ALL,MARGIN=20,SMOKE=0,MODELS=spliceai2
# Env knobs: MARGIN=3 NSHUF=5 SEED=0 DEVICE=cuda AG_LENGTH=16384 AG_MB=8 SMOKE=1 SPT_PY=... AG_PY=...
#            MODELS="sptransformer alphagenome" (or spliceai2) SAI2_PY SAI2_ROOT SAI2_CKPT SAI2_MB=8
#            RUNS=runs (root of the run dirs)  PANG_PY  ANALYZE_PY (analyze_shuffle.py python)
#            SCORE_EXTRA= (extra scorer args) ANALYZE_LEVEL=mean (analyze_shuffle --level)
#   csh013 (stop-free orders): SCORE_EXTRA="--perm-table csh013.stop_free/perms.tsv.gz" \
#       ANALYZE_LEVEL=member sbatch ... --export=ALL,MARGIN=20,NSHUF=20,RUNS=csh013.stop_free,MODELS=<m>
#   csh015 (stop-free, plain span; run_csh015_perms.sh): MANIFEST=csh015.stopfree_plain/manifest.margin20.plain.tsv \
#       SCORE_EXTRA="--no-frame --perm-table csh015.stopfree_plain/perms.tsv.gz" ANALYZE_LEVEL=member \
#       sbatch ... --export=ALL,MARGIN=20,NSHUF=10,SMOKE=0,RUNS=csh015.stopfree_plain,MODELS=<m>
#   MANIFEST= (full-run manifest; default manifests/manifest.margin<MARGIN>.tsv; the smoke keeps its own)
#   AGFT_PY AGFT_BASE AGFT_FT (MODELS=alphagenome_ft; the base AG weights come from $ALPHAGENOME_WEIGHTS,
#       default $AG_WEIGHTS)
#   SB_PY SB_BASE SB_FT SB_FT_NAME SB_MB=64 (MODELS=splicebert; torch env with transformers;
#       csp040 SpliceBERT-LORIS: SB_FT=<csp040 ckpt_flank0 seed2020> SB_FT_NAME=splicebert.mlm-mrna-lncrna-ft.seed2020)
#   HANDLES (MODELS=spliceai_series)  CKPT_SPEC CKPT_GROUP (MODELS=ckpt)
#   csh017 (p3nt: margin 3, leftover held in place; run_csh015_perms.sh MARGIN=3 ANCHOR_SPLIT=1):
#       MANIFEST=csh017.stopfree_plain_p3nt/manifest.margin3.plain.tsv SCORE_EXTRA="--no-frame
#       --perm-table csh017.stopfree_plain_p3nt/perms.tsv.gz" ANALYZE_LEVEL=member
#       --export=ALL,MARGIN=3,NSHUF=10,SMOKE=0,RUNS=csh017.stopfree_plain_p3nt,MODELS=<m> (README there)
set -euo pipefail

HERE="$PWD"                                                    # canonical-cohort/ (run from there)
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"                      # analysis repo: data inputs only
LORIS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # this repo (release copy)
SKILL="$LORIS_REPO/shuffle_test/scripts"                       # = the skill's scripts/

SPT_PY="${SPT_PY:-$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python}"
AG_PY="${AG_PY:-$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python}"
# third-party clones come from the environment (as run: SPT_ROOT = misc/splice_model_bench/tools/
# SpliceTransformer, AG_ROOT / SAI2_ROOT = randi clones, PANGOLIN_ROOT = <analysis repo>/related-works/Pangolin)
SPT_ROOT="${SPT_ROOT:-}"
AG_ROOT="${AG_ROOT:-}"
PANGOLIN_ROOT="${PANGOLIN_ROOT:-}"
AG_WEIGHTS="${AG_WEIGHTS:-${AG_ROOT:+$AG_ROOT/weights/model_all_folds.safetensors}}"
AG_LENGTH="${AG_LENGTH:-16384}"; AG_MB="${AG_MB:-8}"
# SpliceAI2 defaults as analysis/shuffle-test/spliceai2/scripts/run_sai2_randi.sh (csh009);
# one weight (m01): the figures use one weight per model
SAI2_PY="${SAI2_PY:-$HOME/opt/miniforge3.202511/envs/torch/bin/python}"   # torch 2.8 + lightning
SAI2_ROOT="${SAI2_ROOT:-${SPLICEAI2_ROOT:-}}"
SAI2_CKPT="${SAI2_CKPT:-/gpfs/data/mchen-lab/kenchen/Documents/SpliceAI2_models/spliceai2_multispecies_13M_01/model.ckpt}"
SAI2_MB="${SAI2_MB:-8}"
PANG_PY="${PANG_PY:-$HOME/opt/miniforge3.202511/envs/torch/bin/python}"  # genuine Pangolin (torch only)
# AlphaGenome checkpoint pair (MODELS=alphagenome_ft): torch env with alphagenome_pytorch (lab0 default)
AGFT_PY="${AGFT_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
AGFT_BASE="${AGFT_BASE:-$REPO_ROOT/analysis/alphagenome_ft/init/ag.head.S16384.F4096.fp32.init.pt}"
AGFT_FT="${AGFT_FT:-$REPO_ROOT/analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384/best.lncrna.fp32.pt}"
# SpliceBERT checkpoint pair (MODELS=splicebert): one weight per model (seed 2020 each)
SB_PY="${SB_PY:-$HOME/opt/miniforge3/envs/torch/bin/python}"
SB_BASE="${SB_BASE:-$REPO_ROOT/analysis/splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt}"
SB_FT="${SB_FT:-$REPO_ROOT/analysis/splicebert_ft/csp002.splicebert_lncRNA_FT/seed2020/best.pt}"
SB_FT_NAME="${SB_FT_NAME:-splicebert.lncrna.seed2020}"     # member name of the SB_FT weight
SB_MB="${SB_MB:-64}"
# SpliceAI-series handles (MODELS=spliceai_series; run_local.sh's default) and a raw --ckpt arm
HANDLES="${HANDLES:-spliceai.base.m1,spliceai.mrna.m1,spliceai.lncrna.m1,pangolin.mrna.r1t0,pangolin.lncrna.r1t0}"
CKPT_SPEC="${CKPT_SPEC:-}"; CKPT_GROUP="${CKPT_GROUP:-}"      # MODELS=ckpt: NAME=PATH, run-dir group
SPTFT_CKPT="${SPTFT_CKPT:-}"   # MODELS=sptransformer_ft / _fullft: converted csp026 / csp045 checkpoint (no default)
export ALPHAGENOME_WEIGHTS="${ALPHAGENOME_WEIGHTS:-$AG_WEIGHTS}"   # base reload of the checkpoints
MODELS="${MODELS:-sptransformer alphagenome}"
GENOME_H5="${GENOME_H5:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"
ORF_H5="${ORF_H5:-$HOME/Documents/cisplice/cisplice-data/data/ORF/gencode.v50lift37.ORF.GRCh37.h5}"
NSHUF="${NSHUF:-5}"; SEED="${SEED:-0}"; DEVICE="${DEVICE:-cuda}"; SMOKE="${SMOKE:-1}"
MARGIN="${MARGIN:-3}"
RUNS="${RUNS:-runs}"                                         # root of the run dirs
SCORE_EXTRA="${SCORE_EXTRA:-}"                               # appended to the scorer (word-split)
ANALYZE_LEVEL="${ANALYZE_LEVEL:-mean}"                       # mean | member (deltas per weight)
ANALYZE_PY="${ANALYZE_PY:-}"           # analyze_shuffle.py python (default: the model's; it needs
                                       # polars >= 1, which the splicetransformer env lacks)
MANIFEST="${MANIFEST:-manifests/manifest.margin$MARGIN.tsv}"  # full-run manifest
SMOKE_MANIFEST="smoke/manifest.smoke.margin$MARGIN.tsv"
if [ "$SMOKE" = "1" ] && [ ! -e "$HERE/$SMOKE_MANIFEST" ]; then
    echo "no smoke manifest $SMOKE_MANIFEST; set SMOKE=0 for MARGIN=$MARGIN" >&2; exit 1
fi

cd "$HERE"
export PYTHONPATH="$LORIS_REPO${PYTHONPATH:+:$PYTHONPATH}"    # so `import loris_core._io._genome` resolves (vendored)
TS="$(date +%Y%m%d_%H%M%S)"
echo "=== csh010 randi @ $TS host=$(hostname) job=${SLURM_JOB_ID:-none} cwd=$(pwd) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# score_run <model> <manifest> <run_dir>: score + analyze one model into <run_dir>.
score_run() {
    local model="$1" manifest="$2" run="$3" t0=$SECONDS py args
    case "$model" in
    sptransformer)
        py="$SPT_PY"; args=(--sptransformer sptransformer --sptransformer-root "$SPT_ROOT") ;;
    sptransformer_ft)  # SpliceTransformer lncRNA-FT (csp026 frozen, lr 3e-4), upstream-layout ckpt
        [ -n "$SPTFT_CKPT" ] || { echo "MODELS=sptransformer_ft needs SPTFT_CKPT" >&2; return 1; }
        py="$SPT_PY"; args=(--sptransformer sptransformer.lncrna.frozenFT.lr3e-4
                            --sptransformer-root "$SPT_ROOT" --sptransformer-ckpt "$SPTFT_CKPT") ;;
    sptransformer_fullft)  # SpliceTransformer lncRNA-FT (csp045 full, lr 1e-4), upstream-layout ckpt
        [ -n "$SPTFT_CKPT" ] || { echo "MODELS=sptransformer_fullft needs SPTFT_CKPT" >&2; return 1; }
        py="$SPT_PY"; args=(--sptransformer sptransformer.lncrna.fullFT.lr1e-4
                            --sptransformer-root "$SPT_ROOT" --sptransformer-ckpt "$SPTFT_CKPT") ;;
    alphagenome)
        py="$AG_PY"; args=(--alphagenome "alphagenome.S$AG_LENGTH" --alphagenome-root "$AG_ROOT"
                           --alphagenome-weights "$AG_WEIGHTS" --alphagenome-length "$AG_LENGTH"
                           --alphagenome-micro-batch "$AG_MB") ;;
    spliceai2)  # one checkpoint -> member spliceai2.base.m01 (the adapter drops the .ens)
        py="$SAI2_PY"; args=(--spliceai2 spliceai2.base.ens --spliceai2-root "$SAI2_ROOT"
                             --spliceai2-ckpt "$SAI2_CKPT" --spliceai2-micro-batch "$SAI2_MB") ;;
    pangolin)   # genuine published Pangolin: 12 nets from $PANGOLIN_ROOT
        py="$PANG_PY"; args=(--pangolin-orig pangolin.base.ens --pangolin-root "$PANGOLIN_ROOT") ;;
    alphagenome_ft)  # AlphaGenome base vs lncRNA-FT, loris_core checkpoints (S = 16384)
        py="$AGFT_PY"; args=(--ag-ckpt "alphagenome.base.S16384=$AGFT_BASE"
                             --ag-ckpt "alphagenome.lncrna.S16384=$AGFT_FT"
                             --alphagenome-micro-batch "$AG_MB") ;;
    splicebert)  # SpliceBERT base (mRNA, GTEx) vs lncRNA-FT, loris_core checkpoints (1,024-nt crops)
        py="$SB_PY"; args=(--splicebert-ckpt "splicebert.base.gtex2020=$SB_BASE"
                           --splicebert-ckpt "$SB_FT_NAME=$SB_FT"
                           --splicebert-micro-batch "$SB_MB") ;;
    spliceai_series)  # SpliceAI-series handles (torch env) + genuine Pangolin at margin 3 (run_local.sh)
        py="$PANG_PY"; args=(--handle "$HANDLES")
        [ "$MARGIN" = "3" ] && args+=(--pangolin-orig pangolin.base.ens
                                      --pangolin-root "$PANGOLIN_ROOT") ;;
    ckpt)  # one raw SpliceAI checkpoint arm, NAME=PATH (e.g. csp038 joint base, csp040 lncRNA-only)
        [ -n "$CKPT_SPEC" ] && [ -n "$CKPT_GROUP" ] \
            || { echo "MODELS=ckpt needs CKPT_SPEC=NAME=PATH and CKPT_GROUP" >&2; return 1; }
        py="$PANG_PY"; args=(--ckpt "$CKPT_SPEC") ;;
    *) echo "unknown model $model" >&2; return 1 ;;
    esac
    echo "=== csh010 run $run @ $(date -Iseconds) ==="
    echo "host=$(hostname) job=${SLURM_JOB_ID:-none} model=$model py=$py"
    echo "manifest=$manifest margin=$MARGIN nshuf=$NSHUF seed=$SEED device=$DEVICE"
    echo "genome_h5=$GENOME_H5"; echo "orf_h5=$ORF_H5"; echo "pythonpath=$PYTHONPATH"
    echo "score_extra=$SCORE_EXTRA analyze_level=$ANALYZE_LEVEL"

    echo; echo "--- score ---"
    "$py" "$SKILL/run_shuffle_test.py" "${args[@]}" \
        --manifest "$manifest" --margin "$MARGIN" \
        --genome-h5 "$GENOME_H5" --orf-h5 "$ORF_H5" \
        --codon-disrupt-offsets 1 -1 --n-shuffles "$NSHUF" --seed "$SEED" \
        --per-member --device "$DEVICE" \
        -o "$run/tracks/shuffle_scores.parquet" $SCORE_EXTRA

    echo; echo "--- analyze ---"
    "${ANALYZE_PY:-$py}" "$SKILL/analyze_shuffle.py" \
        --scores "$run/tracks/shuffle_scores.parquet" --out-dir "$run/metrics" --level "$ANALYZE_LEVEL"
    echo "=== $run done in $((SECONDS - t0)) s ==="
}

for MODEL in $MODELS; do
    case "$MODEL" in
        alphagenome) SUFFIX="alphagenome_S$AG_LENGTH" ;;
        alphagenome_ft) SUFFIX="alphagenome_ft_S16384" ;;
        spliceai2)   SUFFIX="spliceai2_base" ;;
        pangolin)    SUFFIX="pangolin_base" ;;
        ckpt)        SUFFIX="$CKPT_GROUP" ;;
        *)           SUFFIX="$MODEL" ;;
    esac
    if [ "$SMOKE" = "1" ]; then
        RUN="smoke/randi.m$MARGIN.$SUFFIX.$TS"; mkdir -p "$RUN"
        score_run "$MODEL" "$SMOKE_MANIFEST" "$RUN" 2>&1 | tee -a "$RUN/run.$TS.log"
    fi
    RUN="$RUNS/m$MARGIN.$SUFFIX"
    if [ -e "$RUN/tracks/shuffle_scores.parquet" ]; then
        echo "skip $RUN (parquet exists)"; continue
    fi
    mkdir -p "$RUN"
    score_run "$MODEL" "$MANIFEST" "$RUN" 2>&1 | tee -a "$RUN/run.$TS.log"
done
echo "=== csh010 randi done @ $(date -Iseconds) ==="
