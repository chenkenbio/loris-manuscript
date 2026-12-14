#!/usr/bin/env bash
# hypothesis-2 -- mint the 5 from-scratch SpliceAI inits (one per seed).
#
# Every arm (a/b/c/d) of a given seed warm-starts from the SAME random init, so the
# only difference between arms is the training data / adversary. Seeds get DIFFERENT
# inits (independent replicates). Seed 0 REUSES the hyp001 init verbatim (so hyp2 s0
# and hyp001 share initialization); seeds 1-4 are minted here with make_scratch_init.py.
#
# Run locally in the torch env (needs loris_core + torch):
#   bash finetune/control_joint_training/make_seed_inits.sh
#
# Writes: dev/hypothesis-2/data/spliceai.scratch.init.s{0..4}.pt
set -euo pipefail

# code = this repository; the inits stay in the analysis tree WORK_DIR
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "$HERE/../.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/Documents/cisplice/cisplice}"
PYT="${PYT:-$HOME/opt/miniforge3/envs/torch/bin/python}"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"

DATA="$WORK_DIR/dev/hypothesis-2/data"
HYP1_INIT="$WORK_DIR/dev/hopothesis-1/data/spliceai.scratch.init.pt"
mkdir -p "$DATA"

# seed 0: reuse the hyp001 init verbatim
S0="$DATA/spliceai.scratch.init.s0.pt"
if [[ ! -f "$S0" ]]; then
    [[ -f "$HYP1_INIT" ]] || { echo "missing hyp001 init $HYP1_INIT"; exit 2; }
    cp "$HYP1_INIT" "$S0"
    echo "seed 0: copied hyp001 init -> $S0"
else
    echo "seed 0: exists -> $S0"
fi

# seeds 1-4: mint fresh random inits (byte-reproducible from the seed)
for s in 1 2 3 4; do
    OUT="$DATA/spliceai.scratch.init.s${s}.pt"
    if [[ -f "$OUT" ]]; then echo "seed $s: exists -> $OUT"; continue; fi
    echo "seed $s: minting -> $OUT"
    "$PYT" "$HERE/make_scratch_init.py" --out "$OUT" --seed "$s"
done

echo "=== all seed inits ==="
ls -la "$DATA"/spliceai.scratch.init.s*.pt
