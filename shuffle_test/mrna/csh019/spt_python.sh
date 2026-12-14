#!/usr/bin/env bash
# SPT_PY for lab0 (run_lane.sh / run_control_exact.sh): the torch env python running
# spt_microbatch.py, which micro-batches SpliceTransformer forwards (SPT_MB, default 8) and then
# runs the scorer script ($1) unchanged. Called as "$SPT_PY" <run_shuffle_test.py> <args>.
exec "$HOME/opt/miniforge3/envs/torch/bin/python" "$(dirname "${BASH_SOURCE[0]}")/spt_microbatch.py" "$@"
