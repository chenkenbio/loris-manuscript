"""Run the shuffle scorer with SpliceTransformer forwards micro-batched (lab0 16 GB GPU).

``sptransformer_adapter.SpTransformerMember.forward`` scores an exon's 91 rows (original + 90
shuffles) in one fp32 forward, which needs > 16 GB (lab0 RTX 5070 Ti OOM; randi used A100 40 GB).
This wrapper splits that forward into chunks of ``SPT_MB`` rows (default 8: 16 peaked at 15.5
GB on a 191-nt exon, and the input grows with the exon, up to 12,988 nt) and concatenates the
outputs, then runs the unchanged scorer script given as the first argument with the rest of
the arguments (``runpy``, ``__main__``). The skill scorer and the csh010 driver stay read-only:
``spt_python.sh`` is passed as ``SPT_PY``. Rows are scored independently (eval mode, no
cross-row state), but SpliceTransformer's Sinkhorn sort-net picks buckets by a hard top-1
(``differentiable_topk``, ``non_permutative=True``), so float noise from a different batch size
or GPU can flip a bucket: exon 0 P differs by up to 0.018 between SPT_MB 8 and 16 (csh019
pre-flight), the same size as lab0 vs csh017's randi A100 (the weights are the same).

Usage: ``python spt_microbatch.py <run_shuffle_test.py> [scorer args ...]``

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import torch


def main() -> None:
    """Patch the SpT member forward, then run the scorer as ``__main__``."""
    script = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(script.parent))       # the scorer imports its sibling adapters
    import sptransformer_adapter as spt

    mb = int(os.environ.get("SPT_MB", "8"))
    forward = spt.SpTransformerMember.forward

    def chunked(self: torch.nn.Module, x: torch.Tensor) -> "spt._TrackOutput":
        """Forward ``x`` in chunks of ``mb`` rows; same ``(B, W, 3)`` output."""
        outs = [forward(self, x[i:i + mb]).logits for i in range(0, x.shape[0], mb)]
        return spt._TrackOutput(logits=torch.cat(outs, dim=0))

    spt.SpTransformerMember.forward = chunked
    print(f"spt_microbatch: SpTransformerMember.forward chunked by SPT_MB={mb}", flush=True)
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
