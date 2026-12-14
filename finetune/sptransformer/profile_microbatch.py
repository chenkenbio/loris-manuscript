#!/usr/bin/env python3
r"""Profile one (init checkpoint, micro-batch) training step for csp026.

Times the GPU side of a ``loris_core.train.finetune`` micro-step on random one-hot input
at the native SpT geometry (``L = 9000`` -> ``W = 1000``): train-mode forward under
autocast, cross-entropy on the ``(B, W, 3)`` logits, backward, AdamW step. Data loading
is excluded (the on-the-fly BED path is measured by the smoke runs instead).

Appends one row to ``--out-tsv``: ``host, gpu, arm, micro_batch, amp, windows_per_s,
peak_vram_mb, status`` (``status = oom`` when the micro-batch does not fit). Run one
micro-batch per process (bash loop) so an OOM cannot poison the next measurement.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import socket
import time
from pathlib import Path

import torch
import torch.nn as nn

from loris_core.train.finetune import build_model_from_init

logger = logging.getLogger("profile_microbatch")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--arm", required=True, help="label for the TSV row")
    p.add_argument("--micro-batch", type=int, required=True)
    p.add_argument("--window", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--amp-dtype", choices=["bfloat16", "none"], default="none")
    p.add_argument("--out-tsv", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device("cuda")
    model, _ = build_model_from_init(args.init_ckpt, device)
    use_amp = args.amp_dtype != "none"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    length = args.window + 2 * model.flanking_size
    b = args.micro_batch
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (b, length), device=device), 4)
    x = x.permute(0, 2, 1).float().contiguous()
    y = torch.randint(0, 3, (b * args.window,), device=device)

    def step() -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).logits
            loss = crit(logits.reshape(-1, 3), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats(device)
    status, wps = "ok", float("nan")
    try:
        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()
        wps = args.steps * b / (time.time() - t0)
    except torch.OutOfMemoryError:
        status = "oom"
    peak = torch.cuda.max_memory_allocated(device) / 1024 ** 2

    out = Path(args.out_tsv)
    new = not out.exists()
    with out.open("a") as fh:
        if new:
            fh.write("host\tgpu\tarm\tmicro_batch\tamp\twindows_per_s\tpeak_vram_mb\tstatus\n")
        fh.write(f"{socket.gethostname()}\t{torch.cuda.get_device_name(device)}\t{args.arm}\t{b}\t"
                 f"{args.amp_dtype}\t{wps:.2f}\t{peak:.0f}\t{status}\n")
    logger.info("arm=%s micro=%d amp=%s -> %.2f windows/s, peak %.0f MB (%s)",
                args.arm, b, args.amp_dtype, wps, peak, status)


if __name__ == "__main__":
    main()
