"""Fine-tuning stack for loris_core splice-site models.

Self-contained (no ``tsplice`` dependency): checkpoint I/O
(:mod:`loris_core.train.checkpoint`) and a minimal single-domain fine-tune loop
(:mod:`loris_core.train.finetune`). ``torch`` is imported lazily by the submodules.
"""
