"""Splice-site prediction models and warm-start helpers.

Exposes the vanilla :class:`~loris_core.models.spliceai.SpliceAI` token classifier
(the shared fine-tuning target for both the SpliceAI and Pangolin families) and the
state-dict remappers that warm-start it from published checkpoints. ``torch`` is
imported lazily only when these are used, so ``import loris_core`` stays light.
"""

from .adversarial import (
    AdversarialHead,
    AdversarialOutput,
    AdversarialSpliceAI,
    GradientReversal,
    GradientReversalLayer,
    ShallowAdversarialSpliceAI,
    lambda_schedule,
)
from .loris_core_conv2k import (
    LorisCoreConv2k,
    LorisCoreConv2kConfig,
    LorisCoreConv2kOutput,
)
from .loris_core_mobile2k import (
    LorisCoreMobile2k,
    LorisCoreMobile2kConfig,
    LorisCoreMobile2kOutput,
)
from .loris_core_v0 import LorisCoreV0, LorisCoreV0Config, LorisCoreV0Output
from .signal_aux import SignalAuxOutput, SignalAuxSpliceAI
from .spliceai import SpliceAI, SpliceAIConfig, SpliceAIOutput
from .splicebert import SpliceBERTConfig, SpliceBERTForSpliceSite, SpliceBERTOutput
from .sptransformer import (
    SpliceTransformerConfig,
    SpliceTransformerForSpliceSite,
    SpliceTransformerOutput,
)
from .warmstart import (
    load_pangolin_backbone,
    remap_pangolin_to_spliceai,
    remap_spliceai_official_to_vanilla,
)

__all__ = [
    "AdversarialHead",
    "AdversarialOutput",
    "AdversarialSpliceAI",
    "GradientReversal",
    "GradientReversalLayer",
    "ShallowAdversarialSpliceAI",
    "lambda_schedule",
    "LorisCoreConv2k",
    "LorisCoreConv2kConfig",
    "LorisCoreConv2kOutput",
    "LorisCoreMobile2k",
    "LorisCoreMobile2kConfig",
    "LorisCoreMobile2kOutput",
    "LorisCoreV0",
    "LorisCoreV0Config",
    "LorisCoreV0Output",
    "SignalAuxOutput",
    "SignalAuxSpliceAI",
    "SpliceAI",
    "SpliceAIConfig",
    "SpliceAIOutput",
    "SpliceBERTConfig",
    "SpliceBERTForSpliceSite",
    "SpliceBERTOutput",
    "SpliceTransformerConfig",
    "SpliceTransformerForSpliceSite",
    "SpliceTransformerOutput",
    "load_pangolin_backbone",
    "remap_pangolin_to_spliceai",
    "remap_spliceai_official_to_vanilla",
]
