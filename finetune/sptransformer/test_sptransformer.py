"""Unit tests for :mod:`loris_core.models.sptransformer` (csp026 SpliceTransformer adapter).

Fast checks run on a tiny random-init config (``context_len=100``, ``max_seq_len=256``,
1 attention layer; the two CNN encoders keep their fixed 128/64 widths):

* class permutation: ``.logits`` = SpT's ``{none, acceptor, donor}`` reordered to
  ``{none, donor, acceptor}``, channel-last;
* ``frozen``: encoder params get no gradient, BatchNorm running stats do not move in a
  train-mode forward;
* ``full``: encoder params get gradients, BatchNorm running stats still do not move;
* ``save_checkpoint`` -> ``load_model`` round trip reproduces the outputs;
* ``lora`` (csp045): starts at the base logits; trainable = LoRA ``A`` / ``B`` + splice head
  only (40 wrapped Linears, 279,299 params at rank 8 on the default architecture); only
  those get gradients; round trip with non-zero adapters.

Real-weight checks (skipped unless ``$SPT_ROOT`` points to an upstream SpliceTransformer
clone with the published checkpoint): native-geometry shape ``(B, 4, 9000) -> (B, 1000, 3)``,
logits equal to the probe adapter
(``shuffle_test/scripts/sptransformer_adapter.py``),
which runs the unmodified upstream ``model/model.py`` (fp32, TF32 off, max abs diff
<= 1e-5), and the published model with LoRA added gives the published logits.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sinkhorn_transformer")
pytest.importorskip("axial_positional_embedding")

from loris_core.models.sptransformer import (
    SPT_TO_LORIS_CORE,
    LoRALinear,
    SpliceTransformerConfig,
    SpliceTransformerForSpliceSite,
)
from loris_core.train.checkpoint import load_model, save_checkpoint

REPO = Path(__file__).resolve().parents[2]
_SPT = os.environ.get("SPT_ROOT")                         # upstream SpliceTransformer clone
SPT_ROOT = Path(os.path.expandvars(os.path.expanduser(_SPT))) if _SPT else None
SPT_CKPT = SPT_ROOT / "model" / "weights" / "SpTransformer_pytorch.ckpt" if SPT_ROOT else None
ADAPTER = REPO / "shuffle_test" / "scripts" / "sptransformer_adapter.py"
needs_weights = pytest.mark.skipif(SPT_CKPT is None or not SPT_CKPT.exists(),
                                   reason=f"no SpT weights (SPT_ROOT={SPT_ROOT})")

TINY = dict(dim=16, context_len=100, max_seq_len=256, attn_depth=1)
TINY_W = 100
TINY_L = TINY_W + 2 * TINY["context_len"]   # 300
#: LoRA rank 8 on the default architecture: 8 layers x 5 Linears (278,528) + splice head (771)
N_LORA_DEFAULT = 279_299


def random_onehot(batch: int, length: int, seed: int = 0) -> torch.Tensor:
    """Random ACGT one-hot ``(batch, 4, length)`` float32."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 4, (batch, length), generator=g)
    return torch.nn.functional.one_hot(idx, 4).permute(0, 2, 1).float()


def tiny_model(freeze_encoder: bool, seed: int = 0, lora_rank: int = 0) -> SpliceTransformerForSpliceSite:
    """Random-init tiny model."""
    torch.manual_seed(seed)
    return SpliceTransformerForSpliceSite(SpliceTransformerConfig(**TINY, freeze_encoder=freeze_encoder,
                                                                  lora_rank=lora_rank))


def bn_buffers(model: SpliceTransformerForSpliceSite) -> dict[str, torch.Tensor]:
    """Snapshot of the encoders' BatchNorm running stats."""
    return {k: v.clone() for k, v in model.net.encoder.state_dict().items()
            if "running_" in k or "num_batches_tracked" in k}


def train_step(model: SpliceTransformerForSpliceSite) -> None:
    """One train-mode forward + backward on random data."""
    model.train()
    x = random_onehot(2, TINY_L, seed=1)
    out = model(x)
    loss = out.logits.square().mean() + out.usage_logits.square().mean()
    loss.backward()


def test_shapes_and_class_permutation():
    model = tiny_model(freeze_encoder=True).eval()
    x = random_onehot(2, TINY_L)
    with torch.no_grad():
        out = model(x)
        raw = model.net(x)                                  # (B, 3 + 15, W) native order
    assert out.logits.shape == (2, TINY_W, 3)
    assert out.usage_logits.shape == (2, TINY_W, 15)
    assert model.flanking_size == TINY["context_len"]
    assert SPT_TO_LORIS_CORE == [0, 2, 1]
    torch.testing.assert_close(out.logits[..., 0], raw[:, 0])   # none
    torch.testing.assert_close(out.logits[..., 1], raw[:, 2])   # donor    <- SpT channel 2
    torch.testing.assert_close(out.logits[..., 2], raw[:, 1])   # acceptor <- SpT channel 1
    torch.testing.assert_close(out.usage_logits, raw[:, 3:].transpose(1, 2))


def test_train_mode_keeps_encoder_eval():
    model = tiny_model(freeze_encoder=False)
    assert not model.net.encoder.training                  # already at construction
    model.train()
    assert model.training and model.net.attn.training
    assert not any(m.training for m in model.net.encoder.modules())
    model.eval()
    assert not model.training


def test_frozen_encoder_no_grad_and_bn_stable():
    model = tiny_model(freeze_encoder=True)
    before = bn_buffers(model)
    train_step(model)
    for name, p in model.net.encoder.named_parameters():
        assert not p.requires_grad, name
        assert p.grad is None, name
    assert model.net.conv2.weight.grad is not None
    assert model.net.attn.norm.weight.grad is not None
    for k, v in bn_buffers(model).items():
        assert torch.equal(v, before[k]), k


def test_full_encoder_gets_grad_and_bn_stable():
    model = tiny_model(freeze_encoder=False)
    before = bn_buffers(model)
    train_step(model)
    for enc in model.net.encoder:
        g = enc.resblocks[0].conv1.weight.grad
        assert g is not None and g.abs().sum() > 0
        assert enc.resblocks[-1].bn2.weight.grad is not None  # BN affine params still train
    for k, v in bn_buffers(model).items():
        assert torch.equal(v, before[k]), k


@pytest.mark.parametrize("freeze_encoder", [True, False])
def test_checkpoint_roundtrip(tmp_path, freeze_encoder):
    model = tiny_model(freeze_encoder=freeze_encoder).eval()
    path = tmp_path / "spt.pt"
    save_checkpoint(path, model, meta={"note": "test"})
    reloaded = load_model(path)
    assert isinstance(reloaded, SpliceTransformerForSpliceSite)
    assert reloaded.config == model.config
    assert all(p.requires_grad != freeze_encoder for p in reloaded.net.encoder.parameters())
    x = random_onehot(2, TINY_L, seed=3)
    with torch.no_grad():
        a, b = model(x), reloaded(x)
    assert torch.equal(a.logits, b.logits)
    assert torch.equal(a.usage_logits, b.usage_logits)


def test_lora_init_equals_base():
    base = tiny_model(freeze_encoder=True).eval()
    lora = tiny_model(freeze_encoder=True, lora_rank=4).eval()      # same seed -> same base weights
    x = random_onehot(2, TINY_L, seed=4)
    with torch.no_grad():
        assert torch.equal(lora(x).logits, base(x).logits)


def test_lora_trainable_set_and_count():
    model = SpliceTransformerForSpliceSite(SpliceTransformerConfig(lora_rank=8))   # default architecture
    head = {"net.splice.weight", "net.splice.bias"}
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert sum(isinstance(m, LoRALinear) for m in model.modules()) == 40
    assert head <= trainable
    assert all(n in head or n.endswith((".lora_A", ".lora_B")) for n in trainable)
    assert len(trainable) == 2 * 40 + len(head)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == N_LORA_DEFAULT


def test_lora_grads_only_on_trainable_and_bn_stable():
    model = tiny_model(freeze_encoder=True, lora_rank=4)
    before = bn_buffers(model)
    train_step(model)
    for name, p in model.named_parameters():
        assert (p.grad is not None) == p.requires_grad, name
    for k, v in bn_buffers(model).items():
        assert torch.equal(v, before[k]), k


def test_lora_needs_frozen_encoder():
    with pytest.raises(ValueError, match="freeze_encoder"):
        tiny_model(freeze_encoder=False, lora_rank=4)


def test_lora_checkpoint_roundtrip(tmp_path):
    model = tiny_model(freeze_encoder=True, lora_rank=4).eval()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(std=0.1)                           # make the adapter path non-zero
    path = tmp_path / "spt.lora.pt"
    save_checkpoint(path, model, meta={"note": "test"})
    reloaded = load_model(path)
    assert reloaded.config == model.config
    assert ({n for n, p in reloaded.named_parameters() if p.requires_grad}
            == {n for n, p in model.named_parameters() if p.requires_grad})
    x = random_onehot(2, TINY_L, seed=6)
    with torch.no_grad():
        assert torch.equal(model(x).logits, reloaded(x).logits)


@pytest.mark.parametrize("device,dtype", [
    pytest.param("cpu", torch.bfloat16, id="cpu-bf16"),
    pytest.param("cuda", torch.float16, id="cuda-fp16", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="no CUDA")),
])
def test_forward_ignores_caller_autocast(device, dtype):
    # SpT cannot run under autocast (sinkhorn differentiable_topk dtype bug), so the
    # adapter forces fp32 itself; a caller's autocast (e.g. the MPRA scorer) is a no-op.
    model = tiny_model(freeze_encoder=True).to(device).eval()
    x = random_onehot(2, TINY_L, seed=5).to(device)
    with torch.no_grad():
        ref = model(x)
        with torch.autocast(device_type=device, dtype=dtype):
            got = model(x)
    assert got.logits.dtype == torch.float32
    assert torch.equal(got.logits, ref.logits)
    assert torch.equal(got.usage_logits, ref.usage_logits)


@pytest.fixture()
def fp32_strict():
    """Disable TF32 for the duration of a test (exact fp32 parity)."""
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


@needs_weights
def test_native_geometry_shape():
    model = SpliceTransformerForSpliceSite.from_pretrained_base(SPT_CKPT).eval()
    with torch.no_grad():
        out = model(random_onehot(2, 9000))
    assert out.logits.shape == (2, 1000, 3)
    assert out.usage_logits.shape == (2, 1000, 15)


@needs_weights
def test_lora_pretrained_equals_published():
    x = random_onehot(1, 9000, seed=8)
    with torch.no_grad():
        ref = SpliceTransformerForSpliceSite.from_pretrained_base(SPT_CKPT).eval()(x).logits
        got = SpliceTransformerForSpliceSite.from_pretrained_base(SPT_CKPT, lora_rank=8).eval()(x).logits
    assert torch.equal(got, ref)


@needs_weights
@pytest.mark.skipif(not ADAPTER.exists(), reason="probe adapter absent")
def test_matches_probe_adapter(fp32_strict):
    spec = importlib.util.spec_from_file_location("sptransformer_adapter", str(ADAPTER))
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (member,), _ = adapter.load_sptransformer_members("spt", SPT_ROOT, SPT_CKPT, device)
    ours = SpliceTransformerForSpliceSite.from_pretrained_base(SPT_CKPT).to(device).eval()

    x = random_onehot(1, 9000, seed=7).to(device)
    with torch.no_grad():
        ref = member.model(x)[:, :3]                         # upstream raw splice logits
        ref = ref[:, SPT_TO_LORIS_CORE].transpose(1, 2)        # (1, 1000, 3) loris_core order
        ref_prob = member(x).logits                          # adapter's softmax, permuted
        got = ours(x).logits
    assert (got - ref).abs().max().item() <= 1e-5
    assert (torch.softmax(got, -1) - ref_prob).abs().max().item() <= 1e-5
