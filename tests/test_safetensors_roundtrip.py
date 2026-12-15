"""The safetensors conversion must be lossless, and prove it rather than claim it.

This covers the format proposed in `scripts/to_safetensors.py` for a future
release. It does not touch v0.1.0: the published pickles, their checksums and
the pre-registered results stand as they are.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors", reason="safetensors not installed")
from safetensors.torch import load_file  # noqa: E402

from scripts.to_safetensors import convert, verify, weights_digest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CKPTS = sorted((REPO / "checkpoints").glob("camoe_*.pt"))

pytestmark = pytest.mark.skipif(
    not CKPTS, reason="no checkpoints; run scripts/train_and_save.py first")


@pytest.mark.parametrize("pt", CKPTS, ids=lambda p: p.stem)
def test_roundtrip_is_exact(pt, tmp_path):
    """Tensor-for-tensor equality, not allclose: a format change must lose nothing."""
    rec = convert(pt, tmp_path)
    ok, detail = verify(pt, tmp_path / rec["safetensors"])
    assert ok, f"{pt.name}: {detail}"


@pytest.mark.parametrize("pt", CKPTS, ids=lambda p: p.stem)
def test_digest_survives_the_conversion(pt, tmp_path):
    """The weights digest is the identity carried across formats."""
    rec = convert(pt, tmp_path)
    original = torch.load(pt, map_location="cpu", weights_only=False)["state_dict"]
    restored = load_file(str(tmp_path / rec["safetensors"]))
    assert weights_digest(restored) == weights_digest(original) == rec["weights_sha256_16"]


@pytest.mark.parametrize("pt", CKPTS, ids=lambda p: p.stem)
def test_header_reads_without_torch(pt, tmp_path):
    """The point of the format: no unpickling, and metadata readable on its own."""
    rec = convert(pt, tmp_path)
    raw = (tmp_path / rec["safetensors"]).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    assert header["__metadata__"]["weights_sha256_16"] == rec["weights_sha256_16"]
    assert len([k for k in header if k != "__metadata__"]) == 33

    sidecar = json.loads((tmp_path / rec["sidecar"]).read_text())
    assert "arm_kwargs" in sidecar and "eval" in sidecar
    assert sidecar["source_pickle"] == pt.name


@pytest.mark.parametrize("pt", CKPTS, ids=lambda p: p.stem)
def test_restored_weights_load_into_the_model(pt, tmp_path):
    """A format is only lossless if the model still accepts it."""
    from camoe.model import ChannelAwareMoE
    rec = convert(pt, tmp_path)
    sidecar = json.loads((tmp_path / rec["sidecar"]).read_text())
    model = ChannelAwareMoE(**sidecar["arm_kwargs"])
    model.load_state_dict(load_file(str(tmp_path / rec["safetensors"])))
    model.eval()
    with torch.no_grad():
        logits, soft, cost = model(torch.randn(4, 2), torch.rand(4, 1))
    assert logits.shape[0] == 4 and soft.shape == (4, model.n_routes)


def test_v0_1_0_pickles_are_not_modified(tmp_path):
    """The conversion writes elsewhere and leaves the release alone."""
    before = {p: p.read_bytes() for p in CKPTS}
    for p in CKPTS:
        convert(p, tmp_path)
    for p, blob in before.items():
        assert p.read_bytes() == blob, f"{p.name} was modified by the conversion"
