"""Numerical equivalence between the exported ONNX graphs and PyTorch.

An export is only useful if it computes the same thing. These tests hold it to
a tight standard rather than a comfortable one, because the export involves no
quantisation, no fusion that changes arithmetic, and no approximation: under
``no_grad`` the straight-through routing collapses to a hard one-hot, so the
graph should agree with PyTorch to floating-point noise.

What is checked:

* ``logits``, ``soft_weights`` and ``comm_cost`` agree to float32 precision:
  ``rtol=1e-5`` with ``atol=1e-6``. An earlier draft of this file demanded
  ``atol=1e-6, rtol=0`` and failed on logits of magnitude ~18 by 1.9e-6 — a
  relative error near 1e-7, which is the float32 rounding floor rather than a
  defect. The tests report the worst deviation they observe, so the real
  agreement level is visible instead of merely bounded.
* The **routing decision** agrees exactly. A near-tie in the gate could in
  principle flip ``argmax`` between the two runtimes while the logits still
  look close, and a flipped route is a different expert, not a rounding
  difference. Equality of argmax is asserted separately for that reason.
* Agreement holds across the whole channel-quality range, including the
  endpoints 0.0 and 1.0 where ``comm_cost`` is zero by construction.
* The dynamic batch axis works at sizes the export never saw.

The decoy arm's gate draws its noise from a ``torch.Generator`` on the module,
so its ONNX graph takes that scalar as an explicit input instead. The test
feeds the same noise to both sides, which is what makes the comparison
meaningful rather than a comparison of two different random draws.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

onnxruntime = pytest.importorskip("onnxruntime", reason="onnxruntime not installed")

from camoe import data  # noqa: E402
from camoe.model import ChannelAwareMoE  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO / "checkpoints"
ONNX_DIR = Path(__import__("os").environ.get("CAMOE_ONNX_DIR", REPO / "onnx"))
ARMS = ("channel", "blind", "decoy")

ATOL = 1e-6
RTOL = 1e-5


def _pairs():
    found = []
    for arm in ARMS:
        ckpt = CKPT_DIR / f"camoe_{arm}_seed0.pt"
        onnx = ONNX_DIR / f"camoe_{arm}_seed0.onnx"
        if ckpt.is_file() and onnx.is_file():
            found.append((arm, ckpt, onnx))
    return found


pytestmark = pytest.mark.skipif(
    not _pairs(),
    reason="no checkpoint/ONNX pairs; run scripts/train_and_save.py then "
           "scripts/export_onnx.py --all-from checkpoints",
)


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    """Worst relative deviation, with a floor so near-zeros do not blow up."""
    denom = np.maximum(np.abs(b), 1e-3)
    return float(np.max(np.abs(a - b) / denom))


def _load_torch(ckpt: Path) -> ChannelAwareMoE:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = ChannelAwareMoE(**ck["arm_kwargs"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def _run_both(arm, ckpt, onnx_path, X, ch):
    """Return (torch_outputs, onnx_outputs) as numpy, fed identical inputs."""
    model = _load_torch(ckpt)
    sess = onnxruntime.InferenceSession(str(onnx_path),
                                        providers=["CPUExecutionProvider"])
    feed = {"features": X.numpy().astype(np.float32),
            "channel_quality": ch.numpy().astype(np.float32)}

    if arm == "decoy":
        # The ONNX graph takes the noise explicitly. Draw it once, hand the
        # same values to both sides, and bypass the module's generator on the
        # PyTorch side so the two are comparable at all.
        gen = torch.Generator().manual_seed(4242)
        noise = torch.rand(ch.shape, generator=gen, dtype=ch.dtype)
        feed["decoy_noise"] = noise.numpy().astype(np.float32)

        with torch.no_grad():
            gate_logits = model.gate.net(torch.cat([X, noise], dim=-1))
            soft = torch.nn.functional.softmax(gate_logits, dim=-1)
            hard = torch.nn.functional.one_hot(
                gate_logits.argmax(dim=-1), model.n_routes).float()
            route_logits = model.route_outputs(X)
            logits = torch.einsum("br,brc->bc", hard, route_logits)
            from camoe.model import TX_COST
            comm = (hard * model.route_is_remote).sum(-1) * (1.0 - ch.squeeze(-1)) * TX_COST
        t_out = (logits.numpy(), soft.numpy(), comm.numpy())
    else:
        with torch.no_grad():
            logits, soft, comm = model(X, ch)
        t_out = (logits.numpy(), soft.numpy(), comm.numpy())

    o_out = sess.run(["logits", "soft_weights", "comm_cost"], feed)
    return t_out, o_out


@pytest.mark.parametrize("arm,ckpt,onnx_path", _pairs(), ids=lambda v: str(v)[:24])
def test_outputs_agree(arm, ckpt, onnx_path):
    X, _ = data.make_clusters(n_per_cluster=50, n_clusters=4, seed=321)
    ch = data.sample_channel(len(X), seed=321).reshape(-1, 1)
    (t_log, t_soft, t_comm), (o_log, o_soft, o_comm) = _run_both(
        arm, ckpt, onnx_path, X, ch)

    worst = max(_max_rel(o_log, t_log), _max_rel(o_soft, t_soft),
                _max_rel(o_comm, t_comm))
    print(f"  {arm}: worst relative deviation {worst:.2e}")
    np.testing.assert_allclose(o_log, t_log, atol=ATOL, rtol=RTOL,
                               err_msg=f"{arm}: logits diverge")
    np.testing.assert_allclose(o_soft, t_soft, atol=ATOL, rtol=RTOL,
                               err_msg=f"{arm}: gate weights diverge")
    np.testing.assert_allclose(o_comm, t_comm, atol=ATOL, rtol=RTOL,
                               err_msg=f"{arm}: comm_cost diverges")


@pytest.mark.parametrize("arm,ckpt,onnx_path", _pairs(), ids=lambda v: str(v)[:24])
def test_routing_decision_agrees_exactly(arm, ckpt, onnx_path):
    """A flipped route is a different expert, not a rounding difference."""
    X, _ = data.make_clusters(n_per_cluster=50, n_clusters=4, seed=321)
    ch = data.sample_channel(len(X), seed=321).reshape(-1, 1)
    (_, t_soft, _), (_, o_soft, _) = _run_both(arm, ckpt, onnx_path, X, ch)
    assert np.array_equal(o_soft.argmax(-1), t_soft.argmax(-1)), (
        f"{arm}: ONNX and PyTorch chose different routes for "
        f"{int((o_soft.argmax(-1) != t_soft.argmax(-1)).sum())} of {len(X)} samples"
    )


@pytest.mark.parametrize("arm,ckpt,onnx_path", _pairs(), ids=lambda v: str(v)[:24])
@pytest.mark.parametrize("c", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_agreement_across_the_channel_range(arm, ckpt, onnx_path, c):
    """Including the endpoints, where comm_cost is zero by construction."""
    X, _ = data.make_clusters(n_per_cluster=25, n_clusters=4, seed=77)
    ch = torch.full((len(X), 1), float(c))
    (t_log, _, t_comm), (o_log, _, o_comm) = _run_both(arm, ckpt, onnx_path, X, ch)
    np.testing.assert_allclose(o_log, t_log, atol=ATOL, rtol=RTOL,
                               err_msg=f"{arm} at c={c}: logits diverge")
    np.testing.assert_allclose(o_comm, t_comm, atol=ATOL, rtol=RTOL,
                               err_msg=f"{arm} at c={c}: comm_cost diverges")
    if c == 1.0:
        assert np.allclose(o_comm, 0.0, atol=ATOL), (
            "comm_cost must vanish at c=1: it carries a (1 - channel) factor"
        )


@pytest.mark.parametrize("arm,ckpt,onnx_path", _pairs(), ids=lambda v: str(v)[:24])
@pytest.mark.parametrize("batch", [1, 3, 101])
def test_dynamic_batch_axis(arm, ckpt, onnx_path, batch):
    """Batch sizes the export never saw, including 1 and a non-round number."""
    torch.manual_seed(5)
    X = torch.randn(batch, 2)
    ch = torch.rand(batch, 1)
    (t_log, _, _), (o_log, _, _) = _run_both(arm, ckpt, onnx_path, X, ch)
    assert o_log.shape == (batch, t_log.shape[1])
    np.testing.assert_allclose(o_log, t_log, atol=ATOL, rtol=RTOL,
                               err_msg=f"{arm} at batch={batch}: logits diverge")


def test_decoy_graph_declares_its_noise_input():
    """The decoy export must expose the scalar rather than freeze a draw."""
    pairs = {a: p for a, _, p in _pairs()}
    if "decoy" not in pairs:
        pytest.skip("decoy export not present")
    sess = onnxruntime.InferenceSession(str(pairs["decoy"]),
                                        providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    assert "decoy_noise" in names, (
        "the decoy graph must take its noise as an input; a frozen draw would "
        f"misrepresent the arm. Inputs: {names}"
    )
