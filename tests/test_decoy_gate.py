"""The decoy gate must be a valid capacity control, not a second channel gate.

If the decoy arm accidentally leaked channel information, or had a different
parameter count from the channel-aware gate, the ablation in
benchmarks/ablation_decoy.py would prove nothing. These tests pin both.
"""
import pytest
import torch

from camoe.experts import Gate
from camoe.model import ChannelAwareMoE


def _n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_decoy_and_channel_gates_have_identical_capacity():
    """Same input width, same parameter count — the control is like-for-like."""
    g_ch = Gate(channel_aware=True)
    g_dec = Gate(channel_aware=False, decoy_scalar=True)
    g_blind = Gate(channel_aware=False)
    assert _n_params(g_ch) == _n_params(g_dec), (
        "decoy gate must match the channel-aware gate in capacity, else the "
        "ablation confounds information with parameters"
    )
    assert _n_params(g_blind) < _n_params(g_ch), "blind gate should be smaller"


def test_decoy_output_does_not_depend_on_the_channel():
    """Feeding two very different channels must not systematically move the logits."""
    torch.manual_seed(0)
    g = Gate(channel_aware=False, decoy_scalar=True)
    x = torch.randn(4096, 2)
    torch.manual_seed(1)
    out_bad = g(x, torch.zeros(4096, 1))
    torch.manual_seed(1)
    out_good = g(x, torch.ones(4096, 1))
    # same RNG state -> same decoy draw -> byte-identical, proving the channel
    # argument is never read
    assert torch.equal(out_bad, out_good), "decoy gate is reading the channel"


def test_channel_gate_does_depend_on_the_channel():
    torch.manual_seed(0)
    g = Gate(channel_aware=True)
    x = torch.randn(256, 2)
    assert not torch.allclose(g(x, torch.zeros(256, 1)), g(x, torch.ones(256, 1)))


def test_cannot_request_both_modes():
    with pytest.raises(ValueError):
        Gate(channel_aware=True, decoy_scalar=True)


@pytest.mark.parametrize("kw", [
    dict(channel_aware=True), dict(channel_aware=False),
    dict(channel_aware=False, decoy_scalar=True),
])
def test_all_three_arms_run_end_to_end(kw):
    m = ChannelAwareMoE(**kw)
    x = torch.randn(32, 2)
    c = torch.rand(32, 1)
    logits, soft, cost = m(x, c)
    assert logits.shape == (32, 8)
    assert soft.shape == (32, m.n_routes)
    assert cost.shape == (32,)
    assert torch.all(cost >= 0)


def test_decoy_arm_still_pays_the_real_channel_cost():
    """The cost model must use the true channel even when the gate cannot see it."""
    m = ChannelAwareMoE(channel_aware=False, decoy_scalar=True)
    x = torch.randn(512, 2)
    _, _, cost_perfect = m(x, torch.ones(512, 1))
    assert torch.allclose(cost_perfect, torch.zeros_like(cost_perfect)), (
        "a perfect channel must be free regardless of what the gate sees"
    )
