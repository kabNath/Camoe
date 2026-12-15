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
    """Feeding two opposite channels must not change the logits at all.

    The decoy draw comes from the gate's own generator, so resetting it before
    each call fixes the noise; anything that then differs between the two calls
    could only have come from the channel argument. Byte-identical output
    proves that argument is never read.
    """
    torch.manual_seed(0)
    g = Gate(channel_aware=False, decoy_scalar=True)
    x = torch.randn(4096, 2)
    g.reset_decoy_rng()
    out_bad = g(x, torch.zeros(4096, 1))
    g.reset_decoy_rng()
    out_good = g(x, torch.ones(4096, 1))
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


def test_decoy_evaluation_is_reproducible():
    """hard_route must give the same answer twice: the arm's numbers are published.

    The decoy gate draws fresh noise on every forward pass, which is correct
    during training but made its *evaluation* depend on how many passes had
    preceded it. A reloaded checkpoint then failed to reproduce its own recorded
    accuracy (0.710677 stored, 0.709896 on reload).
    """
    m = ChannelAwareMoE(channel_aware=False, decoy_scalar=True)
    x = torch.randn(512, 2)
    c = torch.rand(512, 1)
    a = m.hard_route(x, c)[1]
    b = m.hard_route(x, c)[1]
    assert torch.equal(a, b), "decoy evaluation is not reproducible"
    # and it must stay reproducible after unrelated forward passes have advanced it
    m(torch.randn(64, 2), torch.rand(64, 1))
    assert torch.equal(m.hard_route(x, c)[1], a), (
        "evaluation depends on preceding forward passes")


def test_decoy_training_noise_is_still_fresh_each_step():
    """Resetting at evaluation must not freeze the noise during training."""
    m = ChannelAwareMoE(channel_aware=False, decoy_scalar=True)
    x = torch.randn(256, 2)
    c = torch.rand(256, 1)
    first = m(x, c)[1]
    second = m(x, c)[1]
    assert not torch.allclose(first, second), (
        "the decoy control needs independent noise per training step")


def test_decoy_seed_changes_the_evaluation():
    x = torch.randn(256, 2)
    c = torch.rand(256, 1)
    torch.manual_seed(0); m0 = ChannelAwareMoE(channel_aware=False, decoy_scalar=True, decoy_seed=0)
    torch.manual_seed(0); m1 = ChannelAwareMoE(channel_aware=False, decoy_scalar=True, decoy_seed=7)
    assert not torch.equal(m0.hard_route(x, c)[1], m1.hard_route(x, c)[1])


def test_decoy_arm_still_pays_the_real_channel_cost():
    """The cost model must use the true channel even when the gate cannot see it."""
    m = ChannelAwareMoE(channel_aware=False, decoy_scalar=True)
    x = torch.randn(512, 2)
    _, _, cost_perfect = m(x, torch.ones(512, 1))
    assert torch.allclose(cost_perfect, torch.zeros_like(cost_perfect)), (
        "a perfect channel must be free regardless of what the gate sees"
    )
