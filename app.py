"""CAMoE interactive demo — runs the real trained model, not a mock.

Every number and picture on the page comes from a forward pass through the
checkpoint in `checkpoints/`. Nothing is precomputed or faked.

    pip install -e ".[demo]"
    python scripts/train_and_save.py     # writes checkpoints/
    python app.py

On Hugging Face Spaces this file is the entry point; `checkpoints/` must be
committed alongside it, or the app trains once on startup (~15 s).

SCOPE, stated on the page as well: the task is synthetic — four Gaussian
clusters with an XOR split, a scalar "channel quality" drawn uniformly, and an
analytic cost model. This is not a real radio link and not a real MoE language
model.
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from camoe.data import make_clusters, train_test_split
from camoe.model import ChannelAwareMoE
from camoe.train import TrainConfig, evaluate_by_channel, train

CKPT_DIR = Path("checkpoints")
SEED = 0
ROUTE_COLORS = ["#0B5FA5", "#C2451E", "#2E7D32", "#6A3D9A", "#9E9E9E"]
ROUTE_NAMES = ["remote expert 1", "remote expert 2", "remote expert 3",
               "remote expert 4", "LOCAL fallback"]


def _train_arm(arm_kwargs, Xtr, ytr):
    torch.manual_seed(SEED)
    m = ChannelAwareMoE(**arm_kwargs)
    train(m, Xtr, ytr, TrainConfig(steps=2000, beta=5.0, seed=SEED))
    return m


def load_models():
    """Load checkpoints if present, otherwise train once (and say so)."""
    X, y = make_clusters(seed=SEED)
    Xtr, ytr, Xte, yte = train_test_split(X, y, seed=SEED)
    models, note = {}, ""
    for arm, kw in (("channel", dict(channel_aware=True)),
                    ("blind", dict(channel_aware=False))):
        p = CKPT_DIR / f"camoe_{arm}_seed{SEED}.pt"
        if p.exists():
            payload = torch.load(p, map_location="cpu", weights_only=False)
            m = ChannelAwareMoE(**payload["arm_kwargs"])
            m.load_state_dict(payload["state_dict"])
            m.eval()
            models[arm] = m
        else:
            models[arm] = _train_arm(kw, Xtr, ytr)
            note = ("⚠️ No checkpoint found, so the models were trained on "
                    "startup. Run `python scripts/train_and_save.py` to pin them.")
    return models, (X, y, Xte, yte), note


MODELS, DATA, LOAD_NOTE = load_models()
X_ALL, Y_ALL, X_TEST, Y_TEST = DATA


def _fig_to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    from PIL import Image
    return Image.open(buf)


@torch.no_grad()
def inspect_point(x1, x2, channel):
    """One real forward pass: which route, with what confidence, at what cost."""
    m = MODELS["channel"]
    x = torch.tensor([[float(x1), float(x2)]], dtype=torch.float32)
    c = torch.tensor([[float(channel)]], dtype=torch.float32)
    logits = m.gate(x, c)
    soft = torch.softmax(logits, dim=-1)[0].numpy()
    route = int(np.argmax(soft))
    _, _, cost = m.hard_route(x, c)

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ax.bar(range(len(soft)), soft,
           color=[ROUTE_COLORS[i] if i == route else "#D6D6D6" for i in range(len(soft))])
    ax.set_xticks(range(len(soft)))
    ax.set_xticklabels(["E1", "E2", "E3", "E4", "local"], fontsize=9)
    ax.set_ylabel("gate probability", fontsize=9)
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"chosen: {ROUTE_NAMES[route]}", loc="left", fontsize=10)

    verdict = (f"**Route:** {ROUTE_NAMES[route]}  \n"
               f"**Gate confidence:** {soft[route]:.3f}  \n"
               f"**Communication cost:** {float(cost[0]):.3f}  "
               f"({'free — local' if route == m.local_idx else f'(1−c)·TX = (1−{channel:.2f})·1.0'})")
    return _fig_to_image(fig), verdict


@torch.no_grad()
def routing_map(channel, arm):
    """The decision surface the gate actually implements, at this channel."""
    m = MODELS[arm]
    lo, hi = float(X_ALL.min()) - 0.5, float(X_ALL.max()) + 0.5
    g = torch.linspace(lo, hi, 220)
    gx, gy = torch.meshgrid(g, g, indexing="xy")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    c = torch.full((len(pts), 1), float(channel))
    _, route_idx, _ = m.hard_route(pts, c)
    grid = route_idx.reshape(220, 220).numpy()

    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    ax.imshow(grid, origin="lower", extent=[lo, hi, lo, hi],
              cmap=ListedColormap(ROUTE_COLORS), vmin=0, vmax=4, alpha=0.55,
              interpolation="nearest")
    ax.scatter(X_ALL[:, 0], X_ALL[:, 1], c="black", s=2, alpha=0.35, linewidths=0)
    remote = float((route_idx != m.local_idx).float().mean())
    ax.set_title(f"{arm} gate · channel = {channel:.2f} · "
                 f"{100*remote:.0f}% routed remote", loc="left", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    return _fig_to_image(fig)


@torch.no_grad()
def channel_sweep():
    """Accuracy and cost across the channel range, both arms, on the test split."""
    levels = torch.linspace(0, 1, 11)
    out = {a: evaluate_by_channel(MODELS[a], X_TEST, Y_TEST, levels) for a in MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for arm, color, style in (("channel", "#0B5FA5", "-"), ("blind", "#6B6B6B", "--")):
        axes[0].plot(out[arm]["channel"], out[arm]["accuracy"], style, color=color,
                     marker="o", ms=3.5, lw=1.8, label=arm)
        axes[1].plot(out[arm]["channel"], out[arm]["comm_cost"], style, color=color,
                     marker="s", ms=3.5, lw=1.8, label=arm)
    axes[0].set_ylabel("accuracy"); axes[1].set_ylabel("communication cost")
    for ax, t in zip(axes, ("Accuracy adapts to the channel",
                            "Cost is spent where the channel is cheap")):
        ax.set_xlabel("channel quality c"); ax.set_title(t, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9)
    fig.subplots_adjust(wspace=0.28)
    return _fig_to_image(fig)


SCOPE = """
### What this is, and is not

A **synthetic** proof of concept. The task is four Gaussian clusters split by an
XOR pattern; "channel quality" is a scalar drawn uniformly in [0, 1]; the cost
of reaching a remote expert is the analytic `(1 − c) × TX_COST`. There is no
radio link, no real traffic, and no language model here.

The model running on this page is real: every route, probability and cost below
is a live forward pass through the trained checkpoint.

**What the experiments support** (15 paired seeds, details in the repo README):
a mean accuracy gain of +5.76 points, 95% CI [+2.20, +9.07], and a lower
communication cost, against a channel-blind gate. The routing you can watch
below is real — only this gate's routing responds to the channel, moving from
0.7% remote at *c* = 0 to 65% at *c* = 1.

**What they do not yet support**: that the *accuracy* gain comes from the
channel information rather than from the gate simply having one more input. A
capacity-matched control fed pure noise recovers +4.29 of those +5.76 points,
and the channel-vs-noise contrast is +1.46 points at p = 0.39 — underpowered at
this sample size, so open rather than refuted. Nor does any of it transfer to a
real deployment. Three of the 15 seeds favoured the blind baseline.
"""


def build():
    import gradio as gr
    with gr.Blocks(title="CAMoE — channel-aware routing") as demo:
        gr.Markdown("# CAMoE — Channel-Aware Mixture-of-Experts")
        if LOAD_NOTE:
            gr.Markdown(LOAD_NOTE)
        gr.Markdown(SCOPE)

        with gr.Tab("Inspect one decision"):
            gr.Markdown("Pick a point and a channel quality; the gate decides live.")
            with gr.Row():
                with gr.Column(scale=1):
                    x1 = gr.Slider(-4, 4, value=1.5, step=0.05, label="x₁")
                    x2 = gr.Slider(-4, 4, value=1.5, step=0.05, label="x₂")
                    ch = gr.Slider(0, 1, value=0.8, step=0.01,
                                   label="channel quality c (0 = poor, 1 = perfect)")
                with gr.Column(scale=2):
                    bars = gr.Image(label="gate distribution", type="pil")
                    verdict = gr.Markdown()
            for comp in (x1, x2, ch):
                comp.change(inspect_point, [x1, x2, ch], [bars, verdict])
            demo.load(inspect_point, [x1, x2, ch], [bars, verdict])

        with gr.Tab("Routing map"):
            gr.Markdown("The decision surface the gate implements. Move the channel "
                        "slider: the channel-aware map should change, the blind one "
                        "should not.")
            with gr.Row():
                ch2 = gr.Slider(0, 1, value=0.2, step=0.01, label="channel quality c")
                arm = gr.Radio(["channel", "blind"], value="channel", label="gate")
            mapimg = gr.Image(label="routing map", type="pil")
            for comp in (ch2, arm):
                comp.change(routing_map, [ch2, arm], mapimg)
            demo.load(routing_map, [ch2, arm], mapimg)

        with gr.Tab("Channel sweep"):
            gr.Markdown("Both arms evaluated across the channel range, on the held-out "
                        "split, computed when this page loads.")
            sweep = gr.Image(label="accuracy and cost vs channel", type="pil")
            demo.load(channel_sweep, None, sweep)

    return demo


if __name__ == "__main__":
    build().launch()
