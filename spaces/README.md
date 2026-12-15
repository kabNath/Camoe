---
title: CAMoE — Channel-Aware Mixture-of-Experts
emoji: 📡
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# CAMoE — Channel-Aware Mixture-of-Experts

A Mixture-of-Experts router that sees **wireless channel quality** before
deciding whether to pay for a remote specialist or fall back to a cheap local
expert. The demo runs the real trained checkpoint: every route, gate
probability and cost on the page is a live forward pass.

**Synthetic by construction.** Four Gaussian clusters with an XOR split, a
scalar channel quality drawn uniformly, an analytic cost model. No radio link,
no real traffic, no language model. The demo shows a mechanism, not a product.

What the experiments support, over 15 paired seeds: a mean accuracy gain of
**+5.76 points, 95 % CI [+2.20, +9.07]** over a channel-blind gate, with a
decoy-input control showing that extra gate capacity cannot account for it.
Three of the 15 seeds favoured the blind baseline. Full method, limitations and
raw numbers: [github.com/kabNath/Camoe](https://github.com/kabNath/Camoe).

---

## How this Space is built

This directory is **not** the Space itself — it holds the files to copy into
one. The Space is not created automatically; publishing it needs the owner's
explicit go-ahead.

To deploy:

```bash
# 1. create the Space on huggingface.co (SDK: gradio), then
git clone https://huggingface.co/spaces/<user>/camoe && cd camoe

# 2. copy the application and everything it imports
cp -r <repo>/camoe <repo>/app.py <repo>/configs .
cp -r <repo>/checkpoints .          # required, or the Space trains on boot (~15 s)
cp <repo>/spaces/README.md  README.md
cp <repo>/spaces/requirements.txt requirements.txt

git add -A && git commit -m "CAMoE demo" && git push
```

`checkpoints/` must be committed: without it the Space still works but retrains
on every cold start, which is slow and makes the page non-deterministic.

Generate them first with:

```bash
python scripts/train_and_save.py --config configs/default.yaml
```
