---
title: CAMoE — Channel-Aware Mixture-of-Experts
emoji: 📡
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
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

**The headline result is pre-registered, on 60 seeds.** The question the
exploratory run left open — whether the gain comes from the channel
*information* or merely from the gate having one more input — was tested
against a capacity-matched control fed pure uniform noise (`decoy`), under a
protocol written before the first seed was drawn:

| contrast | points | 95 % CI | p |
|---|---:|---|---:|
| **channel − decoy** (H1) | **+3.699** | **[+2.163, +5.210]** | **< 0.0001** |
| channel − const | +2.82 | [+1.38, +4.30] | 0.0004 |
| channel − blind | +2.80 | [+0.46, +5.02] | 0.0194 |
| decoy − blind | −0.90 | [−3.15, +1.17] | 0.42 |

The interval excludes zero, so the advantage is real. The point estimate
(+3.699) clears the smallest effect of interest fixed in advance (3.0 points)
but the **lower bound does not**, so this is *statistical superiority with
practical relevance estimated, not established*. It is not a demonstration that
channel information buys 3 points or more.

This **reverses** the exploratory estimate, and that sequence is left visible
rather than tidied away: at n = 15 the same contrast read +1.46 at p = 0.39. The
exploratory run was simply underpowered — with a paired sd near 6 points it
could detect about 4.4 points at 80 % power, so a true effect of 3.7 would have
been missed more often than caught. A p of 0.39 was never evidence of absence.
The `decoy − blind` gain of +4.29 that the exploratory run showed does not
survive either: −0.90, p = 0.42.

Routing cost (H2) is **−0.0139, 95 % CI [−0.0289, +0.0003], p = 0.075** — the
interval contains zero, and H2 is not used to prop up H1.

The mechanism is the clean part: routing correlation with channel quality is
**+0.872** for the channel arm and **exactly 0.000** for decoy, const and blind.

Full method, decision table, limitations and raw per-seed data:
[github.com/kabNath/Camoe](https://github.com/kabNath/Camoe).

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
