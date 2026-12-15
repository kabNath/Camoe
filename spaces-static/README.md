---
title: CAMoE — Channel-Aware Routing
emoji: 📡
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

# CAMoE — channel-aware routing, in your browser

The three published checkpoints from
[kabNath/Camoe](https://github.com/kabNath/Camoe), exported to ONNX and run
**client-side** with `onnxruntime-web`. No server, no Python, no inference API:
the weights download once and every number on the page is computed in your
browser.

## What it shows

**One decision.** Pick an arm, move the two features and the channel quality,
and watch the gate choose a route. The gate weights, the chosen expert and the
communication cost update on every move.

**Channel sweep.** 63 forward passes — 21 channel values per arm across three arms —
run on the page, plotting the share of samples routed to the *remote* expert
against channel quality. Only the `channel` arm's curve moves. A flat line is
exactly what the two controls are for.

## What it is not evidence of

These are **single-seed (seed 0)** checkpoints. The pre-registered contrast
over 60 seeds is `channel − decoy = +3.699`, 95 % CI `[+2.163, +5.210]`,
p < 0.0001. The interval excludes zero, so the advantage is real — but the point
estimate clears the 3.0-point smallest effect of interest fixed in advance while
the **lower bound does not**. Statistical superiority with practical relevance
*estimated*, not established.

**Synthetic by construction**: four Gaussian clusters with an XOR split, a
uniform channel-quality scalar, an analytic cost model. No radio link, no real
traffic.

## The decoy arm's noise is an input here

In PyTorch that scalar comes from a `torch.Generator` held on the module.
`forward()` advances it on every call, so repeated passes on the same input
drift: 76.00, then 75.75, 75.75, 75.75 per cent accuracy. The model's own
`hard_route()` calls `reset_decoy_rng()` first and **is** repeatable — that is
the evaluation path to use, and a decoy number taken from a plain `forward()`
is the first call after loading. A traced graph cannot carry a mutable RNG stream, so
rather than freeze one draw into the graph and pass it off as the model, the
export exposes the scalar and this page gives you a slider for it.

## Equivalence with PyTorch

Measured, not assumed. Worst relative deviation **2.7e-07** across logits, gate
weights and communication cost, with routing decisions identical on every
sample, over the full channel range and at batch sizes the export never saw.
See `tests/test_onnx_equivalence.py` in the repository.

Exported at **opset 17** by `scripts/export_onnx.py`.

## Building it

The ONNX runtime is vendored, not loaded from a CDN, so the page makes no
third-party request and works offline. It is fetched at build time rather than
committed — 11 MB of WebAssembly does not belong in a research repository, and
the version is pinned so the fetch is reproducible:

```bash
./fetch_runtime.sh          # vendors onnxruntime-web 1.20.1 into ort/
python -m http.server 8000  # then open http://127.0.0.1:8000/
```

Regenerate the models with
`python ../scripts/export_onnx.py --all-from ../checkpoints --out-dir .`.

## Files

| File | From |
|---|---|
| `camoe_channel_seed0.onnx` | `camoe_channel_seed0.pt` |
| `camoe_blind_seed0.onnx` | `camoe_blind_seed0.pt` |
| `camoe_decoy_seed0.onnx` | `camoe_decoy_seed0.pt` |
| `onnx_manifest.json` | export record: source digests, opset, input and output shapes |

Weights: [Nathan226/camoe-channel-aware-moe](https://huggingface.co/Nathan226/camoe-channel-aware-moe).
