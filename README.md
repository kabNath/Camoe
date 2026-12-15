# CAMoE — Channel-Aware Mixture-of-Experts

[![tests](https://github.com/kabNath/camoe/actions/workflows/ci.yml/badge.svg)](https://github.com/kabNath/camoe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/camoe.svg)](https://pypi.org/project/camoe/)
[![Release](https://img.shields.io/github/v/release/kabNath/camoe)](https://github.com/kabNath/camoe/releases/latest)

> A small, runnable proof-of-concept: a Mixture-of-Experts router that looks at **wireless channel quality** before deciding whether to pay for a remote specialist expert or fall back to a cheap local one.

Trains in a few seconds on CPU. One command reproduces every number and figure below.

```bash
pip install -e .
python demo.py
```

![Routing animation](assets/routing_animation.gif)

*As the channel quality sweeps from poor to good, the gate shifts from the grey local fallback to the coloured remote specialists — a policy it learned on its own.*

## Weights, and how to verify them

Published on the Hugging Face Hub as
[`Nathan226/camoe-channel-aware-moe`](https://huggingface.co/Nathan226/camoe-channel-aware-moe)
— the three `v0.1.0` release checkpoints themselves, not regenerated files.
Also attached to the
[v0.1.0 GitHub release](https://github.com/kabNath/Camoe/releases/tag/v0.1.0).

```python
from huggingface_hub import hf_hub_download
import torch
from camoe.model import ChannelAwareMoE

path = hf_hub_download("Nathan226/camoe-channel-aware-moe", "camoe_channel_seed0.pt")
ck = torch.load(path, map_location="cpu", weights_only=False)
model = ChannelAwareMoE(**ck["arm_kwargs"])
model.load_state_dict(ck["state_dict"]); model.eval()
```

### Validation evidence

Downloaded anonymously on native Windows and re-run independently from the
published PyPI wheel. Both runs agree on every figure, at seed 123 over 800
samples:

| arm | single draw, seed 123 | `manifest.json` `mean_accuracy` |
|---|---:|---:|
| channel | **83.00 %** | 82.63 % |
| blind | **74.50 %** | 76.88 % |
| decoy | **76.00 %** | 73.91 % |

**The two columns are different measurements and must not be compared row to
row.** The left column is one draw at a sampled channel quality; `manifest.json`
records the mean over a channel sweep. On this single draw decoy (76.00 %)
comes out above blind (74.50 %), which inverts the manifest's ordering — and
neither column is evidence that decoy beats blind. The pre-registered 60-seed
contrast is `decoy − blind = −0.90`, 95 % CI `[−3.15, +1.17]`, p = 0.42.

**A decoy number is the first `forward()` after loading.** That gate draws its
noise from a `torch.Generator` held on the module, and `forward()` advances it,
so repeated passes on the same input drift: 76.00, then 75.75, 75.75, 75.75 %.
`hard_route()` calls `reset_decoy_rng()` first and is repeatable — use it for
evaluation. The channel and blind arms repeat exactly either way.

Integrity: the `state_dict` digests reproduce `checkpoints/manifest.json`
exactly — `85a871bdbc1ea96f`, `900ef4f482a7f781`, `1727d36d652f2185`. The
companion `sha256_16` covers the file, whose payload embeds a timestamp, so it
changes on every run and is **not** a reproducibility check.

### Run it in a browser

`spaces-static/` is a static Hugging Face Space: the three checkpoints exported
to ONNX (opset 17) and run client-side with a vendored `onnxruntime-web`. No
server, no Python, no inference API, and no third-party request — the runtime is
committed alongside the models.

Equivalence with PyTorch was measured, not assumed: worst relative deviation
**2.7e-07** across logits, gate weights and communication cost, with routing
decisions identical on every sample, over the full channel range and at batch
sizes the export never saw (`tests/test_onnx_equivalence.py`). Verified in a
real browser: the in-page sweep gives a remote-routing share of 0 → 0.7396 for
`channel` against PyTorch's 0 → 0.7292, with `blind` and `decoy` flat in both.

```bash
python scripts/export_onnx.py --all-from checkpoints --out-dir onnx
pytest tests/test_onnx_equivalence.py
```

### Checkpoint format, for releases after v0.1.0

`scripts/to_safetensors.py` converts a checkpoint to safetensors plus a JSON
sidecar. Loading a pickle executes code in it; safetensors is a flat buffer with
no such path, and the metadata moves to a file readable without torch.
Round-trip is exact — 33 tensors identical per arm, not merely close — and the
files are about 27 % smaller. **v0.1.0 is untouched**: this is a proposal for a
future release, and `tests/test_safetensors_roundtrip.py` asserts the published
pickles are not modified by the conversion.

## Install

```bash
pip install camoe
```

Published on PyPI as [`camoe`](https://pypi.org/project/camoe/); the
distributions and the three pretrained checkpoints are also attached to the
[v0.1.0 release](https://github.com/kabNath/camoe/releases/tag/v0.1.0).

Verified from the published wheel, not from this working tree:

```python
import torch
from camoe.model import ChannelAwareMoE

ck = torch.load("camoe_channel_seed0.pt", map_location="cpu", weights_only=False)
m = ChannelAwareMoE(**ck["arm_kwargs"])
m.load_state_dict(ck["state_dict"]); m.eval()

from camoe import data
X, y = data.make_clusters(n_per_cluster=200, n_clusters=4, seed=123)
ch = data.sample_channel(len(X), seed=123).reshape(-1, 1)
logits, gate, comm_cost = m(X, ch)        # accuracy 0.8300 on this draw
```

Running that against the PyPI package reproduces the routing mechanism: the
remote-routing rate of the `channel` checkpoint rises 0.0 -> 0.716 as channel
quality goes 0 -> 1 (correlation +0.978 on seed 0), while the `blind` and
`decoy` checkpoints are exactly flat at 0.1975 and 0.0113. That flatness is the
point of those two arms, and it matches the pre-registered 60-seed run, where
their routing correlation is exactly 0.000.

## The idea in one sentence

In a standard Mixture-of-Experts model, the router (gate) picks experts based only on the input. But if some experts live on a **remote server reached over a wireless link**, routing to them costs bandwidth and energy — and that cost explodes when the radio channel is poor. CAMoE feeds the **channel quality** into the gate, so it learns to use remote specialists when the channel is good and a cheap local fallback when the channel is bad.

## Result

A channel-aware gate is compared against an identical baseline whose gate cannot see the channel. Both are trained on the same synthetic task with the same cost penalty, on **15 paired seeds** — same seed, same data, same protocol for both arms.

| Metric | Mean effect over 15 seeds | 95% CI (bootstrap) | paired *t* | seeds in favour |
|---|---|---|---|---|
| Task accuracy | **+5.8 points** | [+2.2, +9.1] | p = 0.0073 | 12 / 15 |
| Communication cost | **−0.05 absolute** | [−0.094, −0.010] | p = 0.040 | 10 / 15 |

![Seed variance](assets/seed_variance.png)

**Both effects are statistically significant, and both carry wide seed variance.** The accuracy gain ranges from −10.6 to +16.9 points across seeds; the gate wins on accuracy *and* cost simultaneously on **7 of 15 seeds**. Read the mean with its interval, not the best run.

<details>
<summary>Why this replaced the previous single-seed table (and why "−44%" is gone)</summary>

The earlier README reported seed 0 alone: accuracy 0.769 → 0.826 (+5.8 points) and communication cost 0.102 → 0.057 (−44%), noting the numbers were "deterministic with the default seed". Both reproduce exactly **in the environment that produced them** — but not on different hardware, and one seed cannot distinguish an effect from a draw either way. CI regenerating the checkpoints on Python 3.11 gets 0.830 / 0.839 / 0.792 against the manifest's 0.826 / 0.769 / 0.739, with the blind arm moving 7 points; repeated runs inside either environment are bit-identical. See [MODEL_CARD.md](MODEL_CARD.md) for the full table.

Running 15 seeds showed two things:

1. **The accuracy claim survives.** The 15-seed mean (+5.76) lands almost exactly on the seed-0 value (+5.8), and the CI excludes zero. That was luck, but the effect is real.
2. **The "−44%" was not a reportable statistic.** As a *ratio* it is unstable: on seeds where the baseline's own cost is already near zero, the denominator collapses and the percentage explodes — across 15 seeds the cost reduction has mean −180%, sd 700%, and ranges from −2668% to +95%. The absolute difference is well behaved; the percentage is not. Only the absolute difference is reported now.

Reproduce: `python benchmarks/seed_variance.py` (~3 min CPU). Raw per-seed numbers and the summary statistics are committed in [`results/seed_variance.json`](results/seed_variance.json).
</details>

Single-seed walkthrough with the three mechanism figures below: `python demo.py`.

### Is it the channel, or just an extra input?

The channel-aware gate takes one more feature than the blind one, and therefore
more parameters. So the first thing a reviewer should ask is whether the gain is
the channel *information* at all, or merely the extra input dimension.

A third arm answers it: the **decoy** gate receives one extra scalar of uniform
noise, statistically independent of the channel — identical input width and
parameter count to the channel-aware gate, zero channel information. The cost
model still uses the real channel. 15 paired seeds, identical protocol:

| Arm | Accuracy (%) | Comm. cost | routing-vs-channel *r* |
|---|---:|---:|---:|
| blind | 74.40 ± 6.66 | 0.0885 | +0.000 |
| **decoy** | **73.84 ± 3.80** | 0.0522 | **−0.077** |
| channel | **80.15 ± 2.78** | 0.0384 | **+0.914** |

| Contrast | Δ accuracy | 95% CI | paired *t* | seeds in favour |
|---|---:|---|---:|---:|
| channel − blind | +5.76 pts | [+2.20, +9.07] | p = 0.0073 | 12/15 |
| **decoy − blind** | **−0.56 pts** | **[−4.61, +3.92]** | **p = 0.81** | 6/15 |
| **channel − decoy** | **+6.32 pts** | **[+3.52, +8.96]** | **p = 0.0006** | 12/15 |

> **This ablation reversed on 2026-12-15 and no longer supports the claim it
> was built to test.** An earlier version of this section reported
> channel − decoy = +6.32 points, p = 0.0006. That run had a defect: the decoy
> gate drew its noise from the *global* RNG, which also drives batch sampling,
> so the decoy arm trained on a different batch sequence from the other two.
> It was not "blind plus a noise input" — it was "blind plus a noise input plus
> different data order". With the decoy noise moved to its own generator, all
> three arms see identical batches and the contrast collapses. The corrected
> run is the one below.

**Accuracy, 15 paired seeds:**

| Contrast | Δ accuracy | 95 % CI | paired *t* | seeds in favour |
|---|---:|---|---:|---:|
| channel − blind | +5.76 pts | [+2.20, +9.07] | p = 0.0073 | 12/15 |
| **decoy − blind** | **+4.29 pts** | [+0.95, +7.95] | **p = 0.037** | 10/15 |
| **channel − decoy** | **+1.46 pts** | [−1.81, +4.45] | **p = 0.39** | 9/15 |

**Communication cost, same seeds (lower is better):**

| Contrast | Δ cost | 95 % CI | paired *t* | seeds in favour |
|---|---:|---|---:|---:|
| channel − blind | −0.0502 | [−0.0945, −0.0103] | p = 0.040 | 10/15 |
| decoy − blind | −0.0145 | [−0.0636, +0.0308] | p = 0.57 | 8/15 |
| channel − decoy | −0.0356 | [−0.0817, −0.0043] | p = 0.11 | 9/15 |

> **Superseded by the 60-seed confirmatory experiment, 2026-12-15.** The
> exploratory figures in the two tables above stand as recorded, and the
> readings below them were the honest readings *at n = 15*. They did not
> survive the pre-registered run: channel − decoy is **+3.70 points,
> 95 % CI [+2.16, +5.21], p < 0.0001** at n = 60, and decoy − blind falls to
> −0.90 (p = 0.42). See
> [**The confirmatory result**](results/CONFIRMATORY_RESULT.md) and the section
> below. The exploratory numbers are kept rather than overwritten because the
> sequence — a reversal, then a pre-registered test that reversed it back — is
> the evidence that the procedure worked.

**What this meant at n = 15.** Against a capacity-matched control, **neither axis
reached significance**. An extra scalar of pure noise appeared to recover +4.29
of the +5.76 accuracy points on its own. The reading at the time was that a good
part of what looked like "the router using the channel" was the router simply
having one more input to condition on — extra capacity, or a regularising effect
from a noisy feature. The confirmatory run does not support that reading.

**What is not in doubt is the mechanism.** Only the channel-aware gate's
routing responds to the channel at all:

| Arm | remote-routing rate at *c* = 0 | at *c* = 1 | swing | *r* vs channel |
|---|---:|---:|---:|---:|
| blind | 0.177 | 0.177 | 0.000 | +0.000 |
| decoy | 0.148 | 0.148 | 0.000 | +0.000 |
| **channel** | **0.007** | **0.647** | **+0.640** | **+0.914** (range [+0.836, +0.996]) |

The channel-aware gate learned the channel-conditional policy — almost
everything local on a poor channel, two thirds remote on a good one — and the
other two cannot express it. (The decoy and blind swings are exactly zero *by
construction*, since neither reads the channel; that row is a sanity check, not
an estimate.)

**And the non-significance is underpowered, not negative.** At the observed
paired standard deviation of 6.36 points, detecting a +1.46-point effect at 80 %
power would take about **150 seeds**; +3.0 points would take ~36. Fifteen seeds
cannot settle a difference this size, so this is not evidence that the channel
adds nothing beyond capacity — it is evidence that the experiment as run cannot
tell.

**Honest status of the project's central claim, as of the confirmatory run.**
The question the exploratory section left open — whether the accuracy gain comes
from the channel information rather than from widening the gate — was
pre-registered and run on 60 fresh seeds. It is no longer open, within the
bounds the interval allows.

### The confirmatory experiment — 60 seeds, pre-registered

Protocol fixed in [`PREREGISTRATION.md`](PREREGISTRATION.md) before the first
seed: hypotheses, primary metric, SESOI, sample size, fresh seeds 1000–1059
disjoint from the exploratory range, five separated RNG sub-streams, a
14-check verification gate, the analysis plan, and a six-way decision rule read
off the bootstrap CI. No interim analysis, no optional stopping.

**Primary (H1), paired channel − decoy, accuracy:**

| | |
|---|---:|
| Point estimate | **+3.699 points** |
| 95 % bootstrap CI | **[+2.163, +5.210]** |
| Paired *t*-test | t = +4.700, p < 0.0001 |
| Wilcoxon (sensitivity) | W = 368.0, p = 0.0001 |
| Realised paired sd | 6.097 |
| Detectable at 80 % power, n = 60 | 2.205 points |
| SESOI, fixed in advance | 3.0 points |

**Category: statistical superiority, estimated practical relevance.** The
interval excludes zero, so the advantage is real. The point estimate exceeds the
SESOI but the lower bound does not, so an effect below practical relevance
stays compatible with the data. This is **not** a demonstration that the channel
information is worth 3 points or more; only an interval entirely above the SESOI
would license that.

**Capacity, separately:** `const` — the channel arm's exact parameter count with
an extra feature that never varies — sits with `blind` (const − blind = −0.03,
p = 0.98), so the extra weights alone buy nothing, while channel − const is
+2.82 [+1.38, +4.30], p = 0.0004. Both are labelled not confirmatory in
`PREREGISTRATION.md` and carry no decision.

**Secondary (H2), routing cost:** −0.0139 [−0.0289, +0.0003], p = 0.0745. The
interval contains zero. The cost advantage seen at n = 15 does not reach
significance here, and H2 is not used to support H1.

**Mechanism, 60 seeds:** routing correlation +0.872 [+0.717, +0.999] for the
channel arm against exactly 0.000 for all three controls, with a remote-routing
swing of +0.561 against 0.000.

Reproduce: `python benchmarks/confirmatory.py` (~25 min CPU, resumable by seed),
then `python benchmarks/analyze_confirmatory.py`. The analysis script refuses to
run on a partial results file.

Exploratory ablation, for reference: `python benchmarks/ablation_decoy.py`
(~5 min CPU), raw numbers in
[`results/ablation_decoy.json`](results/ablation_decoy.json).

> A stale figure lived here until 2026-12-15: it reported the decoy gate's
> routing correlation as **−0.077**. That number predates the decoy-RNG fix. A
> gate with no channel input cannot correlate with the channel at all, so the
> correct value is **exactly 0.000**, as both the ablation and the confirmatory
> run report. A non-zero figure there was a sign the measurement was wrong, and
> it went unnoticed for longer than it should have.

### The three seeds where the channel-aware gate loses

On seeds 3, 8 and 10 the accuracy delta is negative. **These are real cases of
relative underperformance** — on those runs, the channel-blind baseline was the
better model, and nothing below changes that. What the numbers add is where the
variation sat:

| Seed | blind | channel | blind vs its own mean |
|---|---:|---:|---|
| 3 | 0.823 | 0.793 | +1.2 sd |
| 8 | 0.905 | 0.799 | **+2.4 sd** |
| 10 | 0.775 | 0.770 | +0.5 sd (effectively a tie) |

The channel-aware arm scored 0.793 / 0.799 / 0.770 on those seeds, inside its
own observed range (mean 0.8015, sd 0.0278), while the blind arm sat well above
its mean. On this evidence the negative deltas track baseline variation rather
than a collapse of the channel-aware arm — but a user who draws seed 8 gets a
worse model, and that is a property of the method as it stands.

**Observed dispersion**, not a guarantee: over these 15 seeds the blind arm's
standard deviation is 6.66 accuracy points against 2.78 for the channel-aware
arm, a ratio of 2.40. That is a sample statistic from one protocol at n = 15;
no variance test has been run, and it does not establish that the channel-aware
gate is more stable in general.

### Statistical power

Detecting a **+3.0 point** effect at α = 0.05 with 80% power would need about
**45 seeds** — conditional on the paired standard deviation observed here
(7.11 points), this exact protocol (2000 steps, β = 5.0, this task), and a
two-sided paired test. Change the effect size, the variance or the protocol and
the number changes. The 15 seeds run here sufficed only because the observed
effect is larger than 3 points; a future CAMoE comparison below roughly 6 points
would be underpowered at this sample size.

### Scope

Every number in this section comes from the **synthetic task described above** —
four Gaussian clusters with an XOR split, a scalar channel quality sampled
uniformly, and an analytic cost model. None of it is measured on a real wireless
link, a real MoE language model, or real transmission costs. The ablation
establishes a mechanism inside this environment; it does not establish that the
mechanism transfers.

### Accuracy adapts to the channel

![Accuracy vs channel](assets/accuracy_vs_channel.png)

The channel-aware gate climbs from ~70% accuracy on a poor channel (where it falls back to the cheap local head) to ~95% on a good channel (where it pays for specialists). The baseline is flat — it committed to a single strategy because it cannot see the channel.

### It avoids expensive transmissions

![Cost vs channel](assets/cost_vs_channel.png)

The win is clearest at a **poor** channel (left side), where transmission is most expensive: the channel-aware gate spends almost nothing there, while the baseline keeps paying. The channel-aware gate spends its communication budget where it is cheap (good channel), not where it is expensive.

### What the gate actually learned

![Routing map](assets/routing_map.png)

Each pixel is coloured by the route the gate picks for an input at that location. On a **poor** channel (left) almost everything routes to the grey local fallback. On a **good** channel (right) the four data clusters route to their coloured remote specialists. The gate learned the channel-conditional policy on its own.

## One more view: mobility

A device moving through varying coverage, as if a phone or a UAV passes in and out of good radio conditions. Run with `python extras.py`.

![Mobility scenario](assets/mobility.png)

The channel-aware gate's accuracy tracks the channel — climbing when coverage is good (it pays for specialists), easing off when coverage drops. The baseline is flat. Quantitatively, the correlation between channel quality and how often the channel-aware gate routes to a remote specialist is **0.99**; for the baseline it is undefined, because its routing never changes with the channel.

## How it works

- **Task** — a 2D classification problem with four Gaussian clusters, each split into two interleaved sub-classes by an XOR pattern (so the task is not linearly separable). 2D keeps it easy to visualize.
- **Experts** — four nonlinear specialist MLPs (one effectively per cluster) plus one small linear-ish **local fallback**. Specialists are accurate but "remote"; the fallback is weaker but "local" and free.
- **Gate** — an MLP router. The channel-aware variant takes the input *and* a scalar channel-quality value `c ∈ [0, 1]`; the baseline takes only the input.
- **Cost model** — reaching a remote specialist costs `(1 − c) · TX_COST`: expensive on a poor channel, free on a perfect one. The local fallback costs nothing.
- **Objective** — `cross_entropy + β · communication_cost + load_balancing`. A short warm-up at `β = 0` lets the experts and gate learn the task before the cost pressure is ramped in (otherwise the gate collapses to always-local and the specialists never train).
- **Routing** — straight-through top-1 (hard forward pass, soft gradient) so each expert specialises cleanly.

See [`camoe/model.py`](camoe/model.py) for the model and [`camoe/train.py`](camoe/train.py) for the objective.

## Project layout

```
camoe/
├── data.py       synthetic multi-regime task (XOR-in-cluster)
├── experts.py    Expert, LocalFallback, Gate modules
├── model.py      ChannelAwareMoE — routing + cost model
├── train.py      training loop (beta warm-up) + evaluation
├── viz.py        the three core result figures
├── analysis.py   beta sweep + accuracy/cost frontier (optional, not featured)
├── mobility.py   time-varying-channel scenario
└── animate.py    routing-animation GIF
benchmarks/
└── seed_variance.py  15 paired seeds: means, bootstrap CIs, paired tests
demo.py           core demo: train, evaluate, plot, summarise
extras.py         supplementary figures: mobility + animation GIF
notebooks/
└── explore.ipynb interactive walkthrough (pre-run, with outputs)
tests/            pytest suite (6 tests)
```

## Reproduce / test

```bash
pip install -e ".[dev]"
python demo.py                       # single-seed walkthrough + 3 figures (~15 s)
python benchmarks/seed_variance.py   # the headline result, 15 seeds (~3 min)
python extras.py                     # mobility scenario + animation GIF (~30 s)
pytest -v                            # 6 tests, ~12 s on CPU
```

Prefer to poke at it interactively? Open [`notebooks/explore.ipynb`](notebooks/explore.ipynb) — it ships pre-run with outputs, and includes a `show_routing(c)` helper to inspect the gate at any channel value.

The test suite checks tensor shapes, the cost model (zero cost on a perfect channel, free local fallback), and the core claim: the channel-aware gate adapts its accuracy to the channel while the channel-blind baseline, by construction, does not.

## Scope and honesty

This is a **proof-of-concept on a synthetic task**, not a production system or a trained LLM. It exists to demonstrate one idea cleanly: that exposing wireless channel state to a MoE router improves the accuracy/communication trade-off. It is the toy version of a larger research direction on wireless-aware federated MoE for LLM agents.

## Author

**Wendenda Nathanael Kaboré** — PhD candidate, National Taipei University of Technology (NTUT), Taipei. Research in AI-native wireless systems, multi-agent deep reinforcement learning, and federated learning for 6G.
ORCID: [0009-0006-8255-8711](https://orcid.org/0009-0006-8255-8711)

## License

MIT — see [LICENSE](LICENSE).
