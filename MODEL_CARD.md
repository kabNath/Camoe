# Model card — CAMoE (Channel-Aware Mixture-of-Experts)

**Not a pretrained model for reuse.** These checkpoints exist so the paper-style
claims in this repository can be checked without retraining. They solve a
synthetic 2-D classification task and have no transfer value.

| | |
|---|---|
| Author | Wendenda Nathanaël Kaboré — PhD candidate, NTUT Taipei |
| Repository | https://github.com/kabNath/Camoe |
| License | MIT |
| Framework | PyTorch |
| Task | 2-D classification, 8 classes (4 Gaussian clusters × XOR split) |
| Parameters | ~6 k per arm — 6 031 channel, 5 999 blind, 6 031 decoy (`checkpoints/manifest.json`) |
| Training cost | ~7 s per arm on one CPU core |
| Checkpoints | `camoe_channel_seed0.pt`, `camoe_blind_seed0.pt`, `camoe_decoy_seed0.pt` |

### Reading the checkpoint manifest

`checkpoints/manifest.json` carries two digests per arm, and they answer
different questions. `weights_sha256_16` covers the `state_dict` tensor bytes
in sorted key order: it is reproducible **within one environment**, so two
runs at the same seed and config on the same machine can be compared. It is
not stable across environments — see "What reproduces, and where" below. `sha256_16` covers the file as written, and the payload
embeds a `saved_at` timestamp, so it changes on every run even when the weights
are bit-identical — it identifies one downloaded file and is not a
reproducibility check.

**The decoy figures in the manifest differ from
[`results/ablation_decoy.json`](results/ablation_decoy.json), and that is
deliberate.** That file is the historical record of the 15-seed exploratory
ablation and is kept as written, including its `acc = 0.8141` and
`cost = 0.0477` for the decoy arm. Those numbers were produced before the decoy
gate was given its own generator: it had been drawing noise from the global RNG,
the one that also drives batch sampling, so the decoy arm trained on a
different batch sequence and was never the equal-capacity control it was meant
to be. Regenerating the checkpoints from the current code gives decoy
`mean_accuracy = 0.7391` and `mean_comm_cost = 0.0047`, reproducibly across
runs in the environment that produced the manifest. The channel and blind arms are unchanged to the last decimal
(0.8263020813465118 and 0.768750011920929), which is what isolates the fault to
the decoy gate alone.

The corrected figure is the one consistent with the pre-registered 60-seed
result: `decoy − blind` is **−0.90, 95 % CI [−3.15, +1.17], p = 0.42**, and the
decoy routing correlation is exactly 0.000. The pre-fix 0.8141 would have put
decoy *above* blind, which is the artefact, not the finding.

## What the model does

A Mixture-of-Experts router decides, per input, whether to use one of four
"remote" specialist experts or a cheap "local" fallback. The channel-aware
variant additionally sees a scalar channel quality `c ∈ [0, 1]`, and the cost of
reaching a remote expert is `(1 − c) × TX_COST`. The research question is whether
exposing radio conditions to the router improves the accuracy/communication
trade-off.

Routing is straight-through top-1: hard argmax forward, soft softmax gradient.
Objective: `cross_entropy + β · comm_cost + λ · load_balance`, with β ramped from
0 after a 40 % warm-up — without the warm-up the gate collapses to always-local
and the specialists never receive gradient.

## Intended use

- Reproducing the numbers in `README.md`.
- Inspecting routing behaviour interactively (`app.py`).
- Teaching material for channel-conditioned routing and for how to ablate a
  claim of this shape.

## Out of scope

- Any real wireless deployment. The channel is a uniform scalar, not a measured
  link; the cost model is analytic.
- Any real MoE language model. The experts are small MLPs on 2-D inputs.
- Transfer to other tasks. The model has four experts matched to four clusters.

## Training data

Generated, not collected: `camoe.data.make_clusters(seed)` produces four
Gaussian clusters, each split into two interleaved sub-classes by an XOR pattern
so the task is not linearly separable. No personal data, no external corpus, no
licensing constraints.

## Evaluation

Held-out split from the same generator, evaluated at six channel levels from 0
to 1 and averaged. Checkpoint `eval` fields store the per-level numbers.

Across **15 paired seeds** (`benchmarks/seed_variance.py`):

| Metric | Mean effect vs channel-blind | 95 % CI | paired *t* |
|---|---:|---|---:|
| Accuracy | +5.76 points | [+2.20, +9.07] | p = 0.0073 |
| Communication cost | −0.05 absolute | [−0.094, −0.010] | p = 0.040 |

**Capacity control** (`benchmarks/ablation_decoy.py`): a decoy gate with the same
input width and the same 6 031 parameters, fed uniform noise instead of the
channel, recovers **+4.29 of the +5.76 accuracy points** on its own
(95 % CI [+0.95, +7.95], p = 0.037). The capacity-matched contrast
channel − decoy is **+1.46 points, p = 0.39** on accuracy and −0.0356,
p = 0.11 on cost — neither significant at n = 15.

That comparison was underpowered, not negative, and it was settled by a
pre-registered confirmatory experiment.

### Confirmatory result, 60 seeds (1000-1059)

Protocol fixed in `PREREGISTRATION.md` before the first seed; no interim
analysis, no optional stopping. Paired channel - decoy on accuracy:

**+3.699 points, 95 % bootstrap CI [+2.163, +5.210], paired t p < 0.0001**,
Wilcoxon p = 0.0001, realised paired sd 6.097.

Category, from the pre-registered decision rule: **statistical superiority,
estimated practical relevance.** The interval excludes zero, so the advantage
is real; the point estimate exceeds the 3.0-point SESOI but the lower bound
does not, so an effect below practical relevance stays compatible with the
data. This is **not** a demonstration that the channel information is worth
3 points or more.

The exploratory decoy - blind figure of +4.29 (p = 0.037) did not survive
either: at 60 seeds it is -0.90 (p = 0.42). Both exploratory figures came from
a sample too small to support them.

Routing cost (secondary): -0.0139 [-0.0289, +0.0003], p = 0.0745 - the interval
contains zero, and this endpoint is not used to support the primary one.

Full record: `results/CONFIRMATORY_RESULT.md`.

What was never in doubt is the mechanism: only the channel-aware gate's routing
responds to the channel. Over the 60 confirmatory seeds its routing correlates
with channel quality at *r* = +0.872 (range [+0.717, +0.999]) with a
remote-routing swing of +0.561, against exactly 0.000 for all three controls.
The blind, decoy and const gates cannot vary with the channel at all, by
construction.

## Limitations and failure modes

- **Wide seed variance.** The accuracy delta spans −10.6 to +16.9 points. On 3 of
  15 seeds the channel-blind baseline was the better model. A single run is not
  representative.
- **Underpowered below ~6 points.** Detecting a +3-point effect at 80 % power
  would need ~45 seeds under this protocol.
- **Observed, not guaranteed, stability.** The blind arm's standard deviation was
  2.4× the channel-aware arm's over these 15 seeds; no variance test was run.
- **Percentage cost reduction is not reportable.** Where the baseline's cost is
  near zero the ratio explodes (range −2668 % to +95 %). Use the absolute
  difference.
- Synthetic throughout. Nothing here was measured on a real link.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/train_and_save.py --config configs/default.yaml
python benchmarks/seed_variance.py
python benchmarks/ablation_decoy.py
```

`configs/default.yaml` holds every hyperparameter behind the published numbers.
Each checkpoint stores its config, seed, torch version and evaluation, so a
checkpoint can always be traced to the protocol that produced it.

## Citation

```bibtex
@misc{kabore2026camoe,
  author       = {Wendenda Nathanael Kabor\'e},
  title        = {{CAMoE}: Channel-Aware Mixture-of-Experts routing},
  year         = {2026},
  howpublished = {\url{https://github.com/kabNath/Camoe}}
}
```


## What reproduces, and where

Training is deterministic **within an environment** and not across them. This
was not assumed: CI regenerates the checkpoints on every run, and on
2026-12-15 it produced different weights from the committed manifest while
being perfectly self-consistent.

| arm | manifest (Python 3.13, torch 2.15.0, numpy 2.5.3) | GitHub CI (Python 3.11, torch 2.15.0, numpy 2.4.6) |
|---|---:|---:|
| channel | 0.826302 | 0.830469 |
| blind | 0.768750 | **0.839063** |
| decoy | 0.739062 | 0.792188 |

Repeated runs inside either environment are bit-identical, and the CPU thread
count was ruled out (1, 2 and 4 threads give the same digests). The blind arm
moves by 7 points, which is larger than several of the contrasts this project
reports — so **a single-seed checkpoint metric is an environment-specific
number, and the per-seed figures here should be read as such.**

This does not touch the 60-seed pre-registered result, which is a paired
contrast computed within one environment: the comparison is between arms
trained side by side, not between a number here and a number elsewhere.

The CI gate therefore checks the property that is actually true — two runs in
the same environment agree exactly — and reports drift from the manifest as
information rather than failing on it.
