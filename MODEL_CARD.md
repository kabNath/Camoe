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
| Parameters | ~15 k per arm (exact counts in `checkpoints/manifest.json`) |
| Training cost | ~7 s per arm on one CPU core |
| Checkpoints | `camoe_channel_seed0.pt`, `camoe_blind_seed0.pt`, `camoe_decoy_seed0.pt` |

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

So **whether the accuracy gain comes from the channel information rather than
from widening the gate is open.** At the observed paired sd of 6.36 points,
detecting +1.46 points at 80 % power needs ~150 seeds, so this is an
underpowered comparison, not a negative result.

What is not in doubt is the mechanism: only the channel-aware gate's routing
responds to the channel, moving the remote-routing rate from 0.007 at *c* = 0
to 0.647 at *c* = 1 (*r* = +0.914 across seeds). The blind and decoy gates
cannot vary with the channel at all, by construction.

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
