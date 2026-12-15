# Pre-registration — CAMoE confirmatory experiment

**Written 2026-12-15, before any seed in the confirmatory range was run.**
Committed before the run so it cannot be revised in light of the result.

The exploratory work (seeds 0–14) left one question open: whether the
channel-aware gate's accuracy advantage comes from the channel *information* or
from the gate simply having one more input. This experiment is designed to
answer that one question and nothing else.

---

## 1. Hypotheses

**H1 (primary, confirmatory).** A gate that receives the true channel quality
achieves higher mean held-out accuracy than a gate identical in architecture,
input width and parameter count that receives uniform noise instead.

- H1₀: μ(channel) − μ(decoy) = 0
- H1₁: μ(channel) − μ(decoy) ≠ 0 (two-sided)

**H2 (secondary).** The same contrast on mean communication cost, lower being
better.

**H3 (descriptive, not tested).** Only the channel-aware gate's routing
responds to channel quality. Reported as the routing-vs-channel correlation; no
hypothesis test, because the other arms cannot read the channel by construction
and a test against a structural zero is meaningless.

Everything else measured is descriptive and carries no inferential claim.

---

## 2. Primary metric

Mean accuracy on the held-out split, averaged over the six channel levels
`torch.linspace(0, 1, 6)`, expressed in **accuracy points** (percentage points).
The analysis unit is the **paired per-seed difference** channel − decoy.

Pairing is by seed: both arms share the seed, the generated data, the
train/test split and the expert initialisation, so between-seed variance
cancels.

---

## 3. Smallest effect size of interest: **3.0 accuracy points**

Not chosen from the observed estimate — powering to an observed effect is
circular. Chosen on practical relevance, by two arguments that agree:

1. **Run-to-run usability.** The channel-aware arm's own seed-to-seed standard
   deviation is 2.78 points. An advantage smaller than one standard deviation of
   run-to-run variation cannot be relied on by someone who trains the model
   once. Below that, the architectural choice is not actionable.
2. **Share of the headline claim.** The published channel-vs-blind effect is
   +5.76 points. If the channel information accounts for less than roughly half
   of it, then the project's framing — that exposing channel state to the router
   is what helps — is not the right description, whatever the p-value.

An effect below 3.0 points that is nonetheless statistically detectable will be
reported as *detectable but below practical relevance*, not as support for the
claim.

---

## 4. Sample size: **60 seeds**

Paired two-sided test, α = 0.05, observed paired sd of the channel − decoy
difference in the exploratory run: **6.36 points**.

n = ((z₀.₉₇₅ + z₀.₈₀) · sd / δ)² = (2.802 · 6.36 / δ)²

| target effect δ | n for 80 % power |
|---:|---:|
| 3.0 pts (our SESOI) | 36 |
| 2.5 pts | 51 |
| **2.30 pts** | **60** |
| 2.0 pts | 80 |
| 1.46 pts (the exploratory estimate) | 150 |

**60 seeds** is chosen, not 36 and not 150:

- 36 is the bare minimum for the SESOI and leaves nothing for H2, whose cost
  endpoint had a wider relative spread in the exploratory run;
- 60 detects 2.30 points at 80 % power and 3.0 points at ~95 %, so a null
  result at n = 60 genuinely bounds the effect below practical relevance;
- 150 would be powered for 1.46 points, an effect we have already decided is
  not practically relevant, at four times the compute. Powering an experiment
  to an effect that would not change the conclusion is not worth the run.

The exploratory sd is itself an estimate from 15 seeds, so the realised power
may differ. The analysis will report the realised sd and the effect the final
sample could detect at 80 %.

---

## 5. Seeds

**1000–1059**, disjoint from the exploratory range 0–14. No seed used in an
exploratory run enters the confirmatory analysis. The exploratory results are
kept and reported separately; they are not pooled with these.

---

## 6. Random-number separation

Three independent sources, verified before the run rather than assumed:

| stream | source | must be |
|---|---|---|
| data generation, train/test split | `make_clusters(seed)`, `train_test_split(seed)` | identical across arms at a given seed |
| parameter initialisation of the experts and the local fallback | `torch.manual_seed(seed)` before constructing the model | identical across arms |
| batch index sequence and training channel samples | global torch RNG inside `train()` | identical across arms |
| decoy noise | the gate's own `torch.Generator`, seeded with the run seed | independent of the above, different per seed |

The decoy noise lives in its own generator precisely because drawing it from
the global RNG consumed draws that also drive batch sampling — which is what
invalidated the first version of this ablation. That failure is the reason this
section exists.

### Verification gate (runs first, aborts on failure)

`benchmarks/verify_protocol.py` asserts, for a sample of the confirmatory seeds:

1. the batch index sequence is **identical** across all four arms;
2. the training channel samples are **identical** across all four arms;
3. the expert and local-fallback initial weights are **identical** across arms
   (only the gate's first layer may differ, and only in width);
4. the decoy noise differs between seeds and is reproducible within a seed;
5. the decoy gate's output is unchanged when the channel is replaced by its
   opposite, proving it never reads the channel.

**If any check fails the confirmatory run does not start.**

---

## 7. Arms

Four, each justified. Arms were not added because they were cheap.

| arm | gate input | params | why it is here |
|---|---|---|---|
| `channel` | x, true channel | 6 031 | the claim |
| `decoy` | x, uniform noise | 6 031 | **the primary control** — matches capacity and the channel's marginal distribution (both U(0,1)) |
| `const` | x, constant 0.5 | 6 031 | separates *width* from *a varying input*: if `const` matches `decoy`, the benefit is the extra weights, not the variability |
| `blind` | x | 5 999 | connects to the published channel-vs-blind claim |

**Deliberately excluded, with reasons:**

- *Permuted channel* (channel values shuffled within the batch). The channel is
  sampled `torch.rand`, i.e. U(0,1), and the decoy is also U(0,1) — so a
  permuted-channel arm has the same marginal distribution as the decoy arm and
  tests the same thing. Adding it would be a second measurement of one control.
- *Wider hidden layer, no extra input.* `decoy` and `const` already match the
  channel arm's parameter count exactly, which is the comparison that matters.
  A wider-blind arm would test a different architecture, not this one.

---

## 8. Analysis plan

Fixed in advance; no alternative will be substituted after seeing the data.

- **Primary:** paired two-sided *t*-test on the 60 per-seed differences
  channel − decoy, α = 0.05, with a 10 000-resample bootstrap 95 % CI of the
  mean difference.
- **Sensitivity:** Wilcoxon signed-rank on the same differences. Reported
  alongside; it does not replace the primary test, and a disagreement between
  them will be reported as a disagreement.
- **Secondary (H2):** the same two tests on the cost differences. H2 is
  secondary and is not used to rescue H1.
- **Multiplicity:** one primary hypothesis, so no correction. The secondary and
  descriptive contrasts (channel − blind, decoy − blind, const − decoy,
  const − blind) are reported with intervals and explicitly labelled as not
  confirmatory.
- Every contrast is reported with its interval and the realised sample size,
  whatever the p-value.

### Decision rule, fixed now

| outcome | conclusion to be written |
|---|---|
| CI excludes 0 **and** point estimate ≥ 3.0 pts | H1 supported: the channel information drives the gain |
| CI excludes 0 **and** point estimate < 3.0 pts | statistically detectable, **below practical relevance**; the claim is not supported as framed |
| CI includes 0 | **not demonstrated.** Report the interval and the effect the sample could detect. This conclusion will be kept and published |

The third row is binding. If the advantage is not demonstrated, that is the
result, and the README will say so.

---

## 9. Stopping rules

- **No interim analysis.** No contrast is computed until all 60 seeds have
  finished. The runner writes one line per seed to `results/confirmatory.jsonl`
  and prints nothing but per-seed accuracies while running.
- **No optional stopping.** The run does not stop early on a favourable result,
  and is not extended on an unfavourable one. If more seeds are ever wanted,
  that is a new, separately pre-registered experiment.
- **Resumption:** the runner is resumable by seed so a stopped process can
  continue. Resuming is not an interim look: no contrast is computed on partial
  data.
- **Exclusions:** none planned. A seed is excluded only if a run raises an
  exception, in which case the exception and the seed are recorded and the seed
  is re-run once with identical settings. Divergent-but-completed runs are kept.

---

## 10. What this experiment cannot settle

- Anything outside the synthetic task: four Gaussian clusters with an XOR split,
  a scalar channel drawn uniformly, an analytic cost model.
- Whether channel-aware routing helps a real MoE language model over a real
  radio link. Nothing here speaks to that.
- The size of the effect in other configurations — a different number of
  experts, a different β, a harder task.

---

## 11. Deviation log

Any departure from this document is recorded below, with its reason, before the
analysis is reported. An empty section means the protocol was followed.

*(empty at time of writing)*
