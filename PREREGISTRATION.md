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
- 60 detects 2.30 points at 80 % power and 3.0 points at ~95 %. **This does
  not mean a null result at n = 60 bounds the effect below the SESOI** — an
  earlier draft claimed that, and it is wrong. High power raises the chance
  of detecting a real effect of that size; it says nothing on its own about
  any particular non-significant outcome. Only the realised confidence
  interval bounds what remains compatible with the data, and section 8 makes
  the interval, not the power, decide;
- 150 would be powered for 1.46 points, an effect already judged not
  practically relevant, at **2.5x the compute of 60** (150/60), not 4x as an
  earlier draft of this document stated. Powering an experiment to an effect
  that would not change the conclusion is still not worth 2.5x the run.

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

Five streams, each derived from the run seed by a **named, deterministic
sub-seed** (`camoe.seeding.substream`, built on `numpy.random.SeedSequence`).

An earlier draft used the run seed directly for two different purposes —
`torch.manual_seed(seed)` and `decoy_seed=seed`. Two generators initialised
from the same integer are not independent in any guaranteed sense; depending
on the backend they can be correlated or identical. A control whose noise is
correlated with the batch order is not a control. `SeedSequence` spawns streams
that are independent by construction, and each stream is named so that adding
one later cannot silently shift the others.

| stream | consumer | requirement |
|---|---|---|
| `data` | `make_clusters`, `train_test_split` | identical across arms at a given seed |
| `init` | parameter initialisation | identical across arms for every shared module |
| `training` | batch indices and training channel samples | identical across arms |
| `decoy_noise` | the decoy gate during training | independent of all the above; different per seed |
| `eval_noise` | the decoy gate at evaluation | fixed within a seed, independent of `decoy_noise` |

All five sub-seeds are written into the results file for every run, so any
number can be traced to the exact streams that produced it.

### Verification gate (runs first, aborts on failure)

`benchmarks/verify_protocol.py` asserts, for a sample of the confirmatory seeds:

1. the batch index sequence is **identical** across all four arms;
2. the training channel samples are **identical** across all four arms;
3. the expert and local-fallback initial weights are **identical** across arms
   (only the gate's first layer may differ, and only in width);
4. the decoy noise differs between seeds and is reproducible within a seed;
5. the decoy and const gates' outputs are unchanged when the channel is
   replaced by its opposite, proving they never read it, and the channel
   gate's output does change;
6. the **gate** weights initialise identically across the three arms that
   share a gate architecture (channel, decoy, const), so those three differ
   only in what the extra feature carries;
7. the sub-seeds of the five streams are pairwise distinct for every
   confirmatory seed, and the `decoy_noise` and `training` streams produce
   uncorrelated sequences;
8. the decoy arm's evaluation is insensitive to which `eval_noise` draw is
   used — measured, not assumed, by re-evaluating a trained decoy model under
   several independent eval draws and reporting the spread. If that spread is
   an appreciable fraction of the SESOI, the primary metric for the decoy arm
   becomes the mean over 10 eval draws, and this document is amended before
   the run.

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

- **Primary estimate:** the mean paired difference channel − decoy over the 60
  seeds, with a **10 000-resample bootstrap 95 % CI** (percentile).
- **Primary test:** paired two-sided *t*-test, α = 0.05.
- **Governing rule when they disagree:** the **bootstrap CI governs the
  conclusion**, the *t*-test is reported alongside. The CI makes no normality
  assumption, and the exploratory differences were visibly skewed (−10.6 to
  +16.9 points at n = 15). A disagreement is reported as a disagreement, never
  resolved by picking the more convenient of the two.
- **Sensitivity:** Wilcoxon signed-rank on the same differences.
- **Secondary (H2):** the same three on the cost differences. H2 is secondary
  and is not used to rescue H1.
- **Multiplicity:** one primary hypothesis, so no correction. All other
  contrasts (channel − blind, decoy − blind, const − decoy, const − blind) are
  reported with intervals and labelled not confirmatory.
- The realised paired sd and the effect the realised sample could detect at
  80 % power are reported whatever the outcome.

### Decision rule, fixed now

δ is the SESOI, 3.0 accuracy points. The conclusion is read off **the bootstrap
CI**, because the interval says which effects remain compatible with the data
and a p-value does not.

| CI for channel − decoy | category | conclusion to be written |
|---|---|---|
| entirely above +δ | **demonstrated practical relevance** | the channel information drives the gain, at a size that matters |
| excludes 0, point estimate ≥ +δ, lower bound below +δ | **statistical superiority, estimated practical relevance** | a real advantage; its size is consistent with mattering but is not established at δ |
| excludes 0, point estimate < +δ | **statistical superiority, practical relevance not established** | detectable but small; the claim is not supported as framed |
| contains 0, **and lies entirely within (−δ, +δ)** | **practically equivalent** | no advantage of a size that would matter; the capacity explanation stands |
| contains 0, **and extends beyond ±δ** | **inconclusive** | the experiment cannot separate "no effect" from "an effect that matters". Report the interval and what it would take to resolve |
| entirely below 0 | **underperformance** | the channel-aware gate is worse; report it |

Two rows carry weight and are stated explicitly because they are easy to
conflate. A CI containing zero **does not** by itself mean the effect is below
practical relevance — only the fourth row licenses that, and only because the
whole interval sits inside the equivalence band. The fifth row is a confession
that the experiment was too small for the question, not a null result.

Whatever row applies, it is written into the README and kept.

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

**2026-12-15, before any confirmatory seed was run.** Eight corrections
applied to this document after review, all recorded here rather than silently
edited:

1. removed the claim that high power lets a non-significant result bound the
   effect below the SESOI (section 4);
2. rebuilt the decision rule around six named outcome categories, separating
   statistical superiority, estimated practical relevance, demonstrated
   practical relevance, practical equivalence, inconclusiveness and
   underperformance (section 8);
3. made the bootstrap CI, not the p-value, govern the conclusion, and stated
   what happens when the *t*-test and the CI disagree (section 8);
4. replaced same-integer generator seeding with named deterministic sub-streams
   (`camoe.seeding`, section 6);
5. added a gate-initialisation check across the three arms that share a gate
   architecture (section 6, gate check 6);
6. added a sub-seed independence check (gate check 7);
7. added a measurement of the decoy arm's sensitivity to the evaluation noise
   draw, with a pre-committed amendment if the spread is material (gate check 8);
8. corrected the compute ratio: 150 seeds is 2.5x 60 seeds, not 4x (section 4).

No confirmatory seed had been executed when these were made.
