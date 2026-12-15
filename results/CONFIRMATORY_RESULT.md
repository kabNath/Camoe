# The confirmatory result

Run 2026-12-15 on seeds 1000–1059, under `PREREGISTRATION.md` as written before
the first seed. Verification gate passed on every check. No interim analysis:
the runner printed per-seed accuracies and nothing else, and
`benchmarks/analyze_confirmatory.py` refuses to compute a contrast until all 60
seeds are present — a refusal that was exercised at 40 seeds.

## Primary hypothesis (H1): channel − decoy, accuracy

| | |
|---|---:|
| Point estimate | **+3.699 points** |
| 95 % bootstrap CI (10 000 resamples, seed 0) | **[+2.163, +5.210]** |
| Paired *t*-test | t = +4.700, p < 0.0001 |
| Wilcoxon signed-rank (sensitivity) | W = 368.0, p = 0.0001 |
| Realised paired sd | 6.097 |
| Detectable at 80 % power, n = 60 | 2.205 points |
| SESOI, fixed in advance | 3.0 points |

**Category, read off the pre-registered decision rule: statistical
superiority, estimated practical relevance.**

The interval excludes zero, so there is a real advantage. The point estimate
(3.699) exceeds the smallest effect size of interest (3.0), but the lower bound
(2.163) does not, so an effect below practical relevance remains compatible
with the data. The pre-registration fixed the wording for this row and it is
used unchanged: *a real advantage; its size is consistent with mattering but is
not established at the SESOI.*

What that rules out, specifically: this is **not** a demonstration that the
channel information buys an effect of 3 points or more. Only the first row of
the decision table — a CI entirely above the SESOI — would license that, and
this interval straddles it.

## This reverses the exploratory finding, and that is the point

| Run | n | channel − decoy | p |
|---|---:|---:|---:|
| Exploratory (ablation) | 15 | +1.46 | 0.39 |
| **Confirmatory** | **60** | **+3.70** | **< 0.0001** |

A result that moves from +1.46 (not significant) to +3.70 (p < 0.0001) when the
sample quadruples invites one obvious suspicion: that the experiment was
extended until it cooperated. It was not, and the record is checkable:

- the sample size was fixed at **60 seeds** in section 4 before any
  confirmatory seed ran, with the arithmetic shown and 150 seeds explicitly
  rejected as not worth 2.5x the compute;
- the seeds were fixed at **1000–1059**, disjoint from the exploratory 0–14,
  and none was swapped;
- section 9 forbids interim analysis and optional stopping. The runner is
  built so that no contrast can be computed during the run, and the analysis
  script refuses a partial file;
- `results/confirmatory.jsonl` holds one line per seed with the five sub-seeds
  that produced it, so any number traces to its streams.

The honest reading of the discrepancy is that **the exploratory estimate was
underpowered**, not that the confirmatory one is lucky. At n = 15 with a paired
sd near 6 points, the detectable effect at 80 % power was about 4.4 points; an
effect of 3.7 would have been missed more often than not. The exploratory p of
0.39 was never evidence of absence, which is why the pre-registration was
written rather than the question closed.

## Secondary hypothesis (H2): channel − decoy, routing cost

| | |
|---|---:|
| Point estimate | −0.0139 |
| 95 % bootstrap CI | [−0.0289, +0.0003] |
| Paired *t*-test | p = 0.0745 |

The interval contains zero, barely. H2 is secondary and is not used to support
H1. The cost advantage seen in the 15-seed study does not reach significance
here.

## Arms

| arm | gate input | params | accuracy | routing cost | routing *r* |
|---|---|---:|---|---|---:|
| `channel` | x, true channel | 6 031 | 75.10 ± 4.92 | 0.0370 ± 0.0293 | **+0.872** |
| `decoy` | x, uniform noise | 6 031 | 71.40 ± 6.64 | 0.0510 ± 0.0516 | 0.000 |
| `const` | x, constant 0.5 | 6 031 | 72.28 ± 5.82 | 0.0389 ± 0.0369 | 0.000 |
| `blind` | x | 5 999 | 72.30 ± 7.29 | 0.0620 ± 0.0781 | 0.000 |

## Other contrasts — not confirmatory

No decision rests on these and no multiplicity correction is applied, because
none is claimed.

| contrast | points | 95 % CI | p |
|---|---:|---|---:|
| channel − blind | +2.80 | [+0.46, +5.02] | 0.0194 |
| **channel − const** | **+2.82** | **[+1.38, +4.30]** | **0.0004** |
| decoy − blind | −0.90 | [−3.15, +1.17] | 0.4242 |
| const − decoy | +0.87 | [−0.53, +2.32] | 0.2353 |
| const − blind | −0.03 | [−2.28, +2.11] | 0.9815 |

Two of these are worth reading, with that caveat attached.

`channel − const` separates a *varying* extra input from merely a wider gate:
`const` has the channel arm's exact parameter count and an extra feature that
never changes. It sits with `blind` (−0.03, p = 0.98), which says the extra
weights on their own buy nothing. The channel arm is ahead of it by +2.82.

`decoy − blind` is −0.90 and not significant. In the 15-seed ablation the decoy
arm appeared to recover most of the channel arm's gain (+4.29, p = 0.037); at 60
seeds it does not. That earlier figure, like the +1.46, came from a sample too
small to support it.

## Routing responsiveness

Diagnostic, not an endpoint. It says whether the mechanism is present, not
whether it pays.

| arm | correlation with channel | range | remote-rate swing |
|---|---:|---|---:|
| `channel` | **+0.872** | [+0.717, +0.999] | +0.561 |
| `decoy` | 0.000 | [0.000, 0.000] | 0.000 |
| `const` | 0.000 | [0.000, 0.000] | 0.000 |
| `blind` | 0.000 | [0.000, 0.000] | 0.000 |

The channel-aware gate demonstrably reads the channel: its remote-routing rate
moves across more than half the available range as channel quality sweeps, and
correlates at +0.872 with it. The three controls are flat to machine precision,
which is the expected result and confirms they are controls rather than
accidentally channel-aware.

## Scope

Synthetic channel simulator, in this repository. These are not measurements on
real radio data, and nothing here establishes that the architecture transfers to
one. The verification gate, the seed separation and the decision rule address
*internal* validity — whether the measured difference is real given the
simulator — and say nothing about external validity.

Raw per-seed data: `results/confirmatory.jsonl`.
Full analysis output: `results/confirmatory_analysis.json`.
