"""Is CAMoE's gain the channel *information*, or just an extra gate input?

The headline comparison is channel-aware vs channel-blind. Those two gates do
not have the same input width: the channel-aware one takes `in_dim + 1`
features and therefore more parameters. A sceptical reviewer's first question
is whether the gain comes from the channel at all, or merely from giving the
router one more number to condition on.

This script adds the control that answers it. Three arms, identical protocol,
paired by seed:

    blind    gate sees x
    decoy    gate sees x and ONE EXTRA SCALAR of uniform noise, independent of
             the channel -- same input width and parameter count as channel,
             zero channel information. The cost model still uses the real channel.
    channel  gate sees x and the true channel quality

Reading the result. The quantity of interest is the paired channel-minus-decoy
contrast: same architecture, same input width, same parameter count, differing
only in whether the extra feature carries the channel or noise. Report it with
its interval and its power. Do NOT conclude equivalence from a non-significant
contrast, and do not compare one contrast's interval bound against another
contrast's point estimate -- an earlier version of this file did, and it is not
a valid test.

As measured here (15 seeds), decoy recovers most of the channel-aware accuracy
gain on its own and channel-minus-decoy is not significant. The comparison is
badly underpowered at this sample size: see the power line the script prints.

A note on the decoy's RNG, because it changed the answer. The decoy noise must
come from the gate's own generator, not the global one. Drawing from the global
RNG also consumes the draws that drive batch sampling, so the decoy arm trains
on a different batch sequence from the other two -- it is then not a clean
capacity control, and the contrast it produces is wrong. The generator is also
seeded per run seed, so replications do not share one noise sequence.

It also reports routing responsiveness: how much the gate's remote-routing rate
actually moves with the channel. A channel-aware gate that ignores the channel
would be a silent failure the accuracy numbers alone would not reveal.

    python benchmarks/ablation_decoy.py                  # 15 seeds, ~8 min CPU
    python benchmarks/ablation_decoy.py --seeds 5 --json results/ablation_decoy.json
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone

import numpy as np
import torch

from camoe.data import make_clusters, train_test_split
from camoe.model import ChannelAwareMoE
from camoe.seeding import substream
from camoe.train import TrainConfig, evaluate_by_channel, train

ARMS = {
    "blind":   dict(channel_aware=False, decoy_scalar=False),
    "decoy":   dict(channel_aware=False, decoy_scalar=True),
    "channel": dict(channel_aware=True,  decoy_scalar=False),
}


@torch.no_grad()
def routing_response(model, X, levels):
    """How strongly does the remote-routing rate track the channel?

    Returns (pearson_r, remote_rate_at_worst, remote_rate_at_best). A gate that
    ignores the channel gives r ~ 0 and a flat rate.
    """
    rates = []
    for c in levels:
        cb = torch.full((len(X), 1), float(c))
        _, route_idx, _ = model.hard_route(X, cb)
        rates.append(float((route_idx != model.local_idx).float().mean()))
    rates = np.array(rates)
    lv = np.array([float(c) for c in levels])
    if rates.std() < 1e-12:
        r = 0.0
    else:
        r = float(np.corrcoef(lv, rates)[0, 1])
    return r, float(rates[0]), float(rates[-1])


def run_seed(seed, steps, beta, levels):
    X, y = make_clusters(seed=seed)
    Xtr, ytr, Xte, yte = train_test_split(X, y, seed=seed)
    cfg = TrainConfig(steps=steps, beta=beta, seed=seed)
    out = {"seed": seed}
    for name, kw in ARMS.items():
        torch.manual_seed(seed)
        # The decoy noise stream is tied to the run seed. With a fixed
        # decoy_seed every replication would see the identical noise sequence,
        # which correlates the decoy arm's runs and breaks the paired design.
        m = ChannelAwareMoE(**kw, **({"decoy_seed": substream(seed, "decoy_noise")}
                                     if kw.get("decoy_scalar") else {}))
        train(m, Xtr, ytr, cfg)
        r = evaluate_by_channel(m, Xte, yte, levels)
        resp, lo, hi = routing_response(m, Xte, levels)
        out[name] = dict(acc=float(np.mean(r["accuracy"])),
                         cost=float(np.mean(r["comm_cost"])),
                         route_r=resp, remote_rate_worst=lo, remote_rate_best=hi)
    return out


def boot_ci(v, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(np.percentile(
        rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1), [2.5, 97.5]))


def power_analysis(sd_points, target_effect=3.0, alpha=0.05, power=0.80):
    """Paired-design sample size for a given effect, from the observed sd."""
    try:
        from scipy import stats
    except ImportError:
        return None
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    n = ((z_a + z_b) * sd_points / target_effect) ** 2
    return int(np.ceil(n))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--json", default="results/ablation_decoy.json")
    args = ap.parse_args(argv)

    levels = torch.linspace(0, 1, 6)
    rows = [run_seed(s, args.steps, args.beta, levels) for s in range(args.seeds)]
    for r in rows:
        print(f"seed {r['seed']:3d}: acc blind {r['blind']['acc']:.3f} | "
              f"decoy {r['decoy']['acc']:.3f} | channel {r['channel']['acc']:.3f}   "
              f"route_r channel={r['channel']['route_r']:+.2f} decoy={r['decoy']['route_r']:+.2f}",
              flush=True)

    print("\n" + "=" * 74)
    summary = {}
    for arm in ARMS:
        acc = np.array([r[arm]["acc"] for r in rows]) * 100
        cost = np.array([r[arm]["cost"] for r in rows])
        rr = np.array([r[arm]["route_r"] for r in rows])
        summary[arm] = dict(acc_mean=float(acc.mean()), acc_sd=float(acc.std(ddof=1)),
                            cost_mean=float(cost.mean()),
                            route_r_mean=float(rr.mean()), route_r_sd=float(rr.std(ddof=1)))
        print(f"{arm:8s} acc {acc.mean():6.2f} ± {acc.std(ddof=1):5.2f}   "
              f"cost {cost.mean():.4f}   routing-vs-channel r = {rr.mean():+.3f}")

    print("\n--- paired contrasts (accuracy points) ---")
    contrasts = {}
    for a, b in (("channel", "blind"), ("decoy", "blind"), ("channel", "decoy")):
        d = np.array([(r[a]["acc"] - r[b]["acc"]) * 100 for r in rows])
        lo, hi = boot_ci(d)
        entry = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), ci95=[float(lo), float(hi)],
                     wins=int((d > 0).sum()), n=len(d))
        try:
            from scipy import stats
            entry["paired_t_p"] = float(stats.ttest_rel(
                [r[a]["acc"] for r in rows], [r[b]["acc"] for r in rows]).pvalue)
            entry["wilcoxon_p"] = float(stats.wilcoxon(d).pvalue)
        except Exception:
            pass
        contrasts[f"{a}_minus_{b}"] = entry
        p = f"p = {entry.get('paired_t_p', float('nan')):.4f}"
        print(f"{a:8s} - {b:8s}: {d.mean():+6.2f} pts  95% CI "
              f"[{lo:+.2f}, {hi:+.2f}]  {p}  wins {entry['wins']}/{len(d)}")

    sd = summary["channel"]["acc_sd"]
    n_needed = power_analysis(np.array([(r["channel"]["acc"] - r["blind"]["acc"]) * 100
                                        for r in rows]).std(ddof=1))
    if n_needed:
        print(f"\npower: to detect a +3.0 point effect at alpha=0.05 with 80% power, "
              f"given the observed paired sd, you need ~{n_needed} seeds")

    if args.json:
        rec = dict(generated_by="benchmarks/ablation_decoy.py",
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   python=sys.version.split()[0], torch=torch.__version__,
                   steps=args.steps, beta=args.beta, n_seeds=args.seeds,
                   per_seed=rows, summary=summary, contrasts=contrasts,
                   seeds_for_3pt_effect_80pct_power=n_needed)
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2); fh.write("\n")
        print(f"wrote {args.json}")
    return rows, summary, contrasts


if __name__ == "__main__":
    main()
