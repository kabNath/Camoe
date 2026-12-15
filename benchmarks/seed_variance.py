"""How much of CAMoE's headline result is the seed?

`demo.py` trains one channel-aware model and one channel-blind baseline on
seed 0 and reports +5.8 accuracy points and -44% communication cost. Both
numbers are reproducible, but a single seed cannot say whether the effect is
real. This script runs the identical protocol over N paired seeds and reports
the distribution.

    python benchmarks/seed_variance.py                     # 15 seeds, ~3 min CPU
    python benchmarks/seed_variance.py --seeds 30 --json results/seed_variance.json

What it found at N=15 (committed in results/seed_variance.json):

  accuracy  mean +5.76 points, 95% CI [+2.20, +9.07], paired t p = 0.0073
            -> the accuracy effect is real
  cost      mean delta -0.05, 95% CI [-0.09, -0.01], paired t p = 0.040
            -> the cost effect is real but weaker
  cost %    mean -180%, sd 700%, range -2668% to +95%
            -> the PERCENTAGE is not a reportable statistic: on seeds where the
               baseline's cost is already near zero the ratio explodes. Report
               the absolute difference.
  both      the channel-aware gate wins on accuracy AND cost on 7 of 15 seeds

The honest summary is therefore "a significant mean accuracy gain and a smaller
significant cost reduction, with wide seed variance", not "wins on both axes".
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone

import numpy as np
import torch

from camoe.data import make_clusters, train_test_split
from camoe.model import ChannelAwareMoE
from camoe.train import TrainConfig, evaluate_by_channel, train


def run_one_seed(seed: int, steps: int, beta: float, levels: torch.Tensor) -> dict:
    """Train both arms on one seed under an identical protocol."""
    X, y = make_clusters(seed=seed)
    Xtr, ytr, Xte, yte = train_test_split(X, y, seed=seed)
    cfg = TrainConfig(steps=steps, beta=beta, seed=seed)

    torch.manual_seed(seed)
    ca = ChannelAwareMoE(channel_aware=True)
    train(ca, Xtr, ytr, cfg)

    torch.manual_seed(seed)
    bl = ChannelAwareMoE(channel_aware=False)
    train(bl, Xtr, ytr, cfg)

    rca = evaluate_by_channel(ca, Xte, yte, levels)
    rb = evaluate_by_channel(bl, Xte, yte, levels)
    return dict(
        seed=seed,
        ca_acc=float(np.mean(rca["accuracy"])), bl_acc=float(np.mean(rb["accuracy"])),
        ca_cost=float(np.mean(rca["comm_cost"])), bl_cost=float(np.mean(rb["comm_cost"])),
    )


def bootstrap_ci(v, n_resamples=10_000, seed=0, alpha=5.0):
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_resamples, len(v)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [alpha / 2, 100 - alpha / 2]))


def summarise(rows: list[dict]) -> dict:
    d_acc = np.array([r["ca_acc"] - r["bl_acc"] for r in rows]) * 100
    d_cost = np.array([r["ca_cost"] - r["bl_cost"] for r in rows])
    red = np.array([100 * (1 - r["ca_cost"] / r["bl_cost"]) if r["bl_cost"] > 0 else np.nan
                    for r in rows])
    out = {}
    for key, v in (("accuracy_points", d_acc), ("cost_absolute", d_cost),
                   ("cost_reduction_pct", red)):
        lo, hi = bootstrap_ci(v)
        out[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                        ci95=[float(lo), float(hi)],
                        min=float(v.min()), max=float(v.max()))
    out["wins_accuracy"] = int((d_acc > 0).sum())
    out["wins_cost"] = int((d_cost < 0).sum())
    out["wins_both"] = int(((d_acc > 0) & (d_cost < 0)).sum())
    out["n_seeds"] = len(rows)
    try:
        from scipy import stats
        out["paired_t_accuracy_p"] = float(
            stats.ttest_rel([r["ca_acc"] for r in rows], [r["bl_acc"] for r in rows]).pvalue)
        out["paired_t_cost_p"] = float(
            stats.ttest_rel([r["ca_cost"] for r in rows], [r["bl_cost"] for r in rows]).pvalue)
        out["wilcoxon_accuracy_p"] = float(stats.wilcoxon(d_acc).pvalue)
        out["wilcoxon_cost_p"] = float(stats.wilcoxon(d_cost).pvalue)
    except ImportError:
        pass
    return out


def make_figure(rows, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    d_acc = np.array([r["ca_acc"] - r["bl_acc"] for r in rows]) * 100
    d_cost = np.array([r["ca_cost"] - r["bl_cost"] for r in rows])
    grey, focal, warn = "#6B6B6B", "#0B5FA5", "#C2451E"

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, v, label, lo_hi in (
        (axes[0], d_acc, "Accuracy change (points)", summary["accuracy_points"]["ci95"]),
        (axes[1], d_cost, "Communication cost change", summary["cost_absolute"]["ci95"]),
    ):
        order = np.argsort(v)
        good = focal if ax is axes[0] else warn
        colors = [good if (x > 0) == (ax is axes[0]) else grey for x in v[order]]
        ax.bar(range(len(v)), v[order], color=colors, edgecolor="none")
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(v.mean(), color=focal, lw=1.2, ls="--")
        ax.fill_between([-0.6, len(v) - 0.4], lo_hi[0], lo_hi[1],
                        color=focal, alpha=0.12, lw=0)
        ax.set_xlim(-0.6, len(v) - 0.4)
        ax.set_xlabel("seed (sorted)")
        ax.set_ylabel(label)
        ax.set_xticks([])
    axes[0].set_title("Accuracy: gain is real but varies widely", loc="left")
    axes[1].set_title("Cost: smaller effect, 5 of 15 seeds go the wrong way", loc="left")
    axes[0].annotate(f"mean {d_acc.mean():+.1f}, 95% CI "
                     f"[{summary['accuracy_points']['ci95'][0]:+.1f}, "
                     f"{summary['accuracy_points']['ci95'][1]:+.1f}]",
                     xy=(0.04, 0.92), xycoords="axes fraction", fontsize=8, color=grey)
    axes[1].annotate(f"mean {d_cost.mean():+.3f}, 95% CI "
                     f"[{summary['cost_absolute']['ci95'][0]:+.3f}, "
                     f"{summary['cost_absolute']['ci95'][1]:+.3f}]",
                     xy=(0.04, 0.92), xycoords="axes fraction", fontsize=8, color=grey)
    for ax, letter in zip(axes, "ab"):
        ax.annotate(letter, xy=(-0.16, 1.05), xycoords="axes fraction",
                    fontweight="bold", fontsize=10)
    fig.suptitle(f"CAMoE vs channel-blind baseline, {len(rows)} paired seeds "
                 f"(dashed = mean, band = 95% CI)", fontsize=8, color=grey, y=1.06)
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(path)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--json", default="results/seed_variance.json")
    ap.add_argument("--figure", default="assets/seed_variance.png")
    args = ap.parse_args(argv)

    levels = torch.linspace(0, 1, 6)
    rows = []
    for s in range(args.seeds):
        rows.append(run_one_seed(s, args.steps, args.beta, levels))
        r = rows[-1]
        print(f"seed {s:3d}: acc {r['bl_acc']:.3f} -> {r['ca_acc']:.3f} "
              f"({r['ca_acc']-r['bl_acc']:+.3f}) | "
              f"cost {r['bl_cost']:.3f} -> {r['ca_cost']:.3f}", flush=True)

    summary = summarise(rows)
    print("\n" + "=" * 70)
    for k in ("accuracy_points", "cost_absolute", "cost_reduction_pct"):
        s = summary[k]
        print(f"{k:20s} mean {s['mean']:+9.2f}  sd {s['sd']:8.2f}  "
              f"95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]")
    print(f"\nwins on accuracy: {summary['wins_accuracy']}/{summary['n_seeds']}   "
          f"wins on cost: {summary['wins_cost']}/{summary['n_seeds']}   "
          f"wins on BOTH: {summary['wins_both']}/{summary['n_seeds']}")
    if "paired_t_accuracy_p" in summary:
        print(f"paired t  accuracy p={summary['paired_t_accuracy_p']:.2e}   "
              f"cost p={summary['paired_t_cost_p']:.2e}")

    if args.json:
        rec = dict(generated_by="benchmarks/seed_variance.py",
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   python=sys.version.split()[0], torch=torch.__version__,
                   steps=args.steps, beta=args.beta, per_seed=rows, summary=summary)
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2); fh.write("\n")
        print(f"wrote {args.json}")

    if args.figure:
        make_figure(rows, summary, args.figure)
        print(f"wrote {args.figure}")
    return rows, summary


if __name__ == "__main__":
    main()
