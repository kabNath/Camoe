"""The pre-registered analysis of the confirmatory experiment, and only that.

PREREGISTRATION.md section 8 fixes the analysis; this script executes it. It
refuses to run on a partial results file, because section 9 forbids interim
analysis and the cheapest way to honour that is to make looking impossible
rather than merely discouraged.

Nothing here is chosen after seeing the data. The primary estimate, the primary
test, which method governs when the two disagree, the sensitivity analysis, and
the six-way decision rule were all written down before the first seed ran. The
only thing this script decides is which row of that rule the data land in.

    python benchmarks/analyze_confirmatory.py
    python benchmarks/analyze_confirmatory.py --json results/confirmatory_analysis.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np

SEEDS = list(range(1000, 1060))
SESOI = 3.0                 # accuracy points, PREREGISTRATION.md section 3
ALPHA = 0.05
N_BOOT = 10_000
BOOT_SEED = 0               # fixed in advance so the interval is reproducible

PRIMARY = ("channel", "decoy")
SECONDARY_CONTRASTS = [
    ("channel", "blind"),
    ("decoy", "blind"),
    ("const", "decoy"),
    ("const", "blind"),
    ("channel", "const"),
]

IN = pathlib.Path("results/confirmatory.jsonl")


def load(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"{path} does not exist. Run benchmarks/confirmatory.py first.")
    records, excluded = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        (excluded if rec.get("excluded") else records).append(rec)
    return records, excluded


def gate(records: list[dict], excluded: list[dict]) -> None:
    """Section 9: no contrast until every seed is in."""
    have = {r["seed"] for r in records}
    missing = [s for s in SEEDS if s not in have]
    if missing:
        sys.exit(
            f"REFUSING TO ANALYSE.\n\n"
            f"{len(have)}/{len(SEEDS)} seeds present; {len(missing)} missing: "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}\n\n"
            f"PREREGISTRATION.md section 9 forbids interim analysis. Finish the "
            f"run (python benchmarks/confirmatory.py) and analyse once."
        )
    if excluded:
        print(f"NOTE: {len(excluded)} seed(s) excluded after a second failure: "
              f"{[r['seed'] for r in excluded]}")
    extra = sorted(have - set(SEEDS))
    if extra:
        sys.exit(f"REFUSING TO ANALYSE. Seeds outside the pre-registered range "
                 f"are present: {extra}. The analysis is defined on 1000-1059.")


def bootstrap_ci(diffs: np.ndarray, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    means = rng.choice(diffs, size=(n_boot, diffs.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


def paired_t(diffs: np.ndarray):
    try:
        from scipy import stats
    except ImportError:
        return None, None
    t, p = stats.ttest_rel(diffs, np.zeros_like(diffs))
    return float(t), float(p)


def wilcoxon(diffs: np.ndarray):
    try:
        from scipy import stats
    except ImportError:
        return None, None
    if np.allclose(diffs, 0):
        return None, None
    s, p = stats.wilcoxon(diffs)
    return float(s), float(p)


def detectable_at_80(sd: float, n: int):
    """The effect this realised sample could detect at 80 % power."""
    try:
        from scipy import stats
    except ImportError:
        return None
    z_a = stats.norm.ppf(1 - ALPHA / 2)
    z_b = stats.norm.ppf(0.80)
    return float((z_a + z_b) * sd / np.sqrt(n))


def classify(lo: float, hi: float, point: float, delta: float = SESOI) -> tuple[str, str]:
    """The decision rule from PREREGISTRATION.md section 8, applied unchanged.

    Read off the bootstrap CI, because the interval says which effects remain
    compatible with the data and a p-value does not. The order of these tests
    matters and is the pre-registered order.
    """
    if hi < 0:
        return ("underperformance",
                "the channel-aware gate is WORSE than the capacity-matched "
                "control; report it")
    if lo > delta:
        return ("demonstrated practical relevance",
                "the channel information drives the gain, at a size that matters")
    if lo > 0:
        if point >= delta:
            return ("statistical superiority, estimated practical relevance",
                    "a real advantage; its size is consistent with mattering but "
                    "is not established at the SESOI")
        return ("statistical superiority, practical relevance not established",
                "detectable but small; the claim is not supported as framed")
    # The interval contains zero.
    if lo > -delta and hi < delta:
        return ("practically equivalent",
                "no advantage of a size that would matter; the capacity "
                "explanation stands")
    return ("inconclusive",
            "the experiment cannot separate 'no effect' from 'an effect that "
            "matters'. Report the interval and what it would take to resolve")


def contrast(records, a: str, b: str, field: str):
    by_seed = {r["seed"]: r for r in records}
    diffs = np.asarray([by_seed[s][a][field] - by_seed[s][b][field]
                        for s in sorted(by_seed)], dtype=float)
    return diffs


def describe(diffs, label, scale=1.0):
    point = float(diffs.mean()) * scale
    sd = float(diffs.std(ddof=1)) * scale
    lo, hi = bootstrap_ci(diffs)
    t, p = paired_t(diffs)
    return dict(contrast=label, n=int(diffs.size), point=point, sd=sd,
                ci95=[lo * scale, hi * scale], t=t, p=p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(IN))
    ap.add_argument("--json", default="results/confirmatory_analysis.json")
    args = ap.parse_args()

    records, excluded = load(pathlib.Path(args.input))
    gate(records, excluded)
    records.sort(key=lambda r: r["seed"])
    n = len(records)

    print("=" * 74)
    print(f"CAMoE confirmatory analysis — {n} seeds, "
          f"{SEEDS[0]}–{SEEDS[-1]}")
    print("Analysis fixed in PREREGISTRATION.md section 8 before the first seed ran.")
    print("=" * 74)

    # ---- arm summaries -------------------------------------------------
    arms = ("channel", "decoy", "const", "blind")
    print(f"\n{'arm':>9} {'accuracy':>18} {'cost':>18} {'params':>8} "
          f"{'route r':>9}")
    summary = {}
    for a in arms:
        acc = np.asarray([r[a]["acc"] for r in records]) * 100.0
        cost = np.asarray([r[a]["cost"] for r in records])
        rr = np.asarray([r[a]["route_r"] for r in records])
        summary[a] = dict(
            acc_mean=float(acc.mean()), acc_sd=float(acc.std(ddof=1)),
            cost_mean=float(cost.mean()), cost_sd=float(cost.std(ddof=1)),
            route_r_mean=float(rr.mean()), route_r_min=float(rr.min()),
            route_r_max=float(rr.max()),
            n_params=int(records[0][a]["n_params"]),
        )
        print(f"{a:>9} {acc.mean():>9.2f} ± {acc.std(ddof=1):>5.2f} "
              f"{cost.mean():>10.4f} ± {cost.std(ddof=1):>5.4f} "
              f"{records[0][a]['n_params']:>8} {rr.mean():>9.3f}")

    # ---- primary -------------------------------------------------------
    a, b = PRIMARY
    d_acc = contrast(records, a, b, "acc") * 100.0
    prim = describe(d_acc, f"{a} - {b} (accuracy, points)")
    t, p = prim["t"], prim["p"]
    w, wp = wilcoxon(d_acc)
    lo, hi = prim["ci95"]
    category, conclusion = classify(lo, hi, prim["point"])
    det = detectable_at_80(prim["sd"], n)

    print(f"\n{'-' * 74}\nPRIMARY (H1): paired {a} − {b}, accuracy points\n{'-' * 74}")
    print(f"  point estimate            {prim['point']:+.3f}")
    print(f"  95% bootstrap CI          [{lo:+.3f}, {hi:+.3f}]   "
          f"({N_BOOT} resamples, seed {BOOT_SEED})")
    if p is not None:
        print(f"  paired t-test             t = {t:+.3f}, p = {p:.4f}")
    if wp is not None:
        print(f"  Wilcoxon (sensitivity)    W = {w:.1f}, p = {wp:.4f}")
    print(f"  realised paired sd        {prim['sd']:.3f}")
    if det is not None:
        print(f"  detectable at 80% power   {det:.3f} points at n = {n}")

    if p is not None:
        t_sig = p < ALPHA
        ci_sig = not (lo <= 0 <= hi)
        if t_sig != ci_sig:
            print(f"\n  DISAGREEMENT: the t-test says "
                  f"{'significant' if t_sig else 'not significant'} while the "
                  f"bootstrap CI {'excludes' if ci_sig else 'contains'} zero.")
            print(f"  Section 8 fixed the bootstrap CI as governing, so the "
                  f"conclusion follows the interval.")
            print(f"  Both are reported; the disagreement is not resolved by "
                  f"picking the convenient one.")

    print(f"\n  SESOI = {SESOI:.1f} points")
    print(f"  CATEGORY: {category.upper()}")
    print(f"  {conclusion}")

    # ---- secondary H2 --------------------------------------------------
    d_cost = contrast(records, a, b, "cost")
    sec = describe(d_cost, f"{a} - {b} (routing cost)")
    print(f"\n{'-' * 74}\nSECONDARY (H2): paired {a} − {b}, routing cost\n{'-' * 74}")
    print(f"  point estimate            {sec['point']:+.4f}")
    print(f"  95% bootstrap CI          [{sec['ci95'][0]:+.4f}, {sec['ci95'][1]:+.4f}]")
    if sec["p"] is not None:
        print(f"  paired t-test             p = {sec['p']:.4f}")
    print(f"  H2 is secondary and is not used to rescue H1.")

    # ---- other contrasts, labelled -------------------------------------
    print(f"\n{'-' * 74}\nOTHER CONTRASTS — NOT CONFIRMATORY\n{'-' * 74}")
    print("Reported with intervals for completeness. No decision rests on them,")
    print("and no multiplicity correction is applied because none is claimed.")
    print(f"\n{'contrast':>20} {'points':>9} {'95% CI':>22} {'p':>8}")
    others = []
    for x, y in SECONDARY_CONTRASTS:
        dd = contrast(records, x, y, "acc") * 100.0
        res = describe(dd, f"{x} - {y} (accuracy, points)")
        others.append(res)
        ci = f"[{res['ci95'][0]:+.2f}, {res['ci95'][1]:+.2f}]"
        pv = f"{res['p']:.4f}" if res["p"] is not None else "n/a"
        print(f"{x + ' - ' + y:>20} {res['point']:>+9.2f} {ci:>22} {pv:>8}")

    # ---- routing responsiveness ----------------------------------------
    print(f"\n{'-' * 74}\nROUTING RESPONSIVENESS (diagnostic, not an endpoint)\n{'-' * 74}")
    for arm in arms:
        s = summary[arm]
        swing = np.mean([r[arm]["remote_rate_best"] - r[arm]["remote_rate_worst"]
                         for r in records])
        print(f"  {arm:>9}  r = {s['route_r_mean']:+.3f} "
              f"[{s['route_r_min']:+.3f}, {s['route_r_max']:+.3f}]   "
              f"remote-rate swing {swing:+.3f}")
    print("  A gate that ignores the channel gives r = 0 and a flat rate. This")
    print("  says whether the mechanism is present, not whether it pays.")

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_seeds": n,
        "seeds": [r["seed"] for r in records],
        "excluded": [r["seed"] for r in excluded],
        "sesoi": SESOI,
        "arms": summary,
        "primary": dict(prim, wilcoxon_W=w, wilcoxon_p=wp,
                        detectable_at_80_power=det,
                        category=category, conclusion=conclusion),
        "secondary_h2": sec,
        "other_contrasts": others,
    }
    pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(f"\nwrote {args.json}")
    print("\nWhatever row applies is written into the README and kept "
          "(section 8).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
