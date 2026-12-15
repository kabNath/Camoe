"""The confirmatory experiment, run exactly as PREREGISTRATION.md fixes it.

This script deliberately does almost nothing. It trains the four arms on each
of the 60 pre-registered seeds and appends one line per seed to
`results/confirmatory.jsonl`. It computes no contrast, no mean, no interval and
no p-value, and it prints nothing but per-seed accuracies.

That restraint is the point. Section 9 of the pre-registration forbids interim
analysis, and the cheapest way to honour that is for the runner to be incapable
of it. Analysis lives in `benchmarks/analyze_confirmatory.py`, which refuses to
run until all 60 seeds are present.

Resumable by design: seeds already in the results file are skipped, so a
stopped process continues where it left off. Resuming is not an interim look --
nothing is aggregated on the way through.

    python benchmarks/confirmatory.py                    # all 60 seeds
    python benchmarks/confirmatory.py --chunk 10          # the next 10 only
    python benchmarks/confirmatory.py --verify-only       # run the gate, stop

The verification gate (`benchmarks/verify_protocol.py`) runs first and aborts
the experiment if any of its 14 checks fails.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

from camoe.data import make_clusters, train_test_split
from camoe.model import ChannelAwareMoE
from camoe.seeding import STREAMS, report as seed_report, substream
from camoe.train import TrainConfig, evaluate_by_channel, train

# Pre-registration section 5. Disjoint from the exploratory range 0-14.
SEEDS = list(range(1000, 1060))

# Pre-registration section 7. Order fixed so the results file is stable.
ARMS = {
    "channel": dict(channel_aware=True, decoy_scalar=False, const_scalar=False),
    "decoy": dict(channel_aware=False, decoy_scalar=True, const_scalar=False),
    "const": dict(channel_aware=False, decoy_scalar=False, const_scalar=True),
    "blind": dict(channel_aware=False, decoy_scalar=False, const_scalar=False),
}

LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9]
OUT = pathlib.Path("results/confirmatory.jsonl")


@torch.no_grad()
def routing_response(model, X, levels):
    """Remote-routing rate against channel quality: correlation and endpoints.

    Recorded per seed because a channel-aware gate that ignores the channel is
    a silent failure the accuracy numbers alone would not reveal. It is not a
    pre-registered endpoint and no decision depends on it.
    """
    rates = []
    for c in levels:
        cb = torch.full((len(X), 1), float(c))
        _, route_idx, _ = model.hard_route(X, cb)
        rates.append(float((route_idx != model.local_idx).float().mean()))
    rates = np.asarray(rates)
    lv = np.asarray([float(c) for c in levels])
    r = 0.0 if rates.std() < 1e-12 else float(np.corrcoef(lv, rates)[0, 1])
    return r, float(rates[0]), float(rates[-1])


def run_one_seed(seed: int, steps: int) -> dict:
    """One seed, four arms, streams separated as section 6 requires."""
    sub = seed_report(seed)

    # `data` stream: the dataset is identical across arms at a given seed.
    X, y = make_clusters(seed=sub["data"])
    Xtr, ytr, Xte, yte = train_test_split(X, y, seed=sub["data"])

    out = {
        "seed": seed,
        "substreams": sub,
        "steps": steps,
        "levels": LEVELS,
        "torch": torch.__version__,
        "finished_utc": None,
    }

    for name, kw in ARMS.items():
        # `init` stream: every shared module starts from identical weights, so
        # the arms differ only in what the extra gate feature carries.
        torch.manual_seed(sub["init"])
        extra = {"decoy_seed": sub["decoy_noise"]} if kw["decoy_scalar"] else {}
        model = ChannelAwareMoE(**kw, **extra)

        # `training` stream: identical batch indices and training channel
        # samples across all four arms.
        train(model, Xtr, ytr, TrainConfig(steps=steps, seed=sub["training"]))

        # `eval_noise` stream: fixed within a seed, independent of the noise the
        # decoy gate saw while training. Check 8 of the gate measured the
        # evaluation spread at sd 0.0045-0.0053 accuracy points against a
        # pre-committed 0.02 threshold, so a single draw stands and the
        # pre-registration needed no amendment.
        if kw["decoy_scalar"]:
            model.gate.decoy_seed = sub["eval_noise"]
            model.gate.reset_decoy_rng()

        res = evaluate_by_channel(model, Xte, yte, LEVELS)
        r, lo, hi = routing_response(model, Xte, LEVELS)
        out[name] = {
            "acc": float(np.mean(res["accuracy"])),
            "cost": float(np.mean(res["comm_cost"])),
            "acc_by_level": [float(v) for v in res["accuracy"]],
            "cost_by_level": [float(v) for v in res["comm_cost"]],
            "route_r": r,
            "remote_rate_worst": lo,
            "remote_rate_best": hi,
            "n_params": int(sum(p.numel() for p in model.parameters())),
        }

    out["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return out


def done_seeds() -> set[int]:
    if not OUT.exists():
        return set()
    seen = set()
    for line in OUT.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            seen.add(int(json.loads(line)["seed"]))
        except (json.JSONDecodeError, KeyError, ValueError):
            # A line cut short by a stopped process. Its seed is re-run.
            continue
    return seen


def run_gate() -> bool:
    """Section 6: the gate runs first and the experiment aborts if it fails."""
    print("Verification gate (PREREGISTRATION.md section 6)...", flush=True)
    proc = subprocess.run(
        [sys.executable, "benchmarks/verify_protocol.py"],
        capture_output=True, text=True,
    )
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        print("\nGATE FAILED -- the confirmatory run does not start.")
        return False
    print("Gate passed.\n", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=0,
                    help="run at most this many outstanding seeds, then stop")
    ap.add_argument("--skip-gate", action="store_true",
                    help="only for a resumed chunk whose gate already passed")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if not args.skip_gate and not run_gate():
        return 1
    if args.verify_only:
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = done_seeds()
    todo = [s for s in SEEDS if s not in have]
    if args.chunk:
        todo = todo[: args.chunk]

    print(f"{len(have)}/{len(SEEDS)} seeds already recorded; "
          f"running {len(todo)} now.", flush=True)

    for i, seed in enumerate(todo, 1):
        t0 = time.time()
        try:
            rec = run_one_seed(seed, args.steps)
        except Exception as exc:  # section 9: record, re-run once, then give up
            print(f"  seed {seed} raised {type(exc).__name__}: {exc}; retrying once",
                  flush=True)
            try:
                rec = run_one_seed(seed, args.steps)
            except Exception as exc2:
                with OUT.open("a") as fh:
                    fh.write(json.dumps({"seed": seed, "excluded": True,
                                         "exception": f"{type(exc2).__name__}: {exc2}"}) + "\n")
                print(f"  seed {seed} EXCLUDED after a second failure", flush=True)
                continue

        with OUT.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

        # Per-seed accuracies only. No contrast, no running mean (section 9).
        accs = "  ".join(f"{a}={rec[a]['acc']:.4f}" for a in ARMS)
        print(f"  [{i}/{len(todo)}] seed {seed}  {accs}  ({time.time() - t0:.0f}s)",
              flush=True)

    remaining = len(SEEDS) - len(done_seeds())
    if remaining:
        print(f"\n{remaining} seeds remain. Re-run to continue; no contrast is "
              f"computed until all {len(SEEDS)} are present.")
    else:
        print(f"\nAll {len(SEEDS)} seeds recorded in {OUT}. "
              f"Analysis: python benchmarks/analyze_confirmatory.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
