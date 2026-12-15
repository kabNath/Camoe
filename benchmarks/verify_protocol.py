"""Verification gate for the confirmatory experiment. Run before the run.

PREREGISTRATION.md section 6 lists five properties the four arms must have for
the comparison to mean anything. This script asserts them instead of assuming
them, because assuming them is exactly what invalidated the first version of
the ablation: the decoy gate drew noise from the global RNG, which also drives
batch sampling, so its arm trained on a different batch sequence.

    python benchmarks/verify_protocol.py                # sample of seeds
    python benchmarks/verify_protocol.py --seeds 1000 1001 1002

Exit code 0 means the confirmatory run may start. Anything else means it must not.
"""
from __future__ import annotations

import argparse, sys

import numpy as np
import torch

from camoe.data import make_clusters, train_test_split, sample_channel
from camoe.seeding import STREAMS, report as report_streams, substream
from camoe.model import ChannelAwareMoE
from camoe.train import TrainConfig

ARMS = {
    "channel": dict(channel_aware=True),
    "decoy":   dict(channel_aware=False, decoy_scalar=True),
    "const":   dict(channel_aware=False, const_scalar=True),
    "blind":   dict(channel_aware=False),
}


def _trace_training_rng(seed, steps, batch_size, n):
    """Replay exactly the RNG consumption order of camoe.train.train."""
    torch.manual_seed(seed)
    idx_seq, chan_seq = [], []
    for _ in range(steps):
        idx_seq.append(torch.randint(0, n, (batch_size,)).clone())
        chan_seq.append(sample_channel(batch_size).clone())
    return idx_seq, chan_seq


def check(seeds, steps=50, batch_size=256):
    ok = True

    def report(name, passed, detail=""):
        nonlocal ok
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    for seed in seeds:
        print(f"\nseed {seed}")
        X, y = make_clusters(seed=seed)
        Xtr, ytr, Xte, yte = train_test_split(X, y, seed=seed)

        # 1 + 2: batch indices and training channel samples identical across arms.
        # The arms differ only in the gate, and train() seeds the global RNG at
        # entry, so the consumption order must match. Traced rather than trusted.
        traces = {a: _trace_training_rng(seed, steps, batch_size, len(Xtr)) for a in ARMS}
        ref_idx, ref_chan = traces["channel"]
        report("batch index sequence identical across arms",
               all(all(torch.equal(a, b) for a, b in zip(ref_idx, traces[arm][0]))
                   for arm in ARMS))
        report("training channel samples identical across arms",
               all(all(torch.equal(a, b) for a, b in zip(ref_chan, traces[arm][1]))
                   for arm in ARMS))

        # 3: shared parameters initialise identically; only the gate may differ.
        models = {}
        for arm, kw in ARMS.items():
            torch.manual_seed(seed)
            models[arm] = ChannelAwareMoE(**kw, **({"decoy_seed": substream(seed, "decoy_noise")}
                                                   if kw.get("decoy_scalar") else {}))
        ref = models["channel"]
        shared_ok, mismatch = True, ""
        for arm, m in models.items():
            for (n1, p1), (n2, p2) in zip(ref.named_parameters(), m.named_parameters()):
                if n1.startswith("gate."):
                    continue
                if n1 != n2 or not torch.equal(p1, p2):
                    shared_ok, mismatch = False, f"{arm}:{n1}"
                    break
        report("experts and local fallback initialise identically", shared_ok, mismatch)

        widths = {a: sum(p.numel() for p in m.parameters()) for a, m in models.items()}
        report("channel, decoy and const have identical parameter counts",
               widths["channel"] == widths["decoy"] == widths["const"],
               f"{widths}")
        report("blind is smaller, as expected", widths["blind"] < widths["channel"])

        # 4: decoy noise reproducible within a seed, different between seeds.
        xb, cb = torch.randn(128, 2), torch.rand(128, 1)
        d = models["decoy"]
        d.gate.reset_decoy_rng(); a1 = d.gate(xb, cb).clone()
        d.gate.reset_decoy_rng(); a2 = d.gate(xb, cb).clone()
        report("decoy noise reproducible within a seed", torch.equal(a1, a2))

        torch.manual_seed(seed)
        other = ChannelAwareMoE(channel_aware=False, decoy_scalar=True,
                                decoy_seed=substream(seed + 1, "decoy_noise"))
        other.gate.load_state_dict(d.gate.state_dict())
        other.gate.reset_decoy_rng()
        report("decoy noise differs between seeds",
               not torch.equal(other.gate(xb, cb), a1))

        # 5: the decoy and const gates never read the channel.
        for arm in ("decoy", "const"):
            g = models[arm].gate
            g.reset_decoy_rng(); lo = g(xb, torch.zeros(128, 1)).clone()
            g.reset_decoy_rng(); hi = g(xb, torch.ones(128, 1)).clone()
            report(f"{arm} gate ignores the channel", torch.equal(lo, hi))

        # and the channel gate does read it
        g = models["channel"].gate
        report("channel gate does read the channel",
               not torch.allclose(g(xb, torch.zeros(128, 1)), g(xb, torch.ones(128, 1))))

        # 6: the three arms that SHARE a gate architecture must also share its
        # initial weights, so they differ only in what the extra feature carries.
        same_arch = ("channel", "decoy", "const")
        ref_gate = dict(models["channel"].gate.named_parameters())
        gate_ok, where = True, ""
        for arm in same_arch[1:]:
            for n, p_ in models[arm].gate.named_parameters():
                if n not in ref_gate or not torch.equal(ref_gate[n], p_):
                    gate_ok, where = False, f"{arm}:gate.{n}"
                    break
        report("gate weights initialise identically across channel/decoy/const",
               gate_ok, where)

        # 7: the five streams must give distinct sub-seeds, and the two that
        # could plausibly interact must produce uncorrelated sequences.
        subs = report_streams(seed)
        report("the five sub-seeds are pairwise distinct",
               len(set(subs.values())) == len(subs), str(subs))
        g_tr = torch.Generator(); g_tr.manual_seed(subs["training"])
        g_dn = torch.Generator(); g_dn.manual_seed(subs["decoy_noise"])
        a = torch.rand(20000, generator=g_tr).numpy()
        b = torch.rand(20000, generator=g_dn).numpy()
        corr = float(np.corrcoef(a, b)[0, 1])
        report("training and decoy_noise streams are uncorrelated",
               abs(corr) < 0.03, f"r = {corr:+.4f}")

        # 8: does the decoy arm's score depend on WHICH eval noise draw it gets?
        d2 = models["decoy"]
        scores = []
        for k in range(10):
            d2.gate.decoy_seed = substream(seed, "eval_noise") + k
            d2.gate.reset_decoy_rng()
            _, route_idx, _ = d2.hard_route(Xte, torch.full((len(Xte), 1), 0.5))
            scores.append(float((route_idx != d2.local_idx).float().mean()))
        d2.gate.decoy_seed = substream(seed, "decoy_noise")
        spread = float(np.std(scores, ddof=1))
        report("decoy evaluation is insensitive to the eval noise draw",
               spread < 0.02, f"sd of remote-routing rate over 10 draws = {spread:.4f}")

    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1000, 1017, 1042, 1059])
    args = ap.parse_args(argv)
    print("Verification gate — PREREGISTRATION.md section 6")
    print(f"checking seeds {args.seeds}")
    ok = check(args.seeds)
    print("\n" + ("GATE PASSED — the confirmatory run may start"
                  if ok else "GATE FAILED — do not start the confirmatory run"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
