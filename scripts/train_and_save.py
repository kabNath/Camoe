"""Train the three arms from a config and save reproducible checkpoints.

    python scripts/train_and_save.py                         # default config
    python scripts/train_and_save.py --config configs/default.yaml --out checkpoints

Each checkpoint stores the weights AND everything needed to reproduce them:
config, seed, torch version, and the evaluation the run produced. A checkpoint
without its protocol is not reproducible evidence.
"""
from __future__ import annotations

import argparse, json, hashlib, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from camoe.data import make_clusters, train_test_split
from camoe.model import ChannelAwareMoE
from camoe.seeding import substream
from camoe.train import TrainConfig, evaluate_by_channel, train

ARMS = {
    "channel": dict(channel_aware=True, decoy_scalar=False),
    "blind":   dict(channel_aware=False, decoy_scalar=False),
    "decoy":   dict(channel_aware=False, decoy_scalar=True),
}

DEFAULT = dict(seed=0, steps=2000, beta=5.0, lr=5e-3, batch_size=256,
               warmup_frac=0.4, load_balance=0.05,
               n_clusters=4, n_classes=8, in_dim=2)


def load_config(path: str | None) -> dict:
    cfg = dict(DEFAULT)
    if path:
        text = Path(path).read_text()
        try:
            import yaml
            cfg.update(yaml.safe_load(text) or {})
        except ImportError:                       # keep the script dependency-light
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if not line or ":" not in line:
                    continue
                k, v = (s.strip() for s in line.split(":", 1))
                if not v:
                    continue
                cfg[k] = float(v) if ("." in v or "e-" in v) else int(v)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args(argv)

    cfg = load_config(args.config if Path(args.config).exists() else None)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])

    X, y = make_clusters(seed=seed)
    Xtr, ytr, Xte, yte = train_test_split(X, y, seed=seed)
    tcfg = TrainConfig(steps=int(cfg["steps"]), lr=float(cfg["lr"]),
                       batch_size=int(cfg["batch_size"]), beta=float(cfg["beta"]),
                       warmup_frac=float(cfg["warmup_frac"]),
                       load_balance=float(cfg["load_balance"]), seed=seed)
    levels = torch.linspace(0, 1, 6)

    manifest = {}
    for arm in args.arms:
        torch.manual_seed(seed)
        extra = ({"decoy_seed": substream(seed, "decoy_noise")}
                 if ARMS[arm].get("decoy_scalar") else {})
        model = ChannelAwareMoE(n_clusters=int(cfg["n_clusters"]),
                                n_classes=int(cfg["n_classes"]),
                                in_dim=int(cfg["in_dim"]), **ARMS[arm], **extra)
        train(model, Xtr, ytr, tcfg)
        res = evaluate_by_channel(model, Xte, yte, levels)
        path = out / f"camoe_{arm}_seed{seed}.pt"
        payload = dict(
            arm=arm, arm_kwargs=ARMS[arm], config=cfg,
            state_dict=model.state_dict(),
            eval=dict(channel=res["channel"], accuracy=res["accuracy"],
                      comm_cost=res["comm_cost"],
                      mean_accuracy=float(np.mean(res["accuracy"])),
                      mean_comm_cost=float(np.mean(res["comm_cost"]))),
            torch_version=torch.__version__, python=sys.version.split()[0],
            saved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        torch.save(payload, path)
        # Two digests, because they answer different questions.
        #
        # sha256_16 covers the file as written. The payload embeds `saved_at`,
        # so this value changes on every run even when the weights are
        # bit-identical: it identifies one downloaded file, and it is NOT a
        # reproducibility check. Treating it as one is what let a stale
        # manifest sit next to corrected code without anything flagging it.
        #
        # weights_sha256_16 covers the state_dict tensor bytes alone, in sorted
        # key order. That is reproducible across runs and across machines with
        # the same seed and config, so two runs can be compared.
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        h = hashlib.sha256()
        for key in sorted(payload["state_dict"]):
            h.update(key.encode("utf-8"))
            h.update(payload["state_dict"][key].detach().cpu().numpy().tobytes())
        weights_digest = h.hexdigest()[:16]
        manifest[arm] = dict(file=path.name, sha256_16=digest,
                             weights_sha256_16=weights_digest,
                             mean_accuracy=payload["eval"]["mean_accuracy"],
                             mean_comm_cost=payload["eval"]["mean_comm_cost"],
                             params=sum(p.numel() for p in model.parameters()))
        print(f"{arm:8s} acc {payload['eval']['mean_accuracy']:.4f}  "
              f"cost {payload['eval']['mean_comm_cost']:.4f}  "
              f"params {manifest[arm]['params']}  sha {digest}  -> {path}")

    (out / "manifest.json").write_text(json.dumps(
        dict(config=cfg, seed=seed, arms=manifest,
             generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds")),
        indent=2) + "\n")
    print(f"\nwrote {out/'manifest.json'}")
    return manifest


if __name__ == "__main__":
    main()
