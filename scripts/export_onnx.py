"""Export a CAMoE checkpoint to ONNX.

The export target is inference, and the model's training-time machinery reduces
cleanly there. ``forward`` builds its routing as a straight-through estimator::

    routing = hard + soft - soft.detach()

Under ``torch.no_grad`` the detached copy equals the live one, so the two soft
terms cancel exactly and ``routing == hard``: a hard top-1 one-hot. The export
therefore carries no gradient trick and no approximation, which is why the
equivalence test in ``tests/test_onnx_equivalence.py`` can demand bit-near
agreement rather than a loose tolerance.

Three outputs are exported, matching ``forward``:

    logits      (batch, n_classes)   class scores
    soft        (batch, n_routes)    softmax gate weights, before the hard pick
    comm_cost   (batch,)             remote_weight * (1 - channel) * TX_COST

Inputs take a dynamic batch axis, so one exported file serves a single
interactive query and a whole evaluation sweep.

The decoy arm needs a third input, and the reason is worth stating. Its gate
draws its noise scalar from a ``torch.Generator`` held on the module, advancing
that generator on every call. A traced graph cannot carry a mutable RNG stream,
so exporting it as-is fails outright with a ``prim::Constant`` of type
``Generator``. Rather than freeze one draw into the graph and pass it off as
the model, the decoy export takes

    decoy_noise (batch, 1)

as an explicit input. The caller supplies the scalar, which makes the ONNX
graph a faithful and now reproducible description of the arm. The PyTorch model
is not modified: v0.1.0 numerics, including the pre-registered 60-seed result,
are untouched.

A consequence of that same generator, documented here because it bites anyone
validating the published checkpoints: **decoy inference is not repeatable
within a process.** Four consecutive calls on the same input give 76.00, 75.75,
75.75, 75.75 per cent accuracy — the first call seeds the generator lazily, and
later calls continue the stream. A reported decoy number is therefore the first
call after loading, and re-running it in the same process will differ. The
channel and blind arms are unaffected and repeat exactly.

    python scripts/export_onnx.py --checkpoint checkpoints/camoe_channel_seed0.pt \
        --out onnx/camoe_channel_seed0.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from camoe.model import ChannelAwareMoE

OPSET = 17


def load_checkpoint(path: Path) -> tuple[ChannelAwareMoE, dict]:
    """Rebuild a model from a checkpoint, using only what the file records."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" not in ck:
        raise SystemExit(f"error: {path} has no 'state_dict'; not a CAMoE checkpoint")
    kwargs = ck.get("arm_kwargs")
    if kwargs is None:
        raise SystemExit(
            f"error: {path} has no 'arm_kwargs', so the architecture cannot be "
            "rebuilt from the file alone. Re-save with scripts/train_and_save.py."
        )
    model = ChannelAwareMoE(**kwargs)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


class _DecoyWithExplicitNoise(torch.nn.Module):
    """Wraps a decoy-gate model so the noise scalar arrives as an input.

    The wrapped graph is the same arithmetic the PyTorch model performs; the
    only change is where the scalar comes from. Nothing in ``camoe`` is
    modified, so the checkpoint's own numerics are untouched.
    """

    def __init__(self, model: ChannelAwareMoE):
        super().__init__()
        self.model = model

    def forward(self, features, channel_quality, decoy_noise):
        gate = self.model.gate
        inp = torch.cat([features, decoy_noise], dim=-1)
        gate_logits = gate.net(inp)
        soft = torch.nn.functional.softmax(gate_logits, dim=-1)
        hard = torch.nn.functional.one_hot(
            gate_logits.argmax(dim=-1), self.model.n_routes).float()
        # Under no_grad the straight-through terms cancel: routing == hard.
        routing = hard
        route_logits = self.model.route_outputs(features)
        logits = torch.einsum("br,brc->bc", routing, route_logits)
        remote_weight = (routing * self.model.route_is_remote).sum(dim=-1)
        from camoe.model import TX_COST
        comm_cost = remote_weight * (1.0 - channel_quality.squeeze(-1)) * TX_COST
        return logits, soft, comm_cost


def export(checkpoint: Path, out: Path, batch: int = 8) -> dict:
    model, ck = load_checkpoint(checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)

    in_dim = model.in_dim if hasattr(model, "in_dim") else 2
    x = torch.randn(batch, in_dim)
    channel = torch.rand(batch, 1)

    is_decoy = bool(getattr(model.gate, "decoy_scalar", False))
    if is_decoy:
        graph = _DecoyWithExplicitNoise(model).eval()
        args = (x, channel, torch.rand(batch, 1))
        input_names = ["features", "channel_quality", "decoy_noise"]
        dyn = {"decoy_noise": {0: "batch"}}
    else:
        graph = model
        args = (x, channel)
        input_names = ["features", "channel_quality"]
        dyn = {}

    with torch.no_grad():
        torch.onnx.export(
            graph,
            args,
            str(out),
            input_names=input_names,
            output_names=["logits", "soft_weights", "comm_cost"],
            dynamic_axes={
                "features": {0: "batch"},
                "channel_quality": {0: "batch"},
                "logits": {0: "batch"},
                "soft_weights": {0: "batch"},
                "comm_cost": {0: "batch"},
                **dyn,
            },
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {
        "source_checkpoint": checkpoint.name,
        "source_weights_sha256_16": _weights_digest(ck["state_dict"]),
        "onnx_file": out.name,
        "onnx_sha256": digest,
        "onnx_bytes": out.stat().st_size,
        "opset": OPSET,
        "arm_kwargs": ck.get("arm_kwargs", {}),
        "recorded_eval": ck.get("eval", {}),
        "decoy_noise_is_an_input": is_decoy,
        "inputs": (
            {"features": ["batch", in_dim], "channel_quality": ["batch", 1],
             "decoy_noise": ["batch", 1]}
            if is_decoy else
            {"features": ["batch", in_dim], "channel_quality": ["batch", 1]}
        ),
        "outputs": {
            "logits": ["batch", getattr(model, "n_classes", None)],
            "soft_weights": ["batch", model.n_routes],
            "comm_cost": ["batch"],
        },
    }
    return meta


def _weights_digest(state_dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        h.update(k.encode("utf-8"))
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, help="a single checkpoint to export")
    ap.add_argument("--out", type=Path, help="output .onnx path (with --checkpoint)")
    ap.add_argument("--all-from", type=Path,
                    help="directory of camoe_*.pt to export in one go")
    ap.add_argument("--out-dir", type=Path, default=Path("onnx"),
                    help="output directory (with --all-from)")
    args = ap.parse_args(argv)

    metas = []
    if args.all_from:
        ckpts = sorted(args.all_from.glob("camoe_*.pt"))
        if not ckpts:
            raise SystemExit(f"error: no camoe_*.pt under {args.all_from}")
        for c in ckpts:
            out = args.out_dir / (c.stem + ".onnx")
            metas.append(export(c, out))
            print(f"  {c.name} -> {out}  ({out.stat().st_size} bytes)")
        manifest = args.out_dir / "onnx_manifest.json"
        manifest.write_text(json.dumps({"opset": OPSET, "models": metas}, indent=2) + "\n")
        print(f"  wrote {manifest}")
    else:
        if not args.checkpoint or not args.out:
            raise SystemExit("error: give --checkpoint and --out, or --all-from")
        metas.append(export(args.checkpoint, args.out))
        print(f"  {args.checkpoint.name} -> {args.out} "
              f"({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
