"""Convert a v0.1.0 checkpoint to safetensors plus a separate JSON sidecar.

Why this exists. The v0.1.0 checkpoints are ``torch.save`` pickles. Loading a
pickle executes code in it, so a consumer who downloads one from a public hub
has to trust the publisher. ``weights_only=True`` narrows that, but it is a
restriction on the unpickler rather than a format that cannot execute anything,
and it rejects the checkpoints' own metadata: ``arm_kwargs``, ``eval`` and the
digests live in the same pickle as the tensors, so a strict load either drops
them or needs an allowlist.

safetensors separates the two concerns. The tensor file is a flat buffer with a
length-prefixed header and no code path that can execute, and everything that
is not a tensor moves to a plain ``.json`` next to it, readable without torch.

**This does not touch v0.1.0.** The published release, its checksums and the
pre-registered results stand exactly as they are. This is a format proposal for
a future release, and the test beside it
(``tests/test_safetensors_roundtrip.py``) exists to prove the conversion is
lossless rather than to assert it.

    python scripts/to_safetensors.py --in checkpoints --out safetensors_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FORMAT_VERSION = 2


def weights_digest(state_dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        h.update(k.encode("utf-8"))
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def convert(pt_path: Path, out_dir: Path) -> dict:
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    state = {k: v.contiguous() for k, v in ck["state_dict"].items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / (pt_path.stem + ".safetensors")
    json_path = out_dir / (pt_path.stem + ".json")

    # The header carries only what identifies the weights. Everything
    # structured goes to the sidecar, so neither file needs the other to be
    # parsed, and neither needs torch to be read.
    save_file(state, st_path, metadata={
        "format_version": str(FORMAT_VERSION),
        "weights_sha256_16": weights_digest(state),
    })

    sidecar = {
        "format_version": FORMAT_VERSION,
        "weights_file": st_path.name,
        "weights_sha256_16": weights_digest(state),
        "arm_kwargs": ck.get("arm_kwargs", {}),
        "eval": ck.get("eval", {}),
        "source_pickle": pt_path.name,
        "source_pickle_sha256_16": hashlib.sha256(
            pt_path.read_bytes()).hexdigest()[:16],
        "note": (
            "Converted from the v0.1.0 release checkpoint. The v0.1.0 pickle "
            "remains the published artifact; this pair is a format proposal "
            "for a future release and changes no published number."
        ),
    }
    json_path.write_text(json.dumps(sidecar, indent=2) + "\n")
    return {
        "pickle": pt_path.name,
        "safetensors": st_path.name,
        "sidecar": json_path.name,
        "pickle_bytes": pt_path.stat().st_size,
        "safetensors_bytes": st_path.stat().st_size,
        "weights_sha256_16": sidecar["weights_sha256_16"],
    }


def verify(pt_path: Path, st_path: Path) -> tuple[bool, str]:
    """Reload both and compare tensor by tensor. Equality, not closeness."""
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    original = ck["state_dict"]
    restored = load_file(str(st_path))

    if set(original) != set(restored):
        missing = set(original) ^ set(restored)
        return False, f"key sets differ: {sorted(missing)}"
    for k in sorted(original):
        a, b = original[k], restored[k]
        if a.shape != b.shape:
            return False, f"{k}: shape {tuple(a.shape)} vs {tuple(b.shape)}"
        if a.dtype != b.dtype:
            return False, f"{k}: dtype {a.dtype} vs {b.dtype}"
        if not torch.equal(a, b):
            return False, f"{k}: values differ (max abs {float((a - b).abs().max())})"
    return True, f"{len(original)} tensors identical"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, default=Path("checkpoints"))
    ap.add_argument("--out", dest="dst", type=Path, default=Path("safetensors_v2"))
    args = ap.parse_args(argv)

    pts = sorted(args.src.glob("camoe_*.pt"))
    if not pts:
        raise SystemExit(f"error: no camoe_*.pt under {args.src}")

    records, all_ok = [], True
    for pt in pts:
        rec = convert(pt, args.dst)
        ok, detail = verify(pt, args.dst / rec["safetensors"])
        all_ok &= ok
        rec["roundtrip"] = detail
        records.append(rec)
        delta = rec["safetensors_bytes"] - rec["pickle_bytes"]
        print(f"  {pt.name:28s} -> {rec['safetensors']:34s} "
              f"{rec['pickle_bytes']:>7} -> {rec['safetensors_bytes']:>7} B "
              f"({delta:+d})  {'OK' if ok else 'FAIL'}: {detail}")

    (args.dst / "manifest.json").write_text(
        json.dumps({"format_version": FORMAT_VERSION, "files": records}, indent=2) + "\n")
    print(f"  wrote {args.dst / 'manifest.json'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
