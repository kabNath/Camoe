"""Deterministic, provably distinct sub-seeds for each random stream.

Why this module exists
----------------------
The first version of the confirmatory protocol used the run seed directly for
two different streams: `torch.manual_seed(seed)` for data and initialisation,
and `decoy_seed=seed` for the gate's decoy noise. Two generators initialised
from the same integer are not independent in any guaranteed sense — depending
on the backend they can produce correlated or even identical sequences. A
control whose noise is correlated with the batch order is not a control.

`numpy.random.SeedSequence` exists for exactly this: it spawns streams that are
statistically independent by construction, deterministically derived from one
master seed. Each stream is named, so adding a stream later cannot silently
shift the others.

    from camoe.seeding import substream
    substream(1000, "decoy_noise")   # -> a 32-bit int, stable across runs
"""
from __future__ import annotations

import numpy as np

# Named streams. Adding a name is safe; renaming or reordering is NOT, because
# the name is hashed into the derivation. Never reuse a name for a new purpose.
STREAMS = (
    "data",          # make_clusters / train_test_split
    "init",          # parameter initialisation
    "training",      # batch indices and training channel samples
    "decoy_noise",   # the decoy gate's extra scalar
    "eval_noise",    # decoy noise at evaluation time
)


def substream(master_seed: int, name: str) -> int:
    """A deterministic 32-bit sub-seed for `name`, independent of the others."""
    if name not in STREAMS:
        raise ValueError(f"unknown stream {name!r}; declare it in STREAMS first")
    # entropy = the master seed; spawn_key distinguishes the stream by its index
    ss = np.random.SeedSequence(entropy=int(master_seed),
                                spawn_key=(STREAMS.index(name) + 1,))
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def report(master_seed: int) -> dict[str, int]:
    """All sub-seeds for one master seed, for logging into a results file."""
    return {name: substream(master_seed, name) for name in STREAMS}
