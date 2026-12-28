"""
Reproducible random numbers.

There is no global random state in ApxKit. Every random quantity has a *name*, and its
values depend on the root seed and that name only::

    uniforms((1000, 3), 42, "points", "uniform", 3)

So nothing depends on what was computed before, on the order of the dimensions, or on which
scales are part of a run.

The numbers are derived from the raw 64-bit output of PCG64, which NumPy guarantees not to
change between versions (the higher-level ``Generator`` methods carry no such guarantee).
"""

import hashlib

import numpy as np


def uniforms(shape: tuple[int, ...], seed: int, *name: str | int) -> np.ndarray:
    """
    Uniform random numbers in the open interval (0, 1), identified by ``seed`` and ``name``.

    The numbers are filled row by row, so a smaller request is always a prefix of a larger
    one: ``uniforms((10, d), ...)`` equals ``uniforms((99, d), ...)[:10]``. This is what makes
    the random point sets nested across scales.
    """
    label = "/".join(str(part) for part in (seed, *name))
    entropy = int.from_bytes(hashlib.sha256(label.encode()).digest(), "little")
    raw = np.random.PCG64(entropy).random_raw(int(np.prod(shape)))
    # 53 random bits, shifted by half a step so that 0 and 1 are never produced.
    return (((raw >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53).reshape(shape)
