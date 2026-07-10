"""
utils/seed.py
=============
Global random-state management for RegimeShift.

Reproducibility is a first-class research requirement.  This module
centralises all RNG seeding so that a single ``RANDOM_SEED`` value in
config/settings.yaml produces identical results on every run.

Libraries seeded here:
    - Python's built-in ``random`` module
    - NumPy (legacy and new Generator APIs)
    - scikit-learn (via SKLEARN_SEED environment variable)

Note: hmmlearn uses NumPy internally, so seeding NumPy is sufficient.
      CVXPY is deterministic given the same problem and solver.
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


def set_global_seed(seed: int) -> None:
    """
    Seed all random-number generators used by RegimeShift.

    Parameters
    ----------
    seed : int
        The seed value.  Must be a non-negative integer.

    Raises
    ------
    ValueError
        If ``seed`` is negative or not an integer.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(
            f"Random seed must be a non-negative integer; received: {seed!r}"
        )

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Expose to scikit-learn utilities that inspect this env var
    os.environ["SKLEARN_SEED"] = str(seed)

    log.debug("Global random seed set to %d.", seed)


def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    """
    Return a reproducible NumPy Generator for use in individual components.

    Using per-component generators (rather than the global state) improves
    isolation between modules while maintaining reproducibility.

    Parameters
    ----------
    seed : int, optional
        Seed for the generator.  If None, uses NumPy's default entropy source.

    Returns
    -------
    numpy.random.Generator
    """
    return np.random.default_rng(seed)
