"""Seeded Random Number Generator core for reproducible data generation."""

from typing import Any
import numpy as np


class SeededRNG:
    """Central seed management ensuring reproducible synthetic data generation across all modules."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    @property
    def rng(self) -> np.random.Generator:
        """Get the underlying NumPy random generator instance."""
        return self._rng

    def reset(self, new_seed: int | None = None) -> None:
        """Reset RNG state to initial seed or a new seed."""
        if new_seed is not None:
            self.seed = new_seed
        self._rng = np.random.default_rng(self.seed)

    def spawn_child_rng(self) -> np.random.Generator:
        """Spawn a child generator derived deterministically from the parent RNG."""
        child_seed = int(self._rng.integers(0, 2**31 - 1))
        return np.random.default_rng(child_seed)


# Global seed manager default instance
global_rng = SeededRNG(42)
