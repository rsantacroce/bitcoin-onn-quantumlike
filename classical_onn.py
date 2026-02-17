"""
Classical Oscillatory Neural Network for ECDLP

A standard Kuramoto-model ONN used as a baseline.
No quantum-like features: no tunneling, no amplitude amplification,
no entanglement-biased coupling.  Just coupled oscillators with
nearest-neighbor weights and random-walk dynamics.

This provides the "classical ONN" leg of the three-way comparison:
    Random Search  vs  Classical ONN  vs  Quantum-Like ONN
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List

from secp256k1 import Secp256k1, Point
from quantum_onn import _cached_eval  # reuse the LRU-cached oracle


@dataclass
class ClassicalONNConfig:
    """Configuration for the classical ONN solver."""

    num_oscillators: int = 256      # One oscillator per key bit
    coupling_strength: float = 0.3  # Kuramoto coupling constant K
    natural_freq_spread: float = 0.1  # Spread of natural frequencies
    dt: float = 0.01                # Integration time step
    noise_sigma: float = 0.05       # Gaussian noise amplitude
    samples_per_step: int = 50      # Candidates sampled per iteration


class ClassicalONNECDLP:
    """
    Classical (non-quantum-like) ONN solver for ECDLP.

    Uses standard Kuramoto model:
        dθ_i/dt = ω_i + (K/N) Σ_j sin(θ_j − θ_i) + noise

    Candidate keys are read from the binary phase pattern
    (θ > π → bit 1, else bit 0).
    """

    def __init__(
        self,
        target_public_key: Point,
        config: Optional[ClassicalONNConfig] = None,
    ):
        if target_public_key is None:
            raise ValueError("Target public key cannot be the point at infinity.")

        self.target_Qx, self.target_Qy = target_public_key
        self.config = config or ClassicalONNConfig()
        N = self.config.num_oscillators

        # Oscillator state: phases in [0, 2π)
        self.phases = np.random.uniform(0, 2 * np.pi, size=N)

        # Natural frequencies (slight disorder breaks symmetry)
        self.omega = np.random.normal(0, self.config.natural_freq_spread, size=N)

        # Nearest-neighbor coupling matrix (symmetric ring)
        self.K_matrix = np.zeros((N, N), dtype=np.float32)
        for i in range(N - 1):
            self.K_matrix[i, i + 1] = self.config.coupling_strength
            self.K_matrix[i + 1, i] = self.config.coupling_strength
        # Wrap-around
        self.K_matrix[0, N - 1] = self.config.coupling_strength
        self.K_matrix[N - 1, 0] = self.config.coupling_strength

        # Search state
        self.iteration: int = 0
        self.best_candidate: int = 0
        self.best_distance: float = float('inf')
        self.distance_history: List[float] = []

    def _step(self) -> None:
        """One Kuramoto integration step."""
        N = self.config.num_oscillators
        dt = self.config.dt

        # Phase differences: diff[i,j] = phases[j] - phases[i]
        diff = self.phases[np.newaxis, :] - self.phases[:, np.newaxis]
        coupling = np.sum(self.K_matrix * np.sin(diff), axis=1) / N

        # Euler integration
        noise = np.random.normal(0, self.config.noise_sigma, size=N)
        self.phases = (self.phases + dt * (self.omega + coupling) + noise) % (2 * np.pi)

    def _read_candidate(self) -> int:
        """Convert current phase pattern to a candidate private key."""
        bits = (self.phases > np.pi).astype(int)
        key = 0
        for i, b in enumerate(bits):
            key |= (int(b) << i)
        key = key % (Secp256k1.n - 1) + 1
        return key

    def evaluate_candidate(self, private_key: int) -> float:
        """Evaluate candidate using the shared LRU-cached oracle."""
        return _cached_eval(private_key, self.target_Qx, self.target_Qy)

    def solve(self, max_iterations: int = 100_000, verbose: bool = True) -> Optional[int]:
        """
        Run the classical ONN search.

        Args:
            max_iterations: Maximum number of evolution steps.
            verbose: Print progress.

        Returns:
            The private key if found, else None.
        """
        if verbose:
            print("=" * 70)
            print("CLASSICAL ONN ECDLP SOLVER")
            print("=" * 70)
            print(f"Oscillators:        {self.config.num_oscillators}")
            print(f"Coupling K:         {self.config.coupling_strength}")
            print(f"Noise sigma:        {self.config.noise_sigma}")
            print(f"Samples/step:       {self.config.samples_per_step}")
            print("=" * 70)

        for iteration in range(max_iterations):
            self.iteration = iteration

            # 1. Evolve dynamics
            self._step()

            # 2. Sample multiple candidates by adding small phase noise
            for _ in range(self.config.samples_per_step):
                # Slight perturbation for diversity
                perturbed = (self.phases + np.random.normal(0, 0.3, size=len(self.phases))) % (2 * np.pi)
                bits = (perturbed > np.pi).astype(int)
                key = 0
                for i, b in enumerate(bits):
                    key |= (int(b) << i)
                key = key % (Secp256k1.n - 1) + 1

                dist = self.evaluate_candidate(key)

                if dist < self.best_distance:
                    self.best_distance = dist
                    self.best_candidate = key

                if dist == 0.0:
                    if verbose:
                        print(f"\n{'=' * 70}")
                        print(f"SOLUTION FOUND at iteration {iteration}")
                        print(f"Private Key: {key}  (0x{key:x})")
                        print(f"{'=' * 70}")
                    return key

            # 3. Record metrics
            if iteration % 100 == 0:
                self.distance_history.append(self.best_distance)

            # 4. Log
            if verbose and (iteration + 1) % 1000 == 0:
                print(
                    f"Iter {iteration + 1:7d} | "
                    f"Best dist: {self.best_distance:.4e}"
                )

        if verbose:
            print(f"\nMax iterations ({max_iterations}) reached.")
            print(f"Best distance: {self.best_distance:.4e}")
        return None
