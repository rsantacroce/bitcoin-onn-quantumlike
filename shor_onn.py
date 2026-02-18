"""
ONN-Based Period-Finding for Shor's Algorithm

Attempts to replicate Shor's period-finding subroutine using coupled
phase oscillators (Kuramoto model) and classical DFT readout.

Given f(x) = a^x mod N, Shor's algorithm finds the period r such that
a^r ≡ 1 (mod N). The quantum advantage comes from evaluating f(x) in
superposition — a single query encodes all O(r) values simultaneously.

This classical analog computes f(x) sequentially for x = 0..K-1,
maps values to oscillator phases, applies Kuramoto coupling, and
extracts the period via FFT. The sequential evaluation is where the
exponential advantage is lost: we perform O(K) modular exponentiations
instead of O(1) quantum query.

This is a research/educational implementation demonstrating exactly
where and why ONNs fail to replicate quantum speedup for factoring.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from math import gcd

from quantum_tunneling import QuantumTunneling


@dataclass
class ShorONNConfig:
    """Configuration for ONN-based period-finding."""

    num_oscillators: int = 64       # Number of oscillators (DFT resolution)
    coupling_strength: float = 0.3  # Kuramoto coupling K
    tunneling_temperature: float = 1.0
    tunneling_probability: float = 0.1
    decoherence_rate: float = 0.01
    dt: float = 0.01               # Integration time step
    transient_steps: int = 100      # Kuramoto coupling steps before DFT readout
    noise_sigma: float = 0.05       # Noise level for decoherence
    top_k_periods: int = 5          # Number of candidate periods to try


class ShorONNPeriodFinder:
    """
    ONN-based period-finding for Shor's algorithm.

    Architecture:
    1. Phase encoding: theta_i = 2*pi * (a^i mod N) / N
    2. Kuramoto coupling to enhance phase correlations
    3. DFT readout for period extraction
    4. Period verification and GCD factoring

    Critical limitation: Step 1 computes a^i mod N sequentially for
    each oscillator — O(K) evaluations vs O(1) quantum query.
    """

    def __init__(self, a: int, N: int, config: Optional[ShorONNConfig] = None):
        self.a = a
        self.N = N
        self.config = config or ShorONNConfig()

        K = self.config.num_oscillators

        # Build coupling matrix (nearest-neighbor + long-range decay)
        self.coupling_matrix = self._build_coupling_matrix()

        # Natural frequencies (slight disorder)
        self.omega = np.random.normal(0, 0.1, size=K)

        # Tunneling engine
        self.tunneling = QuantumTunneling(self.config.tunneling_temperature)

        # Metrics
        self.modexp_evaluations = 0
        self.coupling_steps = 0

    def _build_coupling_matrix(self) -> np.ndarray:
        """Build Kuramoto coupling matrix with nearest-neighbor + long-range."""
        K_osc = self.config.num_oscillators
        K_coup = self.config.coupling_strength

        M = np.zeros((K_osc, K_osc), dtype=np.float32)

        # Nearest-neighbor (ring topology)
        for i in range(K_osc - 1):
            M[i, i + 1] = K_coup
            M[i + 1, i] = K_coup
        M[0, K_osc - 1] = K_coup
        M[K_osc - 1, 0] = K_coup

        # Long-range decay (1/r^1.5)
        for i in range(K_osc):
            for j in range(i + 2, K_osc):
                c = K_coup * 0.3 / (abs(j - i) ** 1.5)
                if c > 0.005:
                    M[i, j] = c
                    M[j, i] = c

        return M

    def _encode_modular_exp(self) -> np.ndarray:
        """
        Encode f(x) = a^x mod N into oscillator phases.

        theta_i = 2*pi * (a^i mod N) / N

        This is the classical analog of the quantum register encoding.
        Each evaluation is O(log N) for modular exponentiation.
        Total: O(K * log N) — vs O(log N) for quantum superposition.
        """
        K = self.config.num_oscillators
        phases = np.zeros(K)

        val = 1  # a^0 mod N
        for i in range(K):
            phases[i] = 2.0 * np.pi * val / self.N
            val = (val * self.a) % self.N
            self.modexp_evaluations += 1

        return phases

    def _evolve(self, phases: np.ndarray, steps: int) -> np.ndarray:
        """
        Evolve oscillator phases via Kuramoto dynamics.

        dtheta_i/dt = omega_i + (K/N) * sum_j M_ij * sin(theta_j - theta_i)
        + tunneling + decoherence
        """
        K = self.config.num_oscillators
        dt = self.config.dt

        for _ in range(steps):
            # Kuramoto coupling
            diff = phases[np.newaxis, :] - phases[:, np.newaxis]
            coupling = np.sum(self.coupling_matrix * np.sin(diff), axis=1) / K
            phases = (phases + dt * (self.omega + coupling)) % (2 * np.pi)

            # Tunneling
            if self.config.tunneling_probability > 0:
                for i in range(K):
                    if np.random.random() < self.config.tunneling_probability:
                        energy_fn = lambda phi: np.sin(phi) ** 2
                        phases[i] = self.tunneling.apply_tunneling(phases[i], energy_fn)

            # Decoherence
            if self.config.decoherence_rate > 0:
                noise = np.random.normal(0, self.config.decoherence_rate, size=K)
                phases = (phases + noise) % (2 * np.pi)

            self.coupling_steps += 1

        return phases

    def _extract_period_dft(self, phases: np.ndarray) -> List[int]:
        """
        Extract candidate periods via FFT on the phase array.

        Classical analog of the quantum Fourier transform step.
        The QFT itself has bond dimension ~8 (Chen et al., 2023)
        and is classically simulable — it's NOT the quantum barrier.
        """
        K = self.config.num_oscillators

        # Compute complex amplitudes from phases
        signal = np.exp(1j * phases)

        # FFT
        spectrum = np.fft.fft(signal)
        magnitudes = np.abs(spectrum[1:K // 2])  # Skip DC, use positive freqs

        # Find top-k peaks
        top_k = self.config.top_k_periods
        if len(magnitudes) < top_k:
            top_k = len(magnitudes)

        peak_indices = np.argsort(magnitudes)[-top_k:][::-1]

        # Convert frequency indices to candidate periods
        candidates = []
        for idx in peak_indices:
            freq = idx + 1  # +1 because we skipped DC
            if freq > 0:
                # Period = K / frequency
                period = round(K / freq)
                if period > 1 and period not in candidates:
                    candidates.append(period)

        # Also try continued fraction convergents of peak_freq / K
        # (this is what real Shor's algorithm does)
        for idx in peak_indices:
            freq = idx + 1
            for r_candidate in range(2, min(self.N, K)):
                # Check if freq/K ≈ s/r for some integer s
                if abs(freq * r_candidate - round(freq * r_candidate / K) * K) < 2:
                    if r_candidate not in candidates:
                        candidates.append(r_candidate)
                    break

        return candidates[:self.config.top_k_periods]

    def _verify_period(self, r: int) -> bool:
        """Check if r is a valid period: a^r ≡ 1 (mod N)."""
        if r <= 0 or r >= self.N:
            return False
        return pow(self.a, r, self.N) == 1

    def _period_to_factors(self, r: int) -> Optional[Tuple[int, int]]:
        """
        Use a valid period to attempt factoring N.

        If r is even, compute gcd(a^(r/2) ± 1, N).
        """
        if r % 2 != 0:
            return None

        half = r // 2
        x = pow(self.a, half, self.N)

        f1 = gcd(x - 1, self.N)
        f2 = gcd(x + 1, self.N)

        for f in [f1, f2]:
            if 1 < f < self.N:
                other = self.N // f
                if f * other == self.N:
                    return (min(f, other), max(f, other))

        return None

    def find_period(self, max_attempts: int = 10, verbose: bool = False) -> Optional[int]:
        """
        Main period-finding loop.

        For each attempt: encode → evolve → DFT → verify.

        Returns:
            The period r if found, else None.
        """
        for attempt in range(max_attempts):
            # 1. Encode f(x) = a^x mod N into phases
            phases = self._encode_modular_exp()

            # 2. Evolve with Kuramoto dynamics
            phases = self._evolve(phases, self.config.transient_steps)

            # 3. Extract candidate periods via DFT
            candidates = self._extract_period_dft(phases)

            if verbose:
                print(f"  Attempt {attempt + 1}: candidates = {candidates}")

            # 4. Verify candidates
            for r in candidates:
                if self._verify_period(r):
                    if verbose:
                        print(f"  → Valid period found: r = {r}")
                    return r

            # Re-randomize natural frequencies for next attempt
            self.omega = np.random.normal(0, 0.1, size=self.config.num_oscillators)

        return None

    def factor(self, max_attempts: int = 10, verbose: bool = False) -> Optional[Tuple[int, int]]:
        """
        Factor N using ONN-based period-finding.

        Returns:
            Tuple of (p, q) factors if found, else None.
        """
        # Try multiple bases
        bases_tried = []
        for _ in range(max_attempts):
            # Choose a random base
            a = np.random.randint(2, self.N - 1)
            g = gcd(a, self.N)
            if g > 1:
                # Lucky: found factor without period-finding
                other = self.N // g
                return (min(g, other), max(g, other))

            self.a = a
            bases_tried.append(a)

            if verbose:
                print(f"Trying base a = {a}")

            r = self.find_period(max_attempts=3, verbose=verbose)
            if r is not None:
                result = self._period_to_factors(r)
                if result is not None:
                    return result

        return None


def brute_force_period(a: int, N: int) -> int:
    """Baseline: find period by brute force iteration."""
    val = a % N
    for r in range(1, N):
        if val == 1:
            return r
        val = (val * a) % N
    return N


def brute_force_factor(N: int) -> Optional[Tuple[int, int]]:
    """Baseline: trial division up to sqrt(N)."""
    if N < 4:
        return None
    if N % 2 == 0:
        return (2, N // 2)
    i = 3
    while i * i <= N:
        if N % i == 0:
            return (i, N // i)
        i += 2
    return None
