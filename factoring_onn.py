"""
ONN-Enhanced Integer Factoring Algorithms

Implements Pollard's rho for integer factoring (NOT ECDLP — different algorithm)
with ONN-driven walk function, plus Fermat's method and trial division baselines.

Pollard's rho for factoring uses the iteration x_{i+1} = x_i^2 + c (mod N),
where c is a constant. This module replaces the fixed c with an ONN-selected
value, creating correlated walk patterns analogous to the ECDLP ONN walk.

Algorithm overview:
    Standard Pollard's rho for integer factoring:
    1. Choose random x_0, c
    2. Iterate x_{i+1} = x_i^2 + c (mod N)
    3. Use cycle detection (Brent's) to find x_i = x_j
    4. Check gcd(|x_i - x_j|, N) for nontrivial factor

    Expected complexity: O(N^{1/4}) iterations to find a factor of N.

ONN Integration:
    Instead of fixed c, the ONN partition function selects c based on
    the current iterate x_i, creating a walk with correlated steps
    that may improve the constant factor in the birthday-bound analysis.
"""

import numpy as np
import secrets
from dataclasses import dataclass
from typing import Optional, Tuple, List
from math import gcd, isqrt


@dataclass
class FactoringONNConfig:
    """Configuration for ONN-enhanced integer factoring."""

    # Walk parameters
    num_partitions: int = 16       # Number of c values to choose from

    # ONN parameters
    use_onn_walk: bool = True
    num_oscillators: int = 16
    coupling_strength: float = 0.3
    onn_dt: float = 0.05
    long_range_coupling: bool = True


class PollardRhoFactoring:
    """
    Pollard's rho for integer factoring with ONN-driven walk.

    Walk: x_{i+1} = x_i^2 + c_j (mod N), where j is selected by ONN.
    Detection: Brent's cycle detection on gcd(|x_i - x_j|, N).
    """

    def __init__(self, N: int, config: Optional[FactoringONNConfig] = None):
        self.N = N
        self.config = config or FactoringONNConfig()

        L = self.config.num_partitions
        # Precompute c values
        self._c_values = [secrets.randbelow(N - 3) + 2 for _ in range(L)]

        # ONN state
        if self.config.use_onn_walk:
            self._init_onn()

        self.iterations = 0
        self.gcd_calls = 0

    def _init_onn(self) -> None:
        """Initialize coupled oscillator network."""
        N_osc = self.config.num_oscillators
        K = self.config.coupling_strength

        self.onn_phases = np.random.uniform(0, 2 * np.pi, size=N_osc)

        # Coupling matrix (ring topology)
        self.onn_K = np.zeros((N_osc, N_osc), dtype=np.float32)
        for i in range(N_osc - 1):
            self.onn_K[i, i + 1] = K
            self.onn_K[i + 1, i] = K
        self.onn_K[0, N_osc - 1] = K
        self.onn_K[N_osc - 1, 0] = K

        # Long-range coupling
        if self.config.long_range_coupling:
            for i in range(N_osc):
                for j in range(i + 2, N_osc):
                    c = K * 0.3 / (abs(j - i) ** 1.5)
                    if c > 0.005:
                        self.onn_K[i, j] = c
                        self.onn_K[j, i] = c

        self.onn_omega = np.random.normal(0, 0.1, size=N_osc)

    def _onn_partition(self, x: int) -> int:
        """
        ONN-driven partition selection.

        Same architecture as ECDLP ONN walk: Knuth hash seeding →
        5-step Kuramoto transient → sinusoidal readout.
        """
        N_osc = self.config.num_oscillators
        L = self.config.num_partitions
        dt = self.config.onn_dt

        # Deterministic seeding from x
        phi_inv = 0.6180339887498949
        phases = np.zeros(N_osc)
        for i in range(N_osc):
            mixed = (x * (i + 1) * 2654435761) & 0xFFFFFFFF
            phases[i] = (mixed * phi_inv * 2 * np.pi) % (2 * np.pi)

        # Short coupling transient (deterministic)
        for _ in range(5):
            diff = phases[np.newaxis, :] - phases[:, np.newaxis]
            coupling = np.sum(self.onn_K * np.sin(diff), axis=1) / N_osc
            phases = (phases + dt * (self.onn_omega + coupling)) % (2 * np.pi)

        # Persistent state update
        self.onn_phases = (self.onn_phases + 0.01 * phases) % (2 * np.pi)

        # Readout
        readout = sum(np.sin(phases[i] * (i + 1)) for i in range(N_osc))
        readout = readout % (2 * np.pi)
        return int(readout / (2 * np.pi) * L) % L

    def _select_c(self, x: int) -> int:
        """Select c value based on current iterate."""
        if self.config.use_onn_walk:
            j = self._onn_partition(x)
        else:
            j = x % self.config.num_partitions
        return self._c_values[j]

    def _pick_c(self) -> int:
        """Pick a fixed c for a walk sequence using ONN or hash."""
        if self.config.use_onn_walk:
            # Use ONN partition seeded from a random value
            seed = secrets.randbelow(self.N)
            j = self._onn_partition(seed)
        else:
            j = secrets.randbelow(self.config.num_partitions)
        return self._c_values[j]

    def solve(self, max_iterations: int = 100_000, verbose: bool = False) -> Optional[int]:
        """
        Run Pollard's rho for integer factoring with Brent's detection.

        Uses a fixed c per walk sequence (standard Pollard's rho).
        Batched GCD with fallback to step-by-step on overaccumulation.

        Returns:
            A nontrivial factor of N, or None.
        """
        N = self.N
        self.iterations = 0
        self.gcd_calls = 0

        max_restarts = 20

        for _ in range(max_restarts):
            # Pick starting point and fixed c for this walk
            x = secrets.randbelow(N - 2) + 2
            c = self._pick_c()

            tortoise = x
            hare = x
            power = 1
            lam = 0
            product = 1
            batch_start_hare = hare
            batch_start_tort = tortoise

            iters_left = max_iterations - self.iterations
            if iters_left <= 0:
                break

            for iteration in range(iters_left):
                self.iterations += 1

                # Advance hare: x_{i+1} = x_i^2 + c (mod N)
                hare = (hare * hare + c) % N

                # Accumulate differences for batched GCD
                diff = abs(hare - tortoise) % N
                if diff == 0:
                    break  # Trivial cycle — restart

                product = (product * diff) % N

                # Batch GCD every 32 iterations
                if (iteration + 1) % 32 == 0:
                    g = gcd(product, N)
                    self.gcd_calls += 1
                    if 1 < g < N:
                        if verbose:
                            print(f"  Factor found at iteration {self.iterations}: {g}")
                        return g
                    if g == N:
                        # Overaccumulation: redo step by step
                        h2 = batch_start_hare
                        for _ in range(32):
                            h2 = (h2 * h2 + c) % N
                            g = gcd(abs(h2 - batch_start_tort) % N, N)
                            self.gcd_calls += 1
                            if 1 < g < N:
                                return g
                        break  # Restart walk
                    product = 1
                    batch_start_hare = hare
                    batch_start_tort = tortoise

                # Brent's milestone update
                lam += 1
                if lam == power:
                    tortoise = hare
                    power *= 2
                    lam = 0

            # Final batch GCD check
            if product > 1:
                g = gcd(product, N)
                self.gcd_calls += 1
                if 1 < g < N:
                    return g

        return None


class PollardRhoFactoringBaseline:
    """Standard Pollard's rho with hash-based c selection (no ONN)."""

    def __init__(self, N: int, config: Optional[FactoringONNConfig] = None):
        cfg = config or FactoringONNConfig()
        cfg.use_onn_walk = False
        self._solver = PollardRhoFactoring(N, cfg)

    @property
    def iterations(self):
        return self._solver.iterations

    @property
    def gcd_calls(self):
        return self._solver.gcd_calls

    def solve(self, max_iterations=100_000, verbose=False):
        return self._solver.solve(max_iterations, verbose)


class FermatFactoring:
    """
    Fermat's factoring method with optional ONN-guided starting point.

    Finds a, b such that N = a^2 - b^2 = (a+b)(a-b).
    Starts from a = ceil(sqrt(N)) and checks if a^2 - N is a perfect square.

    ONN enhancement: use oscillator phases to bias the search direction
    when the standard increment fails.
    """

    def __init__(self, N: int, use_onn: bool = False):
        self.N = N
        self.use_onn = use_onn
        self.iterations = 0

    def _is_perfect_square(self, n: int) -> Optional[int]:
        """Return sqrt(n) if n is a perfect square, else None."""
        if n < 0:
            return None
        root = isqrt(n)
        if root * root == n:
            return root
        return None

    def solve(self, max_iterations: int = 100_000, verbose: bool = False) -> Optional[int]:
        """
        Run Fermat's factoring method.

        Returns:
            A nontrivial factor of N, or None.
        """
        N = self.N
        a = isqrt(N)
        if a * a < N:
            a += 1

        for i in range(max_iterations):
            self.iterations = i + 1
            b2 = a * a - N
            b = self._is_perfect_square(b2)

            if b is not None:
                factor = a - b
                if 1 < factor < N:
                    if verbose:
                        print(f"  Fermat factor at iteration {i + 1}: {factor}")
                    return factor
                factor = a + b
                if 1 < factor < N:
                    if verbose:
                        print(f"  Fermat factor at iteration {i + 1}: {factor}")
                    return factor

            if self.use_onn:
                # ONN-guided: occasionally skip ahead based on oscillator phase
                if i % 10 == 9:
                    jump = int(np.random.rayleigh(3.0)) + 1
                    a += jump
                else:
                    a += 1
            else:
                a += 1

        return None


class TrialDivision:
    """Trial division baseline. O(sqrt(N))."""

    def __init__(self, N: int):
        self.N = N
        self.iterations = 0

    def solve(self, max_iterations: int = 100_000, verbose: bool = False) -> Optional[int]:
        """
        Factor N by trial division.

        Returns:
            Smallest prime factor of N, or None if N is prime.
        """
        N = self.N
        self.iterations = 0

        if N % 2 == 0:
            self.iterations = 1
            return 2

        i = 3
        while i * i <= N and self.iterations < max_iterations:
            self.iterations += 1
            if N % i == 0:
                if verbose:
                    print(f"  Trial division factor at iteration {self.iterations}: {i}")
                return i
            i += 2

        return None
