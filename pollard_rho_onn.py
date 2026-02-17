"""
Hybrid Pollard's Rho with ONN-Driven Random Walk

Pollard's rho algorithm for ECDLP achieves O(√n) expected group
operations, which is optimal for generic groups.  The standard version
uses a hash-based partitioning function to create the pseudo-random walk.

This module replaces the hash-based walk with an oscillator-driven walk,
where coupled oscillator dynamics determine the "step" at each iteration.
The hypothesis: oscillator coupling creates quasi-periodic, low-discrepancy
walk patterns that might find collisions faster than hash-based walks
(better constant factor within the O(√n) bound).

Algorithm:
    Standard Pollard's rho for ECDLP on E(F_p):

    Given: G (generator), Q = k*G (target), n = ord(G)
    Find:  k such that Q = k*G

    Walk: Define a sequence of points W_i = a_i*G + b_i*Q where
          the step function updates (W, a, b) based on a partition
          of the group.

    If W_i = W_j (collision via Floyd's or Brent's cycle detection):
        a_i*G + b_i*Q = a_j*G + b_j*Q
        (a_i - a_j)*G = (b_j - b_i)*Q = (b_j - b_i)*k*G
        k = (a_i - a_j) * (b_j - b_i)^{-1} mod n

ONN Integration:
    Instead of partitioning into L classes by hash(W.x) % L, we use
    L coupled oscillators whose phases determine the step.  At each
    iteration, the oscillators evolve one step and their collective
    phase pattern selects the walk step.

    This gives:
    1. Correlated step selection (nearby points get similar steps)
    2. Quasi-periodic walk patterns (oscillator coupling)
    3. Deterministic walk (same oscillator state → same step)

References:
    - Pollard (1978): Monte Carlo methods for index computation
    - van Oorschot & Wiener (1999): Parallel collision search
    - Bernstein et al. (2013): Faster elliptic-curve discrete logarithms
"""

import numpy as np
import secrets
from dataclasses import dataclass
from typing import Optional, Tuple, List

from secp256k1 import Secp256k1, Point


def _randbelow(n: int) -> int:
    """Cryptographically secure random integer in [1, n-1]."""
    return secrets.randbelow(n - 1) + 1


@dataclass
class PollardRhoConfig:
    """Configuration for the Pollard's rho solver."""

    # Walk parameters
    num_partitions: int = 32       # Number of walk step classes (L)
    use_negation_map: bool = True  # Use negation map for ~0.886x speedup

    # ONN-driven walk parameters
    use_onn_walk: bool = True      # Use ONN instead of hash for step selection
    num_oscillators: int = 32      # Number of oscillators (= num_partitions)
    coupling_strength: float = 0.3 # Kuramoto coupling K
    onn_dt: float = 0.05           # ONN integration step
    onn_noise: float = 0.02        # ONN noise level
    long_range_coupling: bool = True  # Include 1/r^1.5 coupling

    # Cycle detection
    cycle_detection: str = "brent" # "brent" or "floyd"


class PollardRhoONN:
    """
    Pollard's rho ECDLP solver with ONN-driven random walk.

    The walk step function is driven by coupled oscillator dynamics
    instead of a simple hash partition, creating correlated walk
    patterns that may improve the constant factor in collision search.
    """

    def __init__(
        self,
        target_public_key: Point,
        config: Optional[PollardRhoConfig] = None,
    ):
        if target_public_key is None:
            raise ValueError("Target public key cannot be the point at infinity.")

        self.Q = target_public_key
        self.config = config or PollardRhoConfig()

        # The curve
        self.G = (Secp256k1.Gx, Secp256k1.Gy)
        self.n = Secp256k1.n
        self.p = Secp256k1.p

        # Precompute step multipliers for the random walk
        # Each partition i has random (r_i, s_i) such that step adds r_i*G + s_i*Q
        L = self.config.num_partitions
        self._r = [_randbelow(self.n) for _ in range(L)]
        self._s = [_randbelow(self.n) for _ in range(L)]

        # Precompute step points: R_i = r_i*G + s_i*Q
        self._step_points = []
        for i in range(L):
            rG = Secp256k1.scalar_mult_g(self._r[i])
            sQ = Secp256k1.scalar_mult(self._s[i], self.Q)
            R = Secp256k1.point_add(rG, sQ)
            self._step_points.append(R)

        # ONN state for walk function
        if self.config.use_onn_walk:
            self._init_onn()

        # Search state
        self.iteration: int = 0
        self.group_ops: int = 0   # Count of EC point operations

    # ------------------------------------------------------------------
    # ONN Walk Function
    # ------------------------------------------------------------------

    def _init_onn(self) -> None:
        """Initialize the coupled oscillator network for walk step selection."""
        N = self.config.num_oscillators
        K = self.config.coupling_strength

        self.onn_phases = np.random.uniform(0, 2 * np.pi, size=N)

        # Coupling matrix
        self.onn_K = np.zeros((N, N), dtype=np.float32)
        for i in range(N - 1):
            self.onn_K[i, i + 1] = K
            self.onn_K[i + 1, i] = K
        # Wrap-around
        self.onn_K[0, N - 1] = K
        self.onn_K[N - 1, 0] = K

        # Long-range coupling
        if self.config.long_range_coupling:
            for i in range(N):
                for j in range(i + 2, N):
                    c = K * 0.3 / (abs(j - i) ** 1.5)
                    if c > 0.005:
                        self.onn_K[i, j] = c
                        self.onn_K[j, i] = c

        # Natural frequencies (slight disorder)
        self.onn_omega = np.random.normal(0, 0.1, size=N)

    def _onn_partition(self, point_x: int) -> int:
        """
        Use ONN dynamics to select a partition for the walk step.

        Unlike hash(x) % L, we:
        1. Seed oscillator phases deterministically from x (mixing via xor + golden ratio)
        2. Run a short coupling transient (5 steps) to let oscillators interact
        3. Read out partition from the collective phase pattern

        This creates a point-dependent partition that:
        - Is deterministic (same x → same partition, required for cycle detection)
        - Has correlations: nearby x values get *related* but not identical partitions
        - Benefits from oscillator coupling (correlated exploration)

        The key insight: after seeding, the coupling transient creates a
        nonlinear mixing function of the input bits, analogous to mixing
        rounds in hash functions but with physics-inspired dynamics.
        """
        N = self.config.num_oscillators
        L = self.config.num_partitions
        dt = self.config.onn_dt

        # 1. Deterministic seeding from point x-coordinate
        # Use golden ratio hashing for bit mixing
        phi_inv = 0.6180339887498949  # 1/golden_ratio
        phases = np.zeros(N)
        for i in range(N):
            # Mix bits: different oscillators see different combinations of bits
            mixed = (point_x * (i + 1) * 2654435761) & 0xFFFFFFFF  # Knuth multiplicative hash
            phases[i] = (mixed * phi_inv * 2 * np.pi) % (2 * np.pi)

        # 2. Short coupling transient (deterministic — no noise)
        # This is the key: coupling creates nonlinear correlations between
        # phases that depend on the structure of the seeding
        for _ in range(5):
            diff = phases[np.newaxis, :] - phases[:, np.newaxis]
            coupling = np.sum(self.onn_K * np.sin(diff), axis=1) / N
            phases = (phases + dt * (self.onn_omega + coupling)) % (2 * np.pi)

        # Also evolve the persistent ONN state (for inter-step correlations)
        self.onn_phases = (self.onn_phases + 0.01 * phases) % (2 * np.pi)

        # 3. Read out: use individual oscillator phases, not just order parameter
        # Sum of sin(phase_i) weighted by position creates a richer mixing
        readout = 0.0
        for i in range(N):
            readout += np.sin(phases[i] * (i + 1))
        readout = readout % (2 * np.pi)

        partition = int(readout / (2 * np.pi) * L) % L
        return partition

    # ------------------------------------------------------------------
    # Walk Step Function
    # ------------------------------------------------------------------

    def _partition(self, point: Point) -> int:
        """
        Determine which partition a point belongs to.

        For hash walk: point.x % L
        For ONN walk:  oscillator-driven partition
        """
        if point is None:
            return 0

        x, _ = point
        L = self.config.num_partitions

        if self.config.use_onn_walk:
            return self._onn_partition(x)
        else:
            return int(x % L)

    def _walk_step(
        self,
        W: Point,
        a: int,
        b: int,
    ) -> Tuple[Point, int, int]:
        """
        One step of the random walk.

        Given W = a*G + b*Q, compute next point:
            W' = W + R_j    where j = partition(W)
            a' = a + r_j mod n
            b' = b + s_j mod n
        """
        j = self._partition(W)

        # W' = W + R_j (point addition)
        W_next = Secp256k1.point_add(W, self._step_points[j])
        self.group_ops += 1

        a_next = (a + self._r[j]) % self.n
        b_next = (b + self._s[j]) % self.n

        return W_next, a_next, b_next

    def _normalize_point(self, W: Point, a: int, b: int) -> Tuple[Point, int, int]:
        """
        Apply the negation map for speedup.

        If W.y > p/2, replace W with -W and negate the linear combination:
            -W = -(a*G + b*Q) = (-a)*G + (-b)*Q
        """
        if not self.config.use_negation_map or W is None:
            return W, a, b

        x, y = W
        if y > self.p // 2:
            W = (x, self.p - y)
            a = (-a) % self.n
            b = (-b) % self.n

        return W, a, b

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------

    def _solve_collision(self, a1: int, b1: int, a2: int, b2: int) -> Optional[int]:
        """
        Given a collision a1*G + b1*Q = a2*G + b2*Q, solve for k.

        k = (a1 - a2) * (b2 - b1)^{-1} mod n
        """
        da = (a1 - a2) % self.n
        db = (b2 - b1) % self.n

        if db == 0:
            return None  # Degenerate collision

        # Modular inverse of db
        try:
            db_inv = pow(db, -1, self.n)
        except (ValueError, ZeroDivisionError):
            return None

        k = (da * db_inv) % self.n

        # Verify
        kG = Secp256k1.scalar_mult_g(k)
        if kG == self.Q:
            return k

        return None

    def solve(self, max_iterations: int = 1_000_000, verbose: bool = True) -> Optional[int]:
        """
        Run Pollard's rho with cycle detection.

        Uses Brent's cycle detection (faster than Floyd's in practice):
        - Keep a "power of 2" milestone
        - Compare current point to milestone
        - When they match, we have a collision

        Args:
            max_iterations: Maximum walk steps.
            verbose: Print progress.

        Returns:
            The private key if found, else None.
        """
        walk_type = "ONN-driven" if self.config.use_onn_walk else "Hash-based"

        if verbose:
            print("=" * 70)
            print(f"POLLARD'S RHO ECDLP SOLVER ({walk_type})")
            print("=" * 70)
            print(f"Target Qx: {hex(self.Q[0])[:24]}...")
            print(f"Partitions:         {self.config.num_partitions}")
            print(f"Negation map:       {self.config.use_negation_map}")
            print(f"Cycle detection:    {self.config.cycle_detection}")
            if self.config.use_onn_walk:
                print(f"ONN oscillators:    {self.config.num_oscillators}")
                print(f"ONN coupling:       {self.config.coupling_strength}")
            print("=" * 70)

        if self.config.cycle_detection == "brent":
            return self._solve_brent(max_iterations, verbose)
        else:
            return self._solve_floyd(max_iterations, verbose)

    def _solve_brent(self, max_iterations: int, verbose: bool) -> Optional[int]:
        """Brent's cycle detection variant."""
        # Random starting point: a0*G + b0*Q
        a0 = _randbelow(self.n)
        b0 = _randbelow(self.n)
        W0 = Secp256k1.point_add(
            Secp256k1.scalar_mult_g(a0),
            Secp256k1.scalar_mult(b0, self.Q),
        )
        self.group_ops += 2

        W0, a0, b0 = self._normalize_point(W0, a0, b0)

        # Brent's algorithm
        # tortoise stays fixed at power-of-2 milestones
        # hare advances one step at a time
        tortoise_W, tortoise_a, tortoise_b = W0, a0, b0
        hare_W, hare_a, hare_b = W0, a0, b0

        power = 1
        lam = 1  # steps since last milestone

        for iteration in range(max_iterations):
            self.iteration = iteration

            # Advance hare
            hare_W, hare_a, hare_b = self._walk_step(hare_W, hare_a, hare_b)
            hare_W, hare_a, hare_b = self._normalize_point(hare_W, hare_a, hare_b)

            # Check for collision
            if hare_W == tortoise_W:
                k = self._solve_collision(hare_a, hare_b, tortoise_a, tortoise_b)
                if k is not None:
                    if verbose:
                        print(f"\n{'=' * 70}")
                        print(f"COLLISION FOUND at iteration {iteration}")
                        print(f"Private Key: {k}  (0x{k:x})")
                        print(f"Group operations: {self.group_ops}")
                        print(f"{'=' * 70}")
                    return k
                else:
                    # Degenerate collision, restart
                    a0 = _randbelow(self.n)
                    b0 = _randbelow(self.n)
                    W0 = Secp256k1.point_add(
                        Secp256k1.scalar_mult_g(a0),
                        Secp256k1.scalar_mult(b0, self.Q),
                    )
                    self.group_ops += 2
                    W0, a0, b0 = self._normalize_point(W0, a0, b0)
                    tortoise_W, tortoise_a, tortoise_b = W0, a0, b0
                    hare_W, hare_a, hare_b = W0, a0, b0
                    power = 1
                    lam = 1
                    continue

            # Brent: update milestone at power-of-2 boundaries
            lam += 1
            if lam == power:
                tortoise_W = hare_W
                tortoise_a = hare_a
                tortoise_b = hare_b
                power *= 2
                lam = 0

            if verbose and (iteration + 1) % 10000 == 0:
                print(
                    f"Iter {iteration + 1:7d} | "
                    f"Group ops: {self.group_ops:,d} | "
                    f"Power: 2^{int(np.log2(max(power, 1)))}"
                )

        if verbose:
            print(f"\nMax iterations ({max_iterations}) reached.")
            print(f"Group operations: {self.group_ops}")
        return None

    def _solve_floyd(self, max_iterations: int, verbose: bool) -> Optional[int]:
        """Floyd's tortoise-and-hare cycle detection."""
        # Random starting point
        a0 = _randbelow(self.n)
        b0 = _randbelow(self.n)
        W0 = Secp256k1.point_add(
            Secp256k1.scalar_mult_g(a0),
            Secp256k1.scalar_mult(b0, self.Q),
        )
        self.group_ops += 2
        W0, a0, b0 = self._normalize_point(W0, a0, b0)

        # Floyd: tortoise moves 1 step, hare moves 2 steps
        tort_W, tort_a, tort_b = W0, a0, b0
        hare_W, hare_a, hare_b = W0, a0, b0

        for iteration in range(max_iterations):
            self.iteration = iteration

            # Tortoise: 1 step
            tort_W, tort_a, tort_b = self._walk_step(tort_W, tort_a, tort_b)
            tort_W, tort_a, tort_b = self._normalize_point(tort_W, tort_a, tort_b)

            # Hare: 2 steps
            hare_W, hare_a, hare_b = self._walk_step(hare_W, hare_a, hare_b)
            hare_W, hare_a, hare_b = self._normalize_point(hare_W, hare_a, hare_b)
            hare_W, hare_a, hare_b = self._walk_step(hare_W, hare_a, hare_b)
            hare_W, hare_a, hare_b = self._normalize_point(hare_W, hare_a, hare_b)

            if tort_W == hare_W:
                k = self._solve_collision(tort_a, tort_b, hare_a, hare_b)
                if k is not None:
                    if verbose:
                        print(f"\n{'=' * 70}")
                        print(f"COLLISION FOUND at iteration {iteration}")
                        print(f"Private Key: {k}  (0x{k:x})")
                        print(f"Group operations: {self.group_ops}")
                        print(f"{'=' * 70}")
                    return k
                else:
                    # Restart
                    a0 = _randbelow(self.n)
                    b0 = _randbelow(self.n)
                    W0 = Secp256k1.point_add(
                        Secp256k1.scalar_mult_g(a0),
                        Secp256k1.scalar_mult(b0, self.Q),
                    )
                    self.group_ops += 2
                    W0, a0, b0 = self._normalize_point(W0, a0, b0)
                    tort_W, tort_a, tort_b = W0, a0, b0
                    hare_W, hare_a, hare_b = W0, a0, b0

            if verbose and (iteration + 1) % 10000 == 0:
                print(
                    f"Iter {iteration + 1:7d} | "
                    f"Group ops: {self.group_ops:,d}"
                )

        if verbose:
            print(f"\nMax iterations ({max_iterations}) reached.")
        return None


class PollardRhoHash:
    """
    Standard Pollard's rho with hash-based walk (baseline).

    Same algorithm but uses hash(W.x) % L for partition selection.
    This is the "textbook" version for comparison.
    """

    def __init__(self, target_public_key: Point, config: Optional[PollardRhoConfig] = None):
        cfg = config or PollardRhoConfig()
        cfg.use_onn_walk = False
        self._solver = PollardRhoONN(target_public_key, cfg)

    @property
    def iteration(self):
        return self._solver.iteration

    @property
    def group_ops(self):
        return self._solver.group_ops

    def solve(self, max_iterations=1_000_000, verbose=True):
        return self._solver.solve(max_iterations, verbose)


# ======================================================================
# Small-Curve Pollard's Rho for Testing Walk Quality
# ======================================================================

class SmallCurvePoint:
    """Point on a small elliptic curve y^2 = x^3 + ax + b (mod p)."""
    __slots__ = ('x', 'y', 'curve')

    def __init__(self, x, y, curve):
        self.x = x
        self.y = y
        self.curve = curve

    def __eq__(self, other):
        if other is None:
            return False
        return self.x == other.x and self.y == other.y

    def __hash__(self):
        return hash((self.x, self.y))

    def __repr__(self):
        return f"({self.x}, {self.y})"


class SmallCurve:
    """
    Small elliptic curve for testing Pollard's rho walk quality.

    Uses curves with known small group orders so we can actually
    observe collisions in reasonable time.
    """

    def __init__(self, p: int, a: int, b: int, Gx: int, Gy: int, n: int):
        self.p = p
        self.a = a
        self.b = b
        self.G = SmallCurvePoint(Gx, Gy, self)
        self.n = n  # Group order

    def add(self, P, Q):
        """Add two points on the curve."""
        if P is None:
            return Q
        if Q is None:
            return P
        if P.x == Q.x and P.y != Q.y:
            return None  # P + (-P) = O
        if P.x == Q.x and P.y == Q.y:
            if P.y == 0:
                return None
            lam = (3 * P.x * P.x + self.a) * pow(2 * P.y, -1, self.p) % self.p
        else:
            lam = (Q.y - P.y) * pow(Q.x - P.x, -1, self.p) % self.p

        x3 = (lam * lam - P.x - Q.x) % self.p
        y3 = (lam * (P.x - x3) - P.y) % self.p
        return SmallCurvePoint(x3, y3, self)

    def mul(self, k: int, P):
        """Scalar multiplication k*P using double-and-add."""
        k = k % self.n
        if k == 0:
            return None
        R = None
        Q = P
        while k > 0:
            if k & 1:
                R = self.add(R, Q)
            Q = self.add(Q, Q)
            k >>= 1
        return R

    def neg(self, P):
        """Negate a point."""
        if P is None:
            return None
        return SmallCurvePoint(P.x, (-P.y) % self.p, self)


# Some small curves with known orders for testing
# y^2 = x^3 + 2x + 3 (mod 263), G=(200,39), order=270
SMALL_CURVE_270 = SmallCurve(p=263, a=2, b=3, Gx=200, Gy=39, n=270)

# y^2 = x^3 + 7 (mod 65537), G needs to be found
# For testing, let's use a Weierstrass curve with known order
# y^2 = x^3 + x + 1 (mod 1021), order = 1032
SMALL_CURVE_1032 = SmallCurve(p=1021, a=1, b=1, Gx=0, Gy=1, n=1032)


def _find_generator(curve: SmallCurve) -> SmallCurvePoint:
    """Find a generator point of the curve by brute force."""
    for x in range(curve.p):
        rhs = (x**3 + curve.a * x + curve.b) % curve.p
        # Check if rhs is a quadratic residue
        y = pow(rhs, (curve.p + 1) // 4, curve.p)
        if (y * y) % curve.p == rhs:
            P = SmallCurvePoint(x, y, curve)
            # Check order
            Q = P
            for i in range(2, curve.n + 2):
                Q = curve.add(Q, P)
                if Q is None:
                    if i + 1 == curve.n:
                        return P  # Found generator of full group
                    break
    return curve.G  # Fallback


class SmallCurvePollardRho:
    """
    Pollard's rho on a small curve for testing walk quality.

    This lets us compare ONN-walk vs hash-walk collision times
    at scales where collisions actually happen in reasonable time.
    """

    def __init__(self, curve: SmallCurve, target_k: int, use_onn_walk: bool = True,
                 num_partitions: int = 16, coupling_strength: float = 0.3):
        self.curve = curve
        self.target_k = target_k
        self.Q = curve.mul(target_k, curve.G)
        self.use_onn_walk = use_onn_walk
        self.num_partitions = num_partitions

        L = num_partitions
        self._r = [secrets.randbelow(curve.n - 1) + 1 for _ in range(L)]
        self._s = [secrets.randbelow(curve.n - 1) + 1 for _ in range(L)]
        self._step_points = []
        for i in range(L):
            rG = curve.mul(self._r[i], curve.G)
            sQ = curve.mul(self._s[i], self.Q)
            R = curve.add(rG, sQ)
            self._step_points.append(R)

        # ONN
        if use_onn_walk:
            N = num_partitions
            self.onn_phases = np.random.uniform(0, 2 * np.pi, size=N)
            K = coupling_strength
            self.onn_K = np.zeros((N, N), dtype=np.float32)
            for i in range(N - 1):
                self.onn_K[i, i + 1] = K
                self.onn_K[i + 1, i] = K
            self.onn_K[0, N - 1] = K
            self.onn_K[N - 1, 0] = K
            self.onn_omega = np.random.normal(0, 0.1, size=N)

        self.group_ops = 0
        self.iteration = 0

    def _partition(self, P) -> int:
        if P is None:
            return 0
        L = self.num_partitions
        if self.use_onn_walk:
            # Deterministic seeding from point x-coordinate
            N = L
            phi_inv = 0.6180339887498949
            phases = np.zeros(N)
            for i in range(N):
                mixed = (P.x * (i + 1) * 2654435761) & 0xFFFFFFFF
                phases[i] = (mixed * phi_inv * 2 * np.pi) % (2 * np.pi)
            # Short coupling transient (deterministic)
            for _ in range(5):
                diff = phases[np.newaxis, :] - phases[:, np.newaxis]
                coupling = np.sum(self.onn_K * np.sin(diff), axis=1) / N
                phases = (phases + 0.05 * (self.onn_omega + coupling)) % (2 * np.pi)
            # Persistent state update
            self.onn_phases = (self.onn_phases + 0.01 * phases) % (2 * np.pi)
            # Readout
            readout = sum(np.sin(phases[i] * (i + 1)) for i in range(N))
            readout = readout % (2 * np.pi)
            return int(readout / (2 * np.pi) * L) % L
        else:
            return P.x % L

    def _walk_step(self, W, a, b):
        j = self._partition(W)
        W_next = self.curve.add(W, self._step_points[j])
        self.group_ops += 1
        a_next = (a + self._r[j]) % self.curve.n
        b_next = (b + self._s[j]) % self.curve.n
        return W_next, a_next, b_next

    def solve(self, max_iterations: int = 100_000, verbose: bool = False) -> Optional[int]:
        """Run Pollard's rho with Brent's cycle detection on the small curve."""
        n = self.curve.n

        a0 = secrets.randbelow(n - 1) + 1
        b0 = secrets.randbelow(n - 1) + 1
        W0 = self.curve.add(
            self.curve.mul(a0, self.curve.G),
            self.curve.mul(b0, self.Q),
        )
        self.group_ops += 2

        tort_W, tort_a, tort_b = W0, a0, b0
        hare_W, hare_a, hare_b = W0, a0, b0
        power = 1
        lam = 0

        for iteration in range(max_iterations):
            self.iteration = iteration

            hare_W, hare_a, hare_b = self._walk_step(hare_W, hare_a, hare_b)

            if hare_W is not None and tort_W is not None and hare_W == tort_W:
                da = (hare_a - tort_a) % n
                db = (tort_b - hare_b) % n
                if db != 0:
                    try:
                        db_inv = pow(db, -1, n)
                        k = (da * db_inv) % n
                        # Verify
                        if self.curve.mul(k, self.curve.G) == self.Q:
                            return k
                    except (ValueError, ZeroDivisionError):
                        pass
                # Restart on degenerate collision
                a0 = secrets.randbelow(n - 1) + 1
                b0 = secrets.randbelow(n - 1) + 1
                W0 = self.curve.add(
                    self.curve.mul(a0, self.curve.G),
                    self.curve.mul(b0, self.Q),
                )
                self.group_ops += 2
                tort_W, tort_a, tort_b = W0, a0, b0
                hare_W, hare_a, hare_b = W0, a0, b0
                power = 1
                lam = 0
                continue

            lam += 1
            if lam == power:
                tort_W = hare_W
                tort_a = hare_a
                tort_b = hare_b
                power *= 2
                lam = 0

        return None


class SmallCurveTeskeWalk:
    """
    Teske's r-adding walk on a small curve (optimized baseline).

    Teske (2001) showed that using r precomputed points and selecting
    the step based on hash(W.x) % r gives an L-factor of ~1.29 when
    r >= 20 and the step points are chosen carefully.

    Key improvements over the naive hash walk:
    1. More partitions (r >= 20) for better mixing
    2. Step points r_i*G + s_i*Q with random r_i, s_i
    3. Negation map: if W.y > p/2, replace W with -W

    This is the proper baseline for evaluating ONN walk quality.
    """

    def __init__(self, curve: SmallCurve, target_k: int,
                 num_partitions: int = 20):
        self.curve = curve
        self.target_k = target_k
        self.Q = curve.mul(target_k, curve.G)
        self.num_partitions = num_partitions

        L = num_partitions
        self._r = [secrets.randbelow(curve.n - 1) + 1 for _ in range(L)]
        self._s = [secrets.randbelow(curve.n - 1) + 1 for _ in range(L)]
        self._step_points = []
        for i in range(L):
            rG = curve.mul(self._r[i], curve.G)
            sQ = curve.mul(self._s[i], self.Q)
            R = curve.add(rG, sQ)
            self._step_points.append(R)

        self.group_ops = 0
        self.iteration = 0

    def _partition(self, P) -> int:
        """Teske's partition: use a better hash mixing than simple x % L."""
        if P is None:
            return 0
        L = self.num_partitions
        # Knuth multiplicative hash for better distribution at small x values
        mixed = (P.x * 2654435761) & 0xFFFFFFFF
        return mixed % L

    def _neg(self, P, a, b):
        """Apply negation map: if y > p/2, negate point and coefficients."""
        if P is None:
            return P, a, b
        if P.y > self.curve.p // 2:
            P = self.curve.neg(P)
            a = (-a) % self.curve.n
            b = (-b) % self.curve.n
        return P, a, b

    def _walk_step(self, W, a, b):
        j = self._partition(W)
        W_next = self.curve.add(W, self._step_points[j])
        self.group_ops += 1
        a_next = (a + self._r[j]) % self.curve.n
        b_next = (b + self._s[j]) % self.curve.n
        # Apply negation map
        W_next, a_next, b_next = self._neg(W_next, a_next, b_next)
        return W_next, a_next, b_next

    def solve(self, max_iterations: int = 100_000, verbose: bool = False) -> Optional[int]:
        """Run Pollard's rho with Teske's r-adding walk and Brent's cycle detection."""
        n = self.curve.n

        a0 = secrets.randbelow(n - 1) + 1
        b0 = secrets.randbelow(n - 1) + 1
        W0 = self.curve.add(
            self.curve.mul(a0, self.curve.G),
            self.curve.mul(b0, self.Q),
        )
        self.group_ops += 2
        W0, a0, b0 = self._neg(W0, a0, b0)

        tort_W, tort_a, tort_b = W0, a0, b0
        hare_W, hare_a, hare_b = W0, a0, b0
        power = 1
        lam = 0

        for iteration in range(max_iterations):
            self.iteration = iteration

            hare_W, hare_a, hare_b = self._walk_step(hare_W, hare_a, hare_b)

            if hare_W is not None and tort_W is not None and hare_W == tort_W:
                da = (hare_a - tort_a) % n
                db = (tort_b - hare_b) % n
                if db != 0:
                    try:
                        db_inv = pow(db, -1, n)
                        k = (da * db_inv) % n
                        if self.curve.mul(k, self.curve.G) == self.Q:
                            return k
                    except (ValueError, ZeroDivisionError):
                        pass
                # Restart on degenerate collision
                a0 = secrets.randbelow(n - 1) + 1
                b0 = secrets.randbelow(n - 1) + 1
                W0 = self.curve.add(
                    self.curve.mul(a0, self.curve.G),
                    self.curve.mul(b0, self.Q),
                )
                self.group_ops += 2
                W0, a0, b0 = self._neg(W0, a0, b0)
                tort_W, tort_a, tort_b = W0, a0, b0
                hare_W, hare_a, hare_b = W0, a0, b0
                power = 1
                lam = 0
                continue

            lam += 1
            if lam == power:
                tort_W = hare_W
                tort_a = hare_a
                tort_b = hare_b
                power *= 2
                lam = 0

        return None
