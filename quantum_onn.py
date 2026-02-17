"""
Quantum-Like Oscillatory Neural Network for ECDLP

Each oscillator acts as a "qubit-like" unit with phase and amplitude.
Coupling between oscillators creates entanglement-like correlations.
Quantum tunneling via noise allows escaping local minima.
Amplitude amplification biases phases toward promising candidates.

This is a research/educational implementation exploring whether
oscillator dynamics can provide any speedup over naive random search
for the Elliptic Curve Discrete Logarithm Problem.
"""

import numpy as np
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Tuple, Optional, List

from secp256k1 import Secp256k1, Point
from quantum_tunneling import QuantumTunneling


# Module-level cached evaluation to avoid repeated scalar_mult_g
@lru_cache(maxsize=65536)
def _cached_eval(private_key: int, target_Qx: int, target_Qy: int) -> float:
    """Evaluate candidate with LRU cache."""
    try:
        pub = Secp256k1.scalar_mult_g(private_key)
        if pub is None:
            return float('inf')
        Px, Py = pub
        dx = abs(Px - target_Qx)
        dy = abs(Py - target_Qy)
        if dx == 0 and dy == 0:
            return 0.0
        return np.log1p(float(dx)) + np.log1p(float(dy))
    except Exception:
        return float('inf')


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class QuantumLikeConfig:
    """Configuration for the quantum-like ONN solver."""

    num_qubits: int = 256           # One oscillator per bit of the key
    superposition_degree: float = 0.5   # Controls evolution step size
    entanglement_strength: float = 0.6  # Coupling strength between oscillators
    tunneling_temperature: float = 1.0  # Temperature for quantum tunneling
    decoherence_rate: float = 0.01      # Noise simulating environment
    measurement_collapse: bool = True   # Whether measurement collapses state
    tunneling_probability: float = 0.1  # Chance of tunneling per step
    amplification_rate: float = 0.1     # How fast amplitude amplification acts
    samples_per_step: int = 10          # Parallel oracle queries per iteration
    long_range_cutoff: float = 0.01     # Minimum coupling to keep

    # ECDLP-aware physics (Step 3)
    ecdlp_aware: bool = False           # Enable structure-aware energy landscape
    bsgs_block_size: int = 8            # Block size for BSGS-inspired coupling
    feedback_strength: float = 0.05     # How strongly oracle feedback biases phases


# ---------------------------------------------------------------------------
# Qubit-Like Oscillator
# ---------------------------------------------------------------------------

class QuantumLikeQubit:
    """
    An oscillator that simulates qubit-like behavior.

    State is represented by amplitude and phase:
        state = A * exp(i * theta)

    Phase encodes the probability of measuring |0> vs |1>:
        P(0) = (1 + cos(theta)) / 2
        P(1) = (1 - cos(theta)) / 2
    """

    __slots__ = ('id', 'phase', 'amplitude', 'phase_history')

    def __init__(self, qubit_id: int):
        self.id = qubit_id
        self.phase: float = np.random.uniform(0, 2 * np.pi)
        self.amplitude: float = 1.0
        self.phase_history: List[float] = []

    @property
    def state_vector(self) -> complex:
        """Complex state representation |psi> = A * exp(i*theta)."""
        return self.amplitude * np.exp(1j * self.phase)

    def probability_amplitudes(self) -> Tuple[float, float]:
        """
        Probability amplitudes for |0> and |1>.

        Maps phase to Bloch-sphere-like probabilities:
            alpha^2 = P(0) = (1 + cos(theta)) / 2
            beta^2  = P(1) = (1 - cos(theta)) / 2
        """
        cos_phi = np.cos(self.phase)
        alpha = np.sqrt(max(0.0, (1 + cos_phi) / 2))
        beta = np.sqrt(max(0.0, (1 - cos_phi) / 2))
        return alpha, beta

    def measure(self, collapse: bool = True) -> int:
        """
        Probabilistic measurement, optionally collapsing the state.

        Returns:
            0 or 1, sampled according to phase-derived probabilities.
        """
        alpha, _ = self.probability_amplitudes()
        prob_0 = alpha * alpha
        result = 0 if np.random.random() < prob_0 else 1

        if collapse:
            self.phase = 0.0 if result == 0 else np.pi

        return result

    def evolve(self, hamiltonian: float, dt: float) -> None:
        """
        Unitary-like evolution: theta += H * dt.

        Args:
            hamiltonian: Effective Hamiltonian value for this qubit.
            dt: Time step.
        """
        self.phase = (self.phase + hamiltonian * dt) % (2 * np.pi)

    def record(self) -> None:
        """Save current phase to history."""
        self.phase_history.append(self.phase)


# ---------------------------------------------------------------------------
# Main Solver
# ---------------------------------------------------------------------------

class QuantumLikeONNECDLP:
    """
    Quantum-Like Oscillatory Neural Network solver for ECDLP.

    Given a public key Q = k*G on secp256k1, attempts to find k
    using quantum-inspired oscillator dynamics.
    """

    def __init__(
        self,
        target_public_key: Point,
        config: Optional[QuantumLikeConfig] = None,
    ):
        if target_public_key is None:
            raise ValueError("Target public key cannot be the point at infinity.")

        self.target_Qx, self.target_Qy = target_public_key
        self.config = config or QuantumLikeConfig()

        # Create qubit array
        self.qubits = [
            QuantumLikeQubit(i) for i in range(self.config.num_qubits)
        ]

        # Build coupling / entanglement matrix
        self.entanglement_matrix = self._build_entanglement_matrix()

        # Tunneling engine
        self.tunneling = QuantumTunneling(self.config.tunneling_temperature)

        # Search state
        self.iteration: int = 0
        self.best_candidate: int = 0
        self.best_distance: float = float('inf')
        self.entropy_history: List[float] = []
        self.distance_history: List[float] = []

    # ------------------------------------------------------------------
    # Entanglement matrix
    # ------------------------------------------------------------------

    def _build_entanglement_matrix(self) -> np.ndarray:
        """
        Build the coupling (Hamiltonian) matrix.

        Structure:
        1. Nearest-neighbor coupling (like an Ising chain).
        2. Long-range coupling decaying as 1/distance^1.5.
        3. Diagonal bias from target public key bits.
        4. (ECDLP-aware) Stronger intra-block coupling for BSGS decomposition.
        """
        N = self.config.num_qubits
        s = self.config.entanglement_strength
        cutoff = self.config.long_range_cutoff

        H = np.zeros((N, N), dtype=np.float32)

        # Nearest-neighbor
        for i in range(N - 1):
            H[i, i + 1] = s
            H[i + 1, i] = s

        # Long-range (dipole-dipole-like decay)
        for i in range(N):
            for j in range(i + 2, N):
                coupling = s / (abs(j - i) ** 1.5)
                if coupling > cutoff:
                    H[i, j] = coupling
                    H[j, i] = coupling

        # Diagonal bias from target public key x-coordinate bits
        target_bits = [(self.target_Qx >> i) & 1 for i in range(N)]
        for i in range(N):
            H[i, i] = -0.1 if target_bits[i] == 1 else 0.1

        # BSGS-inspired intra-block coupling (ECDLP-aware)
        if self.config.ecdlp_aware:
            bs = self.config.bsgs_block_size
            for block_start in range(0, N, bs):
                block_end = min(block_start + bs, N)
                for i in range(block_start, block_end):
                    for j in range(i + 1, block_end):
                        # Strong coupling within each BSGS block
                        H[i, j] += s * 0.5
                        H[j, i] += s * 0.5

        return H

    # ------------------------------------------------------------------
    # Quantum-like metrics
    # ------------------------------------------------------------------

    def compute_entanglement_entropy(self) -> float:
        """
        Approximate von Neumann entropy of the oscillator system.

        Groups qubits into blocks of 8, builds a reduced density
        matrix per block, and averages the entropy.
        """
        entropies: List[float] = []
        block_size = 8

        for start in range(0, len(self.qubits), block_size):
            group = self.qubits[start : start + block_size]
            if len(group) < 2:
                continue

            states = np.array([q.state_vector for q in group], dtype=np.complex128)
            rho = np.outer(states, np.conj(states))
            trace = np.trace(rho)
            if abs(trace) < 1e-12:
                continue
            rho = rho / trace

            eigvals = np.linalg.eigvalsh(rho)
            eigvals = eigvals[eigvals > 1e-10]

            S = -np.sum(eigvals * np.log2(eigvals + 1e-15))
            entropies.append(float(S))

        return float(np.mean(entropies)) if entropies else 0.0

    # ------------------------------------------------------------------
    # Evolution step
    # ------------------------------------------------------------------

    def _evolution_step(self) -> None:
        """
        One step of quantum-like dynamics:

        1. Hamiltonian coupling (entanglement via Kuramoto-like interaction).
        2. Quantum tunneling (stochastic escape from local minima).
        3. Decoherence (environment noise).
        """
        N = self.config.num_qubits
        dt = self.config.superposition_degree * 0.01

        # --- 1. Hamiltonian coupling ---
        # Vectorized Kuramoto coupling: dtheta_i/dt = sum_j H_ij * sin(theta_j - theta_i)
        phases = np.array([q.phase for q in self.qubits])
        # Phase differences: diff[i,j] = phases[j] - phases[i]
        diff = phases[np.newaxis, :] - phases[:, np.newaxis]
        # Hamiltonian contribution per qubit
        H_total = np.sum(self.entanglement_matrix * np.sin(diff), axis=1)

        for i, qubit in enumerate(self.qubits):
            qubit.evolve(H_total[i], dt)

        # --- 2. Quantum tunneling ---
        tunnel_prob = self.config.tunneling_probability

        for qubit in self.qubits:
            if np.random.random() < tunnel_prob:
                if self.config.ecdlp_aware and self.best_candidate > 0:
                    # Feedback-driven energy: lower energy near the best
                    # candidate's bit value for this qubit position
                    target_bit = (self.best_candidate >> qubit.id) & 1
                    target_phase = 0.0 if target_bit == 0 else np.pi
                    fb = self.config.feedback_strength
                    energy_fn = lambda phi, tp=target_phase, fb=fb: (
                        fb * (1 - np.cos(phi - tp)) + (1 - fb) * np.sin(phi) ** 2
                    )
                else:
                    energy_fn = lambda phi: np.sin(phi) ** 2
                qubit.phase = self.tunneling.apply_tunneling(qubit.phase, energy_fn)

        # --- 3. Decoherence ---
        decoherence = self.config.decoherence_rate
        for qubit in self.qubits:
            noise = np.random.normal(0, decoherence)
            qubit.phase = (qubit.phase + noise) % (2 * np.pi)

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def _measure_candidate(self, collapse: bool = False) -> int:
        """
        Measure all qubits to produce a candidate private key.

        Args:
            collapse: If True, collapse qubit states after measurement.

        Returns:
            Candidate private key integer.
        """
        private_key = 0
        for i, qubit in enumerate(self.qubits):
            bit = qubit.measure(collapse=collapse)
            private_key |= (bit << i)

        # Clamp to valid range [1, n-1]
        private_key = private_key % (Secp256k1.n - 1) + 1
        return private_key

    # ------------------------------------------------------------------
    # Amplitude amplification
    # ------------------------------------------------------------------

    def _amplify(self, good_candidate: int) -> None:
        """
        Grover-like amplitude amplification.

        Rotates qubit phases toward the bits of a good candidate,
        increasing the probability of re-sampling similar values.

        Args:
            good_candidate: A candidate with low distance to the target.
        """
        rate = self.config.amplification_rate

        for i, qubit in enumerate(self.qubits):
            target_phase = 0.0 if ((good_candidate >> i) & 1) == 0 else np.pi
            diff = target_phase - qubit.phase
            # Wrap to [-pi, pi]
            diff = (diff + np.pi) % (2 * np.pi) - np.pi
            qubit.phase = (qubit.phase + rate * diff) % (2 * np.pi)

    # ------------------------------------------------------------------
    # Candidate evaluation
    # ------------------------------------------------------------------

    def evaluate_candidate(self, private_key: int) -> float:
        """
        Evaluate how close a candidate private key is to the target.

        Uses a module-level LRU cache so repeated candidates are free.

        Returns:
            0.0 if exact match, positive float otherwise.
        """
        return _cached_eval(private_key, self.target_Qx, self.target_Qy)

    # ------------------------------------------------------------------
    # Main search loop
    # ------------------------------------------------------------------

    def solve(self, max_iterations: int = 100_000, verbose: bool = True) -> Optional[int]:
        """
        Run the quantum-like search for the private key.

        Args:
            max_iterations: Maximum number of evolution steps.
            verbose: Print progress.

        Returns:
            The private key if found, else None.
        """
        if verbose:
            print("=" * 70)
            print("QUANTUM-LIKE ONN ECDLP SOLVER")
            print("=" * 70)
            print(f"Target Qx: {hex(self.target_Qx)[:24]}...")
            print(f"Target Qy: {hex(self.target_Qy)[:24]}...")
            print(f"Qubits:             {self.config.num_qubits}")
            print(f"Entanglement:       {self.config.entanglement_strength}")
            print(f"Tunneling temp:     {self.config.tunneling_temperature}")
            print(f"Samples/step:       {self.config.samples_per_step}")
            print(f"ECDLP-aware:        {self.config.ecdlp_aware}")
            print("=" * 70)

        for iteration in range(max_iterations):
            self.iteration = iteration

            # 1. Evolve quantum-like dynamics
            self._evolution_step()

            # 2. Sample multiple candidates from superposition
            candidates = [
                self._measure_candidate(collapse=False)
                for _ in range(self.config.samples_per_step)
            ]

            # 3. Evaluate candidates
            best_local = None
            best_local_dist = float('inf')

            for candidate in candidates:
                dist = self.evaluate_candidate(candidate)

                if dist < best_local_dist:
                    best_local_dist = dist
                    best_local = candidate

                if dist < self.best_distance:
                    self.best_distance = dist
                    self.best_candidate = candidate

                if dist == 0.0:
                    if verbose:
                        print(f"\n{'=' * 70}")
                        print(f"SOLUTION FOUND at iteration {iteration}")
                        print(f"Private Key: {candidate}  (0x{candidate:x})")
                        print(f"{'=' * 70}")
                    return candidate

            # 4. Amplitude amplification toward best local candidate
            if best_local is not None:
                self._amplify(best_local)

            # 4b. ECDLP-aware: update Hamiltonian diagonal from best candidate
            if self.config.ecdlp_aware and best_local is not None:
                fb = self.config.feedback_strength
                N = self.config.num_qubits
                for i in range(N):
                    bit = (self.best_candidate >> i) & 1
                    self.entanglement_matrix[i, i] = -fb if bit == 1 else fb

            # 5. Anneal tunneling temperature
            progress = iteration / max_iterations
            self.tunneling.adaptive_temperature(
                progress,
                T_start=self.config.tunneling_temperature,
                T_end=self.config.tunneling_temperature * 0.1,
            )

            # 6. Record metrics periodically
            if iteration % 100 == 0:
                entropy = self.compute_entanglement_entropy()
                self.entropy_history.append(entropy)
                self.distance_history.append(self.best_distance)

            # 7. Log progress
            if verbose and (iteration + 1) % 1000 == 0:
                ent = self.entropy_history[-1] if self.entropy_history else 0.0
                print(
                    f"Iter {iteration + 1:7d} | "
                    f"Best dist: {self.best_distance:.4e} | "
                    f"Entropy: {ent:.4f}"
                )

        if verbose:
            print(f"\nMax iterations ({max_iterations}) reached.")
            print(f"Best distance: {self.best_distance:.4e}")
            print(f"Best candidate: 0x{self.best_candidate:x}")

        return None

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_phase_snapshot(self) -> np.ndarray:
        """Return current phases of all qubits as a numpy array."""
        return np.array([q.phase for q in self.qubits])

    def get_probability_snapshot(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return P(0) and P(1) for each qubit."""
        p0 = np.array([(1 + np.cos(q.phase)) / 2 for q in self.qubits])
        p1 = 1.0 - p0
        return p0, p1
