"""
Oscillator-Based Ising Machine for ECDLP

Formulates the ECDLP as a combinatorial optimization problem and
solves it using an oscillator-based Ising machine.  The key insight:

    ECDLP as optimization:
        minimize  E(s) = || s*G - Q ||   over s ∈ {1, ..., n-1}

    where s is represented as a binary vector s = Σ s_i * 2^i,
    and each s_i ∈ {0, 1} is mapped to an Ising spin σ_i ∈ {-1, +1}.

The Ising machine uses coupled oscillators where:
    - Each oscillator represents one bit (spin) of the private key
    - Phase 0 → spin +1 → bit 0;  Phase π → spin -1 → bit 1
    - Coupling matrix J_ij encodes pairwise bit correlations
    - External field h_i encodes single-bit biases
    - Dynamics minimize the Ising Hamiltonian:
        H = -Σ_ij J_ij σ_i σ_j - Σ_i h_i σ_i

Unlike standard Ising machines for combinatorial optimization (e.g., MAX-CUT),
ECDLP has no natural quadratic structure.  We construct an *adaptive* Ising
Hamiltonian using oracle feedback:

    1. QUBO from bit correlations:  Learn J_ij and h_i from the best
       candidates seen so far (which bits tend to co-occur in good solutions).
    2. Simulated bifurcation:  Oscillators evolve as coupled Kerr parametric
       oscillators, providing global search capability via spontaneous
       symmetry-breaking.
    3. Chaotic amplitude control:  Kerr nonlinearity creates amplitude-
       dependent frequency shifts that prevent premature convergence.

References:
    - Goto (2019): Bifurcation-based adiabatic quantum computation
    - Tatsumura et al. (2021): FPGA-based simulated bifurcation
    - Babbush et al. (2023): BQP-completeness of coupled oscillators
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple

from secp256k1 import Secp256k1, Point
from quantum_onn import _cached_eval  # reuse the LRU-cached oracle


@dataclass
class IsingONNConfig:
    """Configuration for the Ising machine solver."""

    num_spins: int = 256           # One spin per key bit
    pump_rate: float = 1.0         # Parametric pump strength (drives bifurcation)
    kerr_coefficient: float = 0.01 # Kerr nonlinearity (amplitude saturation)
    coupling_scale: float = 0.5    # Scale factor for learned J_ij coupling
    field_scale: float = 0.3       # Scale factor for learned h_i field
    dt: float = 0.02               # Integration time step
    damping: float = 0.02          # Amplitude damping rate
    noise_strength: float = 0.1    # Stochastic noise level
    pump_schedule: str = "linear"  # Pump ramp schedule: "linear" or "sigmoid"
    samples_per_step: int = 50     # Candidates per iteration
    memory_size: int = 20          # Top-k candidates to remember for learning
    learning_interval: int = 50    # Steps between J/h updates
    restart_interval: int = 500    # Steps between restarts (0 = no restarts)


class IsingONNECDLP:
    """
    Oscillator-based Ising Machine solver for ECDLP.

    Uses simulated bifurcation (SB) dynamics with an adaptively
    learned Ising Hamiltonian.  The coupling matrix J and field h
    are periodically updated from oracle feedback on the best
    candidates found so far.

    Key differences from the quantum-like ONN:
    - Explicit optimization framing (minimize energy = distance)
    - Amplitude + phase dynamics (not just phase)
    - Kerr nonlinearity for amplitude saturation
    - Parametric pump drives spontaneous symmetry-breaking
    - Learned (not fixed) coupling from candidate statistics
    """

    def __init__(
        self,
        target_public_key: Point,
        config: Optional[IsingONNConfig] = None,
    ):
        if target_public_key is None:
            raise ValueError("Target public key cannot be the point at infinity.")

        self.target_Qx, self.target_Qy = target_public_key
        self.config = config or IsingONNConfig()
        N = self.config.num_spins

        # Oscillator state: position x_i and momentum y_i
        # (analogous to in-phase and quadrature amplitudes)
        self.x = np.random.normal(0, 0.01, size=N)
        self.y = np.random.normal(0, 0.01, size=N)

        # Ising Hamiltonian parameters (learned adaptively)
        self.J = np.zeros((N, N), dtype=np.float32)  # Coupling matrix
        self.h = np.zeros(N, dtype=np.float32)        # External field

        # Memory of best candidates for learning
        self.memory: List[Tuple[int, float]] = []  # (candidate, distance)

        # Search state
        self.iteration: int = 0
        self.best_candidate: int = 0
        self.best_distance: float = float('inf')
        self.distance_history: List[float] = []
        self.energy_history: List[float] = []

    # ------------------------------------------------------------------
    # Spin readout
    # ------------------------------------------------------------------

    def _read_spins(self) -> np.ndarray:
        """
        Read spin values from oscillator amplitudes.

        σ_i = sign(x_i):  positive amplitude → spin +1 → bit 0
                          negative amplitude → spin -1 → bit 1
        """
        return np.sign(self.x)

    def _spins_to_key(self, spins: np.ndarray) -> int:
        """Convert spin array to private key integer."""
        bits = (spins < 0).astype(int)  # spin -1 → bit 1
        key = 0
        for i, b in enumerate(bits):
            key |= (int(b) << i)
        key = max(1, key % (Secp256k1.n - 1) + 1)
        return key

    def _key_to_spins(self, key: int) -> np.ndarray:
        """Convert private key to spin array."""
        N = self.config.num_spins
        spins = np.ones(N)
        for i in range(N):
            if (key >> i) & 1:
                spins[i] = -1.0
        return spins

    # ------------------------------------------------------------------
    # Adaptive Ising Hamiltonian learning
    # ------------------------------------------------------------------

    def _update_memory(self, candidate: int, distance: float) -> None:
        """Add candidate to memory, keeping only top-k."""
        self.memory.append((candidate, distance))
        # Sort by distance (ascending) and keep top-k
        self.memory.sort(key=lambda x: x[1])
        self.memory = self.memory[:self.config.memory_size]

    def _learn_hamiltonian(self) -> None:
        """
        Learn J_ij and h_i from the best candidates in memory.

        Strategy:
        1. Convert each candidate to spins.
        2. Weight by inverse distance (better candidates contribute more).
        3. J_ij = weighted covariance of (σ_i, σ_j) across candidates.
        4. h_i = weighted mean of σ_i across candidates.

        This creates an Ising landscape that "attracts" toward
        patterns shared by the best solutions found so far.
        """
        if len(self.memory) < 3:
            return

        N = self.config.num_spins
        candidates = [(k, d) for k, d in self.memory if d < float('inf')]
        if len(candidates) < 3:
            return

        # Build weighted spin matrix
        keys, dists = zip(*candidates)
        dists = np.array(dists, dtype=np.float64)

        # Weights: inverse distance with softmax normalization
        if dists.max() > dists.min():
            w = np.exp(-(dists - dists.min()) / (dists.max() - dists.min() + 1e-10))
        else:
            w = np.ones_like(dists)
        w = w / w.sum()

        # Spin matrix: each row is a candidate's spin vector
        spin_matrix = np.array([self._key_to_spins(k) for k in keys])

        # Weighted mean spin
        mean_spin = np.einsum('k,ki->i', w, spin_matrix)
        self.h = self.config.field_scale * mean_spin.astype(np.float32)

        # Weighted covariance → coupling
        centered = spin_matrix - mean_spin[np.newaxis, :]
        cov = np.einsum('k,ki,kj->ij', w, centered, centered)
        np.fill_diagonal(cov, 0)
        # Normalize
        cov_max = np.abs(cov).max()
        if cov_max > 0:
            cov = cov / cov_max
        self.J = (self.config.coupling_scale * cov).astype(np.float32)

    # ------------------------------------------------------------------
    # Simulated Bifurcation dynamics
    # ------------------------------------------------------------------

    def _get_pump(self, progress: float) -> float:
        """
        Compute pump strength at current progress.

        The pump ramps up from 0 to pump_rate, driving the oscillators
        through a pitchfork bifurcation where they spontaneously
        choose spin +1 or -1.
        """
        p0 = self.config.pump_rate
        if self.config.pump_schedule == "sigmoid":
            # Sigmoid ramp: smooth transition around midpoint
            return p0 / (1 + np.exp(-10 * (progress - 0.5)))
        else:
            # Linear ramp
            return p0 * progress

    def _step(self, progress: float) -> None:
        """
        One step of simulated bifurcation dynamics.

        The equations of motion:
            dx_i/dt = (p(t) - damping) * x_i - kerr * x_i^3
                      + Σ_j J_ij * x_j + h_i + noise
            dy_i/dt = -x_i  (momentum, provides inertia)

        This is a Hamiltonian system with:
        - Parametric gain p(t) that drives bifurcation
        - Kerr nonlinearity that saturates amplitudes
        - Coupling through the Ising J matrix
        - External field h biasing spin directions
        """
        N = self.config.num_spins
        dt = self.config.dt
        p = self._get_pump(progress)
        kerr = self.config.kerr_coefficient
        damping = self.config.damping
        noise = self.config.noise_strength

        # Coupling force from Ising interactions
        coupling = self.J @ self.x + self.h

        # Equations of motion (symplectic Euler)
        # dx/dt = (p - damping)*x - kerr*x^3 + coupling + noise
        self.y += dt * (-self.x)  # momentum update
        x_force = (p - damping) * self.x - kerr * self.x**3 + coupling
        x_noise = np.random.normal(0, noise * (1 - 0.5 * progress), size=N)
        self.x += dt * (x_force + self.y) + np.sqrt(dt) * x_noise

    # ------------------------------------------------------------------
    # Candidate sampling
    # ------------------------------------------------------------------

    def _sample_candidates(self) -> List[int]:
        """
        Sample candidate keys from the current oscillator state.

        Multiple candidates generated by:
        1. Direct readout (sign of x)
        2. Noisy readout (add noise to x, then take sign)
        3. Probabilistic readout (probability proportional to |x|)
        """
        candidates = []
        N = self.config.num_spins
        n_samples = self.config.samples_per_step

        # 1. Direct readout
        spins = self._read_spins()
        candidates.append(self._spins_to_key(spins))

        # 2. Probabilistic readout: P(bit=1) = sigmoid(-x_i * scale)
        scale = 2.0
        probs = 1.0 / (1.0 + np.exp(scale * self.x))
        for _ in range(n_samples - 1):
            random_bits = (np.random.random(N) < probs).astype(int)
            key = 0
            for i, b in enumerate(random_bits):
                key |= (int(b) << i)
            key = max(1, key % (Secp256k1.n - 1) + 1)
            candidates.append(key)

        return candidates

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_candidate(self, private_key: int) -> float:
        """Evaluate candidate using the shared LRU-cached oracle."""
        return _cached_eval(private_key, self.target_Qx, self.target_Qy)

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def solve(self, max_iterations: int = 100_000, verbose: bool = True) -> Optional[int]:
        """
        Run the Ising machine search.

        The algorithm:
        1. Ramp up the pump → oscillators bifurcate to ±1 states
        2. Sample candidates from oscillator amplitudes
        3. Evaluate via EC oracle
        4. Periodically learn J/h from best candidates
        5. Optionally restart with learned Hamiltonian

        Args:
            max_iterations: Maximum number of evolution steps.
            verbose: Print progress.

        Returns:
            The private key if found, else None.
        """
        if verbose:
            print("=" * 70)
            print("ISING MACHINE (SIMULATED BIFURCATION) ECDLP SOLVER")
            print("=" * 70)
            print(f"Spins:              {self.config.num_spins}")
            print(f"Pump rate:          {self.config.pump_rate}")
            print(f"Kerr coeff:         {self.config.kerr_coefficient}")
            print(f"Coupling scale:     {self.config.coupling_scale}")
            print(f"Samples/step:       {self.config.samples_per_step}")
            print(f"Memory size:        {self.config.memory_size}")
            print(f"Pump schedule:      {self.config.pump_schedule}")
            print("=" * 70)

        restart_counter = 0

        for iteration in range(max_iterations):
            self.iteration = iteration
            progress = iteration / max_iterations

            # 1. Evolve dynamics
            self._step(progress)

            # 2. Sample candidates
            candidates = self._sample_candidates()

            # 3. Evaluate
            for candidate in candidates:
                dist = self.evaluate_candidate(candidate)

                # Update memory
                self._update_memory(candidate, dist)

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

            # 4. Periodically learn Hamiltonian from best candidates
            if (iteration + 1) % self.config.learning_interval == 0:
                self._learn_hamiltonian()

            # 5. Restart with fresh noise but keep learned J/h
            restart_counter += 1
            if (self.config.restart_interval > 0 and
                    restart_counter >= self.config.restart_interval):
                restart_counter = 0
                N = self.config.num_spins
                # Small random perturbation biased by best candidate
                best_spins = self._key_to_spins(self.best_candidate)
                self.x = best_spins * 0.01 + np.random.normal(0, 0.01, size=N)
                self.y = np.random.normal(0, 0.01, size=N)

            # 6. Record metrics
            if iteration % 100 == 0:
                # Ising energy: E = -Σ J_ij σ_i σ_j - Σ h_i σ_i
                spins = self._read_spins()
                energy = -float(spins @ self.J @ spins) - float(self.h @ spins)
                self.energy_history.append(energy)
                self.distance_history.append(self.best_distance)

            # 7. Log
            if verbose and (iteration + 1) % 1000 == 0:
                e = self.energy_history[-1] if self.energy_history else 0.0
                amp_mean = float(np.mean(np.abs(self.x)))
                print(
                    f"Iter {iteration + 1:7d} | "
                    f"Best dist: {self.best_distance:.4e} | "
                    f"Energy: {e:.4f} | "
                    f"Amp: {amp_mean:.3f} | "
                    f"Memory: {len(self.memory)}"
                )

        if verbose:
            print(f"\nMax iterations ({max_iterations}) reached.")
            print(f"Best distance: {self.best_distance:.4e}")
            print(f"Best candidate: 0x{self.best_candidate:x}")
        return None

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_amplitude_snapshot(self) -> np.ndarray:
        """Return oscillator amplitudes."""
        return self.x.copy()

    def get_spin_snapshot(self) -> np.ndarray:
        """Return current spin values."""
        return self._read_spins()
