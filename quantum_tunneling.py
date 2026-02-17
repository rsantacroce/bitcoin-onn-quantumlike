"""
Quantum Tunneling Simulation

Simulates quantum tunneling effects using stochastic noise,
allowing oscillators to escape local minima in the energy landscape.
Inspired by the WKB approximation for tunneling probability.
"""

import numpy as np
from typing import Callable


class QuantumTunneling:
    """
    Simulated quantum tunneling for oscillatory networks.

    Uses a temperature parameter to control the tunneling probability.
    Higher temperature = more aggressive tunneling (explores more).
    Lower temperature = conservative (exploits current basin).
    """

    def __init__(self, temperature: float = 1.0):
        """
        Args:
            temperature: Controls tunneling aggressiveness.
                         Analogous to h-bar in quantum mechanics.
        """
        self.T = temperature

    def tunnel_probability(self, barrier: float) -> float:
        """
        Compute tunneling probability through an energy barrier.

        Inspired by WKB approximation:
            P ~ exp(-2 * integral(sqrt(2m(V-E))) / h-bar)

        Simplified to: P = exp(-barrier / T)

        Args:
            barrier: Energy barrier height (positive = uphill).

        Returns:
            Probability in [0, 1].
        """
        if barrier <= 0:
            return 1.0
        return np.exp(-barrier / (self.T + 1e-10))

    def apply_tunneling(self, phase: float, energy_fn: Callable[[float], float]) -> float:
        """
        Attempt to tunnel through the energy landscape.

        Proposes a random phase jump and accepts it probabilistically
        based on the energy barrier (Metropolis-like criterion with
        quantum-inspired jump distribution).

        Args:
            phase: Current phase value.
            energy_fn: Energy function E(phase).

        Returns:
            New phase (jumped or unchanged).
        """
        current_E = energy_fn(phase)

        # Rayleigh-distributed jump size (quantum-inspired)
        jump = np.random.rayleigh(self.T * 0.5)
        # Random direction
        if np.random.random() < 0.5:
            jump = -jump

        new_phase = (phase + jump) % (2 * np.pi)
        new_E = energy_fn(new_phase)

        barrier = new_E - current_E

        if barrier <= 0:
            # Downhill — always accept
            return new_phase
        else:
            # Uphill — accept probabilistically (tunneling)
            if np.random.random() < self.tunnel_probability(barrier):
                return new_phase
            return phase

    def adaptive_temperature(self, progress: float, T_start: float, T_end: float) -> None:
        """
        Anneal the temperature based on search progress.

        Starts hot (high exploration) and cools down (exploitation).

        Args:
            progress: Fraction of search completed, in [0, 1].
            T_start: Initial temperature.
            T_end: Final temperature.
        """
        self.T = T_start * (T_end / T_start) ** progress
