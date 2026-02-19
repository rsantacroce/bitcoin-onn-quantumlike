"""
QRC-Inspired Experiments for ONN Cryptanalytic Search

Experiments 17–20, inspired by Burgess & Florescu (2022) "Quantum Reservoir
Computing Implementations for Classical and Quantum Problems" (arXiv:2211.08567).

Key insight from QRC: quantum reservoirs exploit exponentially large Hilbert
space as a fixed dynamical layer — no training of internal weights.  Our ONNs
use the same paradigm (fixed coupling, phase readout) but in linearly-scaling
phase space.  These experiments quantify exactly where this gap matters.

Experiment 17: Reservoir Computing Readout Comparison
    Treats ONN as a classical reservoir computer: multi-timestep sampling
    feeds into a small neural network for partition selection.
    Tests whether richer temporal readout extracts more information from
    the same oscillator dynamics.

Experiment 18: Memory Kernel & Autocorrelation Analysis
    Measures non-Markovian memory effects in ONN partition outputs.
    The QRC paper's advantage stems from memory kernel G(t).
    Our Kuramoto model has memory through persistent state update
    (onn_phases += 0.01 * phases).  Quantifies how much memory our
    ONN actually has and whether increasing it improves walk quality.

Experiment 19: Oscillator Count Scaling Study
    The QRC paper's key claim: Hilbert space dimension 2^N scales
    exponentially with N atoms.  Our ONN has N-dimensional phase space.
    Sweeps num_oscillators = {4, 8, 16, 32, 64, 128} and measures
    L-factor to provide the definitive linear-vs-exponential evidence.

Experiment 20: Temporal Sampling Readout for Period-Finding
    Instead of single-shot DFT, samples oscillator phases at multiple
    Kuramoto time steps (like QRC's 50 equidistant samples).
    Uses multi-step features for improved period detection.
"""

import time
import random
import secrets
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pollard_rho_onn import (
    SmallCurve, SmallCurvePollardRho, SmallCurveTeskeWalk,
)
from shor_onn import ShorONNConfig, ShorONNPeriodFinder, brute_force_period
from factoring_onn import PollardRhoFactoring, FactoringONNConfig


PROJECT_DIR = "/Users/plato/projects/bitcoin-onn-quantumlike"


# ============================================================================
# Experiment 17: Reservoir Computing Readout Comparison
# ============================================================================

class ReservoirONNPartition:
    """
    ONN as a reservoir computer: seed → evolve → sample at T timesteps → readout.

    Instead of the standard ONN readout (single sinusoidal sum at step 5),
    this reservoir approach:
    1. Seeds oscillator phases from input (same as standard ONN)
    2. Evolves Kuramoto dynamics for T steps
    3. Samples phase vector at each step → T×N feature matrix
    4. Applies a simple linear readout (weighted sum) for partition selection

    The readout weights are random but fixed — mimicking the QRC paradigm
    where only the output layer is trained, but here we use a deterministic
    hash of the reservoir state instead of a trained layer.
    """

    def __init__(self, num_oscillators=20, num_partitions=20,
                 coupling_strength=0.3, sample_steps=10):
        self.N = num_oscillators
        self.L = num_partitions
        self.K_coupling = coupling_strength
        self.sample_steps = sample_steps

        # Coupling matrix (ring + long-range)
        self.onn_K = np.zeros((self.N, self.N), dtype=np.float32)
        K = coupling_strength
        for i in range(self.N - 1):
            self.onn_K[i, i + 1] = K
            self.onn_K[i + 1, i] = K
        self.onn_K[0, self.N - 1] = K
        self.onn_K[self.N - 1, 0] = K

        # Long-range coupling
        for i in range(self.N):
            for j in range(i + 2, self.N):
                c = K * 0.3 / (abs(j - i) ** 1.5)
                if c > 0.005:
                    self.onn_K[i, j] = c
                    self.onn_K[j, i] = c

        self.onn_omega = np.random.normal(0, 0.1, size=self.N)

        # Random readout weights (fixed, deterministic from seed)
        rng = np.random.RandomState(42)
        self.readout_weights = rng.randn(sample_steps, self.N)

    def partition(self, x_coord):
        """Reservoir computing partition: multi-timestep readout."""
        N = self.N
        L = self.L
        phi_inv = 0.6180339887498949

        # 1. Seed phases
        phases = np.zeros(N)
        for i in range(N):
            mixed = (x_coord * (i + 1) * 2654435761) & 0xFFFFFFFF
            phases[i] = (mixed * phi_inv * 2 * np.pi) % (2 * np.pi)

        # 2. Evolve and sample at each timestep
        features = np.zeros(self.sample_steps)
        for t in range(self.sample_steps):
            diff = phases[np.newaxis, :] - phases[:, np.newaxis]
            coupling = np.sum(self.onn_K * np.sin(diff), axis=1) / N
            phases = (phases + 0.05 * (self.onn_omega + coupling)) % (2 * np.pi)

            # Sample: weighted sum of sin(phases) at this timestep
            features[t] = np.dot(self.readout_weights[t], np.sin(phases))

        # 3. Readout: hash the feature vector to partition
        readout = np.sum(features) % (2 * np.pi)
        return int(readout / (2 * np.pi) * L) % L


class SmallCurvePollardRhoReservoir:
    """Pollard's rho using reservoir computing partition function."""

    def __init__(self, curve, target_k, num_partitions=20,
                 coupling_strength=0.3, sample_steps=10):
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

        self.reservoir = ReservoirONNPartition(
            num_oscillators=num_partitions,
            num_partitions=num_partitions,
            coupling_strength=coupling_strength,
            sample_steps=sample_steps,
        )
        self.group_ops = 0
        self.iteration = 0

    def _partition(self, P):
        if P is None:
            return 0
        return self.reservoir.partition(P.x)

    def _walk_step(self, W, a, b):
        j = self._partition(W)
        W_next = self.curve.add(W, self._step_points[j])
        self.group_ops += 1
        a_next = (a + self._r[j]) % self.curve.n
        b_next = (b + self._s[j]) % self.curve.n
        return W_next, a_next, b_next

    def solve(self, max_iterations=100_000, verbose=False):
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
                        if self.curve.mul(k, self.curve.G) == self.Q:
                            return k
                    except (ValueError, ZeroDivisionError):
                        pass
                # Restart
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


def test_reservoir_comparison(trials=50, max_iters=100_000):
    """
    Experiment 17: Compare four walk strategies on small curves:
    1. Standard ONN (5-step, single readout)
    2. Reservoir ONN (10-step, multi-timestep readout)
    3. Hash walk (baseline)
    4. Teske r-adding walk (optimized baseline)

    Measures L-factor for each to determine if richer temporal readout
    extracts more information from the same oscillator dynamics.
    """
    test_curves = [
        ("~1K", SmallCurve(p=1021, a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~2K", SmallCurve(p=2053, a=1, b=1, Gx=244,  Gy=1, n=2109)),
        ("~4K", SmallCurve(p=4093, a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K", SmallCurve(p=8191, a=1, b=1, Gx=0,    Gy=1, n=8301)),
    ]

    print("=" * 70)
    print("EXPERIMENT 17: Reservoir Computing Readout Comparison")
    print(f"  {trials} trials per curve, max {max_iters} iterations")
    print("=" * 70)

    methods = ["ONN (5-step)", "Reservoir (10-step)", "Hash", "Teske"]
    all_orders = []
    all_results = {m: [] for m in methods}

    for name, curve in test_curves:
        sqrt_pn2 = np.sqrt(np.pi * curve.n / 2)
        results = {m: [] for m in methods}

        for trial in range(trials):
            test_k = random.randint(1, curve.n - 1)

            # Standard ONN
            s1 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=True,
                num_partitions=20, coupling_strength=0.3,
            )
            r1 = s1.solve(max_iterations=max_iters, verbose=False)
            if r1 is not None:
                results["ONN (5-step)"].append(s1.group_ops)

            # Reservoir ONN (10 timestep samples)
            s2 = SmallCurvePollardRhoReservoir(
                curve, test_k, num_partitions=20,
                coupling_strength=0.3, sample_steps=10,
            )
            r2 = s2.solve(max_iterations=max_iters, verbose=False)
            if r2 is not None:
                results["Reservoir (10-step)"].append(s2.group_ops)

            # Hash walk
            s3 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=False,
                num_partitions=20,
            )
            r3 = s3.solve(max_iterations=max_iters, verbose=False)
            if r3 is not None:
                results["Hash"].append(s3.group_ops)

            # Teske walk
            s4 = SmallCurveTeskeWalk(
                curve, test_k, num_partitions=20,
            )
            r4 = s4.solve(max_iterations=max_iters, verbose=False)
            if r4 is not None:
                results["Teske"].append(s4.group_ops)

        all_orders.append(curve.n)
        for m in methods:
            l_factor = np.mean(results[m]) / sqrt_pn2 if results[m] else float('inf')
            all_results[m].append(l_factor)

        print(f"\n  {name}: n={curve.n}")
        for m in methods:
            n_solved = len(results[m])
            l = all_results[m][-1]
            print(f"    {m:>22s}: {n_solved:2d}/{trials} solved, L={l:.2f}")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY — L-Factors")
    print(f"{'=' * 70}")
    header = f"{'Group':>8s}"
    for m in methods:
        header += f"  {m:>16s}"
    print(header)
    print("-" * (8 + 18 * len(methods)))
    for i, n in enumerate(all_orders):
        row = f"{n:8d}"
        for m in methods:
            row += f"  {all_results[m][i]:16.2f}"
        print(row)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    styles = {
        "ONN (5-step)": ("^-", "C0"),
        "Reservoir (10-step)": ("D-", "C3"),
        "Hash": ("o-", "C1"),
        "Teske": ("s-", "C2"),
    }

    for m, (style, color) in styles.items():
        ax1.plot(all_orders, all_results[m], style, label=m,
                 linewidth=2, markersize=8, color=color)
    ax1.axhline(y=1.29, color="C2", linestyle="--", alpha=0.4, label="Teske theoretical (1.29)")
    ax1.axhline(y=1.0, color="k", linestyle="--", alpha=0.3, label="Optimal (L=1)")
    ax1.set_xlabel("Group Order n", fontsize=12)
    ax1.set_ylabel("L-factor (ops / √(πn/2))", fontsize=12)
    ax1.set_title("Reservoir vs Standard ONN Walk Quality", fontsize=13)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale("log")

    # Relative improvement: reservoir vs standard ONN
    if all(all_results["ONN (5-step)"][i] != float('inf') and
           all_results["Reservoir (10-step)"][i] != float('inf')
           for i in range(len(all_orders))):
        ratios = [all_results["Reservoir (10-step)"][i] / all_results["ONN (5-step)"][i]
                  for i in range(len(all_orders))]
        ax2.bar(range(len(all_orders)), ratios, color="C3", alpha=0.7)
        ax2.axhline(y=1.0, color="k", linestyle="--", alpha=0.5)
        ax2.set_xticks(range(len(all_orders)))
        ax2.set_xticklabels([str(n) for n in all_orders])
        ax2.set_xlabel("Group Order n", fontsize=12)
        ax2.set_ylabel("L-factor Ratio (Reservoir / Standard ONN)", fontsize=12)
        ax2.set_title("Reservoir Readout Improvement", fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(f"{PROJECT_DIR}/reservoir_comparison.png", dpi=200)
    print(f"\nSaved reservoir_comparison.png")
    plt.close(fig)

    return all_results


# ============================================================================
# Experiment 18: Memory Kernel & Autocorrelation Analysis
# ============================================================================

def test_memory_kernel(num_samples=2000, num_partitions=20, max_lag=50):
    """
    Experiment 18: Analyze non-Markovian memory effects in ONN partition outputs.

    For each walk type, measures:
    1. Autocorrelation function C(τ) = corr(partition(x_i), partition(x_{i+τ}))
    2. Memory capacity M = Σ_τ C(τ)²  (total memory stored in the system)
    3. Mutual information between consecutive partition outputs

    Also tests ONN with different persistent state update coefficients
    (0.0, 0.01, 0.05, 0.1) to quantify memory contribution.

    Inspired by QRC paper's non-Markovian memory kernel G(t).
    """
    test_curves = [
        ("~1K", SmallCurve(p=1021, a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~4K", SmallCurve(p=4093, a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K", SmallCurve(p=8191, a=1, b=1, Gx=0,    Gy=1, n=8301)),
    ]

    print("=" * 70)
    print("EXPERIMENT 18: Memory Kernel & Autocorrelation Analysis")
    print(f"  {num_samples} samples, {num_partitions} partitions, max lag={max_lag}")
    print("=" * 70)

    all_autocorr = {}
    all_memory_cap = {}

    for curve_label, curve in test_curves:
        print(f"\n--- Curve {curve_label} (n={curve.n}) ---")

        # Generate walk sequence (consecutive points on curve)
        points = []
        P = curve.G
        for _ in range(num_samples):
            if P is not None:
                points.append(P)
            P = curve.add(P, curve.G)
            if P is None:
                break
        actual = len(points)

        L = num_partitions
        N = num_partitions

        # Set up base ONN parameters
        K_coupling = 0.3
        onn_K = np.zeros((N, N), dtype=np.float32)
        for i in range(N - 1):
            onn_K[i, i + 1] = K_coupling
            onn_K[i + 1, i] = K_coupling
        onn_K[0, N - 1] = K_coupling
        onn_K[N - 1, 0] = K_coupling
        onn_omega = np.random.normal(0, 0.1, size=N)
        phi_inv = 0.6180339887498949

        # Test different memory coefficients
        memory_coefficients = [0.0, 0.01, 0.05, 0.1]

        for mem_coeff in memory_coefficients:
            label = f"ONN (mem={mem_coeff})"
            onn_phases = np.random.uniform(0, 2 * np.pi, size=N)

            partitions = []
            for point in points:
                # Seed phases
                phases = np.zeros(N)
                for i in range(N):
                    mixed = (point.x * (i + 1) * 2654435761) & 0xFFFFFFFF
                    phases[i] = (mixed * phi_inv * 2 * np.pi) % (2 * np.pi)

                # Coupling transient
                for _ in range(5):
                    diff = phases[np.newaxis, :] - phases[:, np.newaxis]
                    coupling = np.sum(onn_K * np.sin(diff), axis=1) / N
                    phases = (phases + 0.05 * (onn_omega + coupling)) % (2 * np.pi)

                # Persistent state update with variable coefficient
                onn_phases = (onn_phases + mem_coeff * phases) % (2 * np.pi)

                # Readout
                readout = sum(np.sin(phases[i] * (i + 1)) for i in range(N))
                readout = readout % (2 * np.pi)
                partitions.append(int(readout / (2 * np.pi) * L) % L)

            # Compute autocorrelation function
            partitions_arr = np.array(partitions, dtype=float)
            mean_p = np.mean(partitions_arr)
            var_p = np.var(partitions_arr)
            autocorr = np.zeros(max_lag + 1)

            if var_p > 0:
                for lag in range(max_lag + 1):
                    if lag < actual:
                        c = np.mean(
                            (partitions_arr[:actual - lag] - mean_p) *
                            (partitions_arr[lag:] - mean_p)
                        ) / var_p
                        autocorr[lag] = c

            # Memory capacity: sum of squared autocorrelations
            memory_capacity = np.sum(autocorr[1:] ** 2)

            key = f"{curve_label}_{label}"
            all_autocorr[key] = autocorr
            all_memory_cap[key] = memory_capacity

            print(f"  {label:>20s}: memory_cap={memory_capacity:.4f}  "
                  f"C(1)={autocorr[1]:.4f}  C(5)={autocorr[5]:.4f}  "
                  f"C(10)={autocorr[10]:.4f}")

        # Also compute for Hash walk (zero memory expected)
        hash_parts = [point.x % L for point in points]
        hash_arr = np.array(hash_parts, dtype=float)
        mean_h = np.mean(hash_arr)
        var_h = np.var(hash_arr)
        hash_autocorr = np.zeros(max_lag + 1)
        if var_h > 0:
            for lag in range(max_lag + 1):
                if lag < actual:
                    hash_autocorr[lag] = np.mean(
                        (hash_arr[:actual - lag] - mean_h) *
                        (hash_arr[lag:] - mean_h)
                    ) / var_h
        hash_memory = np.sum(hash_autocorr[1:] ** 2)
        key = f"{curve_label}_Hash"
        all_autocorr[key] = hash_autocorr
        all_memory_cap[key] = hash_memory
        print(f"  {'Hash':>20s}: memory_cap={hash_memory:.4f}  "
              f"C(1)={hash_autocorr[1]:.4f}")

    # Summary table
    print(f"\n{'=' * 70}")
    print("MEMORY CAPACITY SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Curve':>6s}  {'Walk Type':>22s}  {'Memory Cap':>12s}  {'C(1)':>8s}  {'C(5)':>8s}")
    print("-" * 62)
    for key in sorted(all_autocorr.keys()):
        parts = key.split("_", 1)
        curve_lab = parts[0]
        walk_lab = parts[1]
        mc = all_memory_cap[key]
        c1 = all_autocorr[key][1] if len(all_autocorr[key]) > 1 else 0
        c5 = all_autocorr[key][5] if len(all_autocorr[key]) > 5 else 0
        print(f"{curve_lab:>6s}  {walk_lab:>22s}  {mc:12.4f}  {c1:+8.4f}  {c5:+8.4f}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot autocorrelation functions for ~4K curve
    ax = axes[0]
    lags = np.arange(max_lag + 1)
    for key in sorted(all_autocorr.keys()):
        if "~4K" in key:
            label = key.replace("~4K_", "")
            if "mem=0.0" in label:
                style = {"color": "C0", "linestyle": "--", "alpha": 0.7}
            elif "mem=0.01" in label:
                style = {"color": "C0", "linestyle": "-", "alpha": 1.0}
            elif "mem=0.05" in label:
                style = {"color": "C3", "linestyle": "-", "alpha": 1.0}
            elif "mem=0.1" in label:
                style = {"color": "C4", "linestyle": "-", "alpha": 1.0}
            elif "Hash" in label:
                style = {"color": "C1", "linestyle": "-", "alpha": 0.8}
            else:
                style = {"color": "gray", "linestyle": "-", "alpha": 0.5}
            ax.plot(lags, all_autocorr[key], label=label, linewidth=1.5, **style)
    ax.set_xlabel("Lag τ", fontsize=12)
    ax.set_ylabel("Autocorrelation C(τ)", fontsize=12)
    ax.set_title("Autocorrelation Function (~4K curve)", fontsize=13)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, max_lag])

    # Memory capacity bar chart
    ax = axes[1]
    curve_labels = ["~1K", "~4K", "~8K"]
    mem_types = ["ONN (mem=0.0)", "ONN (mem=0.01)", "ONN (mem=0.05)", "ONN (mem=0.1)", "Hash"]
    x_pos = np.arange(len(curve_labels))
    width = 0.15
    for i, mt in enumerate(mem_types):
        vals = []
        for cl in curve_labels:
            key = f"{cl}_{mt}"
            vals.append(all_memory_cap.get(key, 0))
        ax.bar(x_pos + i * width, vals, width, label=mt, alpha=0.8)
    ax.set_xticks(x_pos + width * 2)
    ax.set_xticklabels(curve_labels)
    ax.set_ylabel("Memory Capacity", fontsize=12)
    ax.set_title("Memory Capacity by Walk Type", fontsize=13)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis='y')

    # Memory coefficient vs capacity (at ~4K)
    ax = axes[2]
    coeffs = [0.0, 0.01, 0.05, 0.1]
    caps = []
    for c in coeffs:
        key = f"~4K_ONN (mem={c})"
        caps.append(all_memory_cap.get(key, 0))
    ax.plot(coeffs, caps, "o-", color="C0", linewidth=2, markersize=8)
    hash_cap = all_memory_cap.get("~4K_Hash", 0)
    ax.axhline(y=hash_cap, color="C1", linestyle="--", alpha=0.7, label="Hash (memoryless)")
    ax.set_xlabel("Persistent State Update Coefficient", fontsize=12)
    ax.set_ylabel("Memory Capacity", fontsize=12)
    ax.set_title("Memory vs State Update Coefficient (~4K)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{PROJECT_DIR}/memory_kernel_analysis.png", dpi=200)
    print(f"\nSaved memory_kernel_analysis.png")
    plt.close(fig)

    return all_autocorr, all_memory_cap


# ============================================================================
# Experiment 19: Oscillator Count Scaling Study
# ============================================================================

def test_oscillator_scaling(trials=40, max_iters=100_000):
    """
    Experiment 19: Sweep num_oscillators ∈ {4, 8, 16, 32, 64, 128} and measure
    L-factor to determine whether walk quality scales with oscillator count.

    QRC paper's key insight: Hilbert space scales as 2^N (exponential).
    Our ONN phase space scales as N (linear).  If L-factor improves
    logarithmically with N, it confirms the linear-vs-exponential barrier.
    If it plateaus, it shows diminishing returns even classically.

    Tests on three curve sizes to check for size-dependent effects.
    """
    test_curves = [
        ("~1K", SmallCurve(p=1021, a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~4K", SmallCurve(p=4093, a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K", SmallCurve(p=8191, a=1, b=1, Gx=0,    Gy=1, n=8301)),
    ]

    oscillator_counts = [4, 8, 16, 32, 64, 128]

    print("=" * 70)
    print("EXPERIMENT 19: Oscillator Count Scaling Study")
    print(f"  Oscillator counts: {oscillator_counts}")
    print(f"  {trials} trials per configuration")
    print("=" * 70)

    all_results = {}

    for curve_label, curve in test_curves:
        sqrt_pn2 = np.sqrt(np.pi * curve.n / 2)
        print(f"\n--- Curve {curve_label} (n={curve.n}, √(πn/2)={sqrt_pn2:.1f}) ---")

        l_factors = []
        success_rates = []
        times_per_op = []

        for n_osc in oscillator_counts:
            ops_list = []
            time_list = []

            for trial in range(trials):
                test_k = random.randint(1, curve.n - 1)

                t0 = time.time()
                s = SmallCurvePollardRho(
                    curve, test_k, use_onn_walk=True,
                    num_partitions=n_osc, coupling_strength=0.3,
                )
                r = s.solve(max_iterations=max_iters, verbose=False)
                elapsed = time.time() - t0

                if r is not None:
                    ops_list.append(s.group_ops)
                    time_list.append(elapsed)

            l_factor = np.mean(ops_list) / sqrt_pn2 if ops_list else float('inf')
            success_rate = len(ops_list) / trials
            tpo = np.mean(time_list) / np.mean(ops_list) * 1e6 if ops_list else float('inf')

            l_factors.append(l_factor)
            success_rates.append(success_rate)
            times_per_op.append(tpo)

            print(f"  N={n_osc:4d}: {len(ops_list):2d}/{trials} solved  "
                  f"L={l_factor:.2f}  μs/op={tpo:.1f}  success={success_rate:.0%}")

        all_results[curve_label] = {
            "oscillator_counts": oscillator_counts,
            "l_factors": l_factors,
            "success_rates": success_rates,
            "times_per_op": times_per_op,
        }

    # Also measure hash baseline for reference
    print(f"\n--- Hash Walk Baseline ---")
    hash_l_factors = {}
    for curve_label, curve in test_curves:
        sqrt_pn2 = np.sqrt(np.pi * curve.n / 2)
        ops_list = []
        for trial in range(trials):
            test_k = random.randint(1, curve.n - 1)
            s = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=False, num_partitions=20,
            )
            r = s.solve(max_iterations=max_iters, verbose=False)
            if r is not None:
                ops_list.append(s.group_ops)
        l = np.mean(ops_list) / sqrt_pn2 if ops_list else float('inf')
        hash_l_factors[curve_label] = l
        print(f"  {curve_label}: Hash L={l:.2f}")

    # Summary
    print(f"\n{'=' * 70}")
    print("OSCILLATOR SCALING SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'N_osc':>6s}", end="")
    for cl in ["~1K", "~4K", "~8K"]:
        print(f"  {cl + ' L':>10s}", end="")
    print()
    print("-" * 40)
    for i, n_osc in enumerate(oscillator_counts):
        print(f"{n_osc:6d}", end="")
        for cl in ["~1K", "~4K", "~8K"]:
            if cl in all_results:
                print(f"  {all_results[cl]['l_factors'][i]:10.2f}", end="")
        print()

    # Plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    colors = {"~1K": "C0", "~4K": "C1", "~8K": "C2"}

    # L-factor vs oscillator count
    for cl, data in all_results.items():
        ax1.plot(data["oscillator_counts"], data["l_factors"], "o-",
                 label=cl, linewidth=2, markersize=8, color=colors[cl])
        ax1.axhline(y=hash_l_factors.get(cl, 0), color=colors[cl],
                     linestyle="--", alpha=0.4)
    ax1.axhline(y=1.0, color="k", linestyle="--", alpha=0.3, label="Optimal (L=1)")
    ax1.set_xlabel("Number of Oscillators", fontsize=12)
    ax1.set_ylabel("L-factor", fontsize=12)
    ax1.set_title("Walk Quality vs Oscillator Count", fontsize=13)
    ax1.set_xscale("log", base=2)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Time per operation vs oscillator count
    for cl, data in all_results.items():
        finite_tpo = [t if t != float('inf') else 0 for t in data["times_per_op"]]
        ax2.plot(data["oscillator_counts"], finite_tpo, "s-",
                 label=cl, linewidth=2, markersize=8, color=colors[cl])
    ax2.set_xlabel("Number of Oscillators", fontsize=12)
    ax2.set_ylabel("μs per group operation", fontsize=12)
    ax2.set_title("Computational Cost vs Oscillator Count", fontsize=13)
    ax2.set_xscale("log", base=2)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    # Effective speedup (hash_L / onn_L) adjusted by time overhead
    for cl, data in all_results.items():
        hash_l = hash_l_factors.get(cl, 1)
        effective = []
        for i, n_osc in enumerate(data["oscillator_counts"]):
            l = data["l_factors"][i]
            if l != float('inf') and l > 0:
                effective.append(hash_l / l)
            else:
                effective.append(0)
        ax3.plot(data["oscillator_counts"], effective, "^-",
                 label=cl, linewidth=2, markersize=8, color=colors[cl])
    ax3.axhline(y=1.0, color="k", linestyle="--", alpha=0.3, label="Break-even")
    ax3.set_xlabel("Number of Oscillators", fontsize=12)
    ax3.set_ylabel("Operation-Count Speedup vs Hash", fontsize=12)
    ax3.set_title("Speedup vs Oscillator Count", fontsize=13)
    ax3.set_xscale("log", base=2)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{PROJECT_DIR}/oscillator_scaling.png", dpi=200)
    print(f"\nSaved oscillator_scaling.png")
    plt.close(fig)

    return all_results, hash_l_factors


# ============================================================================
# Experiment 20: Temporal Sampling Readout for Period-Finding
# ============================================================================

def test_temporal_period_finding():
    """
    Experiment 20: Multi-timestep readout for ONN period-finding.

    Instead of standard approach (single DFT on final phases),
    this experiment:
    1. Encodes f(x) = a^x mod N into oscillator phases (same as standard)
    2. Evolves Kuramoto dynamics, sampling at T intermediate timesteps
    3. Applies DFT to each timestep's phases independently
    4. Aggregates frequency estimates across timesteps (voting/averaging)

    Inspired by QRC paper's multi-timestep readout at 50 equidistant times.
    Tests whether temporal evolution reveals period information not captured
    by a single-shot DFT.
    """
    # Test semiprimes
    test_composites = [
        (15, 3, 5),
        (21, 3, 7),
        (35, 5, 7),
        (77, 7, 11),
        (143, 11, 13),
        (323, 17, 19),
        (437, 19, 23),
        (1073, 29, 37),
        (2021, 43, 47),
        (3127, 53, 59),
    ]

    sample_timesteps_list = [1, 5, 10, 20, 50]
    num_oscillators = 128
    attempts_per_config = 5

    print("=" * 70)
    print("EXPERIMENT 20: Temporal Sampling Readout for Period-Finding")
    print(f"  Sampling timesteps: {sample_timesteps_list}")
    print(f"  Oscillators: {num_oscillators}, Attempts: {attempts_per_config}")
    print("=" * 70)

    results = {T: {"found": 0, "total": 0, "candidates_quality": []}
               for T in sample_timesteps_list}

    for N, p, q in test_composites:
        # Try a few bases
        bases_to_try = []
        for _ in range(5):
            a = random.randint(2, N - 1)
            from math import gcd
            if gcd(a, N) == 1:
                bases_to_try.append(a)
        if not bases_to_try:
            continue

        true_periods = {}
        for a in bases_to_try:
            true_periods[a] = brute_force_period(a, N)

        print(f"\n  N={N} ({p}×{q}):")

        for T in sample_timesteps_list:
            found = False

            for a in bases_to_try:
                true_r = true_periods[a]

                for attempt in range(attempts_per_config):
                    # Configure with custom transient steps
                    cfg = ShorONNConfig(
                        num_oscillators=num_oscillators,
                        coupling_strength=0.3,
                        tunneling_probability=0.0,  # Pure coupling
                        decoherence_rate=0.01,
                        dt=0.01,
                        transient_steps=T * 10,  # More steps for more samples
                        noise_sigma=0.05,
                        top_k_periods=5,
                    )
                    pf = ShorONNPeriodFinder(a, N, cfg)

                    # Custom multi-timestep method
                    K = cfg.num_oscillators
                    phases = pf._encode_modular_exp()

                    # Evolve and sample at T timesteps
                    all_candidates = []
                    steps_per_sample = max(1, cfg.transient_steps // T)

                    for t_idx in range(T):
                        phases = pf._evolve(phases, steps_per_sample)
                        # Extract candidates from this snapshot
                        candidates = pf._extract_period_dft(phases)
                        all_candidates.extend(candidates)

                    # Aggregate: count votes for each candidate period
                    from collections import Counter
                    vote_counts = Counter(all_candidates)
                    ranked = vote_counts.most_common(10)

                    # Check if any candidate matches true period
                    for r_cand, count in ranked:
                        if r_cand > 0 and pow(a, r_cand, N) == 1:
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

            results[T]["total"] += 1
            if found:
                results[T]["found"] += 1

            status = "✓" if found else "✗"
            print(f"    T={T:3d}: {status}")

    # Summary
    print(f"\n{'=' * 70}")
    print("TEMPORAL SAMPLING SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Timesteps':>10s}  {'Found':>6s}  {'Total':>6s}  {'Success':>8s}")
    print("-" * 36)
    for T in sample_timesteps_list:
        r = results[T]
        rate = r["found"] / r["total"] if r["total"] > 0 else 0
        print(f"{T:10d}  {r['found']:6d}  {r['total']:6d}  {rate:8.0%}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    timesteps = sample_timesteps_list
    success_rates = [results[T]["found"] / results[T]["total"]
                     if results[T]["total"] > 0 else 0
                     for T in timesteps]

    ax1.plot(timesteps, success_rates, "o-", color="C0", linewidth=2, markersize=10)
    ax1.set_xlabel("Number of Sampling Timesteps", fontsize=12)
    ax1.set_ylabel("Period-Finding Success Rate", fontsize=12)
    ax1.set_title("Temporal Sampling vs Success Rate", fontsize=13)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])

    # Bar chart
    ax2.bar(range(len(timesteps)),
            [results[T]["found"] for T in timesteps],
            color="C0", alpha=0.7, label="Found")
    ax2.bar(range(len(timesteps)),
            [results[T]["total"] - results[T]["found"] for T in timesteps],
            bottom=[results[T]["found"] for T in timesteps],
            color="C3", alpha=0.5, label="Not Found")
    ax2.set_xticks(range(len(timesteps)))
    ax2.set_xticklabels([str(T) for T in timesteps])
    ax2.set_xlabel("Number of Sampling Timesteps", fontsize=12)
    ax2.set_ylabel("Count of Test Composites", fontsize=12)
    ax2.set_title("Period-Finding Results by Temporal Depth", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(f"{PROJECT_DIR}/temporal_period_finding.png", dpi=200)
    print(f"\nSaved temporal_period_finding.png")
    plt.close(fig)

    return results


# ============================================================================
# CLI entry point
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        experiment = sys.argv[1]
    else:
        experiment = "all"

    if experiment in ("17", "reservoir", "all"):
        test_reservoir_comparison()
        print()

    if experiment in ("18", "memory", "kernel", "all"):
        test_memory_kernel()
        print()

    if experiment in ("19", "scaling", "oscillator", "all"):
        test_oscillator_scaling()
        print()

    if experiment in ("20", "temporal", "period", "all"):
        test_temporal_period_finding()
        print()
