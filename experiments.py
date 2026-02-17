"""
Experiments for Quantum-Like ONN ECDLP Solver

1. Basic end-to-end test with small keys.
2. Scaling comparison (classical random vs quantum-like ONN).
3. Entanglement strength sweep.
4. Extrapolation to 256-bit keys.
"""

import time
import random
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

from secp256k1 import Secp256k1
from quantum_onn import QuantumLikeConfig, QuantumLikeONNECDLP, _cached_eval
from classical_onn import ClassicalONNConfig, ClassicalONNECDLP
from ising_onn import IsingONNConfig, IsingONNECDLP
from pollard_rho_onn import (
    PollardRhoConfig, PollardRhoONN, PollardRhoHash,
    SmallCurve, SmallCurvePollardRho,
)


# ============================================================================
# Helpers
# ============================================================================

def random_search_baseline(target_public_key, key_bits: int, max_iterations: int) -> int:
    """
    Naive random search baseline.

    Generates random private keys and checks if they match the target
    public key.  Returns the number of iterations used (or max_iterations
    if not found).
    """
    Qx, Qy = target_public_key

    for i in range(max_iterations):
        candidate = random.randint(1, 2**key_bits - 1)
        pub = Secp256k1.scalar_mult(candidate, Secp256k1.generator())
        if pub is not None and pub[0] == Qx and pub[1] == Qy:
            return i + 1

    return max_iterations


# ============================================================================
# Experiment 1: Quick Sanity Test
# ============================================================================

def test_small_keys():
    """Test solver on very small private keys."""
    print("=" * 70)
    print("EXPERIMENT 1: Small Key Sanity Test")
    print("=" * 70)

    test_keys = [1, 2, 7, 42, 100, 256, 1000, 4000]
    results = []

    for key in test_keys:
        _, pub = Secp256k1.generate_keypair(key)

        # key.bit_length() determines search space
        bits = max(12, key.bit_length())

        config = QuantumLikeConfig(
            num_qubits=bits,
            superposition_degree=0.5,
            entanglement_strength=0.3,
            tunneling_temperature=1.5,
            tunneling_probability=0.2,
            decoherence_rate=0.1,
            samples_per_step=50,
            amplification_rate=0.01,
        )

        _cached_eval.cache_clear()
        solver = QuantumLikeONNECDLP(pub, config)
        start_t = time.time()
        found = solver.solve(max_iterations=5000, verbose=False)
        elapsed = time.time() - start_t

        status = "FOUND" if found == key else ("WRONG" if found else "NOT FOUND")
        results.append((key, found, solver.iteration, elapsed, status))
        print(f"  key={key:>6d}  result={status:<10s}  iters={solver.iteration:5d}  time={elapsed:.2f}s")

    found_count = sum(1 for r in results if r[4] == "FOUND")
    print(f"\nFound {found_count}/{len(test_keys)} keys.")
    return results


# ============================================================================
# Experiment 2: Scaling — Quantum-like ONN vs Random Search
# ============================================================================

def test_scaling(key_sizes=None, max_iters=10_000, trials=3):
    """
    Compare quantum-like ONN and random search across key sizes.

    Measures iterations-to-solution (or max_iters if unsolved).
    """
    if key_sizes is None:
        key_sizes = [12, 16, 20, 24, 28, 32]

    print("=" * 70)
    print("EXPERIMENT 2: Scaling Comparison")
    print("=" * 70)

    results_quantum = {bits: [] for bits in key_sizes}
    results_random = {bits: [] for bits in key_sizes}

    for bits in key_sizes:
        print(f"\n--- {bits}-bit keys ({trials} trials) ---")

        for trial in range(trials):
            test_key = random.randint(1, 2**bits - 1)
            _, pub = Secp256k1.generate_keypair(test_key)

            # Quantum-like ONN
            config = QuantumLikeConfig(
                num_qubits=bits,
                superposition_degree=0.5,
                entanglement_strength=0.3,
                tunneling_temperature=1.5,
                tunneling_probability=0.2,
                decoherence_rate=0.1,
                samples_per_step=50,
                amplification_rate=0.01,
            )
            _cached_eval.cache_clear()
            solver = QuantumLikeONNECDLP(pub, config)
            t0 = time.time()
            result_q = solver.solve(max_iterations=max_iters, verbose=False)
            time_q = time.time() - t0
            iters_q = solver.iteration if result_q else max_iters

            # Random search baseline
            t0 = time.time()
            iters_r = random_search_baseline(pub, bits, max_iters)
            time_r = time.time() - t0

            results_quantum[bits].append(iters_q)
            results_random[bits].append(iters_r)

            print(
                f"  trial {trial+1}: quantum={iters_q:6d} ({time_q:.2f}s)  "
                f"random={iters_r:6d} ({time_r:.2f}s)"
            )

    # Aggregate
    avg_quantum = [np.mean(results_quantum[b]) for b in key_sizes]
    avg_random = [np.mean(results_random[b]) for b in key_sizes]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(key_sizes, avg_random, "o-", label="Random Search", linewidth=2, markersize=8)
    ax.semilogy(key_sizes, avg_quantum, "s-", label="Quantum-like ONN", linewidth=2, markersize=8)
    ax.set_xlabel("Key Size (bits)", fontsize=12)
    ax.set_ylabel("Iterations to Solution", fontsize=12)
    ax.set_title("Scaling: Quantum-like ONN vs Random Search", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/scaling_comparison.png", dpi=200)
    print(f"\nSaved scaling_comparison.png")
    plt.close(fig)

    return results_quantum, results_random


# ============================================================================
# Experiment 3: Entanglement Strength Sweep
# ============================================================================

def test_entanglement_sweep(trials=5, key_bits=14, max_iters=5000):
    """
    Measure success rate and convergence speed as entanglement strength varies.
    """
    strengths = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]

    print("=" * 70)
    print("EXPERIMENT 3: Entanglement Strength Sweep")
    print("=" * 70)

    success_rates = []
    avg_iterations = []

    for strength in strengths:
        successes = 0
        iter_list = []

        for trial in range(trials):
            test_key = random.randint(1, 2**key_bits - 1)
            _, pub = Secp256k1.generate_keypair(test_key)

            config = QuantumLikeConfig(
                num_qubits=key_bits,
                entanglement_strength=strength,
                tunneling_temperature=1.5,
                tunneling_probability=0.2,
                decoherence_rate=0.1,
                samples_per_step=50,
                amplification_rate=0.01,
            )
            _cached_eval.cache_clear()
            solver = QuantumLikeONNECDLP(pub, config)
            result = solver.solve(max_iterations=max_iters, verbose=False)

            if result is not None:
                successes += 1
                iter_list.append(solver.iteration)

        rate = successes / trials
        avg_it = np.mean(iter_list) if iter_list else max_iters
        success_rates.append(rate)
        avg_iterations.append(avg_it)
        print(f"  strength={strength:.1f}  success={rate:.0%}  avg_iters={avg_it:.0f}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(strengths, success_rates, "o-", linewidth=2, markersize=8)
    ax1.set_xlabel("Entanglement Strength", fontsize=12)
    ax1.set_ylabel("Success Rate", fontsize=12)
    ax1.set_title("Effect of Entanglement on Success", fontsize=13)
    ax1.set_ylim([-0.05, 1.05])
    ax1.grid(True, alpha=0.3)

    ax2.plot(strengths, avg_iterations, "s-", linewidth=2, markersize=8, color="orange")
    ax2.set_xlabel("Entanglement Strength", fontsize=12)
    ax2.set_ylabel("Avg Iterations to Solution", fontsize=12)
    ax2.set_title("Convergence Speed vs Entanglement", fontsize=13)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/entanglement_sweep.png", dpi=200)
    print(f"\nSaved entanglement_sweep.png")
    plt.close(fig)

    return strengths, success_rates, avg_iterations


# ============================================================================
# Experiment 4: Extrapolate to 256 bits
# ============================================================================

def test_extrapolation(key_sizes=None, trials=3, max_iters=20_000):
    """
    Collect scaling data on small keys and fit an exponential model
    to project the complexity for 256-bit keys.
    """
    if key_sizes is None:
        key_sizes = [12, 16, 20, 24, 28, 32]

    print("=" * 70)
    print("EXPERIMENT 4: Extrapolation to 256-bit Keys")
    print("=" * 70)

    avg_iters_per_size = []

    for bits in key_sizes:
        iter_list = []

        for trial in range(trials):
            test_key = random.randint(1, 2**bits - 1)
            _, pub = Secp256k1.generate_keypair(test_key)

            config = QuantumLikeConfig(
                num_qubits=bits,
                superposition_degree=0.5,
                entanglement_strength=0.3,
                tunneling_temperature=1.5,
                tunneling_probability=0.2,
                decoherence_rate=0.1,
                samples_per_step=50,
                amplification_rate=0.01,
            )
            _cached_eval.cache_clear()
            solver = QuantumLikeONNECDLP(pub, config)
            result = solver.solve(max_iterations=max_iters, verbose=False)
            iters = solver.iteration if result else max_iters
            iter_list.append(iters)

        avg = np.mean(iter_list)
        avg_iters_per_size.append(avg)
        print(f"  {bits:3d}-bit: avg iters = {avg:.0f}")

    # Fit exponential: iterations = a * exp(b * bits)
    try:
        from scipy.optimize import curve_fit

        def exp_model(x, a, b):
            return a * np.exp(b * x)

        popt, _ = curve_fit(
            exp_model,
            np.array(key_sizes, dtype=float),
            np.array(avg_iters_per_size, dtype=float),
            p0=[1.0, 0.1],
            maxfev=10000,
        )
        a, b = popt

        predicted_256 = exp_model(256, a, b)
        log2_pred = np.log2(predicted_256) if predicted_256 > 0 else float('inf')

        print(f"\nFitted: iterations ~ {a:.2e} * exp({b:.6f} * bits)")
        print(f"Predicted for 256-bit: {predicted_256:.2e}  (~2^{log2_pred:.1f})")
        print(f"\nComparison:")
        print(f"  Brute force:      2^256")
        print(f"  Pollard's rho:    2^128")
        print(f"  Shor's (quantum): ~2^64")
        print(f"  Our ONN:          ~2^{log2_pred:.1f}")

        has_scipy = True
    except ImportError:
        print("\nscipy not available — skipping curve fit.")
        a, b, predicted_256, log2_pred = None, None, None, None
        has_scipy = False

    # Plot
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.semilogy(key_sizes, avg_iters_per_size, "o", label="Empirical", markersize=10, zorder=5)

    if has_scipy:
        x_fit = np.linspace(min(key_sizes), max(key_sizes), 200)
        y_fit = exp_model(x_fit, a, b)
        ax.semilogy(x_fit, y_fit, "-", label=f"Fit: {a:.1e}*exp({b:.4f}*x)", linewidth=2)

    # Theoretical curves
    x_th = np.linspace(12, 80, 200)
    ax.semilogy(x_th, 2.0**x_th, "--", label="Brute force (2^n)", alpha=0.5, color="red")
    ax.semilogy(x_th, 2.0**(x_th / 2), "--", label="Pollard's rho (2^(n/2))", alpha=0.5, color="orange")
    ax.semilogy(x_th, 2.0**(x_th / 4), "--", label="Shor's (2^(n/4))", alpha=0.5, color="green")

    ax.set_xlabel("Key Size (bits)", fontsize=12)
    ax.set_ylabel("Iterations to Solution", fontsize=12)
    ax.set_title("Quantum-like ONN Scaling & Extrapolation", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xlim([10, 80])
    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/scaling_extrapolation.png", dpi=200)
    print(f"\nSaved scaling_extrapolation.png")
    plt.close(fig)

    return key_sizes, avg_iters_per_size


# ============================================================================
# Visualization: Quantum Behavior Dashboard
# ============================================================================

def visualize_solver_state(solver: QuantumLikeONNECDLP, filename: str = "quantum_dashboard.png"):
    """
    Generate a 6-panel dashboard showing quantum-like properties of the solver.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Phase distribution (superposition)
    ax = axes[0, 0]
    phases = [q.phase for q in solver.qubits]
    ax.hist(phases, bins=50, alpha=0.7, edgecolor="black", color="steelblue")
    ax.axvline(0, color="red", linestyle="--", alpha=0.6, label="|0>")
    ax.axvline(np.pi, color="blue", linestyle="--", alpha=0.6, label="|1>")
    ax.set_xlabel("Phase (radians)")
    ax.set_ylabel("Count")
    ax.set_title("Superposition State Distribution")
    ax.legend()

    # 2. Entanglement matrix (first 64 qubits)
    ax = axes[0, 1]
    N = min(64, solver.config.num_qubits)
    im = ax.imshow(solver.entanglement_matrix[:N, :N], cmap="RdBu", aspect="auto")
    ax.set_xlabel("Qubit j")
    ax.set_ylabel("Qubit i")
    ax.set_title(f"Entanglement Matrix (first {N})")
    plt.colorbar(im, ax=ax)

    # 3. Entropy + distance evolution
    ax = axes[0, 2]
    if solver.entropy_history:
        x_ent = np.arange(len(solver.entropy_history)) * 100
        ax.plot(x_ent, solver.entropy_history, linewidth=2, color="purple", label="Entropy")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Von Neumann Entropy", color="purple")
        ax.tick_params(axis="y", labelcolor="purple")
        ax.set_title("Entanglement Entropy Over Time")
        ax.grid(True, alpha=0.3)

        if solver.distance_history:
            ax2 = ax.twinx()
            ax2.plot(x_ent[:len(solver.distance_history)], solver.distance_history,
                     linewidth=2, color="crimson", alpha=0.7, label="Best dist")
            ax2.set_ylabel("Best Distance", color="crimson")
            ax2.tick_params(axis="y", labelcolor="crimson")

    # 4. Probability amplitudes (first 32 qubits)
    ax = axes[1, 0]
    num_show = min(32, solver.config.num_qubits)
    probs_0 = []
    probs_1 = []
    for q in solver.qubits[:num_show]:
        alpha, beta = q.probability_amplitudes()
        probs_0.append(alpha**2)
        probs_1.append(beta**2)

    x = np.arange(num_show)
    w = 0.35
    ax.bar(x - w / 2, probs_0, w, label="P(|0>)", alpha=0.7, color="steelblue")
    ax.bar(x + w / 2, probs_1, w, label="P(|1>)", alpha=0.7, color="coral")
    ax.set_xlabel("Qubit Index")
    ax.set_ylabel("Probability")
    ax.set_title(f"Measurement Probabilities (first {num_show})")
    ax.legend()

    # 5. Phase space (polar plot)
    ax_polar = fig.add_subplot(2, 3, 5, projection="polar")
    phases_all = np.array([q.phase for q in solver.qubits])
    amps_all = np.array([q.amplitude for q in solver.qubits])
    ax_polar.scatter(
        phases_all, amps_all,
        c=np.arange(len(phases_all)), cmap="viridis", alpha=0.6, s=10,
    )
    ax_polar.set_title("Quantum Phase Space", y=1.08)
    # Remove the empty matplotlib axes underneath
    axes[1, 1].set_visible(False)

    # 6. Correlation matrix (first 32 qubits)
    ax = axes[1, 2]
    N_corr = min(32, solver.config.num_qubits)
    corr = np.zeros((N_corr, N_corr))
    for i in range(N_corr):
        for j in range(N_corr):
            corr[i, j] = np.cos(solver.qubits[i].phase - solver.qubits[j].phase)

    im = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xlabel("Qubit j")
    ax.set_ylabel("Qubit i")
    ax.set_title("Quantum Correlations")
    plt.colorbar(im, ax=ax)

    fig.tight_layout()
    out_path = f"/Users/plato/projects/bitcoin-onn-quantumlike/{filename}"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {filename}")


# ============================================================================
# Experiment 5: Three-Way Comparison
# ============================================================================

def test_three_way(key_sizes=None, max_iters=10_000, trials=3):
    """
    Three-way comparison: Random Search vs Classical ONN vs Quantum-like ONN.

    Measures iterations to solution at each key size.
    """
    if key_sizes is None:
        key_sizes = [12, 16, 20, 24]

    print("=" * 70)
    print("EXPERIMENT 5: Three-Way Comparison")
    print("=" * 70)

    results = {method: {b: [] for b in key_sizes}
               for method in ("random", "classical_onn", "quantum_onn")}

    for bits in key_sizes:
        print(f"\n--- {bits}-bit keys ({trials} trials) ---")

        for trial in range(trials):
            test_key = random.randint(1, 2**bits - 1)
            _, pub = Secp256k1.generate_keypair(test_key)

            # --- Random search ---
            _cached_eval.cache_clear()
            iters_r = random_search_baseline(pub, bits, max_iters)
            results["random"][bits].append(iters_r)

            # --- Classical ONN ---
            _cached_eval.cache_clear()
            c_config = ClassicalONNConfig(
                num_oscillators=bits,
                coupling_strength=0.3,
                noise_sigma=0.05,
                samples_per_step=50,
            )
            c_solver = ClassicalONNECDLP(pub, c_config)
            c_result = c_solver.solve(max_iterations=max_iters, verbose=False)
            iters_c = c_solver.iteration if c_result else max_iters
            results["classical_onn"][bits].append(iters_c)

            # --- Quantum-like ONN ---
            _cached_eval.cache_clear()
            q_config = QuantumLikeConfig(
                num_qubits=bits,
                superposition_degree=0.5,
                entanglement_strength=0.3,
                tunneling_temperature=1.5,
                tunneling_probability=0.2,
                decoherence_rate=0.1,
                samples_per_step=50,
                amplification_rate=0.01,
            )
            q_solver = QuantumLikeONNECDLP(pub, q_config)
            q_result = q_solver.solve(max_iterations=max_iters, verbose=False)
            iters_q = q_solver.iteration if q_result else max_iters
            results["quantum_onn"][bits].append(iters_q)

            print(
                f"  trial {trial+1}: random={iters_r:6d}  "
                f"classical={iters_c:6d}  quantum={iters_q:6d}"
            )

    # Aggregate
    avg = {m: [np.mean(results[m][b]) for b in key_sizes]
           for m in results}

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(key_sizes, avg["random"], "o-", label="Random Search",
                linewidth=2, markersize=8)
    ax.semilogy(key_sizes, avg["classical_onn"], "s-", label="Classical ONN",
                linewidth=2, markersize=8)
    ax.semilogy(key_sizes, avg["quantum_onn"], "^-", label="Quantum-like ONN",
                linewidth=2, markersize=8)
    ax.set_xlabel("Key Size (bits)", fontsize=12)
    ax.set_ylabel("Iterations to Solution", fontsize=12)
    ax.set_title("Three-Way Comparison: Random vs Classical ONN vs Quantum-like ONN",
                 fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/three_way_comparison.png",
                dpi=200)
    print(f"\nSaved three_way_comparison.png")
    plt.close(fig)

    return results


# ============================================================================
# Experiment 6: Hyperparameter Grid Search
# ============================================================================

def test_hyperparam_sweep(key_bits=14, trials=5, max_iters=5000):
    """
    Systematic grid search over key hyperparameters.

    Sweeps: entanglement_strength, tunneling_temperature, amplification_rate,
    decoherence_rate, and ecdlp_aware flag.

    Reports success rate and mean iterations for each combination.
    """
    print("=" * 70)
    print("EXPERIMENT 6: Hyperparameter Grid Search")
    print(f"  key_bits={key_bits}  trials={trials}  max_iters={max_iters}")
    print("=" * 70)

    param_grid = {
        "entanglement_strength": [0.1, 0.3, 0.6],
        "tunneling_temperature": [0.5, 1.0, 1.5],
        "amplification_rate": [0.0, 0.01, 0.05],
        "decoherence_rate": [0.02, 0.1, 0.2],
    }

    # Generate test keys once (shared across all configs)
    test_cases = []
    for _ in range(trials):
        k = random.randint(1, 2**key_bits - 1)
        _, pub = Secp256k1.generate_keypair(k)
        test_cases.append((k, pub))

    results_rows = []  # (params_dict, success_rate, avg_iters)

    from itertools import product

    keys = list(param_grid.keys())
    combos = list(product(*[param_grid[k] for k in keys]))
    print(f"  Total combinations: {len(combos)}")
    print()

    for idx, combo in enumerate(combos):
        params = dict(zip(keys, combo))

        successes = 0
        iter_list = []

        for test_key, pub in test_cases:
            _cached_eval.cache_clear()

            config = QuantumLikeConfig(
                num_qubits=key_bits,
                superposition_degree=0.5,
                entanglement_strength=params["entanglement_strength"],
                tunneling_temperature=params["tunneling_temperature"],
                tunneling_probability=0.2,
                decoherence_rate=params["decoherence_rate"],
                samples_per_step=50,
                amplification_rate=params["amplification_rate"],
            )
            solver = QuantumLikeONNECDLP(pub, config)
            result = solver.solve(max_iterations=max_iters, verbose=False)

            if result == test_key:
                successes += 1
                iter_list.append(solver.iteration)

        rate = successes / trials
        avg_it = np.mean(iter_list) if iter_list else max_iters
        results_rows.append((params, rate, avg_it))

        if (idx + 1) % 10 == 0 or rate == 1.0:
            print(
                f"  [{idx+1:3d}/{len(combos)}] "
                f"ent={params['entanglement_strength']:.1f} "
                f"T={params['tunneling_temperature']:.1f} "
                f"amp={params['amplification_rate']:.2f} "
                f"dec={params['decoherence_rate']:.2f} "
                f"=> success={rate:.0%} avg_iters={avg_it:.0f}"
            )

    # Sort by (success_rate DESC, avg_iters ASC)
    results_rows.sort(key=lambda r: (-r[1], r[2]))

    print(f"\n{'=' * 70}")
    print("TOP 10 CONFIGURATIONS")
    print(f"{'=' * 70}")
    for i, (params, rate, avg_it) in enumerate(results_rows[:10]):
        print(
            f"  #{i+1}: success={rate:.0%}  avg_iters={avg_it:6.0f}  "
            f"ent={params['entanglement_strength']:.1f} "
            f"T={params['tunneling_temperature']:.1f} "
            f"amp={params['amplification_rate']:.2f} "
            f"dec={params['decoherence_rate']:.2f}"
        )

    # Heatmap: entanglement vs tunneling_temperature (averaged over other params)
    ent_vals = sorted(set(r[0]["entanglement_strength"] for r in results_rows))
    temp_vals = sorted(set(r[0]["tunneling_temperature"] for r in results_rows))

    heatmap = np.zeros((len(ent_vals), len(temp_vals)))
    counts = np.zeros_like(heatmap)

    for params, rate, avg_it in results_rows:
        ei = ent_vals.index(params["entanglement_strength"])
        ti = temp_vals.index(params["tunneling_temperature"])
        heatmap[ei, ti] += rate
        counts[ei, ti] += 1

    heatmap = np.divide(heatmap, counts, where=counts > 0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(heatmap, cmap="YlGn", vmin=0, vmax=1, aspect="auto",
                   origin="lower")
    ax.set_xticks(range(len(temp_vals)))
    ax.set_xticklabels([f"{v:.1f}" for v in temp_vals])
    ax.set_yticks(range(len(ent_vals)))
    ax.set_yticklabels([f"{v:.1f}" for v in ent_vals])
    ax.set_xlabel("Tunneling Temperature", fontsize=12)
    ax.set_ylabel("Entanglement Strength", fontsize=12)
    ax.set_title(f"Success Rate Heatmap ({key_bits}-bit keys)", fontsize=13)

    for i in range(len(ent_vals)):
        for j in range(len(temp_vals)):
            ax.text(j, i, f"{heatmap[i, j]:.0%}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if heatmap[i, j] > 0.5 else "black")

    plt.colorbar(im, ax=ax, label="Success Rate")
    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/hyperparam_heatmap.png",
                dpi=200)
    print(f"\nSaved hyperparam_heatmap.png")
    plt.close(fig)

    return results_rows


# ============================================================================
# Experiment 7: Ising Machine Comparison
# ============================================================================

def test_ising_comparison(key_sizes=None, max_iters=10_000, trials=3):
    """
    Four-way comparison: Random vs Classical ONN vs Quantum-like ONN vs Ising Machine.

    Tests whether the Ising machine's adaptive Hamiltonian learning and
    simulated bifurcation dynamics provide any advantage over the other methods.
    """
    if key_sizes is None:
        key_sizes = [12, 14, 16, 20]

    print("=" * 70)
    print("EXPERIMENT 7: Ising Machine Comparison (Four-Way)")
    print("=" * 70)

    methods = ("random", "classical_onn", "quantum_onn", "ising")
    results = {m: {b: [] for b in key_sizes} for m in methods}

    for bits in key_sizes:
        print(f"\n--- {bits}-bit keys ({trials} trials) ---")

        for trial in range(trials):
            test_key = random.randint(1, 2**bits - 1)
            _, pub = Secp256k1.generate_keypair(test_key)

            # --- Random search ---
            _cached_eval.cache_clear()
            iters_r = random_search_baseline(pub, bits, max_iters)
            results["random"][bits].append(iters_r)

            # --- Classical ONN ---
            _cached_eval.cache_clear()
            c_config = ClassicalONNConfig(
                num_oscillators=bits,
                coupling_strength=0.3,
                noise_sigma=0.05,
                samples_per_step=50,
            )
            c_solver = ClassicalONNECDLP(pub, c_config)
            c_result = c_solver.solve(max_iterations=max_iters, verbose=False)
            iters_c = c_solver.iteration if c_result else max_iters
            results["classical_onn"][bits].append(iters_c)

            # --- Quantum-like ONN ---
            _cached_eval.cache_clear()
            q_config = QuantumLikeConfig(
                num_qubits=bits,
                superposition_degree=0.5,
                entanglement_strength=0.3,
                tunneling_temperature=1.5,
                tunneling_probability=0.2,
                decoherence_rate=0.1,
                samples_per_step=50,
                amplification_rate=0.01,
            )
            q_solver = QuantumLikeONNECDLP(pub, q_config)
            q_result = q_solver.solve(max_iterations=max_iters, verbose=False)
            iters_q = q_solver.iteration if q_result else max_iters
            results["quantum_onn"][bits].append(iters_q)

            # --- Ising machine ---
            _cached_eval.cache_clear()
            i_config = IsingONNConfig(
                num_spins=bits,
                pump_rate=1.5,
                kerr_coefficient=0.01,
                coupling_scale=0.5,
                field_scale=0.3,
                noise_strength=0.1,
                samples_per_step=50,
                memory_size=20,
                learning_interval=50,
                restart_interval=500,
                pump_schedule="linear",
            )
            i_solver = IsingONNECDLP(pub, i_config)
            i_result = i_solver.solve(max_iterations=max_iters, verbose=False)
            iters_i = i_solver.iteration if i_result else max_iters
            results["ising"][bits].append(iters_i)

            print(
                f"  trial {trial+1}: random={iters_r:6d}  "
                f"classical={iters_c:6d}  quantum={iters_q:6d}  "
                f"ising={iters_i:6d}"
            )

    # Aggregate
    avg = {m: [np.mean(results[m][b]) for b in key_sizes] for m in methods}

    # Summary table
    print(f"\n{'=' * 70}")
    print("SUMMARY (Average Iterations)")
    print(f"{'=' * 70}")
    header = f"{'Bits':>6s}  {'Random':>10s}  {'ClassicalONN':>12s}  {'QuantumONN':>12s}  {'Ising':>10s}"
    print(header)
    print("-" * len(header))
    for i, bits in enumerate(key_sizes):
        print(
            f"{bits:6d}  {avg['random'][i]:10.0f}  {avg['classical_onn'][i]:12.0f}  "
            f"{avg['quantum_onn'][i]:12.0f}  {avg['ising'][i]:10.0f}"
        )

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    styles = {
        "random": ("o-", "Random Search"),
        "classical_onn": ("s-", "Classical ONN"),
        "quantum_onn": ("^-", "Quantum-like ONN"),
        "ising": ("D-", "Ising Machine (SB)"),
    }
    for m, (style, label) in styles.items():
        ax.semilogy(key_sizes, avg[m], style, label=label, linewidth=2, markersize=8)

    ax.set_xlabel("Key Size (bits)", fontsize=12)
    ax.set_ylabel("Iterations to Solution", fontsize=12)
    ax.set_title("Four-Way Comparison: Random vs Classical vs Quantum-like vs Ising",
                 fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/ising_comparison.png",
                dpi=200)
    print(f"\nSaved ising_comparison.png")
    plt.close(fig)

    return results


# ============================================================================
# Experiment 8: Pollard's Rho — ONN-Driven vs Hash-Based Walk
# ============================================================================

def test_pollard_rho(trials=50, max_iters=100_000):
    """
    Compare ONN-driven Pollard's rho walk vs standard hash-based walk.

    Uses small elliptic curves (group orders ~1K to 65K) where collisions
    are observable.  Both use Brent's cycle detection.

    We measure group operations (EC point additions) to find the key,
    since that is the metric that determines real-world performance.

    Expected: Both are O(√n), so the comparison is about the constant
    factor.  If the ONN walk creates better-distributed steps, it should
    find collisions in fewer group operations.
    """
    # Small curves with known group orders for testing
    # y^2 = x^3 + ax + b (mod p), generator G, order n
    test_curves = [
        ("~1K",   SmallCurve(p=1021,  a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~2K",   SmallCurve(p=2053,  a=1, b=1, Gx=244,  Gy=1, n=2109)),
        ("~4K",   SmallCurve(p=4093,  a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K",   SmallCurve(p=8191,  a=1, b=1, Gx=0,    Gy=1, n=8301)),
    ]

    print("=" * 70)
    print("EXPERIMENT 8: Pollard's Rho — ONN Walk vs Hash Walk")
    print(f"  {trials} trials per curve, max {max_iters} iterations")
    print("=" * 70)

    all_group_orders = []
    all_onn_avg = []
    all_hash_avg = []
    all_sqrt = []

    for name, curve in test_curves:
        sqrt_n = int(np.sqrt(curve.n))
        onn_ops_list = []
        hash_ops_list = []

        for trial in range(trials):
            test_k = random.randint(1, curve.n - 1)

            # ONN walk
            s1 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=True,
                num_partitions=20, coupling_strength=0.3,
            )
            r1 = s1.solve(max_iterations=max_iters, verbose=False)
            if r1 is not None:
                onn_ops_list.append(s1.group_ops)

            # Hash walk
            s2 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=False,
                num_partitions=20,
            )
            r2 = s2.solve(max_iterations=max_iters, verbose=False)
            if r2 is not None:
                hash_ops_list.append(s2.group_ops)

        onn_mean = np.mean(onn_ops_list) if onn_ops_list else float('inf')
        hash_mean = np.mean(hash_ops_list) if hash_ops_list else float('inf')
        ratio = onn_mean / hash_mean if hash_mean > 0 and hash_mean != float('inf') else float('inf')

        all_group_orders.append(curve.n)
        all_onn_avg.append(onn_mean)
        all_hash_avg.append(hash_mean)
        all_sqrt.append(sqrt_n)

        print(
            f"  {name}: n={curve.n:5d}  √n={sqrt_n:3d}  "
            f"ONN: {len(onn_ops_list):2d}/{trials} avg={onn_mean:6.0f}  "
            f"Hash: {len(hash_ops_list):2d}/{trials} avg={hash_mean:6.0f}  "
            f"ratio={ratio:.2f}x"
        )

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Group':>8s}  {'√n':>6s}  {'ONN ops':>10s}  {'Hash ops':>10s}  "
          f"{'ONN/Hash':>10s}  {'ONN/√n':>8s}  {'Hash/√n':>8s}")
    print("-" * 72)
    for i, (name, curve) in enumerate(test_curves):
        ratio = all_onn_avg[i] / all_hash_avg[i] if all_hash_avg[i] > 0 else float('inf')
        onn_vs_sqrt = all_onn_avg[i] / all_sqrt[i]
        hash_vs_sqrt = all_hash_avg[i] / all_sqrt[i]
        print(
            f"{curve.n:8d}  {all_sqrt[i]:6d}  {all_onn_avg[i]:10.0f}  "
            f"{all_hash_avg[i]:10.0f}  {ratio:10.2f}x  "
            f"{onn_vs_sqrt:8.1f}x  {hash_vs_sqrt:8.1f}x"
        )

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: absolute group operations vs group order
    ax1.loglog(all_group_orders, all_onn_avg, "^-", label="ONN Walk",
               linewidth=2, markersize=8, color="C0")
    ax1.loglog(all_group_orders, all_hash_avg, "o-", label="Hash Walk",
               linewidth=2, markersize=8, color="C1")
    ax1.loglog(all_group_orders, all_sqrt, "k--", label="√n",
               linewidth=1, alpha=0.5)
    ax1.set_xlabel("Group Order n", fontsize=12)
    ax1.set_ylabel("Group Operations", fontsize=12)
    ax1.set_title("Pollard's Rho: ONN Walk vs Hash Walk", fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, which="both")

    # Right: efficiency ratio (ops / √n)
    ratio_onn = [all_onn_avg[i] / all_sqrt[i] for i in range(len(test_curves))]
    ratio_hash = [all_hash_avg[i] / all_sqrt[i] for i in range(len(test_curves))]
    ax2.plot(all_group_orders, ratio_onn, "^-", label="ONN Walk / √n",
             linewidth=2, markersize=8, color="C0")
    ax2.plot(all_group_orders, ratio_hash, "o-", label="Hash Walk / √n",
             linewidth=2, markersize=8, color="C1")
    ax2.axhline(y=1.0, color="k", linestyle="--", alpha=0.3, label="√n baseline")
    ax2.set_xlabel("Group Order n", fontsize=12)
    ax2.set_ylabel("Operations / √n", fontsize=12)
    ax2.set_title("Efficiency Ratio (lower = better)", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale("log")

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/pollard_rho_comparison.png",
                dpi=200)
    print(f"\nSaved pollard_rho_comparison.png")
    plt.close(fig)

    return all_onn_avg, all_hash_avg


# ============================================================================
# CLI entry point
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        experiment = sys.argv[1]
    else:
        experiment = "all"

    if experiment in ("1", "small", "sanity", "all"):
        test_small_keys()
        print()

    if experiment in ("2", "scaling", "all"):
        test_scaling()
        print()

    if experiment in ("3", "entanglement", "all"):
        test_entanglement_sweep()
        print()

    if experiment in ("4", "extrapolation", "all"):
        test_extrapolation()
        print()

    if experiment in ("5", "three_way", "threeway", "all"):
        test_three_way()
        print()

    if experiment in ("6", "hyperparam", "sweep", "all"):
        test_hyperparam_sweep()
        print()

    if experiment in ("7", "ising", "all"):
        test_ising_comparison()
        print()

    if experiment in ("8", "pollard", "rho", "all"):
        test_pollard_rho()
        print()
