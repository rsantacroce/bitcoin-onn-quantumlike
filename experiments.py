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
    SmallCurve, SmallCurvePollardRho, SmallCurveTeskeWalk,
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
# Experiment 9: Teske's r-Adding Walk Comparison
# ============================================================================

def test_teske_comparison(trials=50, max_iters=100_000):
    """
    Three-way Pollard's rho comparison: ONN walk vs Hash walk vs Teske r-adding walk.

    Teske's walk is the proper optimized baseline (L-factor ~1.29) that
    addresses the weakness of comparing against the naive hash walk.
    """
    test_curves = [
        ("~1K",   SmallCurve(p=1021,  a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~2K",   SmallCurve(p=2053,  a=1, b=1, Gx=244,  Gy=1, n=2109)),
        ("~4K",   SmallCurve(p=4093,  a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K",   SmallCurve(p=8191,  a=1, b=1, Gx=0,    Gy=1, n=8301)),
    ]

    print("=" * 70)
    print("EXPERIMENT 9: Teske's r-Adding Walk Comparison")
    print(f"  {trials} trials per curve, max {max_iters} iterations")
    print("=" * 70)

    all_orders = []
    all_onn = []
    all_hash = []
    all_teske = []
    all_sqrt = []

    for name, curve in test_curves:
        sqrt_n = int(np.sqrt(curve.n))
        onn_list, hash_list, teske_list = [], [], []

        for trial in range(trials):
            test_k = random.randint(1, curve.n - 1)

            # ONN walk
            s1 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=True,
                num_partitions=20, coupling_strength=0.3,
            )
            r1 = s1.solve(max_iterations=max_iters, verbose=False)
            if r1 is not None:
                onn_list.append(s1.group_ops)

            # Hash walk (naive x % L)
            s2 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=False,
                num_partitions=20,
            )
            r2 = s2.solve(max_iterations=max_iters, verbose=False)
            if r2 is not None:
                hash_list.append(s2.group_ops)

            # Teske r-adding walk (optimized baseline)
            s3 = SmallCurveTeskeWalk(
                curve, test_k, num_partitions=20,
            )
            r3 = s3.solve(max_iterations=max_iters, verbose=False)
            if r3 is not None:
                teske_list.append(s3.group_ops)

        onn_mean = np.mean(onn_list) if onn_list else float('inf')
        hash_mean = np.mean(hash_list) if hash_list else float('inf')
        teske_mean = np.mean(teske_list) if teske_list else float('inf')

        all_orders.append(curve.n)
        all_onn.append(onn_mean)
        all_hash.append(hash_mean)
        all_teske.append(teske_mean)
        all_sqrt.append(sqrt_n)

        print(
            f"  {name}: n={curve.n:5d}  √n={sqrt_n:3d}  "
            f"ONN: {len(onn_list):2d}/{trials} avg={onn_mean:6.0f}  "
            f"Hash: {len(hash_list):2d}/{trials} avg={hash_mean:6.0f}  "
            f"Teske: {len(teske_list):2d}/{trials} avg={teske_mean:6.0f}"
        )

    # Summary with L-factors
    print(f"\n{'=' * 70}")
    print("SUMMARY — L-factors (ops / √(π·n/2))")
    print(f"{'=' * 70}")
    print(f"{'Group':>8s}  {'√n':>6s}  {'√(πn/2)':>8s}  "
          f"{'ONN L':>8s}  {'Hash L':>8s}  {'Teske L':>8s}  "
          f"{'ONN/Teske':>10s}")
    print("-" * 78)

    for i, (name, curve) in enumerate(test_curves):
        theoretical = np.sqrt(np.pi * curve.n / 2)
        l_onn = all_onn[i] / theoretical if all_onn[i] != float('inf') else float('inf')
        l_hash = all_hash[i] / theoretical if all_hash[i] != float('inf') else float('inf')
        l_teske = all_teske[i] / theoretical if all_teske[i] != float('inf') else float('inf')
        onn_vs_teske = all_onn[i] / all_teske[i] if all_teske[i] > 0 and all_teske[i] != float('inf') else float('inf')
        print(
            f"{curve.n:8d}  {all_sqrt[i]:6d}  {theoretical:8.1f}  "
            f"{l_onn:8.2f}  {l_hash:8.2f}  {l_teske:8.2f}  "
            f"{onn_vs_teske:10.2f}x"
        )

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.loglog(all_orders, all_onn, "^-", label="ONN Walk",
               linewidth=2, markersize=8, color="C0")
    ax1.loglog(all_orders, all_hash, "o-", label="Hash Walk (naive)",
               linewidth=2, markersize=8, color="C1")
    ax1.loglog(all_orders, all_teske, "s-", label="Teske r-adding",
               linewidth=2, markersize=8, color="C2")
    ax1.loglog(all_orders, all_sqrt, "k--", label="√n", linewidth=1, alpha=0.5)
    theoretical_line = [np.sqrt(np.pi * n / 2) for n in all_orders]
    ax1.loglog(all_orders, theoretical_line, "k:", label="√(πn/2)", linewidth=1, alpha=0.5)
    ax1.set_xlabel("Group Order n", fontsize=12)
    ax1.set_ylabel("Group Operations", fontsize=12)
    ax1.set_title("Three-Way Walk Comparison", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, which="both")

    # L-factor comparison
    l_onn_list = [all_onn[i] / np.sqrt(np.pi * all_orders[i] / 2)
                  for i in range(len(all_orders))]
    l_hash_list = [all_hash[i] / np.sqrt(np.pi * all_orders[i] / 2)
                   for i in range(len(all_orders))]
    l_teske_list = [all_teske[i] / np.sqrt(np.pi * all_orders[i] / 2)
                    for i in range(len(all_orders))]

    ax2.plot(all_orders, l_onn_list, "^-", label="ONN Walk",
             linewidth=2, markersize=8, color="C0")
    ax2.plot(all_orders, l_hash_list, "o-", label="Hash Walk (naive)",
             linewidth=2, markersize=8, color="C1")
    ax2.plot(all_orders, l_teske_list, "s-", label="Teske r-adding",
             linewidth=2, markersize=8, color="C2")
    ax2.axhline(y=1.29, color="C2", linestyle="--", alpha=0.5, label="Teske theoretical (1.29)")
    ax2.axhline(y=1.0, color="k", linestyle="--", alpha=0.3, label="L=1 (optimal)")
    ax2.set_xlabel("Group Order n", fontsize=12)
    ax2.set_ylabel("L-factor (ops / √(πn/2))", fontsize=12)
    ax2.set_title("L-Factor Comparison (lower = better)", fontsize=13)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale("log")

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/teske_comparison.png", dpi=200)
    print(f"\nSaved teske_comparison.png")
    plt.close(fig)

    return all_onn, all_hash, all_teske


# ============================================================================
# Experiment 10: Partition Quality Diagnostics
# ============================================================================

def test_partition_quality(num_samples=5000, num_partitions=20):
    """
    Measure partition function quality for ONN walk vs Hash walk vs Teske walk.

    Metrics:
    1. Chi-squared uniformity: how evenly distributed are the partitions?
    2. Lag-1 autocorrelation: are consecutive partition selections correlated?
    3. Coverage rate: how many partitions are hit in the first N steps?
    """
    test_curves = [
        ("~1K",   SmallCurve(p=1021,  a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~4K",   SmallCurve(p=4093,  a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K",   SmallCurve(p=8191,  a=1, b=1, Gx=0,    Gy=1, n=8301)),
    ]

    print("=" * 70)
    print("EXPERIMENT 10: Partition Quality Diagnostics")
    print(f"  {num_samples} sample points, {num_partitions} partitions")
    print("=" * 70)

    from scipy.stats import chisquare

    all_results = []

    for name, curve in test_curves:
        print(f"\n--- Curve {name} (n={curve.n}) ---")

        # Generate sample points by walking along the curve
        points = []
        P = curve.G
        for i in range(1, num_samples + 1):
            P = curve.add(P, curve.G)
            if P is not None:
                points.append(P)

        if len(points) < num_samples // 2:
            print(f"  Warning: only {len(points)} valid points generated")
            continue

        L = num_partitions
        expected_per_bin = len(points) / L

        for walk_name, partition_fn in _get_partition_functions(curve, L):
            # Compute partitions for all points
            partitions = [partition_fn(p) for p in points]

            # 1. Chi-squared uniformity
            observed = np.bincount(partitions, minlength=L)
            chi2_stat, chi2_p = chisquare(observed)

            # 2. Lag-1 autocorrelation
            partitions_arr = np.array(partitions, dtype=float)
            mean_p = np.mean(partitions_arr)
            var_p = np.var(partitions_arr)
            if var_p > 0:
                autocorr = np.mean(
                    (partitions_arr[:-1] - mean_p) * (partitions_arr[1:] - mean_p)
                ) / var_p
            else:
                autocorr = 0.0

            # 3. Coverage rate (fraction of partitions hit in first N steps)
            coverage_at = {}
            seen = set()
            for idx, p in enumerate(partitions):
                seen.add(p)
                if len(seen) == L:
                    coverage_at['full'] = idx + 1
                    break
                for threshold in [10, 50, 100, 500]:
                    if idx + 1 == threshold and threshold not in coverage_at:
                        coverage_at[threshold] = len(seen) / L

            # Fill in coverage for thresholds not yet hit
            for threshold in [10, 50, 100, 500]:
                if threshold not in coverage_at:
                    coverage_at[threshold] = len(set(partitions[:threshold])) / L if len(partitions) >= threshold else len(set(partitions)) / L

            if 'full' not in coverage_at:
                coverage_at['full'] = len(points)  # never achieved

            result = {
                'curve': name,
                'walk': walk_name,
                'chi2': chi2_stat,
                'chi2_p': chi2_p,
                'autocorr': autocorr,
                'coverage_at': coverage_at,
                'observed': observed,
            }
            all_results.append(result)

            uniform_str = "GOOD" if chi2_p > 0.05 else "POOR"
            print(
                f"  {walk_name:>12s}: χ²={chi2_stat:8.1f} (p={chi2_p:.4f} {uniform_str})  "
                f"autocorr={autocorr:+.4f}  "
                f"cover@100={coverage_at[100]:.0%}"
            )

    # Summary table
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Curve':>6s}  {'Walk':>12s}  {'χ²':>8s}  {'p-value':>8s}  "
          f"{'Uniform?':>8s}  {'AutoCorr':>9s}  {'Cov@100':>8s}")
    print("-" * 75)
    for r in all_results:
        uniform = "YES" if r['chi2_p'] > 0.05 else "NO"
        print(
            f"{r['curve']:>6s}  {r['walk']:>12s}  {r['chi2']:8.1f}  "
            f"{r['chi2_p']:8.4f}  {uniform:>8s}  {r['autocorr']:+9.4f}  "
            f"{r['coverage_at'][100]:8.0%}"
        )

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Group results by walk type
    walk_types = list(dict.fromkeys(r['walk'] for r in all_results))
    curves_list = list(dict.fromkeys(r['curve'] for r in all_results))
    colors = {'ONN': 'C0', 'Hash': 'C1', 'Teske': 'C2'}

    # 1. Chi-squared values
    ax = axes[0]
    x_pos = np.arange(len(curves_list))
    width = 0.25
    for i, wt in enumerate(walk_types):
        vals = [r['chi2'] for r in all_results if r['walk'] == wt]
        if vals:
            ax.bar(x_pos[:len(vals)] + i * width, vals, width,
                   label=wt, color=colors.get(wt, f'C{i}'))
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(curves_list)
    ax.set_ylabel("Chi-squared statistic", fontsize=11)
    ax.set_title("Partition Uniformity (lower = better)", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 2. Autocorrelation
    ax = axes[1]
    for i, wt in enumerate(walk_types):
        vals = [abs(r['autocorr']) for r in all_results if r['walk'] == wt]
        if vals:
            ax.bar(x_pos[:len(vals)] + i * width, vals, width,
                   label=wt, color=colors.get(wt, f'C{i}'))
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(curves_list)
    ax.set_ylabel("|Lag-1 Autocorrelation|", fontsize=11)
    ax.set_title("Sequential Correlation (lower = better)", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 3. Coverage at different step counts
    ax = axes[2]
    thresholds = [10, 50, 100, 500]
    # Use the ~4K curve for this plot
    for wt in walk_types:
        matches = [r for r in all_results if r['walk'] == wt and r['curve'] == '~4K']
        if matches:
            cov = matches[0]['coverage_at']
            vals = [cov.get(t, 0) for t in thresholds]
            ax.plot(thresholds, vals, 'o-', label=wt,
                    linewidth=2, markersize=8, color=colors.get(wt, 'C0'))
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel("Steps", fontsize=11)
    ax.set_ylabel("Coverage (fraction of partitions hit)", fontsize=11)
    ax.set_title("Coverage Rate (~4K curve)", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/partition_quality.png", dpi=200)
    print(f"\nSaved partition_quality.png")
    plt.close(fig)

    return all_results


def _get_partition_functions(curve, L):
    """Create partition functions for all walk types for a given curve."""
    # ONN partition
    N = L
    onn_phases = np.random.uniform(0, 2 * np.pi, size=N)
    K_coupling = 0.3
    onn_K = np.zeros((N, N), dtype=np.float32)
    for i in range(N - 1):
        onn_K[i, i + 1] = K_coupling
        onn_K[i + 1, i] = K_coupling
    onn_K[0, N - 1] = K_coupling
    onn_K[N - 1, 0] = K_coupling
    onn_omega = np.random.normal(0, 0.1, size=N)

    def onn_partition(P):
        phi_inv = 0.6180339887498949
        phases = np.zeros(N)
        for i in range(N):
            mixed = (P.x * (i + 1) * 2654435761) & 0xFFFFFFFF
            phases[i] = (mixed * phi_inv * 2 * np.pi) % (2 * np.pi)
        for _ in range(5):
            diff = phases[np.newaxis, :] - phases[:, np.newaxis]
            coupling = np.sum(onn_K * np.sin(diff), axis=1) / N
            phases = (phases + 0.05 * (onn_omega + coupling)) % (2 * np.pi)
        readout = sum(np.sin(phases[i] * (i + 1)) for i in range(N))
        readout = readout % (2 * np.pi)
        return int(readout / (2 * np.pi) * L) % L

    def hash_partition(P):
        return P.x % L

    def teske_partition(P):
        mixed = (P.x * 2654435761) & 0xFFFFFFFF
        return mixed % L

    return [("ONN", onn_partition), ("Hash", hash_partition), ("Teske", teske_partition)]


# ============================================================================
# Experiment 11: Wall-Clock Time Normalization
# ============================================================================

def test_wallclock(trials=30, max_iters=100_000):
    """
    Measure wall-clock time per group operation for each walk type.

    The ONN walk has coupling overhead (~2x per iteration), so the
    2.4-6.8x operation advantage may be smaller in real time.
    """
    test_curves = [
        ("~1K",   SmallCurve(p=1021,  a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~4K",   SmallCurve(p=4093,  a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K",   SmallCurve(p=8191,  a=1, b=1, Gx=0,    Gy=1, n=8301)),
    ]

    print("=" * 70)
    print("EXPERIMENT 11: Wall-Clock Time Normalization")
    print(f"  {trials} trials per curve")
    print("=" * 70)

    all_results = []

    for name, curve in test_curves:
        print(f"\n--- Curve {name} (n={curve.n}) ---")
        sqrt_n = np.sqrt(np.pi * curve.n / 2)

        for walk_type in ["ONN", "Hash", "Teske"]:
            ops_list = []
            time_list = []

            for trial in range(trials):
                test_k = random.randint(1, curve.n - 1)
                t0 = time.time()

                if walk_type == "ONN":
                    s = SmallCurvePollardRho(
                        curve, test_k, use_onn_walk=True,
                        num_partitions=20, coupling_strength=0.3,
                    )
                elif walk_type == "Hash":
                    s = SmallCurvePollardRho(
                        curve, test_k, use_onn_walk=False,
                        num_partitions=20,
                    )
                else:
                    s = SmallCurveTeskeWalk(
                        curve, test_k, num_partitions=20,
                    )

                result = s.solve(max_iterations=max_iters, verbose=False)
                elapsed = time.time() - t0

                if result is not None:
                    ops_list.append(s.group_ops)
                    time_list.append(elapsed)

            if ops_list:
                avg_ops = np.mean(ops_list)
                avg_time = np.mean(time_list)
                time_per_op = avg_time / avg_ops * 1e6  # microseconds
                l_factor = avg_ops / sqrt_n
            else:
                avg_ops = avg_time = time_per_op = l_factor = float('inf')

            all_results.append({
                'curve': name,
                'n': curve.n,
                'walk': walk_type,
                'avg_ops': avg_ops,
                'avg_time': avg_time,
                'time_per_op_us': time_per_op,
                'l_factor': l_factor,
                'success': len(ops_list),
                'trials': trials,
            })

            print(
                f"  {walk_type:>6s}: {len(ops_list):2d}/{trials} solved  "
                f"avg_ops={avg_ops:6.0f}  avg_time={avg_time:.3f}s  "
                f"μs/op={time_per_op:.1f}  L={l_factor:.2f}"
            )

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY — Time-Adjusted Comparison")
    print(f"{'=' * 70}")
    print(f"{'Curve':>6s}  {'Walk':>6s}  {'Avg Ops':>8s}  {'Avg Time':>9s}  "
          f"{'μs/op':>8s}  {'L-factor':>8s}  {'Time-adj L':>10s}")
    print("-" * 72)

    # Find hash time_per_op as normalization baseline for each curve
    for r in all_results:
        # Time-adjusted L-factor: accounts for per-operation overhead
        # = wall_clock_time / (theoretical_ops * hash_time_per_op)
        same_curve_hash = [x for x in all_results
                          if x['curve'] == r['curve'] and x['walk'] == 'Hash']
        if same_curve_hash and same_curve_hash[0]['time_per_op_us'] > 0:
            hash_tpo = same_curve_hash[0]['time_per_op_us']
            time_adj_l = r['avg_time'] / (np.sqrt(np.pi * r['n'] / 2) * hash_tpo * 1e-6)
        else:
            time_adj_l = float('inf')
        r['time_adj_l'] = time_adj_l

        print(
            f"{r['curve']:>6s}  {r['walk']:>6s}  {r['avg_ops']:8.0f}  "
            f"{r['avg_time']:9.3f}s  {r['time_per_op_us']:8.1f}  "
            f"{r['l_factor']:8.2f}  {time_adj_l:10.2f}"
        )

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    curves_list = list(dict.fromkeys(r['curve'] for r in all_results))
    walk_types = ["ONN", "Hash", "Teske"]
    colors = {'ONN': 'C0', 'Hash': 'C1', 'Teske': 'C2'}

    # Left: time per operation
    x_pos = np.arange(len(curves_list))
    width = 0.25
    for i, wt in enumerate(walk_types):
        vals = [r['time_per_op_us'] for r in all_results
                if r['walk'] == wt and r['time_per_op_us'] != float('inf')]
        if vals:
            ax1.bar(x_pos[:len(vals)] + i * width, vals, width,
                    label=wt, color=colors[wt])
    ax1.set_xticks(x_pos + width)
    ax1.set_xticklabels(curves_list)
    ax1.set_ylabel("Microseconds per group operation", fontsize=11)
    ax1.set_title("Per-Operation Cost", fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Right: time-adjusted L-factor
    for i, wt in enumerate(walk_types):
        vals = [r['time_adj_l'] for r in all_results
                if r['walk'] == wt and r['time_adj_l'] != float('inf')]
        curve_ns = [r['n'] for r in all_results
                    if r['walk'] == wt and r['time_adj_l'] != float('inf')]
        if vals:
            ax2.plot(curve_ns, vals, 'o-', label=wt,
                     linewidth=2, markersize=8, color=colors[wt])
    ax2.axhline(y=1.0, color='k', linestyle='--', alpha=0.3, label='Optimal')
    ax2.set_xlabel("Group Order n", fontsize=11)
    ax2.set_ylabel("Time-adjusted L-factor", fontsize=11)
    ax2.set_title("Wall-Clock Efficiency (lower = better)", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale("log")

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/wallclock_comparison.png", dpi=200)
    print(f"\nSaved wallclock_comparison.png")
    plt.close(fig)

    return all_results


# ============================================================================
# Experiment 12: Extended Group Order Range
# ============================================================================

def test_extended_range(trials=20, max_iters=100_000):
    """
    Test ONN walk vs Hash walk vs Teske walk across a wider range
    of group orders (500 to 65K) to get reliable L-factor scaling curves.
    """
    # Extended set of small curves
    extended_curves = [
        ("~500",  SmallCurve(p=509,   a=1, b=1, Gx=0,    Gy=1, n=509)),
        ("~1K",   SmallCurve(p=1021,  a=1, b=1, Gx=0,    Gy=1, n=1042)),
        ("~2K",   SmallCurve(p=2053,  a=1, b=1, Gx=244,  Gy=1, n=2109)),
        ("~4K",   SmallCurve(p=4093,  a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K",   SmallCurve(p=8191,  a=1, b=1, Gx=0,    Gy=1, n=8301)),
        ("~16K",  SmallCurve(p=16381, a=1, b=1, Gx=0,    Gy=1, n=16421)),
        ("~32K",  SmallCurve(p=32749, a=1, b=1, Gx=0,    Gy=1, n=32833)),
        ("~65K",  SmallCurve(p=65521, a=1, b=1, Gx=0,    Gy=1, n=65608)),
    ]

    print("=" * 70)
    print("EXPERIMENT 12: Extended Group Order Range")
    print(f"  {trials} trials per curve, max {max_iters} iterations")
    print("=" * 70)

    all_orders = []
    all_onn_l = []
    all_hash_l = []
    all_teske_l = []

    for name, curve in extended_curves:
        sqrt_n = np.sqrt(np.pi * curve.n / 2)
        onn_ops, hash_ops, teske_ops = [], [], []

        for trial in range(trials):
            test_k = random.randint(1, curve.n - 1)

            # ONN walk
            s1 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=True,
                num_partitions=20, coupling_strength=0.3,
            )
            r1 = s1.solve(max_iterations=max_iters, verbose=False)
            if r1 is not None:
                onn_ops.append(s1.group_ops)

            # Hash walk
            s2 = SmallCurvePollardRho(
                curve, test_k, use_onn_walk=False,
                num_partitions=20,
            )
            r2 = s2.solve(max_iterations=max_iters, verbose=False)
            if r2 is not None:
                hash_ops.append(s2.group_ops)

            # Teske walk
            s3 = SmallCurveTeskeWalk(
                curve, test_k, num_partitions=20,
            )
            r3 = s3.solve(max_iterations=max_iters, verbose=False)
            if r3 is not None:
                teske_ops.append(s3.group_ops)

        l_onn = np.mean(onn_ops) / sqrt_n if onn_ops else float('inf')
        l_hash = np.mean(hash_ops) / sqrt_n if hash_ops else float('inf')
        l_teske = np.mean(teske_ops) / sqrt_n if teske_ops else float('inf')

        all_orders.append(curve.n)
        all_onn_l.append(l_onn)
        all_hash_l.append(l_hash)
        all_teske_l.append(l_teske)

        print(
            f"  {name}: n={curve.n:6d}  "
            f"ONN: {len(onn_ops):2d}/{trials} L={l_onn:.2f}  "
            f"Hash: {len(hash_ops):2d}/{trials} L={l_hash:.2f}  "
            f"Teske: {len(teske_ops):2d}/{trials} L={l_teske:.2f}"
        )

    # Summary
    print(f"\n{'=' * 70}")
    print("L-FACTOR SCALING SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Group n':>8s}  {'ONN L':>8s}  {'Hash L':>8s}  {'Teske L':>8s}  {'ONN/Teske':>10s}")
    print("-" * 48)
    for i in range(len(all_orders)):
        ratio = all_onn_l[i] / all_teske_l[i] if all_teske_l[i] > 0 and all_teske_l[i] != float('inf') else float('inf')
        print(
            f"{all_orders[i]:8d}  {all_onn_l[i]:8.2f}  {all_hash_l[i]:8.2f}  "
            f"{all_teske_l[i]:8.2f}  {ratio:10.2f}x"
        )

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(all_orders, all_onn_l, "^-", label="ONN Walk",
            linewidth=2, markersize=8, color="C0")
    ax.plot(all_orders, all_hash_l, "o-", label="Hash Walk (naive)",
            linewidth=2, markersize=8, color="C1")
    ax.plot(all_orders, all_teske_l, "s-", label="Teske r-adding",
            linewidth=2, markersize=8, color="C2")
    ax.axhline(y=1.29, color="C2", linestyle="--", alpha=0.5, label="Teske theoretical (1.29)")
    ax.axhline(y=1.0, color="k", linestyle="--", alpha=0.3, label="Optimal (L=1)")
    ax.set_xlabel("Group Order n", fontsize=12)
    ax.set_ylabel("L-factor (ops / √(πn/2))", fontsize=12)
    ax.set_title("L-Factor Scaling Across Group Orders", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/extended_range.png", dpi=200)
    print(f"\nSaved extended_range.png")
    plt.close(fig)

    return all_orders, all_onn_l, all_hash_l, all_teske_l


# ============================================================================
# Experiment 13: Ablation Study — Mechanism Isolation
# ============================================================================

def test_ablation(key_bits=14, trials=10, max_iters=5000):
    """
    Systematically disable each quantum-inspired feature to determine
    which mechanisms drive the speedup.

    Configurations tested:
    1. Full quantum-like ONN (all features)
    2. No tunneling (tunneling_probability=0)
    3. No coupling (entanglement_strength=0)
    4. No decoherence (decoherence_rate=0)
    5. No amplification (amplification_rate=0)
    6. Only tunneling (no coupling, no amplification, no decoherence)
    7. Only coupling (no tunneling, no amplification, no decoherence)
    8. Random search baseline
    """
    print("=" * 70)
    print("EXPERIMENT 13: Ablation Study — Mechanism Isolation")
    print(f"  key_bits={key_bits}  trials={trials}  max_iters={max_iters}")
    print("=" * 70)

    configs = {
        "Full QNN": QuantumLikeConfig(
            num_qubits=key_bits,
            entanglement_strength=0.3,
            tunneling_temperature=1.5,
            tunneling_probability=0.2,
            decoherence_rate=0.1,
            amplification_rate=0.01,
            samples_per_step=50,
        ),
        "No Tunneling": QuantumLikeConfig(
            num_qubits=key_bits,
            entanglement_strength=0.3,
            tunneling_temperature=1.5,
            tunneling_probability=0.0,  # DISABLED
            decoherence_rate=0.1,
            amplification_rate=0.01,
            samples_per_step=50,
        ),
        "No Coupling": QuantumLikeConfig(
            num_qubits=key_bits,
            entanglement_strength=0.0,  # DISABLED
            tunneling_temperature=1.5,
            tunneling_probability=0.2,
            decoherence_rate=0.1,
            amplification_rate=0.01,
            samples_per_step=50,
        ),
        "No Decoherence": QuantumLikeConfig(
            num_qubits=key_bits,
            entanglement_strength=0.3,
            tunneling_temperature=1.5,
            tunneling_probability=0.2,
            decoherence_rate=0.0,  # DISABLED
            amplification_rate=0.01,
            samples_per_step=50,
        ),
        "No Amplification": QuantumLikeConfig(
            num_qubits=key_bits,
            entanglement_strength=0.3,
            tunneling_temperature=1.5,
            tunneling_probability=0.2,
            decoherence_rate=0.1,
            amplification_rate=0.0,  # DISABLED
            samples_per_step=50,
        ),
        "Only Tunneling": QuantumLikeConfig(
            num_qubits=key_bits,
            entanglement_strength=0.0,  # DISABLED
            tunneling_temperature=1.5,
            tunneling_probability=0.2,
            decoherence_rate=0.0,  # DISABLED
            amplification_rate=0.0,  # DISABLED
            samples_per_step=50,
        ),
        "Only Coupling": QuantumLikeConfig(
            num_qubits=key_bits,
            entanglement_strength=0.3,
            tunneling_temperature=1.5,
            tunneling_probability=0.0,  # DISABLED
            decoherence_rate=0.0,  # DISABLED
            amplification_rate=0.0,  # DISABLED
            samples_per_step=50,
        ),
    }

    # Generate shared test keys
    test_cases = []
    for _ in range(trials):
        k = random.randint(1, 2**key_bits - 1)
        _, pub = Secp256k1.generate_keypair(k)
        test_cases.append((k, pub))

    results = {}

    for config_name, config in configs.items():
        successes = 0
        iter_list = []

        for test_key, pub in test_cases:
            _cached_eval.cache_clear()
            solver = QuantumLikeONNECDLP(pub, config)
            result = solver.solve(max_iterations=max_iters, verbose=False)

            if result == test_key:
                successes += 1
                iter_list.append(solver.iteration)

        rate = successes / trials
        avg_it = np.mean(iter_list) if iter_list else max_iters
        results[config_name] = {
            'success_rate': rate,
            'avg_iters': avg_it,
            'successes': successes,
            'all_iters': iter_list,
        }
        print(f"  {config_name:>18s}: success={rate:4.0%}  avg_iters={avg_it:6.0f}")

    # Random search baseline
    random_iters = []
    random_successes = 0
    for test_key, pub in test_cases:
        iters = random_search_baseline(pub, key_bits, max_iters)
        if iters < max_iters:
            random_successes += 1
            random_iters.append(iters)
    rate = random_successes / trials
    avg_it = np.mean(random_iters) if random_iters else max_iters
    results["Random Search"] = {
        'success_rate': rate,
        'avg_iters': avg_it,
        'successes': random_successes,
        'all_iters': random_iters,
    }
    print(f"  {'Random Search':>18s}: success={rate:4.0%}  avg_iters={avg_it:6.0f}")

    # Summary
    print(f"\n{'=' * 70}")
    print("ABLATION SUMMARY")
    print(f"{'=' * 70}")
    full_iters = results["Full QNN"]["avg_iters"]
    print(f"{'Configuration':>18s}  {'Success':>8s}  {'Avg Iters':>10s}  {'vs Full':>10s}  {'Impact':>10s}")
    print("-" * 62)
    for name, r in results.items():
        vs_full = r['avg_iters'] / full_iters if full_iters > 0 and full_iters != float('inf') else float('inf')
        if name == "Full QNN":
            impact = "baseline"
        elif vs_full > 1.5:
            impact = "CRITICAL"
        elif vs_full > 1.1:
            impact = "moderate"
        else:
            impact = "minimal"
        print(
            f"{name:>18s}  {r['success_rate']:7.0%}  {r['avg_iters']:10.0f}  "
            f"{vs_full:10.2f}x  {impact:>10s}"
        )

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    names = list(results.keys())
    rates = [results[n]['success_rate'] for n in names]
    iters = [results[n]['avg_iters'] for n in names]

    # Color code: full=green, ablated=orange, random=red
    bar_colors = []
    for n in names:
        if n == "Full QNN":
            bar_colors.append("C2")
        elif n == "Random Search":
            bar_colors.append("C3")
        elif "Only" in n:
            bar_colors.append("C4")
        else:
            bar_colors.append("C1")

    # Success rates
    y_pos = np.arange(len(names))
    ax1.barh(y_pos, rates, color=bar_colors, alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.set_xlabel("Success Rate", fontsize=11)
    ax1.set_title("Success Rate by Configuration", fontsize=12)
    ax1.set_xlim([0, 1.1])
    ax1.grid(True, alpha=0.3, axis='x')

    # Average iterations (log scale)
    ax2.barh(y_pos, iters, color=bar_colors, alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlabel("Average Iterations", fontsize=11)
    ax2.set_title("Convergence Speed by Configuration", fontsize=12)
    ax2.set_xscale("log")
    ax2.grid(True, alpha=0.3, axis='x')

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/ablation_study.png", dpi=200)
    print(f"\nSaved ablation_study.png")
    plt.close(fig)

    return results


# ============================================================================
# Experiment 14: Energy-Delay Product Hardware Analysis
# ============================================================================

def test_edp_analysis():
    """
    Model Energy-Delay Product (EDP) for ONN walk under different
    implementation substrates: CPU software (measured), projected CMOS
    ONN ASIC, and projected photonic ONN.

    Uses measured wall-clock data from Experiment 11 and published
    hardware specifications to project real-world viability.
    """
    print("=" * 70)
    print("EXPERIMENT 14: Energy-Delay Product Hardware Analysis")
    print("=" * 70)

    # --- Step 1: Measure actual CPU timings ---
    curves = [
        ("~1K", SmallCurve(p=1021, a=1, b=1, Gx=0,   Gy=1, n=1042)),
        ("~4K", SmallCurve(p=4093, a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K", SmallCurve(p=8191, a=1, b=1, Gx=0,   Gy=1, n=8301)),
    ]

    print("\n--- Phase 1: Measuring CPU timings (100 partition evaluations) ---")

    cpu_timings = {}
    num_timing_evals = 1000

    for label, curve in curves:
        # Measure ONN partition time
        target_k = random.randint(2, curve.n - 2)
        solver_onn = SmallCurvePollardRho(curve, target_k, use_onn_walk=True)

        test_point = curve.G
        t0 = time.time()
        for _ in range(num_timing_evals):
            solver_onn._partition(test_point)
            test_point = curve.add(test_point, curve.G)
        onn_time = (time.time() - t0) / num_timing_evals

        # Measure Hash partition time
        solver_hash = SmallCurvePollardRho(curve, target_k, use_onn_walk=False)
        test_point = curve.G
        t0 = time.time()
        for _ in range(num_timing_evals):
            solver_hash._partition(test_point)
            test_point = curve.add(test_point, curve.G)
        hash_time = (time.time() - t0) / num_timing_evals

        cpu_timings[label] = {
            "onn_us": onn_time * 1e6,
            "hash_us": hash_time * 1e6,
        }
        print(f"  {label}: ONN={onn_time*1e6:.1f} μs/op  Hash={hash_time*1e6:.1f} μs/op")

    # --- Step 2: Define hardware models ---
    print("\n--- Phase 2: Hardware substrate models ---")

    # Published hardware specifications
    hardware_models = {
        "CPU (measured)": {
            "onn_time_s": np.mean([v["onn_us"] for v in cpu_timings.values()]) * 1e-6,
            "hash_time_s": np.mean([v["hash_us"] for v in cpu_timings.values()]) * 1e-6,
            "onn_energy_j": 150e-9,   # ~150 nJ per ONN eval (matrix ops)
            "hash_energy_j": 10e-9,    # ~10 nJ per hash eval (mod op)
        },
        "CMOS ONN ASIC": {
            # Based on: Chou et al. 2019 (5 cycle convergence),
            # Moy et al. 2022 (1968-node ring oscillator),
            # Graber & Hofmann 2024 (1440 CMOS oscillators)
            "onn_time_s": 10e-9,       # 10 ns (5 oscillation cycles at ~2 GHz)
            "hash_time_s": 3e-6,        # Still CPU for hash (comparison)
            "onn_energy_j": 1e-12,     # 1 pJ per evaluation
            "hash_energy_j": 10e-9,     # 10 nJ hash on CPU
        },
        "Photonic ONN": {
            # Based on: Lightmatter, MIT photonic mesh networks
            # Optical interference computes coupling in single pass
            "onn_time_s": 1e-9,        # 1 ns (speed of light through chip)
            "hash_time_s": 3e-6,        # Still CPU for hash
            "onn_energy_j": 0.1e-12,   # 0.1 pJ (optical switching)
            "hash_energy_j": 10e-9,     # 10 nJ hash on CPU
        },
    }

    # --- Step 3: Compute EDP and effective L-factors ---
    print("\n--- Phase 3: Energy-Delay Product comparison ---")

    # Use measured L-factors from our experiments
    onn_l_factor = 1.80   # Best ONN L-factor at n=4K
    hash_l_factor = 6.35  # Hash L-factor at n=4K

    results = []
    print(f"\n{'Substrate':<20s} {'Walk':<8s} {'Time/op':<12s} {'Energy/op':<12s} "
          f"{'EDP (J·s)':<14s} {'L-factor':<10s} {'Time-adj L':<12s}")
    print("-" * 98)

    for substrate_name, model in hardware_models.items():
        for walk, t, e, l in [
            ("ONN",  model["onn_time_s"],  model["onn_energy_j"],  onn_l_factor),
            ("Hash", model["hash_time_s"], model["hash_energy_j"], hash_l_factor),
        ]:
            edp = t * e
            # Time-adjusted L-factor: if ONN is on fast hardware, its L-factor stands
            # If ONN is on CPU, multiply by time overhead ratio
            if walk == "ONN" and "CPU" in substrate_name:
                time_adj_l = l * (model["onn_time_s"] / model["hash_time_s"])
            elif walk == "Hash":
                time_adj_l = l
            else:
                # Hardware ONN: compare against CPU hash time
                time_adj_l = l * (model["onn_time_s"] / hardware_models["CPU (measured)"]["hash_time_s"])
            results.append({
                "substrate": substrate_name,
                "walk": walk,
                "time_s": t,
                "energy_j": e,
                "edp": edp,
                "l_factor": l,
                "time_adj_l": time_adj_l,
            })

            # Format time
            if t >= 1e-3:
                t_str = f"{t*1e3:.1f} ms"
            elif t >= 1e-6:
                t_str = f"{t*1e6:.1f} μs"
            else:
                t_str = f"{t*1e9:.1f} ns"

            # Format energy
            if e >= 1e-6:
                e_str = f"{e*1e6:.1f} μJ"
            elif e >= 1e-9:
                e_str = f"{e*1e9:.1f} nJ"
            else:
                e_str = f"{e*1e12:.2f} pJ"

            print(f"{substrate_name:<20s} {walk:<8s} {t_str:<12s} {e_str:<12s} "
                  f"{edp:<14.2e} {l:<10.2f} {time_adj_l:<12.4f}")

    # --- Step 4: Speedup projections ---
    print("\n--- Phase 4: Projected speedups ---")

    cpu_hash_edp = hardware_models["CPU (measured)"]["hash_time_s"] * hardware_models["CPU (measured)"]["hash_energy_j"]
    for substrate_name, model in hardware_models.items():
        onn_edp = model["onn_time_s"] * model["onn_energy_j"]
        edp_ratio = cpu_hash_edp / onn_edp
        # Effective speedup = (hash L / ONN L) * (hash time / ONN time)
        effective_speedup = (hash_l_factor / onn_l_factor) * (model["hash_time_s"] / model["onn_time_s"])
        print(f"  {substrate_name}: EDP ratio vs CPU Hash = {edp_ratio:.1e}x, "
              f"Effective wall-clock speedup = {effective_speedup:.1f}x")

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # EDP comparison
    substrates = ["CPU\n(measured)", "CMOS\nASIC", "Photonic\nONN"]
    onn_edps = [r["edp"] for r in results if r["walk"] == "ONN"]
    hash_edps = [r["edp"] for r in results if r["walk"] == "Hash"]

    x = np.arange(len(substrates))
    width = 0.35
    ax1.bar(x - width / 2, onn_edps, width, label="ONN Walk", color="C0", alpha=0.8)
    ax1.bar(x + width / 2, hash_edps, width, label="Hash Walk", color="C1", alpha=0.8)
    ax1.set_yscale("log")
    ax1.set_ylabel("Energy-Delay Product (J·s)", fontsize=12)
    ax1.set_title("EDP by Implementation Substrate", fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(substrates, fontsize=10)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis="y")

    # Time-adjusted L-factor
    time_adj_onn = [r["time_adj_l"] for r in results if r["walk"] == "ONN"]
    time_adj_hash = [r["time_adj_l"] for r in results if r["walk"] == "Hash"]

    ax2.bar(x - width / 2, time_adj_onn, width, label="ONN Walk", color="C0", alpha=0.8)
    ax2.bar(x + width / 2, time_adj_hash, width, label="Hash Walk", color="C1", alpha=0.8)
    ax2.set_yscale("log")
    ax2.set_ylabel("Time-Adjusted L-factor", fontsize=12)
    ax2.set_title("Effective Walk Quality by Substrate", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(substrates, fontsize=10)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/edp_analysis.png", dpi=200)
    print(f"\nSaved edp_analysis.png")
    plt.close(fig)

    return results


# ============================================================================
# Experiment 15: Phase Coherence Dynamics
# ============================================================================

def test_phase_coherence(key_bits=12, trials=5, max_iters=3000):
    """
    Track the Kuramoto order parameter r(t) during the Quantum-Like ONN
    search to visualize how the oscillator system transitions between
    exploratory (low r) and convergent (high r) dynamics.

    Records r(t) = |1/N * sum_j exp(i * theta_j(t))| at each iteration.
    """
    print("=" * 70)
    print("EXPERIMENT 15: Phase Coherence Dynamics")
    print("=" * 70)

    all_trajectories = {"success": [], "failure": []}
    all_distance_trajectories = {"success": [], "failure": []}

    for trial in range(trials):
        test_key = random.randint(1, 2**key_bits - 1)
        _, pub = Secp256k1.generate_keypair(test_key)

        config = QuantumLikeConfig(
            num_qubits=key_bits,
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

        # Custom solve loop tracking order parameter at every step
        r_trajectory = []
        dist_trajectory = []

        for iteration in range(max_iters):
            solver.iteration = iteration

            # Record order parameter BEFORE evolution
            phases = np.array([q.phase for q in solver.qubits])
            r = np.abs(np.mean(np.exp(1j * phases)))
            r_trajectory.append(r)
            dist_trajectory.append(solver.best_distance)

            # Evolution step
            solver._evolution_step()

            # Sample candidates
            candidates = [
                solver._measure_candidate(collapse=False)
                for _ in range(solver.config.samples_per_step)
            ]

            found = False
            best_local = None
            best_local_dist = float('inf')

            for candidate in candidates:
                dist = solver.evaluate_candidate(candidate)
                if dist < best_local_dist:
                    best_local_dist = dist
                    best_local = candidate
                if dist < solver.best_distance:
                    solver.best_distance = dist
                    solver.best_candidate = candidate
                if dist == 0.0:
                    found = True
                    break

            if found:
                # Final r
                phases = np.array([q.phase for q in solver.qubits])
                r_trajectory.append(np.abs(np.mean(np.exp(1j * phases))))
                dist_trajectory.append(0.0)
                all_trajectories["success"].append(r_trajectory)
                all_distance_trajectories["success"].append(dist_trajectory)
                print(f"  Trial {trial+1}: SOLVED at iter {iteration}, "
                      f"final r={r_trajectory[-1]:.4f}")
                break

            if best_local is not None:
                solver._amplify(best_local)

            # Anneal
            progress = iteration / max_iters
            solver.tunneling.adaptive_temperature(
                progress,
                T_start=solver.config.tunneling_temperature,
                T_end=solver.config.tunneling_temperature * 0.1,
            )

        else:
            all_trajectories["failure"].append(r_trajectory)
            all_distance_trajectories["failure"].append(dist_trajectory)
            print(f"  Trial {trial+1}: FAILED, final r={r_trajectory[-1]:.4f}")

    # --- Summary statistics ---
    print(f"\n--- Summary ---")
    n_success = len(all_trajectories["success"])
    n_failure = len(all_trajectories["failure"])
    print(f"  Successes: {n_success}/{trials}")
    print(f"  Failures:  {n_failure}/{trials}")

    if n_success > 0:
        # Analyze phases of successful trajectories
        for traj in all_trajectories["success"]:
            n_iters = len(traj)
            phases_desc = []
            checkpoints = [0, n_iters // 4, n_iters // 2, 3 * n_iters // 4, n_iters - 1]
            for cp in checkpoints:
                if cp < len(traj):
                    phases_desc.append(f"r({cp})={traj[cp]:.3f}")
            print(f"  Trajectory: {', '.join(phases_desc)}")

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Plot order parameter trajectories
    for traj in all_trajectories["success"]:
        ax1.plot(traj, color="green", alpha=0.5, linewidth=1.0)
    for traj in all_trajectories["failure"]:
        ax1.plot(traj, color="red", alpha=0.3, linewidth=0.8)

    # Average trajectories
    if n_success > 0:
        max_len = max(len(t) for t in all_trajectories["success"])
        padded = np.full((n_success, max_len), np.nan)
        for i, t in enumerate(all_trajectories["success"]):
            padded[i, :len(t)] = t
        avg_success = np.nanmean(padded, axis=0)
        ax1.plot(avg_success, color="darkgreen", linewidth=2.5, label=f"Avg success (n={n_success})")

    if n_failure > 0:
        max_len = max(len(t) for t in all_trajectories["failure"])
        padded = np.full((n_failure, max_len), np.nan)
        for i, t in enumerate(all_trajectories["failure"]):
            padded[i, :len(t)] = t
        avg_failure = np.nanmean(padded, axis=0)
        ax1.plot(avg_failure, color="darkred", linewidth=2.5, label=f"Avg failure (n={n_failure})")

    ax1.set_ylabel("Order Parameter r(t)", fontsize=12)
    ax1.set_title(f"Phase Coherence Dynamics ({key_bits}-bit ECDLP)", fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])

    # Plot distance trajectories
    for traj in all_distance_trajectories["success"]:
        ax2.semilogy(traj, color="green", alpha=0.5, linewidth=1.0)
    for traj in all_distance_trajectories["failure"]:
        ax2.semilogy(traj, color="red", alpha=0.3, linewidth=0.8)

    ax2.set_xlabel("Iteration", fontsize=12)
    ax2.set_ylabel("Best Distance (log scale)", fontsize=12)
    ax2.set_title("Distance to Target Over Time", fontsize=14)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/phase_coherence.png", dpi=200)
    print(f"\nSaved phase_coherence.png")
    plt.close(fig)

    return all_trajectories


# ============================================================================
# Experiment 16: Partition Convergence Analysis
# ============================================================================

def test_partition_convergence(num_points=500):
    """
    Analyze how quickly the ONN walk's partition function converges
    during the 5-step Kuramoto transient by measuring partition stability
    and entropy at each intermediate step.
    """
    print("=" * 70)
    print("EXPERIMENT 16: Partition Convergence Analysis")
    print("=" * 70)

    curves = [
        ("~1K", SmallCurve(p=1021, a=1, b=1, Gx=0,   Gy=1, n=1042)),
        ("~4K", SmallCurve(p=4093, a=1, b=3, Gx=4092, Gy=1, n=4163)),
        ("~8K", SmallCurve(p=8191, a=1, b=1, Gx=0,   Gy=1, n=8301)),
    ]

    num_partitions = 20
    coupling_strength = 0.3
    num_steps = 8  # Test more steps than the default 5

    all_results = {}

    for curve_label, curve in curves:
        print(f"\n--- Curve {curve_label} (n={curve.n}) ---")

        # Generate test points
        test_points = []
        P = curve.G
        for _ in range(num_points):
            if P is not None:
                test_points.append(P)
            P = curve.add(P, curve.G)
            if P is None:
                break

        actual_num = len(test_points)
        print(f"  Generated {actual_num} test points")

        # Set up ONN partition parameters (matching SmallCurvePollardRho)
        N = num_partitions
        L = num_partitions
        phi_inv = 0.6180339887498949
        onn_omega = np.random.normal(0, 0.1, size=N)
        onn_K = np.zeros((N, N), dtype=np.float32)
        K = coupling_strength
        for i in range(N - 1):
            onn_K[i, i + 1] = K
            onn_K[i + 1, i] = K
        onn_K[0, N - 1] = K
        onn_K[N - 1, 0] = K

        step_results = []

        for max_steps in range(num_steps + 1):
            partitions = []
            phase_variances = []

            for point in test_points:
                # Seed phases from point x-coordinate
                phases = np.zeros(N)
                for i in range(N):
                    mixed = (point.x * (i + 1) * 2654435761) & 0xFFFFFFFF
                    phases[i] = (mixed * phi_inv * 2 * np.pi) % (2 * np.pi)

                # Run coupling transient for exactly max_steps
                for step in range(max_steps):
                    diff = phases[np.newaxis, :] - phases[:, np.newaxis]
                    coupling = np.sum(onn_K * np.sin(diff), axis=1) / N
                    phases = (phases + 0.05 * (onn_omega + coupling)) % (2 * np.pi)

                # Record phase variance
                phase_variances.append(np.var(phases))

                # Readout
                readout = sum(np.sin(phases[i] * (i + 1)) for i in range(N))
                readout = readout % (2 * np.pi)
                partition = int(readout / (2 * np.pi) * L) % L
                partitions.append(partition)

            # Compute metrics
            partitions = np.array(partitions)

            # Partition stability: compare with previous step
            if max_steps > 0:
                prev_parts = step_results[-1]["partitions"]
                stability = np.mean(partitions == prev_parts)
            else:
                stability = 0.0

            # Shannon entropy of partition distribution (normalized)
            counts = np.bincount(partitions, minlength=L)
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            entropy = -np.sum(probs * np.log2(probs))
            max_entropy = np.log2(L)
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

            # Average phase variance
            avg_phase_var = np.mean(phase_variances)

            step_results.append({
                "step": max_steps,
                "stability": stability,
                "entropy": normalized_entropy,
                "phase_var": avg_phase_var,
                "partitions": partitions.copy(),
            })

            print(f"  Step {max_steps}: stability={stability:.3f}  "
                  f"entropy={normalized_entropy:.3f}  "
                  f"phase_var={avg_phase_var:.4f}")

        all_results[curve_label] = step_results

    # --- Summary table ---
    print(f"\n{'='*70}")
    print(f"{'Step':<6s}", end="")
    for curve_label, _ in curves:
        print(f"  {'Stab':>6s} {'Entr':>6s} {'PhVar':>8s}", end="  ")
    print()
    print("-" * 70)

    for s in range(num_steps + 1):
        print(f"  {s:<4d}", end="")
        for curve_label, _ in curves:
            r = all_results[curve_label][s]
            print(f"  {r['stability']:>6.3f} {r['entropy']:>6.3f} {r['phase_var']:>8.4f}", end="  ")
        print()

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    steps = list(range(num_steps + 1))
    colors = ["C0", "C1", "C2"]

    # Stability
    for idx, (curve_label, _) in enumerate(curves):
        stabs = [all_results[curve_label][s]["stability"] for s in steps]
        axes[0].plot(steps, stabs, "o-", color=colors[idx], label=curve_label,
                     linewidth=2, markersize=6)
    axes[0].set_xlabel("Transient Steps", fontsize=12)
    axes[0].set_ylabel("Partition Stability", fontsize=12)
    axes[0].set_title("Partition Assignment Stability", fontsize=13)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])

    # Entropy
    for idx, (curve_label, _) in enumerate(curves):
        ents = [all_results[curve_label][s]["entropy"] for s in steps]
        axes[1].plot(steps, ents, "s-", color=colors[idx], label=curve_label,
                     linewidth=2, markersize=6)
    axes[1].set_xlabel("Transient Steps", fontsize=12)
    axes[1].set_ylabel("Normalized Shannon Entropy", fontsize=12)
    axes[1].set_title("Partition Distribution Entropy", fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])

    # Phase variance
    for idx, (curve_label, _) in enumerate(curves):
        pvars = [all_results[curve_label][s]["phase_var"] for s in steps]
        axes[2].plot(steps, pvars, "^-", color=colors[idx], label=curve_label,
                     linewidth=2, markersize=6)
    axes[2].set_xlabel("Transient Steps", fontsize=12)
    axes[2].set_ylabel("Average Phase Variance", fontsize=12)
    axes[2].set_title("Oscillator Phase Variance", fontsize=13)
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("/Users/plato/projects/bitcoin-onn-quantumlike/partition_convergence.png", dpi=200)
    print(f"\nSaved partition_convergence.png")
    plt.close(fig)

    return all_results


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

    if experiment in ("9", "teske", "all"):
        test_teske_comparison()
        print()

    if experiment in ("10", "partition", "quality", "all"):
        test_partition_quality()
        print()

    if experiment in ("11", "wallclock", "time", "all"):
        test_wallclock()
        print()

    if experiment in ("12", "extended", "range", "all"):
        test_extended_range()
        print()

    if experiment in ("13", "ablation", "all"):
        test_ablation()
        print()

    if experiment in ("14", "edp", "energy", "all"):
        test_edp_analysis()
        print()

    if experiment in ("15", "coherence", "phase", "all"):
        test_phase_coherence()
        print()

    if experiment in ("16", "convergence", "partition_conv", "all"):
        test_partition_convergence()
        print()
