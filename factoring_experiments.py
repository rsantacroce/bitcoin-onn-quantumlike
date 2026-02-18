"""
Experiments for ONN-Based Period-Finding and Integer Factoring

1. ONN period-finding accuracy on small composites.
2. DFT resolution analysis vs oscillator count.
3. ONN Pollard's rho for factoring vs standard baseline.
4. Scaling analysis — at what composite size does each method fail?
5. Ablation — which ONN components help factoring?
6. Combined comparison of all methods.
"""

import time
import random
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

from shor_onn import ShorONNConfig, ShorONNPeriodFinder, brute_force_period, brute_force_factor
from factoring_onn import (
    FactoringONNConfig,
    PollardRhoFactoring,
    PollardRhoFactoringBaseline,
    FermatFactoring,
    TrialDivision,
)


# ============================================================================
# Test Composites
# ============================================================================

COMPOSITES = [
    (15, 3, 5),
    (21, 3, 7),
    (35, 5, 7),
    (77, 7, 11),
    (143, 11, 13),
    (221, 13, 17),
    (323, 17, 19),
    (437, 19, 23),
    (667, 23, 29),
    (1073, 29, 37),
    (2021, 43, 47),
    (4087, 61, 67),
    (10403, 101, 103),
    (25217, 151, 167),  # ~15-bit
]


# ============================================================================
# Experiment 1: ONN Period-Finding Accuracy
# ============================================================================

def test_period_finding():
    """Test ONN period-finding on small composites with various bases."""
    print("=" * 70)
    print("EXPERIMENT 1: ONN Period-Finding Accuracy")
    print("=" * 70)
    print()

    results = []

    for N, p, q in COMPOSITES:
        # Try several bases
        bases = [2, 3, 5, 7]
        successes_onn = 0
        successes_bf = 0
        total_onn_evals = 0
        total_bf_evals = 0
        trials = 0

        for a in bases:
            if a >= N or np.gcd(a, N) > 1:
                continue
            trials += 1

            # Brute-force period
            t0 = time.time()
            r_bf = brute_force_period(a, N)
            bf_time = time.time() - t0
            total_bf_evals += r_bf  # brute force does r evaluations

            # ONN period-finding
            for num_osc in [32, 64, 128]:
                config = ShorONNConfig(
                    num_oscillators=num_osc,
                    coupling_strength=0.3,
                    tunneling_temperature=1.0,
                    tunneling_probability=0.1,
                    decoherence_rate=0.01,
                    transient_steps=50,
                    top_k_periods=10,
                )
                finder = ShorONNPeriodFinder(a, N, config)
                t0 = time.time()
                r_onn = finder.find_period(max_attempts=5, verbose=False)
                onn_time = time.time() - t0

                if r_onn is not None and pow(a, r_onn, N) == 1:
                    successes_onn += 1
                    total_onn_evals += finder.modexp_evaluations
                    break  # Found with this oscillator count
            else:
                total_onn_evals += finder.modexp_evaluations

            successes_bf += 1  # Brute force always finds it

        rate_onn = successes_onn / max(trials, 1)
        rate_bf = successes_bf / max(trials, 1)

        results.append({
            "N": N, "p": p, "q": q, "trials": trials,
            "onn_rate": rate_onn, "bf_rate": rate_bf,
            "onn_evals": total_onn_evals, "bf_evals": total_bf_evals,
        })

        print(f"  N={N:>6d} ({p}×{q})  ONN: {rate_onn:.0%} ({total_onn_evals} evals)  "
              f"BF: {rate_bf:.0%} ({total_bf_evals} evals)  [{trials} bases]")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ns = [r["N"] for r in results]
    onn_rates = [r["onn_rate"] for r in results]
    bf_rates = [r["bf_rate"] for r in results]

    ax1.plot(ns, onn_rates, 'b-o', label='ONN Period-Finding', markersize=6)
    ax1.plot(ns, bf_rates, 'r--s', label='Brute-Force', markersize=6)
    ax1.set_xlabel("Composite N")
    ax1.set_ylabel("Success Rate")
    ax1.set_title("Period-Finding Success Rate vs Composite Size")
    ax1.set_xscale("log")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    onn_evals = [r["onn_evals"] for r in results]
    bf_evals = [r["bf_evals"] for r in results]

    ax2.plot(ns, onn_evals, 'b-o', label='ONN Total Modexp Evals', markersize=6)
    ax2.plot(ns, bf_evals, 'r--s', label='Brute-Force Evals', markersize=6)
    ax2.set_xlabel("Composite N")
    ax2.set_ylabel("Modular Exponentiation Evaluations")
    ax2.set_title("Computational Cost: ONN vs Brute-Force")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("period_finding_accuracy.png", dpi=150)
    plt.close()
    print(f"\n  Saved: period_finding_accuracy.png")

    return results


# ============================================================================
# Experiment 2: DFT Resolution vs Oscillator Count
# ============================================================================

def test_dft_resolution():
    """Measure period detection accuracy vs number of oscillators."""
    print("=" * 70)
    print("EXPERIMENT 2: DFT Resolution vs Oscillator Count")
    print("=" * 70)
    print()

    test_composites = [(15, 3, 5), (77, 7, 11), (221, 13, 17)]
    osc_counts = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    trials_per = 10

    all_results = {}

    for N, p, q in test_composites:
        results_coupled = []
        results_uncoupled = []

        a = 2
        if np.gcd(a, N) > 1:
            a = 3
        true_period = brute_force_period(a, N)

        print(f"  N={N} (true period of a={a}: r={true_period})")

        for num_osc in osc_counts:
            hits_coupled = 0
            hits_uncoupled = 0

            for trial in range(trials_per):
                # With coupling
                config = ShorONNConfig(
                    num_oscillators=num_osc,
                    coupling_strength=0.3,
                    tunneling_probability=0.05,
                    decoherence_rate=0.005,
                    transient_steps=50,
                    top_k_periods=10,
                )
                finder = ShorONNPeriodFinder(a, N, config)
                r = finder.find_period(max_attempts=3, verbose=False)
                if r is not None and pow(a, r, N) == 1:
                    hits_coupled += 1

                # Without coupling (just DFT on raw encoded phases)
                config_nc = ShorONNConfig(
                    num_oscillators=num_osc,
                    coupling_strength=0.0,
                    tunneling_probability=0.0,
                    decoherence_rate=0.0,
                    transient_steps=0,
                    top_k_periods=10,
                )
                finder_nc = ShorONNPeriodFinder(a, N, config_nc)
                r_nc = finder_nc.find_period(max_attempts=3, verbose=False)
                if r_nc is not None and pow(a, r_nc, N) == 1:
                    hits_uncoupled += 1

            results_coupled.append(hits_coupled / trials_per)
            results_uncoupled.append(hits_uncoupled / trials_per)

            print(f"    K={num_osc:>4d}  coupled={hits_coupled}/{trials_per}  "
                  f"uncoupled={hits_uncoupled}/{trials_per}")

        all_results[N] = (results_coupled, results_uncoupled)

    # Plot
    fig, axes = plt.subplots(1, len(test_composites), figsize=(5 * len(test_composites), 5))
    if len(test_composites) == 1:
        axes = [axes]

    for idx, (N, p, q) in enumerate(test_composites):
        ax = axes[idx]
        coupled, uncoupled = all_results[N]

        ax.plot(osc_counts, coupled, 'b-o', label='With Coupling', markersize=5)
        ax.plot(osc_counts, uncoupled, 'r--s', label='No Coupling (DFT only)', markersize=5)
        ax.set_xlabel("Number of Oscillators")
        ax.set_ylabel("Success Rate")
        ax.set_title(f"N={N} ({p}×{q})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.05)

    plt.suptitle("Period Detection Accuracy vs Oscillator Count", fontsize=14)
    plt.tight_layout()
    plt.savefig("dft_resolution.png", dpi=150)
    plt.close()
    print(f"\n  Saved: dft_resolution.png")

    return all_results


# ============================================================================
# Experiment 3: ONN Pollard's Rho for Integer Factoring
# ============================================================================

def test_pollard_rho_factoring():
    """Compare ONN-driven Pollard's rho vs standard for integer factoring."""
    print("=" * 70)
    print("EXPERIMENT 3: ONN Pollard's Rho for Integer Factoring")
    print("=" * 70)
    print()

    trials_per = 20
    results = []

    for N, p, q in COMPOSITES:
        onn_iters_list = []
        std_iters_list = []
        onn_times = []
        std_times = []

        for trial in range(trials_per):
            # ONN Pollard's rho
            config = FactoringONNConfig(
                num_partitions=16,
                use_onn_walk=True,
                num_oscillators=16,
                coupling_strength=0.3,
            )
            solver = PollardRhoFactoring(N, config)
            t0 = time.time()
            f = solver.solve(max_iterations=100_000, verbose=False)
            onn_time = time.time() - t0
            if f is not None:
                onn_iters_list.append(solver.iterations)
                onn_times.append(onn_time)

            # Standard Pollard's rho
            solver_std = PollardRhoFactoringBaseline(N)
            t0 = time.time()
            f_std = solver_std.solve(max_iterations=100_000, verbose=False)
            std_time = time.time() - t0
            if f_std is not None:
                std_iters_list.append(solver_std.iterations)
                std_times.append(std_time)

        onn_avg = np.mean(onn_iters_list) if onn_iters_list else float('inf')
        std_avg = np.mean(std_iters_list) if std_iters_list else float('inf')
        onn_success = len(onn_iters_list) / trials_per
        std_success = len(std_iters_list) / trials_per
        onn_time_avg = np.mean(onn_times) if onn_times else float('inf')
        std_time_avg = np.mean(std_times) if std_times else float('inf')

        ratio = std_avg / onn_avg if onn_avg > 0 and onn_avg != float('inf') else 0

        results.append({
            "N": N, "p": p, "q": q,
            "onn_avg_iters": onn_avg, "std_avg_iters": std_avg,
            "onn_success": onn_success, "std_success": std_success,
            "onn_time": onn_time_avg, "std_time": std_time_avg,
            "ratio": ratio,
        })

        print(f"  N={N:>6d}  ONN: {onn_avg:>8.1f} iters ({onn_success:.0%})  "
              f"Std: {std_avg:>8.1f} iters ({std_success:.0%})  "
              f"Ratio: {ratio:.2f}x")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ns = [r["N"] for r in results if r["onn_avg_iters"] != float('inf')]
    onn_avgs = [r["onn_avg_iters"] for r in results if r["onn_avg_iters"] != float('inf')]
    std_avgs = [r["std_avg_iters"] for r in results if r["std_avg_iters"] != float('inf')]

    ax1.plot(ns, onn_avgs, 'b-o', label='ONN Pollard\'s ρ', markersize=6)
    ax1.plot(ns, std_avgs, 'r--s', label='Standard Pollard\'s ρ', markersize=6)
    ax1.set_xlabel("Composite N")
    ax1.set_ylabel("Avg Iterations to Factor")
    ax1.set_title("Iterations to Factor: ONN vs Standard")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ratios = [r["ratio"] for r in results if r["ratio"] > 0]
    ns_r = [r["N"] for r in results if r["ratio"] > 0]
    ax2.bar(range(len(ratios)), ratios, color='steelblue', alpha=0.8)
    ax2.set_xticks(range(len(ratios)))
    ax2.set_xticklabels([str(n) for n in ns_r], rotation=45, ha='right', fontsize=7)
    ax2.set_xlabel("Composite N")
    ax2.set_ylabel("Speedup (Std / ONN iterations)")
    ax2.set_title("ONN Speedup Factor")
    ax2.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='Break-even')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("pollard_rho_factoring.png", dpi=150)
    plt.close()
    print(f"\n  Saved: pollard_rho_factoring.png")

    return results


# ============================================================================
# Experiment 4: Scaling Analysis
# ============================================================================

def test_factoring_scaling():
    """Test how each method scales with composite size."""
    print("=" * 70)
    print("EXPERIMENT 4: Factoring Scaling Analysis")
    print("=" * 70)
    print()

    # Generate composites of increasing size (products of primes)
    composites = []

    # Small primes for generating test composites
    primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
              61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127,
              131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191,
              193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257,
              263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331,
              337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401,
              409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467,
              479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563,
              569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631,
              641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709,
              719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797,
              809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877,
              881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953, 967,
              971, 977, 983, 991, 997]

    # Build composites at target bit-sizes
    target_bits = [4, 6, 8, 10, 12, 14, 16, 18, 20, 24]
    for bits in target_bits:
        target = 2 ** (bits - 1)
        # Find two primes whose product is near target
        best = None
        best_dist = float('inf')
        for i, p1 in enumerate(primes):
            for p2 in primes[i:]:
                n = p1 * p2
                if abs(n - target) < best_dist and n > 3:
                    best = (n, p1, p2)
                    best_dist = abs(n - target)
        if best:
            composites.append(best)

    trials = 5
    max_iters = 200_000
    timeout = 10.0  # seconds

    methods = {
        "ONN Period-Find": [],
        "ONN Pollard ρ": [],
        "Std Pollard ρ": [],
        "Trial Division": [],
    }

    print(f"  {'N':>10s}  {'Bits':>4s}  {'ONN PF':>10s}  {'ONN PR':>10s}  "
          f"{'Std PR':>10s}  {'Trial':>10s}")
    print(f"  {'-'*10}  {'-'*4}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")

    for N, p, q in composites:
        bits = N.bit_length()
        row = {"N": N, "bits": bits}

        # ONN Period-Finding
        pf_iters = []
        for _ in range(trials):
            config = ShorONNConfig(num_oscillators=min(128, N), transient_steps=50, top_k_periods=10)
            finder = ShorONNPeriodFinder(2, N, config)
            t0 = time.time()
            result = finder.factor(max_attempts=5, verbose=False)
            elapsed = time.time() - t0
            if result is not None and elapsed < timeout:
                pf_iters.append(finder.modexp_evaluations)
        methods["ONN Period-Find"].append(np.mean(pf_iters) if pf_iters else float('nan'))

        # ONN Pollard's rho
        pr_onn_iters = []
        for _ in range(trials):
            solver = PollardRhoFactoring(N)
            t0 = time.time()
            f = solver.solve(max_iterations=max_iters, verbose=False)
            if f is not None and (time.time() - t0) < timeout:
                pr_onn_iters.append(solver.iterations)
        methods["ONN Pollard ρ"].append(np.mean(pr_onn_iters) if pr_onn_iters else float('nan'))

        # Standard Pollard's rho
        pr_std_iters = []
        for _ in range(trials):
            solver = PollardRhoFactoringBaseline(N)
            t0 = time.time()
            f = solver.solve(max_iterations=max_iters, verbose=False)
            if f is not None and (time.time() - t0) < timeout:
                pr_std_iters.append(solver.iterations)
        methods["Std Pollard ρ"].append(np.mean(pr_std_iters) if pr_std_iters else float('nan'))

        # Trial Division
        td_iters = []
        for _ in range(trials):
            solver = TrialDivision(N)
            t0 = time.time()
            f = solver.solve(max_iterations=max_iters, verbose=False)
            if f is not None and (time.time() - t0) < timeout:
                td_iters.append(solver.iterations)
        methods["Trial Division"].append(np.mean(td_iters) if td_iters else float('nan'))

        def _fmt(v):
            if np.isnan(v):
                return "FAIL"
            return f"{v:.0f}"

        print(f"  {N:>10d}  {bits:>4d}  "
              f"{_fmt(methods['ONN Period-Find'][-1]):>10s}  "
              f"{_fmt(methods['ONN Pollard ρ'][-1]):>10s}  "
              f"{_fmt(methods['Std Pollard ρ'][-1]):>10s}  "
              f"{_fmt(methods['Trial Division'][-1]):>10s}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    bit_sizes = [c[0].bit_length() for c in composites]
    colors = {'ONN Period-Find': 'blue', 'ONN Pollard ρ': 'green',
              'Std Pollard ρ': 'red', 'Trial Division': 'orange'}
    markers = {'ONN Period-Find': 'o', 'ONN Pollard ρ': 's',
               'Std Pollard ρ': '^', 'Trial Division': 'D'}

    for name, iters in methods.items():
        valid_bits = [b for b, v in zip(bit_sizes, iters) if not np.isnan(v)]
        valid_iters = [v for v in iters if not np.isnan(v)]
        if valid_iters:
            ax.semilogy(valid_bits, valid_iters, f'-{markers[name]}',
                       color=colors[name], label=name, markersize=7)

    ax.set_xlabel("Composite Size (bits)")
    ax.set_ylabel("Iterations / Evaluations")
    ax.set_title("Factoring Method Scaling Analysis")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("factoring_scaling.png", dpi=150)
    plt.close()
    print(f"\n  Saved: factoring_scaling.png")

    return methods, composites


# ============================================================================
# Experiment 5: Ablation Study
# ============================================================================

def test_factoring_ablation():
    """Test which ONN components contribute to factoring performance."""
    print("=" * 70)
    print("EXPERIMENT 5: Factoring Ablation Study")
    print("=" * 70)
    print()

    # Test on medium composites
    test_composites = [
        (77, 7, 11),
        (221, 13, 17),
        (667, 23, 29),
        (2021, 43, 47),
        (10403, 101, 103),
    ]

    configs = {
        "Full ONN": FactoringONNConfig(
            use_onn_walk=True, num_oscillators=16,
            coupling_strength=0.3, long_range_coupling=True,
        ),
        "Coupling Only": FactoringONNConfig(
            use_onn_walk=True, num_oscillators=16,
            coupling_strength=0.3, long_range_coupling=True,
        ),
        "No Long-Range": FactoringONNConfig(
            use_onn_walk=True, num_oscillators=16,
            coupling_strength=0.3, long_range_coupling=False,
        ),
        "Weak Coupling": FactoringONNConfig(
            use_onn_walk=True, num_oscillators=16,
            coupling_strength=0.05, long_range_coupling=True,
        ),
        "Strong Coupling": FactoringONNConfig(
            use_onn_walk=True, num_oscillators=16,
            coupling_strength=0.8, long_range_coupling=True,
        ),
        "Hash Baseline": FactoringONNConfig(use_onn_walk=False),
    }

    trials = 30
    results = {name: {"iters": [], "success": []} for name in configs}

    for N, p, q in test_composites:
        print(f"\n  N={N} ({p}×{q}):")
        for name, cfg in configs.items():
            iters_list = []
            successes = 0

            for _ in range(trials):
                solver = PollardRhoFactoring(N, cfg)
                f = solver.solve(max_iterations=100_000, verbose=False)
                if f is not None:
                    iters_list.append(solver.iterations)
                    successes += 1

            avg_iters = np.mean(iters_list) if iters_list else float('inf')
            rate = successes / trials

            results[name]["iters"].append(avg_iters)
            results[name]["success"].append(rate)

            status = f"{avg_iters:>8.1f} iters" if avg_iters != float('inf') else "    FAIL"
            print(f"    {name:<16s}: {status}  ({rate:.0%} success)")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(test_composites))
    width = 0.13
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    for i, (name, data) in enumerate(results.items()):
        iters = [v if v != float('inf') else 0 for v in data["iters"]]
        ax1.bar(x + i * width, iters, width, label=name, color=colors[i], alpha=0.8)

    ax1.set_xticks(x + width * len(configs) / 2)
    ax1.set_xticklabels([f"{N}" for N, _, _ in test_composites])
    ax1.set_xlabel("Composite N")
    ax1.set_ylabel("Avg Iterations")
    ax1.set_title("Iterations to Factor (Ablation)")
    ax1.legend(fontsize=7, loc='upper left')
    ax1.grid(True, alpha=0.3, axis='y')

    for i, (name, data) in enumerate(results.items()):
        ax2.bar(x + i * width, data["success"], width, label=name, color=colors[i], alpha=0.8)

    ax2.set_xticks(x + width * len(configs) / 2)
    ax2.set_xticklabels([f"{N}" for N, _, _ in test_composites])
    ax2.set_xlabel("Composite N")
    ax2.set_ylabel("Success Rate")
    ax2.set_title("Success Rate (Ablation)")
    ax2.legend(fontsize=7, loc='lower left')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("factoring_ablation.png", dpi=150)
    plt.close()
    print(f"\n  Saved: factoring_ablation.png")

    return results


# ============================================================================
# Experiment 6: Combined Comparison
# ============================================================================

def test_combined_comparison():
    """Side-by-side comparison of all factoring methods."""
    print("=" * 70)
    print("EXPERIMENT 6: Combined Factoring Method Comparison")
    print("=" * 70)
    print()

    test_composites_small = [
        (15, 3, 5), (35, 5, 7), (77, 7, 11), (143, 11, 13),
        (221, 13, 17), (667, 23, 29), (2021, 43, 47), (10403, 101, 103),
    ]

    trials = 10
    methods = {}

    # Method 1: ONN Period-Finding
    print("  Running ONN Period-Finding...")
    m_pf = {"iters": [], "times": [], "success": []}
    for N, p, q in test_composites_small:
        succ = 0
        iters_list = []
        times_list = []
        for _ in range(trials):
            config = ShorONNConfig(num_oscillators=min(128, N), transient_steps=50, top_k_periods=10)
            finder = ShorONNPeriodFinder(2, N, config)
            t0 = time.time()
            result = finder.factor(max_attempts=5, verbose=False)
            elapsed = time.time() - t0
            if result is not None:
                succ += 1
                iters_list.append(finder.modexp_evaluations)
                times_list.append(elapsed)
        m_pf["iters"].append(np.mean(iters_list) if iters_list else float('nan'))
        m_pf["times"].append(np.mean(times_list) if times_list else float('nan'))
        m_pf["success"].append(succ / trials)
    methods["ONN Period-Find"] = m_pf

    # Method 2: ONN Pollard's rho
    print("  Running ONN Pollard's ρ...")
    m_pr_onn = {"iters": [], "times": [], "success": []}
    for N, p, q in test_composites_small:
        succ = 0
        iters_list = []
        times_list = []
        for _ in range(trials):
            solver = PollardRhoFactoring(N)
            t0 = time.time()
            f = solver.solve(max_iterations=100_000, verbose=False)
            elapsed = time.time() - t0
            if f is not None:
                succ += 1
                iters_list.append(solver.iterations)
                times_list.append(elapsed)
        m_pr_onn["iters"].append(np.mean(iters_list) if iters_list else float('nan'))
        m_pr_onn["times"].append(np.mean(times_list) if times_list else float('nan'))
        m_pr_onn["success"].append(succ / trials)
    methods["ONN Pollard ρ"] = m_pr_onn

    # Method 3: Standard Pollard's rho
    print("  Running Standard Pollard's ρ...")
    m_pr_std = {"iters": [], "times": [], "success": []}
    for N, p, q in test_composites_small:
        succ = 0
        iters_list = []
        times_list = []
        for _ in range(trials):
            solver = PollardRhoFactoringBaseline(N)
            t0 = time.time()
            f = solver.solve(max_iterations=100_000, verbose=False)
            elapsed = time.time() - t0
            if f is not None:
                succ += 1
                iters_list.append(solver.iterations)
                times_list.append(elapsed)
        m_pr_std["iters"].append(np.mean(iters_list) if iters_list else float('nan'))
        m_pr_std["times"].append(np.mean(times_list) if times_list else float('nan'))
        m_pr_std["success"].append(succ / trials)
    methods["Std Pollard ρ"] = m_pr_std

    # Method 4: Fermat
    print("  Running Fermat's Method...")
    m_fermat = {"iters": [], "times": [], "success": []}
    for N, p, q in test_composites_small:
        succ = 0
        iters_list = []
        times_list = []
        for _ in range(trials):
            solver = FermatFactoring(N, use_onn=False)
            t0 = time.time()
            f = solver.solve(max_iterations=100_000, verbose=False)
            elapsed = time.time() - t0
            if f is not None:
                succ += 1
                iters_list.append(solver.iterations)
                times_list.append(elapsed)
        m_fermat["iters"].append(np.mean(iters_list) if iters_list else float('nan'))
        m_fermat["times"].append(np.mean(times_list) if times_list else float('nan'))
        m_fermat["success"].append(succ / trials)
    methods["Fermat"] = m_fermat

    # Method 5: Trial Division
    print("  Running Trial Division...")
    m_td = {"iters": [], "times": [], "success": []}
    for N, p, q in test_composites_small:
        solver = TrialDivision(N)
        t0 = time.time()
        f = solver.solve(max_iterations=1_000_000, verbose=False)
        elapsed = time.time() - t0
        m_td["iters"].append(solver.iterations if f else float('nan'))
        m_td["times"].append(elapsed if f else float('nan'))
        m_td["success"].append(1.0 if f else 0.0)
    methods["Trial Division"] = m_td

    # Print summary table
    print()
    print(f"  {'Method':<20s}", end="")
    for N, _, _ in test_composites_small:
        print(f"  {N:>8d}", end="")
    print()
    print(f"  {'─'*20}", end="")
    for _ in test_composites_small:
        print(f"  {'─'*8}", end="")
    print()

    for name, data in methods.items():
        print(f"  {name:<20s}", end="")
        for i, (N, _, _) in enumerate(test_composites_small):
            iters = data["iters"][i]
            if np.isnan(iters):
                print(f"  {'FAIL':>8s}", end="")
            else:
                print(f"  {iters:>8.0f}", end="")
        print()

    # Plot: 2x2 dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ns = [N for N, _, _ in test_composites_small]
    colors = {'ONN Period-Find': 'blue', 'ONN Pollard ρ': 'green',
              'Std Pollard ρ': 'red', 'Fermat': 'purple', 'Trial Division': 'orange'}
    markers = {'ONN Period-Find': 'o', 'ONN Pollard ρ': 's',
               'Std Pollard ρ': '^', 'Fermat': 'D', 'Trial Division': 'v'}

    # Top-left: Iterations
    ax = axes[0, 0]
    for name, data in methods.items():
        valid = [(n, v) for n, v in zip(ns, data["iters"]) if not np.isnan(v)]
        if valid:
            ax.semilogy([x[0] for x in valid], [x[1] for x in valid],
                       f'-{markers[name]}', color=colors[name], label=name, markersize=6)
    ax.set_xlabel("Composite N")
    ax.set_ylabel("Iterations")
    ax.set_title("Iterations to Factor")
    ax.set_xscale("log")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Top-right: Wall-clock time
    ax = axes[0, 1]
    for name, data in methods.items():
        valid = [(n, v) for n, v in zip(ns, data["times"]) if not np.isnan(v)]
        if valid:
            ax.semilogy([x[0] for x in valid], [x[1] for x in valid],
                       f'-{markers[name]}', color=colors[name], label=name, markersize=6)
    ax.set_xlabel("Composite N")
    ax.set_ylabel("Wall-Clock Time (s)")
    ax.set_title("Wall-Clock Time")
    ax.set_xscale("log")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Bottom-left: Success rate
    ax = axes[1, 0]
    x = np.arange(len(test_composites_small))
    width = 0.15
    for i, (name, data) in enumerate(methods.items()):
        ax.bar(x + i * width, data["success"], width,
               label=name, color=colors[name], alpha=0.8)
    ax.set_xticks(x + width * len(methods) / 2)
    ax.set_xticklabels([str(N) for N, _, _ in test_composites_small], rotation=45, fontsize=7)
    ax.set_xlabel("Composite N")
    ax.set_ylabel("Success Rate")
    ax.set_title("Factoring Success Rate")
    ax.legend(fontsize=6, loc='lower left')
    ax.grid(True, alpha=0.3, axis='y')

    # Bottom-right: ONN vs Standard speedup for Pollard's rho
    ax = axes[1, 1]
    speedups = []
    ns_valid = []
    for i, (N, _, _) in enumerate(test_composites_small):
        onn_i = methods["ONN Pollard ρ"]["iters"][i]
        std_i = methods["Std Pollard ρ"]["iters"][i]
        if not np.isnan(onn_i) and not np.isnan(std_i) and onn_i > 0:
            speedups.append(std_i / onn_i)
            ns_valid.append(N)

    if speedups:
        ax.bar(range(len(speedups)), speedups, color='steelblue', alpha=0.8)
        ax.set_xticks(range(len(speedups)))
        ax.set_xticklabels([str(n) for n in ns_valid], rotation=45, fontsize=7)
        ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
        ax.set_xlabel("Composite N")
        ax.set_ylabel("Speedup (Std / ONN)")
        ax.set_title("ONN Speedup for Pollard's ρ")
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle("Integer Factoring: Combined Method Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("factoring_comparison.png", dpi=150)
    plt.close()
    print(f"\n  Saved: factoring_comparison.png")

    return methods


# ============================================================================
# CLI Dispatch
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        experiment = sys.argv[1]
    else:
        experiment = "all"

    if experiment in ("1", "period", "all"):
        test_period_finding()
        print()

    if experiment in ("2", "dft", "resolution", "all"):
        test_dft_resolution()
        print()

    if experiment in ("3", "rho", "pollard", "all"):
        test_pollard_rho_factoring()
        print()

    if experiment in ("4", "scaling", "all"):
        test_factoring_scaling()
        print()

    if experiment in ("5", "ablation", "all"):
        test_factoring_ablation()
        print()

    if experiment in ("6", "comparison", "summary", "all"):
        test_combined_comparison()
        print()
