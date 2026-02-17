#!/usr/bin/env python3
"""
Quantum-Like ONN ECDLP Solver — Main Entry Point

Quick demo: solves a small ECDLP instance and visualizes the solver state.
"""

import time
from secp256k1 import Secp256k1
from quantum_onn import QuantumLikeConfig, QuantumLikeONNECDLP, _cached_eval
from experiments import visualize_solver_state


def main():
    # ---- Choose a test private key in a small range ----
    test_private_key = 2023
    _, target_public = Secp256k1.generate_keypair(test_private_key)

    print(f"Target private key (secret): {test_private_key}")
    print(f"Target public key X: {hex(target_public[0])}")
    print(f"Target public key Y: {hex(target_public[1])}")
    print()

    # ---- Configure solver (tuned for ~12-bit search space) ----
    config = QuantumLikeConfig(
        num_qubits=16,
        superposition_degree=0.5,
        entanglement_strength=0.3,
        tunneling_temperature=1.5,
        tunneling_probability=0.2,
        decoherence_rate=0.1,
        samples_per_step=50,
        amplification_rate=0.01,
    )

    # ---- Solve ----
    solver = QuantumLikeONNECDLP(target_public, config)

    start = time.time()
    result = solver.solve(max_iterations=5_000, verbose=True)
    elapsed = time.time() - start

    cache_info = _cached_eval.cache_info()
    print(f"\nElapsed: {elapsed:.2f}s")
    print(f"Unique oracle calls: {cache_info.misses}")
    print(f"Cache hits: {cache_info.hits}")

    if result is not None and result == test_private_key:
        print("Verified: found key matches target!")
    elif result is not None:
        print(f"Found a key ({result}) but expected {test_private_key}.")
        _, check_pub = Secp256k1.generate_keypair(result)
        if check_pub == target_public:
            print("  (It IS a valid private key for this public key!)")
    else:
        print("Key not found within iteration limit.")

    # ---- Visualize quantum-like behavior ----
    visualize_solver_state(solver, "quantum_dashboard.png")

    return solver


if __name__ == "__main__":
    main()
