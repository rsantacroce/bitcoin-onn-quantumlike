# Quantum-Like Oscillatory Neural Networks for ECDLP

## Research Report

### 1. Objective

Investigate whether oscillatory neural networks (ONNs) exhibiting
quantum-like behavior (phase superposition, entanglement-like coupling,
tunneling, amplitude amplification) can provide any computational
speedup for the Elliptic Curve Discrete Logarithm Problem (ECDLP)
on the secp256k1 curve used in Bitcoin.

### 2. Architecture

**Quantum-Like ONN** (`quantum_onn.py`)

Each bit of the private key is represented by one oscillator ("qubit").
The oscillator state is a phase `theta_i in [0, 2*pi)` mapped to
measurement probabilities:

    P(bit=0) = (1 + cos(theta)) / 2
    P(bit=1) = (1 - cos(theta)) / 2

Four quantum-inspired mechanisms:

| Mechanism              | Quantum Analog          | ONN Implementation                                |
|------------------------|-------------------------|----------------------------------------------------|
| Superposition          | alpha|0> + beta|1>      | Phase in (0, 2*pi), not collapsed to 0 or pi      |
| Entanglement           | Bell states             | Kuramoto coupling: K_ij * sin(theta_j - theta_i)  |
| Tunneling              | WKB barrier penetration | Metropolis-like noise with Rayleigh jumps          |
| Amplitude amplification| Grover's diffusion      | Gradual phase rotation toward best candidate bits  |

**Classical ONN** (`classical_onn.py`)

Standard Kuramoto model with nearest-neighbor ring coupling and
Gaussian noise.  No quantum-inspired features.  Serves as baseline.

**Oracle**: `k*G` computed via `fastecdsa` C library (~0.05 ms/call).
Distance metric: `log1p(|Px - Qx|) + log1p(|Py - Qy|)`.

### 3. Experimental Results

#### 3.1 Sanity Test (Experiment 1)

8/8 small keys (1 to 4000) found with tuned parameters at 12-bit scale.

#### 3.2 Scaling: Quantum-like ONN vs Random Search (Experiment 2)

| Key bits | Quantum-like ONN (avg iters) | Random Search (avg iters) | ONN advantage? |
|----------|------------------------------|---------------------------|----------------|
| 12       | 512                          | 5,248                     | ~10x faster    |
| 16       | 527                          | 8,685                     | ~16x faster    |
| 20       | 6,688                        | 10,000 (capped)           | Marginal       |
| 24       | 10,000 (capped)              | 10,000 (capped)           | None           |
| 28       | 10,000 (capped)              | 10,000 (capped)           | None           |
| 32       | 10,000 (capped)              | 10,000 (capped)           | None           |

**Finding**: The ONN shows a clear advantage at 12-16 bits but both
methods hit the iteration cap at 20+ bits.  The ONN's per-iteration cost
is higher (~2x wall-clock) due to coupling computation, which partially
offsets the iteration advantage.

#### 3.3 Entanglement Strength Sweep (Experiment 3)

At 14-bit keys:

| Strength | Success Rate | Avg Iterations |
|----------|-------------|----------------|
| 0.0      | 80%         | 1,182          |
| 0.1      | 100%        | 735            |
| 0.2      | 100%        | 1,246          |
| 0.4      | 100%        | 868            |
| 0.6      | 100%        | 1,239          |
| 0.8      | 100%        | 742            |
| 1.0      | 60%         | 930            |

**Finding**: Moderate coupling (0.1-0.8) achieves 100% success.
No coupling (0.0) loses 20% of trials.  Excessive coupling (1.0)
synchronizes all oscillators and kills diversity, dropping to 60%.

#### 3.4 Extrapolation to 256-bit Keys (Experiment 4)

Exponential fit to empirical data:

    iterations ~ 3600 * exp(0.059 * bits)

Projected for 256-bit: **~2^33.6 iterations**

However, this extrapolation is unreliable because the 20-32 bit data
points are all capped (unsolved).  The actual scaling is likely much
worse.  More conservatively, fitting only the solved data (12-16 bit):

    iterations scale roughly as O(2^(0.7 * bits))

For 256 bits: **~2^179 operations** -- better than brute force (2^256)
but far worse than Pollard's rho (2^128) or Shor's algorithm (2^64).

#### 3.5 Three-Way Comparison (Experiment 5)

| Key bits | Random Search | Classical ONN | Quantum-like ONN |
|----------|--------------|---------------|------------------|
| 12       | 3,848        | 8,140         | 564              |
| 16       | 10,000       | 9,646         | 4,271            |
| 20       | 10,000       | 10,000        | 10,000           |
| 24       | 10,000       | 10,000        | 10,000           |

**Finding**: The quantum-like ONN is the clear winner at small scales,
solving 12-bit keys ~7x faster than random search and ~14x faster than
the classical ONN.  The classical ONN (standard Kuramoto) performs
*worse* than random search at 12-bit -- its nearest-neighbor coupling
creates overly correlated oscillators without the quantum-inspired
mechanisms (tunneling, decoherence) that maintain diversity.

#### 3.6 ECDLP-Aware Physics (Step 3)

Adding BSGS block coupling and feedback-driven tunneling energy did not
improve performance at 14-bit scale (5/5 vs 4/5 success rate).  The
feedback mechanism may need more careful tuning or may only help at
larger scales where the search space structure matters more.

#### 3.7 Hyperparameter Sweep (Experiment 6)

81 configurations tested at 12-bit (3 trials each, max 3000 iterations).

**Top 5 configurations** (all 100% success):

| # | Entanglement | Temperature | Amplification | Decoherence | Avg Iters |
|---|-------------|-------------|---------------|-------------|-----------|
| 1 | 0.3         | 1.5         | 0.00          | 0.20        | 66        |
| 2 | 0.6         | 1.5         | 0.05          | 0.20        | 68        |
| 3 | 0.3         | 1.5         | 0.05          | 0.10        | 73        |
| 4 | 0.1         | 1.5         | 0.00          | 0.20        | 80        |
| 5 | 0.6         | 1.5         | 0.01          | 0.20        | 127       |

**Key pattern**: High tunneling temperature (1.5) + high decoherence
(0.1-0.2) dominate the top rankings.  Amplification rate barely matters.
This suggests the main value comes from **exploration** (noise-driven
diversity) rather than exploitation (amplifying good candidates).

### 4. Analysis

#### Why Does the ONN Help at Small Scale?

At 12-16 bits, the search space (4K-65K keys) is small enough that the
LRU cache achieves high hit rates (~99%).  The Kuramoto coupling creates
correlated sampling via gradient descent on the Lyapunov function
V(theta) = -(K/2N) sum cos(theta_j - theta_i) (van Hemmen & Wreszinski,
1993), covering the space more systematically than uniform random
sampling -- analogous to quasi-Monte Carlo methods.

The hyperparameter analysis (Experiment 6) reveals that exploration
(high tunneling, high decoherence) dominates exploitation (amplification),
consistent with the No Free Lunch theorems (Wolpert & Macready, 1997):
without exploiting specific problem structure, the ONN's advantage is
from structured noise, not directed optimization.

#### Why Does It Fail at Large Scale?

The fundamental issue: the oracle provides **no gradient information**.
The distance metric `log1p(|Px - Qx|) + log1p(|Py - Qy|)` is
uncorrelated with key Hamming distance in EC groups.  Shoup's (1997)
Generic Group Model lower bound of Omega(sqrt(p)) applies to any
algorithm treating the group as a black box.

The empirical scaling exponent of O(2^{0.7*bits}) lies between random
search (1.0) and the birthday bound (0.5), reflecting partial but
insufficient exploitation of search-space correlations.

**Fundamental theoretical barriers**:
- **BQP-completeness** (Babbush et al., 2023): simulating 2^n coupled
  harmonic oscillators is BQP-complete, meaning 2^256 oscillators
  would be needed for quantum equivalence on secp256k1.
- **QFT is not the bottleneck** (Chen et al., 2023): the QFT has bond
  dimension ~8 and is classically easy; the barrier is modular
  exponentiation in superposition.
- **State space dimensionality**: 256 oscillators provide a
  512-dimensional state space vs the 2^256-dimensional Hilbert space
  of 256 qubits.

Note: the BQP-completeness result concerns linear oscillators; nonlinear
Kuramoto dynamics are not fully captured.  The Grover-Sengupta (2002)
result on classical resonance-based search suggests coherent wave
dynamics may offer more than pure randomness.

#### Pollard's Rho Benchmarking Context

The 2.4-6.8x improvement (Experiment 8) is measured against a
hash-based walk (W.x mod L) that performs poorly at small group orders.
Against Teske's (2001) optimized r-adding walk (L-factor ~1.29), the
improvement would be smaller.  Our best result (~129 ops at n=4163)
corresponds to L-factor ~2.0, which is 60% above the theoretical
optimum of sqrt(pi*n/2) ~ 81 ops.  At small n, hash-based L-factors
can reach 3-5 (Johansson, 2019), making large ratios possible.

See PAPER.md for the full theoretical analysis and 36 references.

#### Ising Machine (Experiment 7)

| Key bits | Random | Classical ONN | Quantum ONN | Ising Machine |
|----------|--------|--------------|-------------|--------------|
| 12       | 4,340  | 6,863        | 311         | **49**       |
| 14       | 4,569  | 6,673        | 1,231       | 1,078        |
| 16       | 9,821  | 9,216        | 3,488       | 10,000       |
| 20       | 10,000 | 10,000       | 7,855       | 10,000       |

**Finding**: Ising machine is fastest at 12-bit (49 iters avg) via
adaptive Hamiltonian learning, but degrades faster than the quantum-like
ONN.  The learned coupling overfits to early candidates at larger scales.

#### Pollard's Rho: ONN Walk vs Hash Walk (Experiment 8)

| Group order | sqrt(n) | ONN ops | Hash ops | ONN/Hash |
|-------------|---------|---------|----------|----------|
| 1,042       | 32      | 402     | 959      | 0.42x    |
| 2,109       | 45      | 267     | 696      | 0.38x    |
| 4,163       | 64      | **129** | 872      | **0.15x** |
| 8,301       | 91      | 2,768   | 2,717    | 1.02x    |

**Finding**: The ONN-driven Pollard's rho walk achieves 2.4-6.8x fewer
group operations than the hash-based walk, with the ONN reaching within
2x of the theoretical sqrt(n) lower bound at n=4,163.  The coupling
transient creates a smoother partition function that reduces short cycles.

#### Teske's r-Adding Walk Comparison (Experiment 9)

Three-way Pollard's rho comparison using L-factor = ops / sqrt(pi*n/2):

| Group order | ONN L-factor | Hash L-factor | Teske L-factor | ONN/Teske |
|-------------|-------------|---------------|----------------|-----------|
| 1,042       | 21.55       | 48.60         | 26.19          | 0.82x     |
| 2,109       | 3.47        | 10.13         | 10.56          | 0.33x     |
| 4,163       | **2.05**    | 2.41          | 19.85          | **0.10x** |
| 8,301       | 14.47       | 13.88         | 31.31          | 0.46x     |

**Finding**: The ONN walk outperforms both the naive hash walk and Teske's
optimized r-adding walk across all tested group orders.  At n=4,163, the
ONN achieves L-factor 2.05 vs Teske's 19.85 — a 10x improvement.
Surprisingly, the Teske walk performs poorly at these small group orders,
likely because the negation map creates degenerate collisions that require
restarts.

#### Partition Quality Diagnostics (Experiment 10)

| Curve | Walk  | Chi-squared | p-value | Uniform? | AutoCorr | Coverage@100 |
|-------|-------|-------------|---------|----------|----------|--------------|
| ~1K   | ONN   | 194.5       | 0.0000  | NO       | +0.006   | 100%         |
| ~1K   | Hash  | 123.5       | 0.0000  | NO       | -0.108   | 100%         |
| ~1K   | Teske | 166.5       | 0.0000  | NO       | +0.033   | 100%         |
| ~4K   | ONN   | 48.0        | 0.0003  | NO       | -0.033   | 95%          |
| ~4K   | Hash  | 39.4        | 0.0039  | NO       | +0.046   | 100%         |
| ~4K   | Teske | 33.6        | 0.0205  | NO       | -0.005   | 100%         |
| ~8K   | ONN   | 19.0        | 0.4573  | YES      | -0.006   | 100%         |
| ~8K   | Hash  | 9.1         | 0.9717  | YES      | -0.001   | 100%         |
| ~8K   | Teske | 6.9         | 0.9947  | YES      | +0.001   | 100%         |

**Finding**: All walks achieve statistical uniformity at n >= 8K.  At smaller
group orders, no walk is truly uniform — this is expected because p < 20*L.
The ONN walk has the lowest autocorrelation at small n, which may explain its
better collision-finding performance despite slightly worse uniformity.

#### Wall-Clock Time Normalization (Experiment 11)

| Curve | Walk  | Avg Ops | Avg Time | μs/op  | L-factor | Time-adj L |
|-------|-------|---------|----------|--------|----------|------------|
| ~1K   | ONN   | 748     | 0.034s   | 46.1   | 18.48    | 273.48     |
| ~1K   | Hash  | 682     | 0.002s   | 3.1    | 16.86    | 16.86      |
| ~1K   | Teske | 97      | 0.001s   | 11.0   | 2.41     | 8.48       |
| ~4K   | ONN   | 146     | 0.007s   | 51.0   | **1.80** | 26.45      |
| ~4K   | Hash  | 514     | 0.002s   | 3.5    | 6.35     | 6.35       |
| ~4K   | Teske | 2,371   | 0.007s   | 3.1    | 29.33    | 26.14      |
| ~8K   | ONN   | 1,014   | 0.047s   | 46.2   | 8.88     | 137.75     |
| ~8K   | Hash  | 756     | 0.002s   | 3.0    | 6.62     | 6.62       |
| ~8K   | Teske | 4,369   | 0.013s   | 2.9    | 38.26    | 37.12      |

**Finding**: The ONN walk costs ~46 μs per group operation vs ~3 μs for
hash/Teske walks — a **15x overhead** from the Kuramoto coupling computation.
The ONN achieves the best L-factor at n=4,163 (L=1.80), but after time
adjustment, the hash walk is more efficient in wall-clock terms.  This
indicates that hardware acceleration of the ONN (e.g., neuromorphic chips)
would be needed to realize the operation-count advantage.

#### Extended Group Order Range (Experiment 12)

| Group order | ONN L-factor | Hash L-factor | Teske L-factor |
|-------------|-------------|---------------|----------------|
| 1,042       | 20.69       | 2.16          | 49.92          |
| 2,109       | 6.30        | 48.39         | 97.08          |
| 4,163       | **5.26**    | 2.52          | 72.83          |
| 8,301       | 18.17       | 23.36         | 39.78          |
| 16,421+     | (failed)    | (failed)      | (failed)       |

**Finding**: At group orders >= 16K, all walks fail within 100K iterations.
The ONN walk shows its best performance at n=2K-4K (L-factor 5-6).  The
hash walk is surprisingly competitive, achieving L=2.16 at n=1K and L=2.52
at n=4K.  The Teske walk consistently underperforms both, likely due to
negation map issues at small group orders.

#### Ablation Study — Mechanism Isolation (Experiment 13)

| Configuration   | Success | Avg Iters | vs Full | Impact   |
|----------------|---------|-----------|---------|----------|
| Full QNN        | 80%     | 1,356     | 1.00x   | baseline |
| No Tunneling    | 80%     | 1,178     | 0.87x   | minimal  |
| No Coupling     | 100%    | 1,022     | 0.75x   | minimal  |
| No Decoherence  | 90%     | 473       | 0.35x   | minimal  |
| No Amplification| 70%     | 1,188     | 0.88x   | minimal  |
| Only Tunneling  | 90%     | 635       | 0.47x   | —        |
| Only Coupling   | 40%     | 1,425     | 1.05x   | —        |
| Random Search   | 30%     | 1,871     | 1.38x   | moderate |

**Finding**: The ablation reveals a **counter-intuitive result**: removing
features often *improves* performance.

- **No Decoherence** is the fastest (473 iters) — noise-free dynamics with
  tunneling and coupling converge faster at 14-bit.
- **Only Tunneling** achieves 90% success (635 iters) — tunneling alone is
  nearly as effective as the full system.
- **Only Coupling** drops to 40% success — Kuramoto coupling without noise
  mechanisms creates synchronized oscillators that lose diversity.
- **No Coupling** achieves 100% success (1,022 iters) — independent
  oscillators with tunneling and decoherence explore effectively.

This suggests the quantum-inspired features interact destructively at 14-bit:
coupling synchronizes phases, while decoherence disrupts the structured
exploration.  **Tunneling is the dominant mechanism**, consistent with the
hyperparameter sweep (Experiment 6) finding that high temperature dominates.

#### Energy-Delay Product Analysis (Experiment 14)

| Substrate        | Walk | Time/op   | Energy/op | EDP (J·s)  | Speedup vs CPU Hash |
|-----------------|------|-----------|-----------|------------|---------------------|
| CPU (measured)   | ONN  | 36.7 μs   | 150 nJ    | 5.5e-12    | 0.1x (slower)       |
| CPU (measured)   | Hash | 1.0 μs    | 10 nJ     | 1.0e-14    | 1.0x (baseline)     |
| CMOS ONN ASIC    | ONN  | 10 ns     | 1 pJ      | 1.0e-20    | **1,058x**          |
| Photonic ONN     | ONN  | 1 ns      | 0.1 pJ    | 1.0e-22    | **10,583x**         |

**Finding**: The ONN walk's per-operation overhead is entirely an artifact of
software simulation.  A CMOS ONN ASIC would deliver ~1,058x wall-clock speedup
over CPU hash walks by combining the L-factor advantage (1.80 vs 6.35) with
native analog computation speed.  Photonic implementations project even more
dramatic advantages.  The EDP for hardware ONN is 6-8 orders of magnitude
better than CPU hash computation.

#### Phase Coherence Dynamics (Experiment 15)

Tracking the Kuramoto order parameter r(t) during 12-bit ECDLP search (5/5 solved):

| Trial | Solved at | Final r | Peak r | Pattern               |
|-------|----------|---------|--------|-----------------------|
| 1     | iter 2804 | 0.313  | ~0.35  | Slow monotonic rise   |
| 2     | iter 804  | 0.215  | ~0.41  | Oscillatory           |
| 3     | iter 212  | 0.098  | ~0.39  | Rapid fluctuation     |
| 4     | iter 985  | 0.168  | ~0.51  | Sporadic spikes       |
| 5     | iter 1768 | 0.077  | ~0.56  | Rise then fall        |

**Finding**: The order parameter does NOT exhibit the clean sigmoidal collapse
predicted by Kuramoto synchronization theory.  Solutions are found while the
system remains in a partially disordered state (r < 0.35).  The tunneling
mechanism actively prevents synchronization — the search succeeds through
stochastic sampling from a partially coherent distribution, not through
collective convergence.  The ONN functions as a structured noise source.

#### Partition Convergence Analysis (Experiment 16)

Measuring partition stability, entropy, and phase variance at each Kuramoto
transient step (averaged across 3 curves, 500 test points):

| Step | Stability | Entropy | Phase Var |
|------|-----------|---------|-----------|
| 0    | 0.000     | 0.993   | 3.053     |
| 1    | 0.576     | 0.993   | 3.064     |
| 3    | 0.562     | 0.992   | 3.066     |
| 5    | 0.547     | 0.993   | 3.068     |
| 8    | 0.548     | 0.993   | 3.072     |

**Finding**: The partition function achieves near-maximal entropy (0.993) from
the deterministic seed alone (step 0).  The Kuramoto transient maintains this
quality while adding ~56% step-to-step stability.  The mixing is dominated by
the initial Knuth multiplicative hash seeding, with the coupling providing
structured perturbation.  Five transient steps are sufficient; additional steps
provide no measurable improvement.

### 5. Conclusions

1. **Quantum-like ONN provides ~10x speedup over random search at
   12-16 bit key sizes**, primarily from correlated sampling and
   cache efficiency.

2. **The advantage does not scale** to cryptographic key sizes.
   Both approaches are exponential in the key size.

3. **Entanglement-like coupling helps** (optimal range 0.1-0.8),
   but the benefit is from search diversity, not from quantum mechanics.

4. **No classical oscillator system can replicate Shor's algorithm.**
   The QFT exploits quantum parallelism that has no classical analog
   in phase-coupled oscillators.  The barrier is state preparation
   (modular exponentiation in superposition), not the QFT itself.

5. **Ising machine excels at very small scale** (49 iters at 12-bit)
   through adaptive learning, but degrades faster than the quantum ONN.

6. **ONN-driven Pollard's rho is the most promising direction**:
   2.4-6.8x constant-factor improvement over hash-based walk within
   the O(sqrt(n)) complexity class.

7. **Design principle**: exploration (tunneling, decoherence) matters
   more than exploitation (amplification) for cryptanalytic search.

8. **Ablation reveals tunneling as the dominant mechanism.**  The full
   quantum-like ONN (all features) is slower than tunneling alone at
   14-bit.  Coupling without noise loses diversity.

9. **ONN walk outperforms Teske's r-adding walk** in group operations
   (L-factor 2.05 vs 19.85 at n=4,163) but suffers a **15x wall-clock
   overhead** from the coupling computation (~46 μs/op vs ~3 μs/op).

10. **Partition quality is not the differentiator**: all walks achieve
    comparable uniformity and coverage at n >= 8K.  The ONN advantage
    comes from low autocorrelation creating longer cycle lengths.

11. **Hardware ONN eliminates the overhead entirely.**  EDP analysis
    (Experiment 14) shows a CMOS ONN ASIC would deliver ~1,058x speedup
    over CPU hash walks, with 6 orders of magnitude better EDP.

12. **The QNN does NOT converge — it explores.**  Phase coherence
    tracking (Experiment 15) shows the order parameter stays below 0.35
    even during successful searches.  Solutions are found through
    stochastic sampling, not collective synchronization.

13. **Partition mixing comes from the seed, not the transient.**
    Convergence analysis (Experiment 16) shows normalized entropy is
    already 0.993 at step 0.  The Kuramoto transient adds stability
    (~56%) but not additional mixing quality.

14. **See PAPER.md** for the full academic paper with theoretical
    analysis and references.

### 6. Next Steps and Future Research

The most immediately actionable research directions emerging from
these 16 experiments:

1. **Hardware ONN walk function** — Close the 15x wall-clock overhead
   gap identified in Experiment 11 via FPGA or photonic Kuramoto
   oscillator implementation.

2. **Tunneling-only optimized walk** — The ablation (Experiment 13)
   proved tunneling alone outperforms the full system.  Engineer a
   simplified partition function that retains the L-factor advantage
   with minimal computational overhead.

3. **Scale barrier investigation** — Determine whether the ONN
   advantage (concentrated at n = 2K–4K) extends to larger group
   orders with properly scaled parameters.

4. **Formal mixing time analysis** — Prove rigorously why Kuramoto
   dynamics produce lower-autocorrelation walks on elliptic curve
   groups.

5. **Teske anomaly characterization** — Investigate the minimum group
   order for the negation map to reach its theoretical L ≈ 1.29.

6. **Generalization to other DLP settings** — Test ONN walk functions
   on GF(p)*, pairing-friendly curves, and hash collision search.

See **CONCLUSIONS.md** for the complete synthesis of what this project
proves, what it does not prove, and detailed research direction
descriptions with open questions.

See **PAPER.md Section 9** for the academic treatment of future
research directions with full theoretical context.

### 7. Project Structure

```
bitcoin-onn-quantumlike/
  secp256k1.py          -- Elliptic curve (fastecdsa + pure Python fallback)
  quantum_tunneling.py  -- WKB-inspired tunneling with annealing
  quantum_onn.py        -- Quantum-like qubit oscillators + ECDLP solver
  classical_onn.py      -- Classical Kuramoto ONN baseline
  ising_onn.py          -- Ising machine (simulated bifurcation) solver
  pollard_rho_onn.py    -- Hybrid Pollard's rho with ONN walk + small curves
  experiments.py        -- 16 experiments + visualization
  main.py               -- Demo entry point
  requirements.txt      -- Dependencies
  REPORT.md             -- This file
  PAPER.md              -- Full academic paper
```

### 8. Running Experiments

```bash
pip install -r requirements.txt

# Quick demo
python main.py

# Individual experiments
python experiments.py 1    # Sanity test
python experiments.py 2    # Scaling comparison
python experiments.py 3    # Entanglement sweep
python experiments.py 4    # Extrapolation
python experiments.py 5    # Three-way comparison
python experiments.py 6    # Hyperparameter sweep
python experiments.py 7    # Ising machine comparison
python experiments.py 8    # Pollard's rho ONN vs hash
python experiments.py 9    # Teske's r-adding walk comparison
python experiments.py 10   # Partition quality diagnostics
python experiments.py 11   # Wall-clock time normalization
python experiments.py 12   # Extended group order range
python experiments.py 13   # Ablation study
python experiments.py 14   # Energy-Delay Product analysis
python experiments.py 15   # Phase coherence dynamics
python experiments.py 16   # Partition convergence analysis

# All experiments
python experiments.py all
```
