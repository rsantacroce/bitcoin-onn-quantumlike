# Quantum-Like Oscillatory Neural Networks for ECDLP

Can classical oscillator networks exhibiting quantum-like behavior provide
any computational advantage for the Elliptic Curve Discrete Logarithm
Problem (ECDLP) on Bitcoin's secp256k1 curve?

This project implements and benchmarks three oscillator-based architectures
against established baselines, measuring iteration counts, group operations,
and scaling behavior across 8 experiments.

## What We Are Trying to Show

The ECDLP -- given a public key Q = kG, find the private key k -- is the
hard problem that secures Bitcoin and most modern public-key cryptography.
Shor's quantum algorithm solves it in polynomial time using the Quantum
Fourier Transform (QFT). We ask: **can classical oscillator networks
capture any of that quantum advantage?**

We test three approaches:

1. **Quantum-like ONN**: Kuramoto-coupled oscillators with phase
   superposition, tunneling, decoherence, and amplitude amplification.
   Each oscillator represents one bit of the private key.

2. **Ising Machine**: Simulated bifurcation with adaptive Hamiltonian
   learning. Formulates ECDLP as combinatorial optimization and learns
   coupling structure from oracle feedback.

3. **ONN-driven Pollard's rho**: Replaces the hash-based partition
   function in Pollard's rho (the best known classical algorithm) with
   an oscillator-based nonlinear mixing function.

### Key Findings

| Approach | Best Result | Scales? |
|----------|------------|---------|
| Quantum-like ONN | 7-16x faster than random at 12-16 bit | No -- exponential |
| Ising Machine | 49 avg iterations at 12-bit (best of all) | No -- degrades fast |
| ONN Pollard's rho | **2.4-6.8x fewer group ops** than hash walk | Within O(sqrt(n)) |
| Theoretical limit | No classical system can replicate Shor's | Proven (BQP-completeness) |

The **fundamental barrier** is not the Fourier transform (the QFT itself
has low entanglement). It is the **state preparation**: Shor's algorithm
requires a superposition of 2^256 function evaluations simultaneously,
which needs exponential classical resources (Babbush et al., 2023).

ONNs provide genuine constant-factor improvements through correlated
sampling and structured noise, positioning them as valuable unconventional
computing substrates -- but not as a path to breaking cryptography.

## Project Structure

```
secp256k1.py          -- Elliptic curve arithmetic (fastecdsa + pure Python fallback)
quantum_tunneling.py  -- WKB-inspired tunneling with adaptive temperature annealing
quantum_onn.py        -- Quantum-like ONN solver (superposition, coupling, tunneling, amplification)
classical_onn.py      -- Classical Kuramoto ONN baseline (no quantum-inspired features)
ising_onn.py          -- Ising machine solver (simulated bifurcation, adaptive Hamiltonian)
pollard_rho_onn.py    -- Hybrid Pollard's rho with ONN walk + small-curve test framework
experiments.py        -- All 16 experiments with visualization and CLI
main.py               -- Quick demo (solves a single small key with dashboard plot)
requirements.txt      -- Python dependencies
REPORT.md             -- Technical report with all results
PAPER.md              -- Full academic paper with theoretical analysis and references
CONCLUSIONS.md        -- Conclusions, proofs, and future research directions
README.md             -- This file
```

## Installation

### Prerequisites

- Python 3.8 or later
- pip (Python package manager)
- A C compiler (required by fastecdsa for fast elliptic curve operations)

On macOS, the Xcode command-line tools provide the compiler:

```bash
xcode-select --install   # if not already installed
```

On Ubuntu/Debian:

```bash
sudo apt-get install python3-dev build-essential libgmp-dev
```

### Install Dependencies

```bash
# Clone the repository
git clone <repository-url>
cd bitcoin-onn-quantumlike

# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

The `requirements.txt` includes:

| Package | Purpose |
|---------|---------|
| numpy >= 1.21 | Array operations, linear algebra, random number generation |
| matplotlib >= 3.5 | Plotting experiment results and dashboards |
| scipy >= 1.7 | Scientific computing utilities |
| fastecdsa >= 2.3 | Fast C-based elliptic curve scalar multiplication (~15x vs pure Python) |

If fastecdsa fails to install (missing GMP library), the code falls back
to a pure Python implementation automatically. All experiments will still
work, just slower.

### Verify Installation

```bash
python3 -c "
from secp256k1 import Secp256k1
print(f'fastecdsa available: {Secp256k1.fast}')
_, pub = Secp256k1.generate_keypair(42)
print(f'42*G = ({hex(pub[0])[:16]}..., {hex(pub[1])[:16]}...)')
print('Installation OK')
"
```

Expected output:

```
fastecdsa available: True
42*G = (0x6e3783a35e458b8e..., 0x429271702e3e1e4b...)
Installation OK
```

## Running Experiments

### Quick Demo

```bash
python3 main.py
```

Solves a single 16-bit key using the quantum-like ONN, prints progress,
and generates `quantum_dashboard.png` -- a 6-panel visualization of the
solver state (phase distribution, entanglement matrix, entropy evolution,
probability amplitudes, phase space, and correlations).

### Individual Experiments

Each experiment can be run independently:

```bash
python3 experiments.py <number>
```

| # | Command | What It Measures | Time | Output |
|---|---------|-----------------|------|--------|
| 1 | `python3 experiments.py 1` | Sanity test: can the ONN solve 8 small keys? | ~30s | Console table |
| 2 | `python3 experiments.py 2` | Scaling: quantum ONN vs random search (12-32 bit) | ~2 min | `scaling_comparison.png` |
| 3 | `python3 experiments.py 3` | Entanglement strength sweep (0.0 to 1.0) | ~2 min | `entanglement_sweep.png` |
| 4 | `python3 experiments.py 4` | Extrapolation curve fit to 256-bit | ~3 min | `scaling_extrapolation.png` |
| 5 | `python3 experiments.py 5` | Three-way: random vs classical ONN vs quantum ONN | ~3 min | `three_way_comparison.png` |
| 6 | `python3 experiments.py 6` | Hyperparameter grid search (81 configs x 3 trials) | ~10 min | `hyperparam_heatmap.png` |
| 7 | `python3 experiments.py 7` | Four-way: adds Ising machine to the comparison | ~5 min | `ising_comparison.png` |
| 8 | `python3 experiments.py 8` | Pollard's rho: ONN walk vs hash walk on small curves | ~3 min | `pollard_rho_comparison.png` |
| 9 | `python3 experiments.py 9` | Three-way walk: ONN vs Hash vs Teske r-adding | ~5 min | `teske_comparison.png` |
| 10 | `python3 experiments.py 10` | Partition quality: chi-squared, autocorrelation, coverage | ~1 min | `partition_quality.png` |
| 11 | `python3 experiments.py 11` | Wall-clock time per group operation for each walk | ~3 min | `wallclock_comparison.png` |
| 12 | `python3 experiments.py 12` | Extended group order range (500 to 65K) | ~10 min | `extended_range.png` |
| 13 | `python3 experiments.py 13` | Ablation: disable each mechanism individually | ~5 min | `ablation_study.png` |
| 14 | `python3 experiments.py 14` | Energy-Delay Product: hardware viability analysis | ~1 min | `edp_analysis.png` |
| 15 | `python3 experiments.py 15` | Phase coherence: order parameter r(t) dynamics | ~5 min | `phase_coherence.png` |
| 16 | `python3 experiments.py 16` | Partition convergence: transient step analysis | ~1 min | `partition_convergence.png` |

### Run All Experiments

```bash
python3 experiments.py all
```

This runs experiments 1 through 16 sequentially. Total time: approximately
50-70 minutes depending on hardware.

### Interpreting Results

**Experiments 1-5** measure **iterations to solution** for the ONN-based
direct search. Lower is better. The iteration cap is 10,000 -- if a method
hits the cap, it failed to find the key.

**Experiment 6** produces a heatmap showing which hyperparameter combinations
achieve the highest success rate and lowest iteration count. The key insight:
high tunneling temperature + high decoherence >> amplification rate.

**Experiment 7** adds the Ising machine to the comparison. Look for the
Ising machine's extremely fast performance at 12-bit and its rapid
degradation at larger sizes.

**Experiment 8** measures **group operations** (elliptic curve point
additions), not iterations. This is the true metric for Pollard's rho
because it determines real-world performance. Compare ONN walk ops vs
hash walk ops, and both against sqrt(n) -- the theoretical lower bound.

**Experiment 9** adds Teske's optimized r-adding walk as the proper baseline.
Compare L-factors (ops / sqrt(pi*n/2)) for all three walk types. Lower
L-factor means better walk quality.

**Experiment 10** diagnoses *why* each walk performs as it does. Look for
chi-squared uniformity (is the partition balanced?), autocorrelation (are
consecutive steps correlated?), and coverage rate (how fast do we visit
all partitions?).

**Experiment 11** answers the practical question: does the ONN's operation
advantage survive after accounting for its computational overhead? Compare
the "time-adjusted L-factor" column.

**Experiment 12** extends the group order range to test whether the ONN
advantage persists at larger scales. Look for the L-factor trend.

**Experiment 13** is the most important diagnostic: it shows which
quantum-inspired mechanisms actually matter. Look for configurations where
disabling a feature *improves* performance -- that reveals destructive
interactions between mechanisms.

**Experiment 14** projects the real-world viability of ONN walks on hardware.
Compare the Energy-Delay Product (EDP) across CPU, CMOS ASIC, and photonic
substrates. The key insight: hardware ONN achieves 6-8 orders of magnitude
better EDP than CPU hash walks.

**Experiment 15** visualizes the search dynamics by tracking the Kuramoto
order parameter r(t). Successful vs failed trials show different coherence
patterns. The key insight: solutions are found WITHOUT full synchronization —
the system stays partially disordered.

**Experiment 16** validates the 5-step Kuramoto transient design. Compare
partition entropy and stability at each step to confirm the seed provides
initial mixing quality and the transient adds controlled perturbation.

### Generated Plots

All plots are saved as PNG files in the project root:

| File | Description |
|------|------------|
| `quantum_dashboard.png` | 6-panel solver state visualization |
| `scaling_comparison.png` | Log-scale iteration counts vs key size |
| `entanglement_sweep.png` | Success rate and iterations vs coupling strength |
| `scaling_extrapolation.png` | Exponential fit with 256-bit projection |
| `three_way_comparison.png` | Random vs classical ONN vs quantum ONN |
| `hyperparam_heatmap.png` | Grid search success rate heatmap |
| `ising_comparison.png` | Four-way comparison including Ising machine |
| `pollard_rho_comparison.png` | ONN walk vs hash walk group operations |
| `teske_comparison.png` | Three-way walk comparison with L-factors |
| `partition_quality.png` | Chi-squared, autocorrelation, and coverage diagnostics |
| `wallclock_comparison.png` | Per-operation cost and time-adjusted efficiency |
| `extended_range.png` | L-factor scaling across group orders 500-65K |
| `ablation_study.png` | Success rate and iterations per ablation config |
| `edp_analysis.png` | Energy-Delay Product comparison across substrates |
| `phase_coherence.png` | Order parameter r(t) trajectories during QNN search |
| `partition_convergence.png` | Stability, entropy, and phase variance per transient step |

## Reproducing Specific Measurements

### Measure ONN speedup over random search

```bash
python3 experiments.py 2
```

Look at the output table. The "ONN advantage" column shows the speedup
factor. At 12-bit you should see ~10x; at 16-bit ~16x; at 20+ bit
both methods hit the cap.

### Measure Pollard's rho walk quality

```bash
python3 experiments.py 8
```

The summary table shows average group operations for ONN walk vs hash
walk at each group order. The ONN/Hash ratio below 1.0 means ONN is
faster. The ONN/sqrt(n) column shows how close each method gets to the
theoretical optimum.

### Measure Ising machine performance

```bash
python3 experiments.py 7
```

The four-way table shows iterations for each method. The Ising machine
typically achieves the lowest count at 12-bit but degrades rapidly.

### Find optimal hyperparameters

```bash
python3 experiments.py 6
```

The top-5 table and heatmap show the best configurations. Key pattern:
tunneling_temperature=1.5 and decoherence_rate=0.2 appear in all top
results, while amplification_rate has minimal impact.

## Technical Notes

- **Oracle caching**: All ONN solvers share an LRU cache (64K entries)
  for scalar multiplication results, achieving ~99% hit rate at small
  key sizes. This is fair because it benefits all methods equally.

- **Stochastic results**: All experiments involve randomness. Results
  vary between runs. The reported numbers are averages over 3-50 trials
  per data point. For more stable numbers, increase the `trials` parameter
  in each experiment function.

- **fastecdsa fallback**: If fastecdsa is not installed, the code
  automatically falls back to pure Python elliptic curve arithmetic using
  a precomputed table of 2^i * G. This is ~15x slower but functionally
  identical.

- **Small curves for Pollard's rho**: Since Pollard's rho on secp256k1
  requires ~2^128 group operations, we test on small elliptic curves
  (group orders 1K-8K) where collisions are observable.

## Conclusions and Future Research

See `CONCLUSIONS.md` for a complete synthesis of:

- **What we proved**: ONN walk superiority, tunneling dominance, wall-clock overhead, Teske anomaly
- **What we did not prove**: No practical cryptographic impact, no scaling beyond 4K
- **Future research directions**: Hardware ONN, tunneling-only walk, scale barrier, lattice applications

## References

See `PAPER.md` for the full reference list. Key papers:

- Babbush et al. (2023) -- BQP-completeness of coupled oscillator simulation
- Johri et al. (2023) -- QFT has small entanglement (bond dimension ~8)
- Goto (2019) -- Simulated bifurcation for combinatorial optimization
- Pollard (1978) -- The rho algorithm for discrete logarithms

## License

Research/educational use. This code is not intended for, and cannot be
used for, attacking real cryptographic systems.
