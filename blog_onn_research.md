# I Spent Weeks Arguing With an AI About Whether Oscillators Could Break Bitcoin

*March 2026 — Roberto Santacroce Martins*

---

This started the way most of my side projects start: with a question I couldn't let go of, late at night, after the kids were asleep.

What if classical oscillators — simple things that swing back and forth, like pendulums connected by springs — could somehow mimic what quantum computers do? Specifically, could they crack the math that protects every Bitcoin wallet and every RSA key on the planet?

I'm a programmer. I'm not a physicist, not a cryptographer, not an academic. I'm a father of three living in Madrid who builds software for a living and reads too many papers at night. But I had a hunch, and more importantly, I had a collaborator that doesn't sleep.

## Why Claude Opus

Let me be direct about this: I used Claude Opus extensively throughout this entire research. Not as a text generator — as a thinking partner.

The process looked like this: I would speculate. I would say things like "what if Kuramoto coupling acts like entanglement?" or "could WKB tunneling let oscillators escape local minima the way quantum tunneling does?" And Claude would push back. Hard. It would point me to papers I hadn't read, identify flaws in my reasoning, suggest experiments to test assumptions, and — crucially — tell me when I was wrong.

We went deep. I mean *deep*. We discussed the Kuramoto model's Lyapunov structure, Shoup's generic group model lower bounds, BQP-completeness results, tensor network decompositions of the Quantum Fourier Transform. Claude helped me design ablation studies, structure the experimental methodology, write the mathematical proofs, and interpret results that surprised both of us.

This wasn't "AI-assisted writing." This was speculative research conducted through sustained, adversarial dialogue with a model that has genuine depth in mathematics, physics, and computer science. I brought the curiosity and the stubbornness. Claude brought the rigor and the breadth.

I want to be transparent about that because I think it matters. The question of what one person can accomplish with an AI collaborator is itself interesting, and pretending I did this alone would be dishonest.

## What We Actually Did

We produced two independent research papers, each tackling a different side of the same fundamental question.

### Paper 1: Can Oscillators Attack Bitcoin's Elliptic Curves?

We built three different oscillator network architectures and pointed them at secp256k1 — the specific elliptic curve that protects Bitcoin.

The short answer: **no, they can't break it.** But the long answer is much more interesting.

One of our architectures — an oscillator-driven version of Pollard's rho algorithm — achieved 2.4 to 6.8 times fewer group operations than the standard approach. That's a real, measured, reproducible improvement. It just doesn't scale to the point where it threatens anything. The security impact on a real 256-bit key is about 1.3 to 2.8 bits. Cryptographically, that's nothing.

The most surprising finding came from the ablation study. We had built this elaborate system with four quantum-inspired mechanisms working together. When we tested them individually, the system worked *better* with most of them turned off. Tunneling alone outperformed the full system. The mechanisms were destructively interfering with each other. Simpler beat complex.

We also accidentally found a bug in Teske's walk function from 2001 — a 25-year-old algorithm considered the gold standard. Its negation map causes degenerate collisions at small group orders that nobody had documented before.

Twenty experiments. Full ablation. Hardware projections for CMOS and photonic implementations. The whole thing.

### Paper 2: Can Oscillators Factor Numbers Like Shor's Algorithm?

Same fundamental question, different target. Shor's quantum algorithm can factor integers exponentially faster than any classical method — that's what threatens RSA. Could oscillators replicate any part of that?

**They cannot replicate the quantum speedup.** We put that statement in bold in the abstract because it's the most important finding.

We built an ONN-based period-finding subroutine (the core of Shor's algorithm) and tested it on composites from N=15 to N=25,217. It achieved 100% accuracy only for N up to 21 and degraded rapidly after that. The reason is fundamental: the encoding evaluates the modular exponentiation function sequentially for each oscillator, while Shor's algorithm evaluates it for all inputs simultaneously in a single quantum query. That's the whole gap. It's not a engineering problem — it's a physics boundary.

We also tested ONN-enhanced Pollard's rho for factoring (as opposed to the ECDLP version). Modest iteration-count improvements, identical asymptotic scaling. Exactly what theory predicts.

Six experiments, complete with DFT resolution analysis and scaling studies.

## What I Learned

The most valuable thing about this project isn't any specific result. It's the methodology.

I learned that you can take a speculative idea — "maybe oscillators behave like qubits?" — and through rigorous, systematic experimentation, map exactly where the analogy holds, where it breaks, and *why* it breaks. The answer to our main question was "no," and that "no" is probably the most useful part of the research.

I also learned something about working with AI on hard problems. Claude didn't just help me write faster. It changed what I was capable of attempting. The gap between "I wonder if..." and "here are 26 experiments with mathematical proofs" is enormous, and I could not have crossed it alone. Not because I'm not smart enough — because I don't have the breadth. Nobody does, individually, across cryptography, dynamical systems, quantum computing, and hardware design.

## The Papers

Both papers are complete, with full experimental results, proofs, and source code:

- **ECDLP Paper** (Oscillatory Neural Networks for Cryptanalytic Search) — 20 experiments across three architectures, ablation studies, hardware projections
- **Factoring Paper** (ONN Period-Finding and Integer Factoring) — 6 experiments evaluating classical analogs to Shor's algorithm

Download both here: *(links to Zenodo/arXiv/ePrint once published)*

All code is open source and reproducible: [github.com/rsantacroce/bitcoin-onn-quantumlike](https://github.com/rsantacroce/bitcoin-onn-quantumlike) *(update with your actual repo URL)*

## Now It's Your Turn

I'm publishing this because I want people to tear it apart.

Seriously. If you're a cryptographer, a physicist, someone who works with oscillator networks, or just someone who enjoys poking holes in research — I want to hear from you. The whole point of making this public is to find out what I got wrong.

- **Criticize it.** The methodology, the assumptions, the proofs, the experimental design — all of it is fair game.
- **Cite it.** If any of this is useful to your own work — the Teske anomaly, the ONN walk improvements, the negative results on quantum-like scaling — please use it.
- **Question it.** The most interesting outcome would be someone finding a way past the scaling barriers we identified. I don't think it's possible with classical oscillators, but I'd love to be wrong.

Open an issue on the repo, send a pull request, or reach out directly. This kind of work only gets better through honest scrutiny.

---

*Roberto Santacroce Martins — programmer, father of three, Madrid. I build things at [Santacroce](https://www.santacroce.es).*
