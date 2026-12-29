# Verified Online Softmax and Tiled Attention Reduction Kernels (Lean 4 + C++17/CUDA)

[![Lean CI](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/lean-ci.yml/badge.svg)](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/lean-ci.yml)
[![Truth Gate](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/truth-gate.yml/badge.svg)](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/truth-gate.yml)
[![C++ and Python CI](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/cpp-python-ci.yml/badge.svg)](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/cpp-python-ci.yml)
[![Citation check](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/citation-check.yml/badge.svg)](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/citation-check.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25735342.svg)](https://doi.org/10.5281/zenodo.25735342)
[![Kernel certificate](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/workflows/kernel-certificate.yml/badge.svg)](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/runs/52432201905)

A self-contained C++17 and CUDA-compatible header-only implementation of numerically stable max-shifted safe softmax, Milakov--Gimelshein single-pass online softmax, and FlashAttention-style tiled attention reduction, backed by 31 machine-checked Lean 4 theorems (`leanprover/lean4:v4.26.0`, Mathlib `v4.26.0`, zero `sorry`, standard axioms only, and full `lean4checker` kernel replay).

All Lean 4 theorems certify exact real-arithmetic invariants over `ℝ`. Finite-precision IEEE-754 `float` and `double` behavior in the C++17/CUDA kernel is validated empirically via 106 C++17 assertions and 241 Python 80-digit `Decimal` differential runs (including adversarial overflow regimes at `±1000` in `fp64` and `±90` in `fp32`).

## Repository Layout

```
.
├── VerifiedSoftmax.lean              # Root Lean 4 library module
├── VerifiedSoftmax/
│   ├── Basic.lean                    # Softmax, online (m, d), and tiled attention (m, d, o) definitions
│   ├── Invariants.lean               # 28 core Lean 4 theorems (exactness, simplex, associativity, tiling)
│   ├── Semantics.lean                # Truth Gate Semantics Lock (formal_claim <-> paper_claim)
│   └── AxiomAudit.lean               # #print axioms audit across all 31 exported theorems
├── cpp/
│   ├── include/verified_softmax.hpp  # Single-header C++17 / CUDA (__host__ __device__) kernel
│   ├── src/softmax_cli.cpp           # Host CLI for differential verification
│   └── tests/test_softmax.cpp        # 106-assertion C++17 unit test suite
├── python/verify_differential.py     # 80-digit Python Decimal differential verifier
├── tests/test_differential.py        # Automated unittest suite
├── paper/
│   ├── main.tex                      # LaTeX preprint (Theorem 2.1 locked to Semantics.lean)
│   └── references.bib                # Verified scholarly bibliography
├── scripts/
│   ├── verify_truth_gate.py          # Truth Gate & axiom-log verifier
│   ├── verify-lock.sh                # Full local Truth Gate + build + axiom check
│   └── citation_check.py             # CITATION.cff and bibliography check
├── examples/sample_logits.json       # Adversarial overflow example vector
├── skill/SKILL.md                    # Drop-in reusable verification skill
├── truth-gate.lock.json              # Locked SHA-256 hashes for Semantics.lean and paper/main.tex
├── TRUTH_GATE.md                     # Semantics Lock governance rules
└── .github/workflows/                # Lean CI, Truth Gate, C++/Python CI, and Citation check
```

## Quick Start & Verification

### 1. Lean 4 Build, Axiom Audit, and `lean4checker` Replay
```bash
lake exe cache get
bash scripts/verify-lock.sh
for mod in VerifiedSoftmax.Basic VerifiedSoftmax.Invariants VerifiedSoftmax.Semantics VerifiedSoftmax.AxiomAudit VerifiedSoftmax; do
  lake exe lean4checker "$mod"
done
```

### 2. C++17 Kernel Build & Unit Tests
```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Icpp/include cpp/tests/test_softmax.cpp -o test_softmax
./test_softmax
```

### 3. Python 80-Digit Decimal Differential Suite
```bash
python3 -m unittest discover -s tests -v
```

## Verified Invariants Summary

| Domain | Lean 4 Theorem(s) | Status |
| :--- | :--- | :--- |
| Bounded shifted exponents ($0 < e^{x_i - m} \le 1$) | `exp_shifted_pos`, `exp_shifted_le_one` | Proved |
| Normalizer bounds ($1 \le d \le n$) | `safeDenom_ge_one`, `safeDenom_le_card` | Proved |
| Naive equivalence & shift-invariance | `safeSoftmax_eq_naiveSoftmax`, `safeSoftmax_shift_invariant` | Proved |
| Simplex & monotonicity / argmax | `safeSoftmax_pos`, `safeSoftmax_le_one`, `safeSoftmax_sum_eq_one`, `safeSoftmax_mono_iff`, `safeSoftmax_argmax_preserved` | Proved |
| Online softmax merge associativity & tiling | `OnlineSoftmaxState.merge_assoc`, `onlineFoldL_eq_exact`, `onlineFoldL_append` | Proved |
| Tiled attention merge & weighted-sum exactness | `OnlineAttentionState.merge_assoc`, `onlineAttnFoldL_eq_exact`, `onlineAttnFoldL_append`, `onlineAttnFoldL_output_eq_weighted_sum` | Proved |
| Attention convex output bounds | `twoPassAttention_bounds` | Proved |
| Truth Gate correspondence | `intended_correspondence`, `certified_formal_claim`, `certified_paper_claim` | Locked & Proved |

## Citation

If you use this software, kernel header, or Lean 4 formalization, please cite it using [`CITATION.cff`](CITATION.cff) or the BibTeX entry below.

- **Zenodo DOI:** [10.5281/zenodo.25735342](https://doi.org/10.5281/zenodo.25735342) (version 1.0.1, December 28, 2026). Concept DOI: [10.5281/zenodo.25689150](https://doi.org/10.5281/zenodo.25689150).
- **Machine-checked kernel certificate:** [GitHub Actions run 52432201905](https://github.com/BenFrohman/verified-softmax-kernel-lean/actions/runs/52432201905), artifact `kernel-certificate`, on commit `ba5f18a8efafe87ec92345887ef26d0685e56464`: 48 theorems, 0 `sorry`, axioms within `propext`, `Classical.choice`, `Quot.sound`, stock `lean4checker` replay, replay-coverage gate 5 of 5 source modules replayed (PASS).
- **Author:** Benjamin Stanley Frohman (ORCID: [0009-0006-7068-3718](https://orcid.org/0009-0006-7068-3718))

```bibtex
@software{frohman2026verified_softmax_kernel_lean,
  author  = {Frohman, Benjamin Stanley},
  title   = {Verified Online Softmax and Tiled Attention Reduction Kernels: Lean 4 Formal Invariants and C++17/CUDA Implementation},
  year    = {2026},
  version = {1.0.1},
  license = {Apache-2.0},
  url     = {https://github.com/BenFrohman/verified-softmax-kernel-lean},
  doi     = {10.5281/zenodo.25735342},
  note    = {Concept DOI: 10.5281/zenodo.25689150}
}
```

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
