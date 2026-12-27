---
name: verified-softmax-kernel-lean
description: Build, test, and verify the C++17/CUDA online softmax and tiled attention kernel and its Lean 4 formal invariants.
---

# Verified Softmax & Tiled Attention Kernel Skill

Use this skill to compile, differentially test, and formally verify the online softmax and FlashAttention-style tiled reduction kernels in `BenFrohman/verified-softmax-kernel-lean`.

## Prerequisites
- Lean 4 toolchain (`elan`, pinned in `lean-toolchain`: `leanprover/lean4:v4.26.0`)
- `g++` with C++17 support (or `nvcc` for optional CUDA kernel compilation)
- Python 3.9+ (standard library only; zero external dependencies)

## Verification Workflow
1. **Lean 4 formal verification & Truth Gate:**
   ```bash
   lake exe cache get
   bash scripts/verify-lock.sh
   for mod in VerifiedSoftmax.Basic VerifiedSoftmax.Invariants VerifiedSoftmax.Semantics VerifiedSoftmax.AxiomAudit VerifiedSoftmax; do
     lake exe lean4checker "$mod"
   done
   ```
2. **C++17 kernel compilation & unit tests:**
   ```bash
   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Icpp/include cpp/tests/test_softmax.cpp -o test_softmax
   ./test_softmax
   ```
3. **Python 80-digit Decimal differential verification:**
   ```bash
   python3 -m unittest discover -s tests -v
   ```

## Safety & Secret Discipline
- All checks run completely offline once the Mathlib cache is fetched; zero API keys or environment secrets are required.
- Never claim IEEE-754 finite-precision rounding bounds are proved in Lean 4; Lean 4 certifies exact real-arithmetic invariants, while IEEE-754 behavior is empirically checked by the C++ and Python suites.
