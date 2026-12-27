# Truth Gate — Semantics Lock

This repository enforces a strict Lean 4 Semantics Lock (`VerifiedSoftmax/Semantics.lean` + `truth-gate.lock.json`).

## Rules
1. `paper_claim` in `VerifiedSoftmax/Semantics.lean` is an independent, literal Lean transcription of Theorem 2.1 in `paper/main.tex`. It never references or aliases `formal_claim`.
2. `intended_correspondence : formal_claim ↔ paper_claim` is proved with explicit reasoning (never `Iff.rfl` or `rfl`).
3. Every Lean file in this repository compiles under `leanprover/lean4:v4.26.0` with Mathlib `v4.26.0`, zero `sorry`, zero `admit`, zero `native_decide`, zero custom `axiom`, and only standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
4. `truth-gate.lock.json` records the SHA-256 hashes of `formal_claim`, `paper_claim`, and `paper/main.tex`, plus the pinned Lean toolchain and lock status (`locked`).
5. `bash scripts/verify-lock.sh` and `.github/workflows/truth-gate.yml` must pass green on every push and pull request to `main`.
