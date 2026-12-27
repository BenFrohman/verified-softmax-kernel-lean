import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Finset.Max

open scoped BigOperators

namespace VerifiedSoftmax

/-- Maximum entry of a nonempty finite real vector `x : Fin n → ℝ`. -/
noncomputable def vecMax {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) : ℝ :=
  Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ x

/-- Constant shift of a finite real vector by `c`. -/
def shiftVec {n : ℕ} (c : ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i + c

/-- Naive unshifted softmax normalizer `∑_i exp(x_i)`. -/
noncomputable def naiveDenom {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, Real.exp (x i)

/-- Naive unshifted softmax `exp(x_i) / ∑_j exp(x_j)`. -/
noncomputable def naiveSoftmax {n : ℕ} (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  Real.exp (x i) / naiveDenom x

/-- Max-shifted safe softmax normalizer `∑_i exp(x_i - max(x))`. -/
noncomputable def safeDenom {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, Real.exp (x i - vecMax hn x)

/-- Max-shifted safe softmax `exp(x_i - max(x)) / ∑_j exp(x_j - max(x))`. -/
noncomputable def safeSoftmax {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  Real.exp (x i - vecMax hn x) / safeDenom hn x

/-- Two-pass 1D attention output `∑_i safeSoftmax(s)_i * v_i`. -/
noncomputable def twoPassAttention {n : ℕ} (hn : 0 < n) (s v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, safeSoftmax hn s i * v i

/-- Milakov–Gimelshein (2018) online softmax reduction state `(m, d)`. -/
structure OnlineSoftmaxState where
  m : ℝ
  d : ℝ

namespace OnlineSoftmaxState

/-- Singleton online softmax state for one logit `x`. -/
def singleton (x : ℝ) : OnlineSoftmaxState :=
  ⟨x, 1⟩

/-- Associative block-merge operator for tiled online softmax reduction. -/
noncomputable def merge (a b : OnlineSoftmaxState) : OnlineSoftmaxState :=
  let m' := max a.m b.m
  ⟨m', a.d * Real.exp (a.m - m') + b.d * Real.exp (b.m - m')⟩

end OnlineSoftmaxState

/-- Maximum of a nonempty list represented as `(x, xs)`. -/
def listMax (x : ℝ) (xs : List ℝ) : ℝ :=
  xs.foldl max x

/-- Shifted exponential normalizer over a list relative to reference `m`. -/
noncomputable def listSafeDenom (m : ℝ) (l : List ℝ) : ℝ :=
  (l.map (fun y => Real.exp (y - m))).sum

/-- Exact two-pass softmax state `(max, ∑ exp(x_i - max))` for a nonempty list `(x, xs)`. -/
noncomputable def exactSoftmaxState (x : ℝ) (xs : List ℝ) : OnlineSoftmaxState :=
  ⟨listMax x xs, listSafeDenom (listMax x xs) (x :: xs)⟩

/-- Left-fold single-pass online softmax reduction matching the C++ loop. -/
noncomputable def onlineFoldL (x : ℝ) (xs : List ℝ) : OnlineSoftmaxState :=
  xs.foldl (fun st y => OnlineSoftmaxState.merge st (OnlineSoftmaxState.singleton y))
    (OnlineSoftmaxState.singleton x)

/-- FlashAttention-style tiled online attention state `(m, d, o)`. -/
structure OnlineAttentionState where
  m : ℝ
  d : ℝ
  o : ℝ

namespace OnlineAttentionState

/-- Singleton online attention state for one `(score, value)` pair. -/
def singleton (score value : ℝ) : OnlineAttentionState :=
  ⟨score, 1, value⟩

/-- Associative tile-merge operator for FlashAttention-style reduction. -/
noncomputable def merge (a b : OnlineAttentionState) : OnlineAttentionState :=
  let m' := max a.m b.m
  ⟨m',
   a.d * Real.exp (a.m - m') + b.d * Real.exp (b.m - m'),
   a.o * Real.exp (a.m - m') + b.o * Real.exp (b.m - m')⟩

/-- Normalized scalar attention output `o / d`. -/
noncomputable def output (st : OnlineAttentionState) : ℝ :=
  st.o / st.d

end OnlineAttentionState

/-- Shifted weighted value numerator `∑ exp(s_i - m) * v_i` over a list of `(score, value)` pairs. -/
noncomputable def listAttnNum (m : ℝ) (ps : List (ℝ × ℝ)) : ℝ :=
  (ps.map (fun q => Real.exp (q.1 - m) * q.2)).sum

/-- Exact two-pass attention state `(m, d, o)` for a nonempty list `(p, ps)`. -/
noncomputable def exactAttentionState (p : ℝ × ℝ) (ps : List (ℝ × ℝ)) : OnlineAttentionState :=
  let m := listMax p.1 (ps.map Prod.fst)
  ⟨m, listSafeDenom m (p.1 :: ps.map Prod.fst), listAttnNum m (p :: ps)⟩

/-- Left-fold single-pass online attention reduction matching the C++ loop. -/
noncomputable def onlineAttnFoldL (p : ℝ × ℝ) (ps : List (ℝ × ℝ)) : OnlineAttentionState :=
  ps.foldl (fun st q => OnlineAttentionState.merge st (OnlineAttentionState.singleton q.1 q.2))
    (OnlineAttentionState.singleton p.1 p.2)

end VerifiedSoftmax
