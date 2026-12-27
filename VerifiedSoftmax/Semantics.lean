import VerifiedSoftmax.Invariants

open scoped BigOperators

namespace VerifiedSoftmax

/-- Formal claim assembled from the definitions and theorems of `VerifiedSoftmax`. -/
def formal_claim : Prop :=
  (∀ {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n),
    0 < Real.exp (x i - vecMax hn x) ∧
    Real.exp (x i - vecMax hn x) ≤ 1 ∧
    1 ≤ safeDenom hn x ∧
    safeDenom hn x ≤ (n : ℝ)) ∧
  (∀ {n : ℕ} (hn : 0 < n) (c : ℝ) (x : Fin n → ℝ) (i : Fin n),
    safeSoftmax hn x i = naiveSoftmax x i ∧
    safeSoftmax hn (shiftVec c x) i = safeSoftmax hn x i) ∧
  (∀ {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i j : Fin n),
    0 < safeSoftmax hn x i ∧
    safeSoftmax hn x i ≤ 1 ∧
    (∑ k : Fin n, safeSoftmax hn x k = 1) ∧
    (x i ≤ x j ↔ safeSoftmax hn x i ≤ safeSoftmax hn x j)) ∧
  ((∀ a b c : OnlineSoftmaxState,
      OnlineSoftmaxState.merge (OnlineSoftmaxState.merge a b) c =
        OnlineSoftmaxState.merge a (OnlineSoftmaxState.merge b c)) ∧
   (∀ a b : OnlineSoftmaxState,
      OnlineSoftmaxState.merge a b = OnlineSoftmaxState.merge b a) ∧
   (∀ x : ℝ, ∀ xs : List ℝ, onlineFoldL x xs = exactSoftmaxState x xs) ∧
   (∀ x : ℝ, ∀ xs : List ℝ, ∀ y : ℝ, ∀ ys : List ℝ,
      onlineFoldL x (xs ++ (y :: ys)) =
        OnlineSoftmaxState.merge (onlineFoldL x xs) (onlineFoldL y ys))) ∧
  ((∀ a b c : OnlineAttentionState,
      OnlineAttentionState.merge (OnlineAttentionState.merge a b) c =
        OnlineAttentionState.merge a (OnlineAttentionState.merge b c)) ∧
   (∀ a b : OnlineAttentionState,
      OnlineAttentionState.merge a b = OnlineAttentionState.merge b a) ∧
   (∀ p : ℝ × ℝ, ∀ ps : List (ℝ × ℝ), onlineAttnFoldL p ps = exactAttentionState p ps) ∧
   (∀ p : ℝ × ℝ, ∀ ps : List (ℝ × ℝ), ∀ q : ℝ × ℝ, ∀ qs : List (ℝ × ℝ),
      onlineAttnFoldL p (ps ++ (q :: qs)) =
        OnlineAttentionState.merge (onlineAttnFoldL p ps) (onlineAttnFoldL q qs)) ∧
   (∀ p : ℝ × ℝ, ∀ ps : List (ℝ × ℝ),
      (onlineAttnFoldL p ps).output =
        ((p :: ps).map (fun q =>
          (Real.exp (q.1 - listMax p.1 (ps.map Prod.fst)) /
            listSafeDenom (listMax p.1 (ps.map Prod.fst)) (p.1 :: ps.map Prod.fst)) * q.2)).sum) ∧
   (∀ {n : ℕ} (hn : 0 < n) (s v : Fin n → ℝ) (L U : ℝ),
      (∀ i, L ≤ v i) → (∀ i, v i ≤ U) →
      L ≤ twoPassAttention hn s v ∧ twoPassAttention hn s v ≤ U))

/--
Independent literal Lean transcription of Theorem 2.1 in `paper/main.tex`.

- Paper path: `paper/main.tex`
- Paper SHA-256: `bd806126f46b65c6d6a8928478302c72d281f02219a6bdfa661c05dcf2218972`
- Section: Section 2, Theorem 2.1 (Online Softmax and Tiled Attention Exactness)
- Verbatim English quote:
  "For every nonempty finite real vector x : Fin n -> R (n > 0), every constant shift c in R,
   every index i, j : Fin n, every nonempty logit list (x_0, xs) and split (y_0, ys), and
   every nonempty score-value list (p, ps) and split (q, qs):
   1. Bounded exponents and normalizer: 0 < exp(x_i - max(x)) <= 1 and 1 <= sum_k exp(x_k - max(x)) <= n.
   2. Exact equivalence and shift-invariance: max-shifted safe softmax equals naive softmax identically,
      and shifting every entry by c leaves every output probability unchanged.
   3. Simplex and monotonicity invariants: 0 < safeSoftmax(x)_i <= 1, sum_k safeSoftmax(x)_k = 1,
      and x_i <= x_j <-> safeSoftmax(x)_i <= safeSoftmax(x)_j.
   4. Online softmax associativity and tiled splitting: the Milakov--Gimelshein merge operator on (m, d)
      is associative and commutative, left-folding over (x_0, xs) equals the exact two-pass state
      (max, sum exp(x_k - max)), and concatenating tiles equals merging their independent states.
   5. FlashAttention-style tiled attention exactness: the tile-merge operator on (m, d, o) is
      associative and commutative, left-folding over (p, ps) equals the exact two-pass state,
      concatenating tiles equals merging their states, and the normalized output o/d equals the
      exact softmax-weighted sum of values, which lies within [L, U] whenever all values lie in [L, U]."
-/
def paper_claim : Prop :=
  (∀ (n : ℕ) (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n),
    let m := Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ x
    let d := ∑ k : Fin n, Real.exp (x k - m)
    0 < Real.exp (x i - m) ∧ Real.exp (x i - m) ≤ 1 ∧ 1 ≤ d ∧ d ≤ (n : ℝ)) ∧
  (∀ (n : ℕ) (hn : 0 < n) (c : ℝ) (x : Fin n → ℝ) (i : Fin n),
    let m := Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ x
    let ms := Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ (fun k => x k + c)
    (Real.exp (x i - m) / (∑ k : Fin n, Real.exp (x k - m)) =
      Real.exp (x i) / (∑ k : Fin n, Real.exp (x k))) ∧
    (Real.exp ((x i + c) - ms) / (∑ k : Fin n, Real.exp ((x k + c) - ms)) =
      Real.exp (x i - m) / (∑ k : Fin n, Real.exp (x k - m)))) ∧
  (∀ (n : ℕ) (hn : 0 < n) (x : Fin n → ℝ) (i j : Fin n),
    let m := Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ x
    let d := ∑ k : Fin n, Real.exp (x k - m)
    0 < Real.exp (x i - m) / d ∧
    Real.exp (x i - m) / d ≤ 1 ∧
    (∑ k : Fin n, Real.exp (x k - m) / d = 1) ∧
    (x i ≤ x j ↔ Real.exp (x i - m) / d ≤ Real.exp (x j - m) / d)) ∧
  ((∀ a b c : OnlineSoftmaxState,
      OnlineSoftmaxState.merge (OnlineSoftmaxState.merge a b) c =
        OnlineSoftmaxState.merge a (OnlineSoftmaxState.merge b c)) ∧
   (∀ a b : OnlineSoftmaxState,
      OnlineSoftmaxState.merge a b = OnlineSoftmaxState.merge b a) ∧
   (∀ x : ℝ, ∀ xs : List ℝ,
      let m := xs.foldl max x
      onlineFoldL x xs = ⟨m, ((x :: xs).map (fun y => Real.exp (y - m))).sum⟩) ∧
   (∀ x : ℝ, ∀ xs : List ℝ, ∀ y : ℝ, ∀ ys : List ℝ,
      onlineFoldL x (xs ++ (y :: ys)) =
        OnlineSoftmaxState.merge (onlineFoldL x xs) (onlineFoldL y ys))) ∧
  ((∀ a b c : OnlineAttentionState,
      OnlineAttentionState.merge (OnlineAttentionState.merge a b) c =
        OnlineAttentionState.merge a (OnlineAttentionState.merge b c)) ∧
   (∀ a b : OnlineAttentionState,
      OnlineAttentionState.merge a b = OnlineAttentionState.merge b a) ∧
   (∀ p : ℝ × ℝ, ∀ ps : List (ℝ × ℝ),
      let m := (ps.map Prod.fst).foldl max p.1
      onlineAttnFoldL p ps =
        ⟨m,
         ((p.1 :: ps.map Prod.fst).map (fun y => Real.exp (y - m))).sum,
         ((p :: ps).map (fun q => Real.exp (q.1 - m) * q.2)).sum⟩) ∧
   (∀ p : ℝ × ℝ, ∀ ps : List (ℝ × ℝ), ∀ q : ℝ × ℝ, ∀ qs : List (ℝ × ℝ),
      onlineAttnFoldL p (ps ++ (q :: qs)) =
        OnlineAttentionState.merge (onlineAttnFoldL p ps) (onlineAttnFoldL q qs)) ∧
   (∀ p : ℝ × ℝ, ∀ ps : List (ℝ × ℝ),
      let m := (ps.map Prod.fst).foldl max p.1
      let d := ((p.1 :: ps.map Prod.fst).map (fun y => Real.exp (y - m))).sum
      (onlineAttnFoldL p ps).o / (onlineAttnFoldL p ps).d =
        ((p :: ps).map (fun q => (Real.exp (q.1 - m) / d) * q.2)).sum) ∧
   (∀ (n : ℕ) (hn : 0 < n) (s v : Fin n → ℝ) (L U : ℝ),
      (∀ i, L ≤ v i) → (∀ i, v i ≤ U) →
      let m := Finset.univ.sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ s
      let d := ∑ k : Fin n, Real.exp (s k - m)
      L ≤ (∑ i : Fin n, (Real.exp (s i - m) / d) * v i) ∧
      (∑ i : Fin n, (Real.exp (s i - m) / d) * v i) ≤ U))

theorem intended_correspondence : formal_claim ↔ paper_claim := by
  constructor
  · intro ⟨h1, h2, h3, ⟨h4a, h4b, h4c, h4d⟩, ⟨h5a, h5b, h5c, h5d, h5e, h5f⟩⟩
    refine ⟨?_, ?_, ?_, ⟨h4a, h4b, ?_, h4d⟩, ⟨h5a, h5b, ?_, h5d, ?_, ?_⟩⟩
    · intro n hn x i
      exact h1 hn x i
    · intro n hn c x i
      exact h2 hn c x i
    · intro n hn x i j
      exact h3 hn x i j
    · intro x xs
      exact h4c x xs
    · intro p ps
      exact h5c p ps
    · intro p ps
      exact h5e p ps
    · intro n hn s v L U hL hU
      exact h5f hn s v L U hL hU
  · intro ⟨h1, h2, h3, ⟨h4a, h4b, h4c, h4d⟩, ⟨h5a, h5b, h5c, h5d, h5e, h5f⟩⟩
    refine ⟨?_, ?_, ?_, ⟨h4a, h4b, ?_, h4d⟩, ⟨h5a, h5b, ?_, h5d, ?_, ?_⟩⟩
    · intro n hn x i
      exact h1 n hn x i
    · intro n hn c x i
      exact h2 n hn c x i
    · intro n hn x i j
      exact h3 n hn x i j
    · intro x xs
      exact h4c x xs
    · intro p ps
      exact h5c p ps
    · intro p ps
      exact h5e p ps
    · intro n hn s v L U hL hU
      exact h5f n hn s v L U hL hU

theorem certified_formal_claim : formal_claim := by
  refine ⟨?_, ?_, ?_, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_, ?_, ?_⟩⟩
  · intro n hn x i
    exact ⟨exp_shifted_pos hn x i, exp_shifted_le_one hn x i,
           safeDenom_ge_one hn x, safeDenom_le_card hn x⟩
  · intro n hn c x i
    exact ⟨safeSoftmax_eq_naiveSoftmax hn x i, safeSoftmax_shift_invariant hn c x i⟩
  · intro n hn x i j
    exact ⟨safeSoftmax_pos hn x i, safeSoftmax_le_one hn x i,
           safeSoftmax_sum_eq_one hn x, safeSoftmax_mono_iff hn x i j⟩
  · exact OnlineSoftmaxState.merge_assoc
  · exact OnlineSoftmaxState.merge_comm
  · exact onlineFoldL_eq_exact
  · exact onlineFoldL_append
  · exact OnlineAttentionState.merge_assoc
  · exact OnlineAttentionState.merge_comm
  · exact onlineAttnFoldL_eq_exact
  · exact onlineAttnFoldL_append
  · exact onlineAttnFoldL_output_eq_weighted_sum
  · intro n hn s v L U hL hU
    exact twoPassAttention_bounds hn s v L U hL hU

theorem certified_paper_claim : paper_claim :=
  intended_correspondence.mp certified_formal_claim

end VerifiedSoftmax
