import VerifiedSoftmax.Basic

open scoped BigOperators

namespace VerifiedSoftmax

/-! ### Section 1: Maximum, bounded exponents, and normalizer bounds -/

theorem vecMax_ge {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) :
    x i ≤ vecMax hn x :=
  Finset.le_sup' x (Finset.mem_univ i)

theorem vecMax_exists {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    ∃ i : Fin n, x i = vecMax hn x := by
  obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_sup' ⟨⟨0, hn⟩, Finset.mem_univ _⟩ x
  exact ⟨i, hi.symm⟩

theorem vecMax_shift {n : ℕ} (hn : 0 < n) (c : ℝ) (x : Fin n → ℝ) :
    vecMax hn (shiftVec c x) = vecMax hn x + c := by
  apply le_antisymm
  · refine Finset.sup'_le _ _ (fun i _ => ?_)
    unfold shiftVec; linarith [vecMax_ge hn x i]
  · obtain ⟨i, hi⟩ := vecMax_exists hn x
    rw [← hi]
    exact vecMax_ge hn (shiftVec c x) i

theorem exp_shifted_pos {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) :
    0 < Real.exp (x i - vecMax hn x) :=
  Real.exp_pos _

theorem exp_shifted_le_one {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) :
    Real.exp (x i - vecMax hn x) ≤ 1 := by
  rw [Real.exp_le_one_iff]
  linarith [vecMax_ge hn x i]

theorem safeDenom_ge_one {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    1 ≤ safeDenom hn x := by
  obtain ⟨i₀, hi₀⟩ := vecMax_exists hn x
  unfold safeDenom
  have hmem : i₀ ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ i₀
  have hterm : Real.exp (x i₀ - vecMax hn x) = 1 := by
    rw [hi₀, sub_self, Real.exp_zero]
  calc
    (1 : ℝ) = Real.exp (x i₀ - vecMax hn x) := hterm.symm
    _ ≤ ∑ i : Fin n, Real.exp (x i - vecMax hn x) :=
      Finset.single_le_sum (f := fun i => Real.exp (x i - vecMax hn x)) (fun i _ => le_of_lt (Real.exp_pos _)) hmem

theorem safeDenom_le_card {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    safeDenom hn x ≤ (n : ℝ) := by
  unfold safeDenom
  calc
    ∑ i : Fin n, Real.exp (x i - vecMax hn x)
      ≤ ∑ _i : Fin n, (1 : ℝ) := Finset.sum_le_sum (fun i _ => exp_shifted_le_one hn x i)
    _ = (n : ℝ) := by simp

theorem safeDenom_pos {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    0 < safeDenom hn x :=
  lt_of_lt_of_le zero_lt_one (safeDenom_ge_one hn x)

theorem naiveDenom_pos {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    0 < naiveDenom x := by
  unfold naiveDenom
  have hmem : (⟨0, hn⟩ : Fin n) ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ _
  exact lt_of_lt_of_le (Real.exp_pos (x ⟨0, hn⟩))
    (Finset.single_le_sum (fun i _ => le_of_lt (Real.exp_pos _)) hmem)

/-! ### Section 2: Exact equivalence with naive softmax, shift-invariance, and simplex invariants -/

theorem safeDenom_eq_mul_naiveDenom {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    safeDenom hn x = Real.exp (-vecMax hn x) * naiveDenom x := by
  unfold safeDenom naiveDenom
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← Real.exp_add]
  congr 1
  ring

theorem safeSoftmax_eq_naiveSoftmax {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) :
    safeSoftmax hn x i = naiveSoftmax x i := by
  unfold safeSoftmax naiveSoftmax
  rw [safeDenom_eq_mul_naiveDenom hn x]
  have hnum : Real.exp (x i - vecMax hn x) = Real.exp (-vecMax hn x) * Real.exp (x i) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [hnum, mul_div_mul_left _ _ (ne_of_gt (Real.exp_pos (-vecMax hn x)))]

theorem safeSoftmax_shift_invariant {n : ℕ} (hn : 0 < n) (c : ℝ) (x : Fin n → ℝ) (i : Fin n) :
    safeSoftmax hn (shiftVec c x) i = safeSoftmax hn x i := by
  unfold safeSoftmax safeDenom
  have hdiff : ∀ j : Fin n, shiftVec c x j - vecMax hn (shiftVec c x) = x j - vecMax hn x := by
    intro j
    rw [vecMax_shift hn c x]
    unfold shiftVec
    ring
  simp_rw [hdiff]

theorem safeSoftmax_pos {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) :
    0 < safeSoftmax hn x i :=
  div_pos (exp_shifted_pos hn x i) (safeDenom_pos hn x)

theorem safeSoftmax_le_one {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) :
    safeSoftmax hn x i ≤ 1 := by
  unfold safeSoftmax
  rw [div_le_one (safeDenom_pos hn x)]
  unfold safeDenom
  exact Finset.single_le_sum (f := fun j => Real.exp (x j - vecMax hn x)) (fun j _ => le_of_lt (Real.exp_pos _)) (Finset.mem_univ i)

theorem safeSoftmax_sum_eq_one {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    ∑ i : Fin n, safeSoftmax hn x i = 1 := by
  unfold safeSoftmax
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ (ne_of_gt (safeDenom_pos hn x))

theorem safeSoftmax_mono_iff {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i j : Fin n) :
    x i ≤ x j ↔ safeSoftmax hn x i ≤ safeSoftmax hn x j := by
  unfold safeSoftmax
  rw [div_le_div_iff_of_pos_right (safeDenom_pos hn x), Real.exp_le_exp]
  constructor <;> intro h <;> linarith

theorem safeSoftmax_argmax_preserved {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (i : Fin n) :
    (∀ j : Fin n, x j ≤ x i) ↔ (∀ j : Fin n, safeSoftmax hn x j ≤ safeSoftmax hn x i) := by
  constructor
  · intro h j
    exact (safeSoftmax_mono_iff hn x j i).mp (h j)
  · intro h j
    exact (safeSoftmax_mono_iff hn x j i).mpr (h j)

theorem safeSoftmax_uniform {n : ℕ} (hn : 0 < n) (c : ℝ) (i : Fin n) :
    safeSoftmax hn (fun _ => c) i = (n : ℝ)⁻¹ := by
  have hmax : vecMax hn (fun _ => c) = c := by
    apply le_antisymm
    · exact Finset.sup'_le _ _ (fun _ _ => le_refl c)
    · exact vecMax_ge hn (fun _ => c) ⟨0, hn⟩
  unfold safeSoftmax safeDenom
  simp [hmax]

theorem twoPassAttention_bounds {n : ℕ} (hn : 0 < n) (s v : Fin n → ℝ) (L U : ℝ)
    (hL : ∀ i, L ≤ v i) (hU : ∀ i, v i ≤ U) :
    L ≤ twoPassAttention hn s v ∧ twoPassAttention hn s v ≤ U := by
  unfold twoPassAttention
  constructor
  · calc
      L = (∑ i : Fin n, safeSoftmax hn s i) * L := by rw [safeSoftmax_sum_eq_one hn s, one_mul]
      _ = ∑ i : Fin n, safeSoftmax hn s i * L := by rw [Finset.sum_mul]
      _ ≤ ∑ i : Fin n, safeSoftmax hn s i * v i :=
        Finset.sum_le_sum (fun i _ =>
          mul_le_mul_of_nonneg_left (hL i) (le_of_lt (safeSoftmax_pos hn s i)))
  · calc
      ∑ i : Fin n, safeSoftmax hn s i * v i
        ≤ ∑ i : Fin n, safeSoftmax hn s i * U :=
          Finset.sum_le_sum (fun i _ =>
            mul_le_mul_of_nonneg_left (hU i) (le_of_lt (safeSoftmax_pos hn s i)))
      _ = (∑ i : Fin n, safeSoftmax hn s i) * U := by rw [Finset.sum_mul]
      _ = U := by rw [safeSoftmax_sum_eq_one hn s, one_mul]

/-! ### Section 3: Milakov–Gimelshein online softmax associativity & tiled equivalence -/

private lemma exp_rescale_mul (a b c : ℝ) :
    Real.exp (a - b) * Real.exp (b - c) = Real.exp (a - c) := by
  rw [← Real.exp_add]
  congr 1
  ring

theorem OnlineSoftmaxState.merge_comm (a b : OnlineSoftmaxState) :
    OnlineSoftmaxState.merge a b = OnlineSoftmaxState.merge b a := by
  unfold OnlineSoftmaxState.merge
  simp only [max_comm, add_comm]

theorem OnlineSoftmaxState.merge_assoc (a b c : OnlineSoftmaxState) :
    OnlineSoftmaxState.merge (OnlineSoftmaxState.merge a b) c =
      OnlineSoftmaxState.merge a (OnlineSoftmaxState.merge b c) := by
  unfold OnlineSoftmaxState.merge
  simp only [max_assoc]
  congr 1
  rw [add_mul, add_mul, mul_assoc, mul_assoc, mul_assoc, mul_assoc]
  rw [exp_rescale_mul, exp_rescale_mul, exp_rescale_mul, exp_rescale_mul]
  ring

private lemma foldl_max_eq (a b : ℝ) (xs : List ℝ) :
    xs.foldl max (max a b) = max a (xs.foldl max b) := by
  induction xs generalizing a b with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.foldl_cons]
    rw [max_assoc, ih]

private lemma listSafeDenom_rescale (m₁ m₂ : ℝ) (l : List ℝ) :
    listSafeDenom m₁ l * Real.exp (m₁ - m₂) = listSafeDenom m₂ l := by
  induction l with
  | nil => simp [listSafeDenom]
  | cons y ys ih =>
    simp only [listSafeDenom, List.map_cons, List.sum_cons] at ih ⊢
    rw [add_mul, exp_rescale_mul, ih]

private lemma listSafeDenom_append (m : ℝ) (l₁ l₂ : List ℝ) :
    listSafeDenom m (l₁ ++ l₂) = listSafeDenom m l₁ + listSafeDenom m l₂ := by
  simp [listSafeDenom, List.map_append, List.sum_append]

private lemma onlineFoldL_aux (st : OnlineSoftmaxState) (xs : List ℝ) :
    xs.foldl (fun acc y => OnlineSoftmaxState.merge acc (OnlineSoftmaxState.singleton y)) st =
      match xs with
      | [] => st
      | y :: ys => OnlineSoftmaxState.merge st (onlineFoldL y ys) := by
  induction xs generalizing st with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.foldl_cons, onlineFoldL]
    cases ys with
    | nil => rfl
    | cons z zs =>
      rw [ih (OnlineSoftmaxState.merge st (OnlineSoftmaxState.singleton y))]
      rw [ih (OnlineSoftmaxState.singleton y)]
      exact OnlineSoftmaxState.merge_assoc st (OnlineSoftmaxState.singleton y) (onlineFoldL z zs)

theorem onlineFoldL_append (x : ℝ) (xs : List ℝ) (y : ℝ) (ys : List ℝ) :
    onlineFoldL x (xs ++ (y :: ys)) =
      OnlineSoftmaxState.merge (onlineFoldL x xs) (onlineFoldL y ys) := by
  unfold onlineFoldL
  rw [List.foldl_append]
  exact onlineFoldL_aux _ (y :: ys)

theorem onlineFoldL_eq_exact (x : ℝ) (xs : List ℝ) :
    onlineFoldL x xs = exactSoftmaxState x xs := by
  induction xs generalizing x with
  | nil =>
    simp [onlineFoldL, exactSoftmaxState, OnlineSoftmaxState.singleton, listMax, listSafeDenom]
  | cons y ys ih =>
    have hstep : onlineFoldL x (y :: ys) =
        OnlineSoftmaxState.merge (OnlineSoftmaxState.singleton x) (onlineFoldL y ys) := by
      exact onlineFoldL_append x [] y ys
    rw [hstep, ih y]
    unfold exactSoftmaxState OnlineSoftmaxState.merge OnlineSoftmaxState.singleton listMax
    simp only [List.foldl_cons, one_mul]
    have hmax : ys.foldl max (max x y) = max x (ys.foldl max y) := foldl_max_eq x y ys
    rw [hmax]
    congr 1
    rw [listSafeDenom_rescale (ys.foldl max y) (max x (ys.foldl max y)) (y :: ys)]
    simp [listSafeDenom]

/-! ### Section 4: FlashAttention-style tiled online attention associativity & equivalence -/

theorem OnlineAttentionState.merge_comm (a b : OnlineAttentionState) :
    OnlineAttentionState.merge a b = OnlineAttentionState.merge b a := by
  unfold OnlineAttentionState.merge
  simp only [max_comm, add_comm]

theorem OnlineAttentionState.merge_assoc (a b c : OnlineAttentionState) :
    OnlineAttentionState.merge (OnlineAttentionState.merge a b) c =
      OnlineAttentionState.merge a (OnlineAttentionState.merge b c) := by
  unfold OnlineAttentionState.merge
  simp only [max_assoc]
  congr 1
  · rw [add_mul, add_mul, mul_assoc, mul_assoc, mul_assoc, mul_assoc]
    rw [exp_rescale_mul, exp_rescale_mul, exp_rescale_mul, exp_rescale_mul]
    ring
  · rw [add_mul, add_mul, mul_assoc, mul_assoc, mul_assoc, mul_assoc]
    rw [exp_rescale_mul, exp_rescale_mul, exp_rescale_mul, exp_rescale_mul]
    ring

private lemma listAttnNum_rescale (m₁ m₂ : ℝ) (ps : List (ℝ × ℝ)) :
    listAttnNum m₁ ps * Real.exp (m₁ - m₂) = listAttnNum m₂ ps := by
  induction ps with
  | nil => simp [listAttnNum]
  | cons q qs ih =>
    simp only [listAttnNum, List.map_cons, List.sum_cons] at ih ⊢
    rw [add_mul, ih]
    congr 1
    calc
      Real.exp (q.1 - m₁) * q.2 * Real.exp (m₁ - m₂)
        = (Real.exp (q.1 - m₁) * Real.exp (m₁ - m₂)) * q.2 := by ring
      _ = Real.exp (q.1 - m₂) * q.2 := by rw [exp_rescale_mul]

private lemma onlineAttnFoldL_aux (st : OnlineAttentionState) (ps : List (ℝ × ℝ)) :
    ps.foldl (fun acc q => OnlineAttentionState.merge acc (OnlineAttentionState.singleton q.1 q.2)) st =
      match ps with
      | [] => st
      | q :: qs => OnlineAttentionState.merge st (onlineAttnFoldL q qs) := by
  induction ps generalizing st with
  | nil => rfl
  | cons q qs ih =>
    simp only [List.foldl_cons, onlineAttnFoldL]
    cases qs with
    | nil => rfl
    | cons r rs =>
      rw [ih (OnlineAttentionState.merge st (OnlineAttentionState.singleton q.1 q.2))]
      rw [ih (OnlineAttentionState.singleton q.1 q.2)]
      exact OnlineAttentionState.merge_assoc st (OnlineAttentionState.singleton q.1 q.2) (onlineAttnFoldL r rs)

theorem onlineAttnFoldL_append (p : ℝ × ℝ) (ps : List (ℝ × ℝ)) (q : ℝ × ℝ) (qs : List (ℝ × ℝ)) :
    onlineAttnFoldL p (ps ++ (q :: qs)) =
      OnlineAttentionState.merge (onlineAttnFoldL p ps) (onlineAttnFoldL q qs) := by
  unfold onlineAttnFoldL
  rw [List.foldl_append]
  exact onlineAttnFoldL_aux _ (q :: qs)

theorem onlineAttnFoldL_eq_exact (p : ℝ × ℝ) (ps : List (ℝ × ℝ)) :
    onlineAttnFoldL p ps = exactAttentionState p ps := by
  induction ps generalizing p with
  | nil =>
    simp [onlineAttnFoldL, exactAttentionState, OnlineAttentionState.singleton,
      listMax, listSafeDenom, listAttnNum]
  | cons q qs ih =>
    have hstep : onlineAttnFoldL p (q :: qs) =
        OnlineAttentionState.merge (OnlineAttentionState.singleton p.1 p.2) (onlineAttnFoldL q qs) := by
      exact onlineAttnFoldL_append p [] q qs
    rw [hstep, ih q]
    unfold exactAttentionState OnlineAttentionState.merge OnlineAttentionState.singleton listMax
    simp only [List.map_cons, List.foldl_cons, one_mul]
    have hmax : (qs.map Prod.fst).foldl max (max p.1 q.1) = max p.1 ((qs.map Prod.fst).foldl max q.1) :=
      foldl_max_eq p.1 q.1 (qs.map Prod.fst)
    rw [hmax]
    congr 1
    · rw [listSafeDenom_rescale ((qs.map Prod.fst).foldl max q.1)
            (max p.1 ((qs.map Prod.fst).foldl max q.1)) (q.1 :: qs.map Prod.fst)]
      simp [listSafeDenom]
    · rw [listAttnNum_rescale ((qs.map Prod.fst).foldl max q.1)
            (max p.1 ((qs.map Prod.fst).foldl max q.1)) (q :: qs)]
      simp only [listAttnNum, List.map_cons, List.sum_cons]
      ring

private lemma list_sum_div (l : List ℝ) (d : ℝ) :
    l.sum / d = (l.map (fun x => x / d)).sum := by
  induction l with
  | nil => simp
  | cons a as ih =>
    simp only [List.sum_cons, List.map_cons, add_div, ih]

theorem onlineAttnFoldL_output_eq_weighted_sum (p : ℝ × ℝ) (ps : List (ℝ × ℝ)) :
    (onlineAttnFoldL p ps).output =
      ((p :: ps).map (fun q =>
        (Real.exp (q.1 - listMax p.1 (ps.map Prod.fst)) /
          listSafeDenom (listMax p.1 (ps.map Prod.fst)) (p.1 :: ps.map Prod.fst)) * q.2)).sum := by
  rw [onlineAttnFoldL_eq_exact]
  unfold OnlineAttentionState.output exactAttentionState listAttnNum
  dsimp only
  rw [list_sum_div, List.map_map]
  congr 1
  refine List.map_congr_left (fun q _ => ?_)
  dsimp only [Function.comp_apply]
  ring

end VerifiedSoftmax
