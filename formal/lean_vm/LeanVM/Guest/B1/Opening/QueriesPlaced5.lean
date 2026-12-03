/-
  LeanVM.Guest.B1.Opening.QueriesPlaced5

  A deeper iteration's honest valuation.
-/

module

public import LeanVM.Guest.B1.Opening.QueriesPlaced4

/-!
# A deeper iteration's valuation

`oqIter0F`: a deeper iteration's honest values (one query, its point `positions[x]` and its window
pointer `qptrs[x]`), from its query. `oqIter0_at`: its body holds statement by
statement, its tail's guard and arguments, its loads' pointers.
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value
open LeanVM.Protocol LeanVM.Protocol.KeccakHash LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

variable {rd : Reader}


/-- The tail's values of a deeper iteration: the term's pointer `terms·x` (non-final levels), the guard. -/
def oqIter0C (fin : ℕ) (x N terms : E) : List E :=
  (if fin = 1 then [] else [terms * x]) ++ oqGuardV x N

theorem oqG0_eq (s : Oq) : oqG0 s = oqC0 s + (if s.final = 1 then 0 else 1) := by
  unfold oqG0; split <;> rfl

theorem oqIter0C_guard (fin : ℕ) (x N terms : E) (o : ℕ) :
    (oqIter0C fin x N terms).getD ((if fin = 1 then 0 else 1) + o) 0 = (oqGuardV x N).getD o 0 := by
  unfold oqIter0C
  split
  · rw [List.nil_append, Nat.zero_add]
  · rw [List.getD_append_right _ _ _ _ (by simp)]
    simp

/-- **A deeper iteration's honest values**, from its arguments, its query and its window pointer. -/
def oqIter0F (s : Oq) (args : List E) (D : QD) (i : ℕ) : E :=
  let x := args.getD 0 0
  if i < 9 then args.getD i 0
  else if i = 9 then args.getD 2 0 * x
  else if i = 10 then D.x
  else if i = 11 then args.getD 3 0 * x
  else if i = 12 then D.bpv
  else if i < oqC0 s then D.val i
  else (oqIter0C s.final x (args.getD 1 0) (args.getD 8 0)).getD (i - oqC0 s) 0

/-- **A deeper iteration at its honest values.** -/
theorem oqIter0_at {s : Oq} (hs : s.RowShape) (hfin : s.FinOk) {cd j : ℕ}
    {N positions qptrs cap flags coefs hsp terms : E} {rounds : List FoldRound} {hsv : List E}
    {w : QW} {bp : E}
    (hok : (oqQD s cd 13 true 0 bp cap flags rounds hsv w).Ok rd coefs hsp)
    (hx : LoadHolds rd positions j (eOfNat w.1)) (hb : LoadHolds rd qptrs j bp)
    (hv : s.final ≠ 1 → LoadHolds rd terms j (oqResV s rounds w))
    {σ : Val} (hσ : ∀ i, σ (.n i) = oqIter0F s
      [gen ^ j, N, positions, qptrs, cap, flags, coefs, hsp, terms]
      (oqQD s cd 13 true 0 bp cap flags rounds hsv w) i) :
    oqLoopParams.map σ = [gen ^ j, N, positions, qptrs, cap, flags, coefs, hsp, terms] ∧
      BlockOkC anyCall rd σ (oqLoop0A s) ∧ (oqQD s cd 13 true 0 bp cap flags rounds hsv w).Hv σ ∧
      σ (.n 9) = positions * gen ^ j ∧ σ (.n 11) = qptrs * gen ^ j ∧ σ (.n 12) = bp ∧
      (s.final ≠ 1 → σ (.n (oqC0 s)) = terms * gen ^ j) ∧
      σ (.n (oqG0 s + 2)) = gen ^ j * gen + N ∧ σ (.n (oqG0 s + 4)) = gen ^ j * gen := by
  set D := oqQD s cd 13 true 0 bp cap flags rounds hsv w with hD
  set args : List E := [gen ^ j, N, positions, qptrs, cap, flags, coefs, hsp, terms] with hargs
  have hb' : D.b = 13 := rfl
  have he' : D.e = oqC0 s := rfl
  have i1 := D.b_le_ch
  have i2 := D.ch_lt_e
  have eP : ∀ i < 9, σ (.n i) = args.getD i 0 := fun i hi => by
    rw [hσ]; simp only [oqIter0F, hi, ↓reduceIte]
  have e9 : σ (.n 9) = positions * gen ^ j := by rw [hσ]; simp [oqIter0F, hargs]
  have e10 : σ (.n 10) = D.x := by rw [hσ]; simp [oqIter0F]
  have e11 : σ (.n 11) = qptrs * gen ^ j := by rw [hσ]; simp [oqIter0F, hargs]
  have e12 : σ (.n 12) = bp := by rw [hσ]; simp [oqIter0F, hD, oqQD]
  have eQ : D.Hv σ := fun i h1 h2 => by
    rw [hσ]
    simp only [oqIter0F, show ¬ i < 9 by omega, show i ≠ 9 by omega, show i ≠ 10 by omega,
      show i ≠ 11 by omega, show i ≠ 12 by omega, show i < oqC0 s by omega, ↓reduceIte]
  have eC : ∀ o, σ (.n (oqC0 s + o)) = (oqIter0C s.final (gen ^ j) N terms).getD o 0 := fun o => by
    rw [hσ]
    simp only [oqIter0F, show ¬ oqC0 s + o < 9 by omega, show oqC0 s + o ≠ 9 by omega,
      show oqC0 s + o ≠ 10 by omega, show oqC0 s + o ≠ 11 by omega, show oqC0 s + o ≠ 12 by omega,
      show ¬ oqC0 s + o < oqC0 s by omega, ↓reduceIte, Nat.add_sub_cancel_left]
    rfl
  have hp := D.pad_of_emit rfl eQ
  obtain ⟨hA, hres, -⟩ := D.query_complete (σ := σ) (x := .n 10) (bp := .n 12) (cap := .n oqCap)
    (flags := .n oqFlags) (coefs := .n oqCoefs) (hsp := .n oqHs) (C := anyCall) hs hfin
    (by rw [eP 6 (by omega), eP 7 (by omega)]; exact hok) eQ e10 hp.1 hp.2 e12
    (eP 4 (by omega)) (eP 5 (by omega))
  replace hres : s.final ≠ 1 → σ (.n (oqRes s 13 true)) = oqResV s rounds w := fun hf ↦ by
    simp only [oqResV, hf, ↓reduceIte]; exact hres hf
  have eG : ∀ o < 5, σ (.n (oqG0 s + o)) = (oqGuardV (gen ^ j) N).getD o 0 := fun o _ ↦ by
    rw [oqG0_eq, Nat.add_assoc, eC, oqIter0C_guard]
  obtain ⟨hG, eG2, eG4⟩ := oqGuardA_okC (rd := rd) (C := anyCall) (eP 0 (by omega))
    (eP 1 (by omega)) eG
  have eS : s.final ≠ 1 → σ (.n (oqC0 s)) = terms * gen ^ j := fun hf ↦ by
    have := eC 0
    rw [Nat.add_zero] at this
    rw [this]
    simp [oqIter0C, hf]
  refine ⟨?_, fun a ha => ?_, eQ, e9, e11, e12, eS, eG2, eG4⟩
  · simp only [oqLoopParams, List.map_cons, List.map_nil]
    rw [eP 0 (by omega), eP 1 (by omega), eP 2 (by omega), eP 3 (by omega), eP 4 (by omega),
      eP 5 (by omega), eP 6 (by omega), eP 7 (by omega), eP 8 (by omega)]
    rfl
  simp only [oqLoop0A, List.mem_append] at ha
  rcases ha with (((ha | ha) | ha) | ha)
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl
    · show σ (.n 9) = σ (.n oqPos) * σ (.n oqX)
      rw [e9, eP 2 (by omega), eP 0 (by omega)]; rfl
    · show LoadHolds rd (σ (.n 9)) 0 (σ (.n 10))
      rw [e9, e10, loadHolds_mul_gen_pow, Nat.add_zero]
      exact hx
    · show σ (.n 11) = σ (.n oqQp) * σ (.n oqX)
      rw [e11, eP 3 (by omega), eP 0 (by omega)]; rfl
    · show LoadHolds rd (σ (.n 11)) 0 (σ (.n 12))
      rw [e11, e12, loadHolds_mul_gen_pow, Nat.add_zero]
      exact hb
  · exact hA a ha
  · split at ha
    · simp at ha
    · rename_i hf
      have c0 := eS hf
      set c := oqC0 s with hc'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl
      · show σ (.n c) = σ (.n oqTerms) * σ (.n oqX)
        rw [c0, eP 8 (by omega), eP 0 (by omega)]; rfl
      · show LoadHolds rd (σ (.n c)) 0 (σ (.n (oqRes s 13 true)))
        rw [c0, hres hf, loadHolds_mul_gen_pow, Nat.add_zero]; exact hv hf
  · exact hG a ha

end
end LeanVM.Guest.B1
