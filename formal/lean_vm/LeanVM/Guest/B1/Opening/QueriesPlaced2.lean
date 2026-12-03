/-
  LeanVM.Guest.B1.Opening.QueriesPlaced2

  The pointers an honest query loads through, and a level-0 iteration's honest valuation.
-/

module

public import LeanVM.Guest.B1.Opening.QueriesComplete4
public import LeanVM.Guest.B1.Opening.QueriesPlaced1

/-!
# Pointers of an honest query; an iteration's valuation

`QD.ptr_flag`, `QD.ptr_cap`: at the honest values a query loads its flag through `flags·g^Q` and
its cap leaf through `cap·g^(4Q + 2b_pd)` (`Q = q / 2^(pd+1)`).

`oqQD`: the honest query from `b` of a witness `(q, row, sibs)` below a cap of depth `cd`;
`oqResV`: its result, its fold or (final level) `0`. `oqGuardA_okC`: a loop's guard at its honest
values (`oqGuardV`).

`oqIter1F`: a level-0 iteration's honest values, from its queries and their window pointers. `oqIter1_at`: its body holds statement by statement (`BlockOkC`, any call), its
tail's guard and arguments, its loads' pointers.
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value
open LeanVM.Protocol LeanVM.Protocol.KeccakHash LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

namespace QD

variable (d : QD) {σ : Val}

theorem cq_lt_e (o : ℕ) (ho : o < 9) : d.b ≤ oqCq d.s d.ch + o ∧ oqCq d.s d.ch + o < d.e := by
  have h1 := d.b_le_ch
  have h2 := d.fo_le_v
  have h3 := d.v_lt_e
  have h4 : d.ch ≤ oqCq d.s d.ch := by rw [oqCq, oqWk_eq]; omega
  have h5 : d.fo = oqCq d.s d.ch + 9 := rfl
  omega

/-- The flag a query loads through: `flags·g^Q`. -/
theorem ptr_flag (hv : d.Hv σ) :
    σ (.n (oqCq d.s d.ch + 2)) = d.flagsv * gen ^ (d.q / 2 ^ (d.s.pd + 1)) := by
  obtain ⟨h1, h2⟩ := d.cq_lt_e 2 (by omega)
  rw [hv _ h1 h2, d.val_cap (by omega)]
  rfl

/-- The cap leaf a query loads through: `cap·g^(4Q + 2b_pd)`. -/
theorem ptr_cap (hv : d.Hv σ) :
    σ (.n (oqCq d.s d.ch + 8)) = d.capv * gen ^ (4 * (d.q / 2 ^ (d.s.pd + 1)) +
      (if d.q.testBit d.s.pd then 2 else 0)) := by
  obtain ⟨h1, h2⟩ := d.cq_lt_e 8 (by omega)
  rw [hv _ h1 h2, d.val_cap (by omega)]
  simp only [WD.capV, WD.qV, WD.wbV, List.getD_cons_succ, List.getD_cons_zero]
  show d.capv * (gen ^ (d.q / 2 ^ (d.s.pd + 1)) * gen ^ (d.q / 2 ^ (d.s.pd + 1))) *
    (gen ^ (d.q / 2 ^ (d.s.pd + 1)) * gen ^ (d.q / 2 ^ (d.s.pd + 1))) *
    (gen ^ (if d.q.testBit d.s.pd then 1 else 0) * gen ^ (if d.q.testBit d.s.pd then 1 else 0)) = _
  split <;> ring

end QD

/-- The call relation asking nothing of a call. -/
def anyCall : CallRel := fun _ _ _ ↦ True

/-- **The honest query from `b`** of the witness `w = (q, row, sibs)` below a cap of depth `cd`,
its window pointer `bp`. -/
def oqQD (s : Oq) (cd b : ℕ) (emit : Bool) (pr : ℕ) (bp cap flags : E) (rounds : List FoldRound)
    (hsv : List E) (w : QW) : QD :=
  ⟨s, cd, b, emit, pr, w.2.1, w.1, w.2.2, bp, cap, flags, rounds, hsv⟩

/-- A query's result: its fold, or `0` at the final level. -/
def oqResV (s : Oq) (rounds : List FoldRound) (w : QW) : E :=
  if s.final = 1 then 0 else qwFold s.base rounds w

/-- A loop's guard values: `2`, `x·2`, `x·2 + N`, `2`, `x·2`. -/
def oqGuardV (x N : E) : List E := [word 2 0, x * word 2 0, x * word 2 0 + N, word 2 0, x * word 2 0]

variable {rd : Reader}

/-- **A loop's guard at its honest values.** -/
theorem oqGuardA_okC {C : CallRel} {σ : Val} {g : ℕ} {x N : E} (h0 : σ (.n oqX) = x)
    (h1 : σ (.n oqN) = N) (hg : ∀ o < 5, σ (.n (g + o)) = (oqGuardV x N).getD o 0) :
    BlockOkC C rd σ (oqGuardA g) ∧ σ (.n (g + 2)) = x * gen + N ∧ σ (.n (g + 4)) = x * gen := by
  have g0 : σ (.n g) = word 2 0 := hg 0 (by omega)
  have g1 : σ (.n (g + 1)) = x * word 2 0 := hg 1 (by omega)
  have g2 : σ (.n (g + 2)) = x * word 2 0 + N := hg 2 (by omega)
  have g3 : σ (.n (g + 3)) = word 2 0 := hg 3 (by omega)
  have g4 : σ (.n (g + 4)) = x * word 2 0 := hg 4 (by omega)
  refine ⟨fun a ha ↦ ?_, by rw [g2, word_gen], by rw [g4, word_gen]⟩
  simp only [oqGuardA, List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl | rfl | rfl
  · exact g0
  · show σ (.n (g + 1)) = σ (.n oqX) * σ (.n g)
    rw [g1, h0, g0]
  · show σ (.n (g + 2)) = σ (.n (g + 1)) + σ (.n oqN)
    rw [g2, g1, h1]
  · exact g3
  · show σ (.n (g + 4)) = σ (.n oqX) * σ (.n (g + 3))
    rw [g4, h0, g3]

/-! ## A level-0 iteration -/

/-- The tail's values of a level-0 iteration: the terms' pointer `terms·x²` (non-final levels), the guard. -/
def oqIter1C (fin : ℕ) (x N terms : E) : List E :=
  (if fin = 1 then [] else [terms * (x * x)]) ++ oqGuardV x N

theorem oqG1_eq (s : Oq) : oqG1 s = oqC1 s + (if s.final = 1 then 0 else 1) := by
  unfold oqG1; split <;> rfl

theorem oqIter1C_guard (fin : ℕ) (x N terms : E) (o : ℕ) :
    (oqIter1C fin x N terms).getD ((if fin = 1 then 0 else 1) + o) 0 = (oqGuardV x N).getD o 0 := by
  unfold oqIter1C
  split
  · rw [List.nil_append, Nat.zero_add]
  · rw [List.getD_append_right _ _ _ _ (by simp)]
    simp

/-- **A level-0 iteration's honest values**, from its arguments, its queries and their window
pointers. -/
def oqIter1F (s : Oq) (args : List E) (D1 D2 : QD) (i : ℕ) : E :=
  let x := args.getD 0 0
  if i < 9 then args.getD i 0
  else if i = 9 then x * x
  else if i = 10 then args.getD 2 0 * (x * x)
  else if i = 11 then args.getD 3 0 * (x * x)
  else if i = 12 then D1.x
  else if i = 13 then D1.bpv
  else if i < oqE1 s then D1.val i
  else if i = oqE1 s then D2.x
  else if i = oqE1 s + 1 then D2.bpv
  else if i < oqC1 s then D2.val i
  else (oqIter1C s.final x (args.getD 1 0) (args.getD 8 0)).getD (i - oqC1 s) 0

/-- **A level-0 iteration at its honest values**: at a valuation holding `oqIter1F` (its queries
`D1` at `14`, emitting the padding run, and `D2` after it), its body holds statement by statement,
its parameters are its arguments, and its tail's guard and arguments, its loads' pointers. -/
theorem oqIter1_at {s : Oq} (hs : s.RowShape) (hfin : s.FinOk) {cd j : ℕ}
    {N positions qptrs cap flags coefs hsp terms : E} {rounds : List FoldRound} {hsv : List E}
    {w1 w2 : QW} {bp1 bp2 : E}
    (hok1 : (oqQD s cd 14 true 0 bp1 cap flags rounds hsv w1).Ok rd coefs hsp)
    (hok2 : (oqQD s cd (oqE1 s + 2) false (oqK1 s 14) bp2 cap flags rounds hsv w2).Ok rd coefs hsp)
    (hx1 : LoadHolds rd positions (2 * j) (eOfNat w1.1))
    (hx2 : LoadHolds rd positions (2 * j + 1) (eOfNat w2.1))
    (hb1 : LoadHolds rd qptrs (2 * j) bp1) (hb2 : LoadHolds rd qptrs (2 * j + 1) bp2)
    (hv : s.final ≠ 1 → LoadHolds rd terms (2 * j) (oqResV s rounds w1) ∧
      LoadHolds rd terms (2 * j + 1) (oqResV s rounds w2))
    {σ : Val} (hσ : ∀ i, σ (.n i) = oqIter1F s
      [gen ^ j, N, positions, qptrs, cap, flags, coefs, hsp, terms]
      (oqQD s cd 14 true 0 bp1 cap flags rounds hsv w1)
      (oqQD s cd (oqE1 s + 2) false (oqK1 s 14) bp2 cap flags rounds hsv w2) i) :
    oqLoopParams.map σ = [gen ^ j, N, positions, qptrs, cap, flags, coefs, hsp, terms] ∧
      BlockOkC anyCall rd σ (oqLoop1A s) ∧
      (oqQD s cd 14 true 0 bp1 cap flags rounds hsv w1).Hv σ ∧
      (oqQD s cd (oqE1 s + 2) false (oqK1 s 14) bp2 cap flags rounds hsv w2).Hv σ ∧
      σ (.n 10) = positions * gen ^ (2 * j) ∧ σ (.n 11) = qptrs * gen ^ (2 * j) ∧
      σ (.n 13) = bp1 ∧ σ (.n (oqE1 s + 1)) = bp2 ∧
      (s.final ≠ 1 → σ (.n (oqC1 s)) = terms * gen ^ (2 * j)) ∧
      σ (.n (oqG1 s + 2)) = gen ^ j * gen + N ∧ σ (.n (oqG1 s + 4)) = gen ^ j * gen := by
  set D1 := oqQD s cd 14 true 0 bp1 cap flags rounds hsv w1 with hD1
  set D2 := oqQD s cd (oqE1 s + 2) false (oqK1 s 14) bp2 cap flags rounds hsv w2 with hD2
  set args : List E := [gen ^ j, N, positions, qptrs, cap, flags, coefs, hsp, terms] with hargs
  have hb1' : D1.b = 14 := rfl
  have he1' : D1.e = oqE1 s := rfl
  have hb2' : D2.b = oqE1 s + 2 := rfl
  have he2' : D2.e = oqC1 s := rfl
  have i1 := D1.b_le_ch
  have i2 := D1.ch_lt_e
  have i3 := D2.b_le_ch
  have i4 := D2.ch_lt_e
  have hjj : gen ^ j * gen ^ j = gen ^ (2 * j) := by rw [← pow_add, two_mul]
  have eP : ∀ i < 9, σ (.n i) = args.getD i 0 := fun i hi => by
    rw [hσ]; simp only [oqIter1F, hi, ↓reduceIte]
  have e9 : σ (.n 9) = gen ^ j * gen ^ j := by rw [hσ]; simp [oqIter1F, hargs]
  have e10 : σ (.n 10) = positions * gen ^ (2 * j) := by rw [hσ, ← hjj]; simp [oqIter1F, hargs]
  have e11 : σ (.n 11) = qptrs * gen ^ (2 * j) := by rw [hσ, ← hjj]; simp [oqIter1F, hargs]
  have e12 : σ (.n 12) = D1.x := by rw [hσ]; simp [oqIter1F]
  have e13 : σ (.n 13) = bp1 := by rw [hσ]; simp [oqIter1F, hD1, oqQD]
  have eQ1 : D1.Hv σ := fun i h1 h2 => by
    rw [hσ]
    simp only [oqIter1F, show ¬ i < 9 by omega, show i ≠ 9 by omega, show i ≠ 10 by omega,
      show i ≠ 11 by omega, show i ≠ 12 by omega, show i ≠ 13 by omega,
      show i < oqE1 s by omega, ↓reduceIte]
  have eX2 : σ (.n (oqE1 s)) = D2.x := by
    rw [hσ]
    simp only [oqIter1F, show ¬ oqE1 s < 9 by omega, show oqE1 s ≠ 9 by omega,
      show oqE1 s ≠ 10 by omega, show oqE1 s ≠ 11 by omega, show oqE1 s ≠ 12 by omega,
      show oqE1 s ≠ 13 by omega, lt_irrefl, ↓reduceIte]
  have eB2 : σ (.n (oqE1 s + 1)) = bp2 := by
    rw [hσ]
    simp only [oqIter1F, show ¬ oqE1 s + 1 < 9 by omega, show oqE1 s + 1 ≠ 9 by omega,
      show oqE1 s + 1 ≠ 10 by omega, show oqE1 s + 1 ≠ 11 by omega, show oqE1 s + 1 ≠ 12 by omega,
      show oqE1 s + 1 ≠ 13 by omega, show ¬ oqE1 s + 1 < oqE1 s by omega,
      show oqE1 s + 1 ≠ oqE1 s by omega, ↓reduceIte]
    rfl
  have eQ2 : D2.Hv σ := fun i h1 h2 => by
    rw [hσ]
    simp only [oqIter1F, show ¬ i < 9 by omega, show i ≠ 9 by omega, show i ≠ 10 by omega,
      show i ≠ 11 by omega, show i ≠ 12 by omega, show i ≠ 13 by omega,
      show ¬ i < oqE1 s by omega, show i ≠ oqE1 s by omega, show i ≠ oqE1 s + 1 by omega,
      show i < oqC1 s by omega, ↓reduceIte]
  have eC : ∀ o, σ (.n (oqC1 s + o)) = (oqIter1C s.final (gen ^ j) N terms).getD o 0 := fun o => by
    rw [hσ]
    simp only [oqIter1F, show ¬ oqC1 s + o < 9 by omega, show oqC1 s + o ≠ 9 by omega,
      show oqC1 s + o ≠ 10 by omega, show oqC1 s + o ≠ 11 by omega, show oqC1 s + o ≠ 12 by omega,
      show oqC1 s + o ≠ 13 by omega,
      show ¬ oqC1 s + o < oqE1 s by omega, show oqC1 s + o ≠ oqE1 s by omega,
      show oqC1 s + o ≠ oqE1 s + 1 by omega, show ¬ oqC1 s + o < oqC1 s by omega, ↓reduceIte,
      Nat.add_sub_cancel_left]
    rfl
  have hp1 := D1.pad_of_emit rfl eQ1
  have hpr : D2.prV = D1.prV := rfl
  obtain ⟨hA1, hres1, -⟩ := D1.query_complete (σ := σ) (x := .n 12) (bp := .n 13) (cap := .n oqCap)
    (flags := .n oqFlags) (coefs := .n oqCoefs) (hsp := .n oqHs) (C := anyCall) hs hfin
    (by rw [eP 6 (by omega), eP 7 (by omega)]; exact hok1) eQ1 e12 hp1.1 hp1.2 e13
    (eP 4 (by omega)) (eP 5 (by omega))
  obtain ⟨hA2, hres2, -⟩ := D2.query_complete (σ := σ) (x := .n (oqE1 s)) (bp := .n (oqE1 s + 1))
    (cap := .n oqCap) (flags := .n oqFlags) (coefs := .n oqCoefs) (hsp := .n oqHs) (C := anyCall) hs hfin
    (by rw [eP 6 (by omega), eP 7 (by omega)]; exact hok2) eQ2 eX2 (hpr ▸ hp1.1) (hpr ▸ hp1.2) eB2
    (eP 4 (by omega)) (eP 5 (by omega))
  replace hres1 : s.final ≠ 1 → σ (.n (oqRes s 14 true)) = oqResV s rounds w1 := fun hf ↦ by
    simp only [oqResV, hf, ↓reduceIte]; exact hres1 hf
  replace hres2 : s.final ≠ 1 → σ (.n (oqRes s (oqE1 s + 2) false)) = oqResV s rounds w2 := fun hf ↦ by
    simp only [oqResV, hf, ↓reduceIte]; exact hres2 hf
  have eG : ∀ o < 5, σ (.n (oqG1 s + o)) = (oqGuardV (gen ^ j) N).getD o 0 := fun o _ ↦ by
    rw [oqG1_eq, Nat.add_assoc, eC, oqIter1C_guard]
  obtain ⟨hG, eG2, eG4⟩ := oqGuardA_okC (rd := rd) (C := anyCall) (eP 0 (by omega))
    (eP 1 (by omega)) eG
  have eS : s.final ≠ 1 → σ (.n (oqC1 s)) = terms * (gen ^ j * gen ^ j) := fun hf ↦ by
    have := eC 0
    rw [Nat.add_zero] at this
    rw [this]
    simp [oqIter1C, hf]
  refine ⟨?_, fun a ha => ?_, eQ1, eQ2, e10, e11, e13, eB2, fun hf ↦ by rw [eS hf, hjj], eG2, eG4⟩
  · simp only [oqLoopParams, List.map_cons, List.map_nil]
    rw [eP 0 (by omega), eP 1 (by omega), eP 2 (by omega), eP 3 (by omega), eP 4 (by omega),
      eP 5 (by omega), eP 6 (by omega), eP 7 (by omega), eP 8 (by omega)]
    rfl
  simp only [oqLoop1A, List.mem_append] at ha
  rcases ha with ((((ha | ha) | ha) | ha) | ha) | ha
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl | rfl
    · show σ (.n 9) = σ (.n oqX) * σ (.n oqX)
      rw [e9, eP 0 (by omega)]; rfl
    · show σ (.n 10) = σ (.n oqPos) * σ (.n 9)
      rw [e10, e9, hjj, eP 2 (by omega)]; rfl
    · show σ (.n 11) = σ (.n oqQp) * σ (.n 9)
      rw [e11, e9, hjj, eP 3 (by omega)]; rfl
    · show LoadHolds rd (σ (.n 10)) 0 (σ (.n 12))
      rw [e10, e12, loadHolds_mul_gen_pow, Nat.add_zero]
      exact hx1
    · show LoadHolds rd (σ (.n 11)) 0 (σ (.n 13))
      rw [e11, e13, loadHolds_mul_gen_pow, Nat.add_zero]
      exact hb1
  · exact hA1 a ha
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · show LoadHolds rd (σ (.n 10)) 1 (σ (.n (oqE1 s)))
      rw [e10, eX2, loadHolds_mul_gen_pow]
      exact hx2
    · show LoadHolds rd (σ (.n 11)) 1 (σ (.n (oqE1 s + 1)))
      rw [e11, eB2, loadHolds_mul_gen_pow]
      exact hb2
  · exact hA2 a ha
  · split at ha
    · simp at ha
    · rename_i hf
      obtain ⟨hv0, hv1⟩ := hv hf
      have c0 := eS hf
      set c := oqC1 s with hc'
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl | rfl
      · show σ (.n c) = σ (.n oqTerms) * σ (.n 9)
        rw [c0, eP 8 (by omega), e9]; rfl
      · show LoadHolds rd (σ (.n c)) 0 (σ (.n (oqRes s 14 true)))
        rw [c0, hjj, hres1 hf, loadHolds_mul_gen_pow, Nat.add_zero]; exact hv0
      · show LoadHolds rd (σ (.n c)) 1 (σ (.n (oqRes s (oqE1 s + 2) false)))
        rw [c0, hjj, hres2 hf, loadHolds_mul_gen_pow]; exact hv1
  · exact hG a ha

end
end LeanVM.Guest.B1
