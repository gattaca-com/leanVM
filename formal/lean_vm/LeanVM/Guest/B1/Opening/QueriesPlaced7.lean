/-
  LeanVM.Guest.B1.Opening.QueriesPlaced7

  The honest valuation of `opening_queries`' own body.
-/

module

public import LeanVM.Guest.B1.Opening.QueriesPlaced6
import LeanVM.Guest.Value.FieldBits

/-!
# The function's honest valuation

`oqMainF`: the honest values of `oqMainT`'s body: its parameters; at level 0 `1`, the branch's
word `odd_g + 1`, the odd first query (its point, its window pointer, the query `D`) and the loop's
moved positions, windows and terms; then `1, 1 + nG, 1` and the tail's values `rest`. `oqMain_at`:
its start holds at these values (`OqStartOk`).
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Protocol LeanVM.Protocol.KeccakHash LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

/-- The function's values from `oqMK`: `1, 1 + nG, 1`, then `rest`. -/
def oqMainTl (nG : E) (rest : List E) : List E := [word 1 0, word 1 0 + nG, word 1 0] ++ rest

/-- **The function's honest values**, from its arguments, the odd first query `D` (its window
pointer `D.bpv`), and its values `rest` after `1, 1 + nG, 1`. -/
def oqMainF (s : Oq) (args : List E) (D : QD) (rest : List E) (i : ℕ) : E :=
  let nG := args.getD 7 0
  let oddG := args.getD 8 0
  let e := oqEnd s 13 true
  if i < 9 then args.getD i 0
  else if s.base = 1 then
    (if i = 9 then word 1 0 else if i = 10 then oddG + word 1 0
      else if i = 11 then D.x else if i = 12 then D.bpv else if i < e then D.val i
      else if i = e then args.getD 4 0 * oddG else if i = e + 1 then args.getD 5 0 * oddG
      else if i = e + 2 then args.getD 6 0 * oddG
      else (oqMainTl nG rest).getD (i - oqMK s) 0)
  else (oqMainTl nG rest).getD (i - oqMK s) 0

/-- The branch's word `g^odd + 1` is `0` exactly at `odd = 0`. -/
theorem gen_pow_add_one {odd : ℕ} (h : odd ≤ 1) : gen ^ odd + 1 = 0 ↔ odd = 0 := by
  constructor
  · intro h0
    by_contra hne
    obtain rfl : odd = 1 := by omega
    have h1 : gen ^ 1 = gen ^ 0 := by rw [pow_zero]; exact e_add_eq_zero_iff.mp h0
    exact absurd (gen_pow_inj (by norm_num) (by norm_num) h1) (by decide)
  · rintro rfl; rw [pow_zero]; exact e_add_self 1

variable {rd : Reader}

/-- **The function's start at its honest values**: it holds (`OqStartOk`), its parameters are its
arguments, the loop's guard and start, at level 0 the branch's word and the loop's moved positions,
windows and terms, and the odd query's values. -/
theorem oqMain_at {s : Oq} (hs : s.RowShape) (hfin : s.FinOk) {odd cd : ℕ} (hodd : odd ≤ s.base)
    {cap flags coefs hsp positions qptrs terms nG bp : E}
    {rounds : List FoldRound} {hsv : List E} {w : QW}
    (h1 : odd = 1 → LoadHolds rd positions 0 (eOfNat w.1) ∧ LoadHolds rd qptrs 0 bp ∧
      (oqQD s cd 13 true 0 bp cap flags rounds hsv w).Ok rd coefs hsp ∧
      (s.final ≠ 1 → LoadHolds rd terms 0 (oqResV s rounds w)))
    (rest : List E) {σ : Val}
    (hσ : ∀ i, σ (.n i) = oqMainF s [cap, flags, coefs, hsp, positions, qptrs, terms, nG, gen ^ odd]
      (oqQD s cd 13 true 0 bp cap flags rounds hsv w) rest i) :
    oqMainParams.map σ = [cap, flags, coefs, hsp, positions, qptrs, terms, nG, gen ^ odd] ∧
      (∀ o, σ (.n (oqMK s + o)) = (oqMainTl nG rest).getD o 0) ∧
      (s.base = 1 → σ (.n 10) = gen ^ odd + 1 ∧ σ (.n (oqMK s - 3)) = positions * gen ^ odd ∧
        σ (.n (oqMK s - 2)) = qptrs * gen ^ odd ∧ σ (.n (oqMK s - 1)) = terms * gen ^ odd) ∧
      (odd = 1 → σ (.n 12) = bp ∧ (oqQD s cd 13 true 0 bp cap flags rounds hsv w).Hv σ) ∧
      OqStartOk anyCall rd σ s := by
  set tl := oqMainTl nG rest with htl
  set args : List E := [cap, flags, coefs, hsp, positions, qptrs, terms, nG, gen ^ odd] with hargs
  set D := oqQD s cd 13 true 0 bp cap flags rounds hsv w with hD
  have eP : ∀ i < 9, σ (.n i) = args.getD i 0 := fun i hi => by
    rw [hσ]; simp only [oqMainF, hi, ↓reduceIte]
  have hpar : oqMainParams.map σ = args := by
    simp only [oqMainParams, List.map_cons, List.map_nil, eP 0 (by omega), eP 1 (by omega),
      eP 2 (by omega), eP 3 (by omega), eP 4 (by omega), eP 5 (by omega), eP 6 (by omega),
      eP 7 (by omega), eP 8 (by omega)]
    rfl
  by_cases hb : s.base = 1
  · have hk : oqMK s = oqEnd s 13 true + 3 := by simp [oqMK, hb]
    set e := oqEnd s 13 true with he
    have i1 := D.b_le_ch
    have i2 := D.ch_lt_e
    have hDb : D.b = 13 := rfl
    have hDe : D.e = e := rfl
    have eT : ∀ o, σ (.n (oqMK s + o)) = tl.getD o 0 := fun o => by
      rw [hσ]
      simp only [oqMainF, hb, ← he, show ¬ oqMK s + o < 9 by omega, show oqMK s + o ≠ 9 by omega,
        show oqMK s + o ≠ 10 by omega, show oqMK s + o ≠ 11 by omega, show oqMK s + o ≠ 12 by omega,
        show ¬ oqMK s + o < e by omega, show oqMK s + o ≠ e by omega,
        show oqMK s + o ≠ e + 1 by omega, show oqMK s + o ≠ e + 2 by omega, ↓reduceIte,
        Nat.add_sub_cancel_left]
      rfl
    have e9 : σ (.n 9) = word 1 0 := by rw [hσ]; simp [oqMainF, hb]
    have e10 : σ (.n 10) = gen ^ odd + word 1 0 := by rw [hσ]; simp [oqMainF, hb, hargs]
    have e11 : σ (.n 11) = D.x := by rw [hσ]; simp [oqMainF, hb]
    have e12 : σ (.n 12) = bp := by rw [hσ]; simp [oqMainF, hb, hD, oqQD]
    have eQ : D.Hv σ := fun i h1 h2 => by
      rw [hσ]
      simp only [oqMainF, hb, ← he, show ¬ i < 9 by omega, show i ≠ 9 by omega, show i ≠ 10 by omega,
        show i ≠ 11 by omega, show i ≠ 12 by omega, show i < e by omega, ↓reduceIte]
    have eE0 : σ (.n (oqMK s - 3)) = positions * gen ^ odd := by
      rw [hσ, hk, show e + 3 - 3 = e by omega]
      simp only [oqMainF, hb, ← he, show ¬ e < 9 by omega, show e ≠ 9 by omega, show e ≠ 10 by omega, show e ≠ 11 by omega, show e ≠ 12 by omega, show ¬ e < e by omega, ↓reduceIte]
      rfl
    have eE1 : σ (.n (oqMK s - 2)) = qptrs * gen ^ odd := by
      rw [hσ, hk, show e + 3 - 2 = e + 1 by omega]
      simp only [oqMainF, hb, ← he, show ¬ e + 1 < 9 by omega, show e + 1 ≠ 9 by omega, show e + 1 ≠ 10 by omega, show e + 1 ≠ 11 by omega, show e + 1 ≠ 12 by omega, show ¬ e + 1 < e by omega, show e + 1 ≠ e by omega, ↓reduceIte]
      rfl
    have eE2 : σ (.n (oqMK s - 1)) = terms * gen ^ odd := by
      rw [hσ, hk, show e + 3 - 1 = e + 2 by omega]
      simp only [oqMainF, hb, ← he, show ¬ e + 2 < 9 by omega, show e + 2 ≠ 9 by omega, show e + 2 ≠ 10 by omega, show e + 2 ≠ 11 by omega, show e + 2 ≠ 12 by omega, show ¬ e + 2 < e by omega, show e + 2 ≠ e by omega, show e + 2 ≠ e + 1 by omega, ↓reduceIte]
      rfl
    have t0 : σ (.n (oqMK s)) = word 1 0 := by simpa [htl, oqMainTl] using eT 0
    have t1 : σ (.n (oqMK s + 1)) = word 1 0 + nG := by simpa [htl, oqMainTl] using eT 1
    have t2 : σ (.n (oqMK s + 2)) = word 1 0 := by simpa [htl, oqMainTl] using eT 2
    have e10' : σ (.n 10) = gen ^ odd + 1 := by rw [e10, word_one]
    have hodd1 : odd ≤ 1 := by omega
    refine ⟨hpar, eT, fun _ ↦ ⟨e10', eE0, eE1, eE2⟩, fun _ ↦ ⟨e12, eQ⟩, ?_⟩
    unfold OqStartOk
    simp only [hb, ↓reduceIte]
    refine ⟨fun a ha => ?_, ?_, fun h10 => ?_⟩
    · simp only [oqMainPre, oqMainPost, List.mem_append, List.mem_cons, List.not_mem_nil,
        or_false] at ha
      rcases ha with (rfl | rfl) | (rfl | rfl | rfl | rfl | rfl | rfl)
      · exact e9
      · show σ (.n 10) = σ (.n oqMOdd) + σ (.n 9)
        rw [e10, e9, eP 8 (by omega)]; rfl
      · show σ (.n (oqMK s - 3)) = σ (.n oqMPos) * σ (.n oqMOdd)
        rw [eE0, eP 4 (by omega), eP 8 (by omega)]; rfl
      · show σ (.n (oqMK s - 2)) = σ (.n oqMQp) * σ (.n oqMOdd)
        rw [eE1, eP 5 (by omega), eP 8 (by omega)]; rfl
      · show σ (.n (oqMK s - 1)) = σ (.n oqMTerms) * σ (.n oqMOdd)
        rw [eE2, eP 6 (by omega), eP 8 (by omega)]; rfl
      · exact t0
      · show σ (.n (oqMK s + 1)) = σ (.n (oqMK s)) + σ (.n oqMN)
        rw [t1, t0, eP 7 (by omega)]; rfl
      · exact t2
    · rw [e10', gen_pow_eq_ofK, ← ofK_one, ← ofK_add]; exact ofK_isInK _
    · have ho : odd = 1 := by
        by_contra hne
        exact h10 (by rw [e10']; exact (gen_pow_add_one hodd1).mpr (by omega))
      obtain ⟨hx, hbp, hok, hc0⟩ := h1 ho
      have hp := D.pad_of_emit rfl eQ
      obtain ⟨hA, hres, -⟩ := D.query_complete (σ := σ) (x := .n 11) (bp := .n 12) (cap := .n oqMCap)
        (flags := .n oqMFlags) (coefs := .n oqMCoefs) (hsp := .n oqMHs) (C := anyCall) hs hfin
        (by rw [eP 2 (by omega), eP 3 (by omega)]; exact hok) eQ e11 hp.1 hp.2 e12
        (eP 0 (by omega)) (eP 1 (by omega))
      intro a ha
      simp only [oqOddT, List.mem_append] at ha
      rcases ha with (ha | ha) | ha
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
        rcases ha with rfl | rfl
        · show LoadHolds rd (σ (.n oqMPos)) 0 (σ (.n 11))
          rw [e11, eP 4 (by omega)]; exact hx
        · show LoadHolds rd (σ (.n oqMQp)) 0 (σ (.n 12))
          rw [e12, eP 5 (by omega)]; exact hbp
      · exact hA a ha
      · by_cases hf : s.final = 1
        · simp [hf] at ha
        · simp only [hf, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at ha
          subst ha
          show LoadHolds rd (σ (.n oqMTerms)) 0 (σ (.n (oqRes s 13 true)))
          have hres' : σ (.n (oqRes s 13 true)) = oqResV s rounds w := by
            simp only [oqResV, hf, ↓reduceIte]; exact hres hf
          rw [hres', eP 6 (by omega)]; exact hc0 hf
  · have hb0 : s.base = 0 := by rcases hs with ⟨h, -⟩ | ⟨h, -⟩ <;> omega
    have hk : oqMK s = 9 := by simp [oqMK, hb]
    have eT : ∀ o, σ (.n (oqMK s + o)) = tl.getD o 0 := fun o => by
      rw [hσ]
      simp only [oqMainF, hb, hk, show ¬ 9 + o < 9 by omega, ↓reduceIte, Nat.add_sub_cancel_left]
      rfl
    have t0 : σ (.n (oqMK s)) = word 1 0 := by simpa [htl, oqMainTl] using eT 0
    have t1 : σ (.n (oqMK s + 1)) = word 1 0 + nG := by simpa [htl, oqMainTl] using eT 1
    have t2 : σ (.n (oqMK s + 2)) = word 1 0 := by simpa [htl, oqMainTl] using eT 2
    refine ⟨hpar, eT, fun h ↦ absurd h hb, fun h ↦ absurd h (by omega), ?_⟩
    unfold OqStartOk
    simp only [hb, ↓reduceIte]
    intro a ha
    simp only [oqMainA, hb, ↓reduceIte, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at ha
    rcases ha with rfl | rfl | rfl
    · exact t0
    · show σ (.n (oqMK s + 1)) = σ (.n (oqMK s)) + σ (.n oqMN)
      rw [t1, t0, eP 7 (by omega)]; rfl
    · exact t2

end
end LeanVM.Guest.B1
