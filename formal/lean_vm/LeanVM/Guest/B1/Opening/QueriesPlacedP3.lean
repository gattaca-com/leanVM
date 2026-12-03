/-
  LeanVM.Guest.B1.Opening.QueriesPlacedP3

  `opening_queries` placed with its pops (`RelAtInP`): its odd first query's, then its loop's.
-/

module

public import LeanVM.Guest.B1.Opening.QueriesPlacedP2
import LeanVM.Guest.StmtsAppend

/-!
# `opening_queries`, placed with its pops

The body is flat but for level 0's branch on `odd_g + 1` (`walk_ite_flatM`, `ite_parts`): its
parts are those of the start with the branch taken (`oqStartFlat`) and the loop's call.

* `oqMainPops`: the odd first query's entries, or nothing;
* `oqMain_relAtInP`: the function pops those, then its loop's;
* `oqMain1_placedP`, `oqMain0_placedP`: assembled, the loop's iterations' entries in order, by a
  tree of `fs name + N·fs loop + fs (tailKey loop)` words.
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Protocol LeanVM.Protocol.KeccakHash LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

/-- **The odd first query's entries** (none when `odd ≠ 1`). -/
def oqMainPops (s : Oq) (odd : ℕ) (w : QW) : List Pop := if odd = 1 then oqQE s w else []

theorem find_name {f : FnId} {fn : Fn} (h : coreProgram.find? f = some fn) : fn.id = f := by
  unfold Program.find? at h
  have := List.find?_some h
  simpa using this

/-- **`opening_queries`, placed, with its pops**: its odd first query's (`oqMainPops`), then its
loop's `kl` (`[]` when the loop is skipped). -/
theorem oqMain_relAtInP (hP : coreProgram.Wf) (fs : FnId → ℕ) (cert : FnId → V → ℕ)
    {s : Oq} (hs : s.RowShape) (hfin : s.FinOk) {cd odd : ℕ} (hodd : odd ≤ s.base) {name loop : FnId}
    {fm : Fn} (hfm : coreProgram.find? name = some fm) (hpm : fm.params = oqMainParams)
    (hbm : fm.body = oqMainT s loop) (hne : loop ≠ name)
    {rd : Reader} {R : ℕ → Prop} {fp N m : ℕ}
    {cap flags coefs hsp positions qptrs terms : E} {rounds : List FoldRound} {hsv : List E}
    {w : QW} {bp : E} {kl : List Pop}
    (h1 : odd = 1 → LoadHolds rd positions 0 (eOfNat w.1) ∧ LoadHolds rd qptrs 0 bp ∧
      (oqQD s cd 13 true 0 bp cap flags rounds hsv w).Ok rd coefs hsp ∧
      (s.final ≠ 1 → LoadHolds rd terms 0 (oqResV s rounds w)) ∧
      OqIn R (positions.limb 0 * Parameters.addressOfIndex 0) ∧
      OqIn R (qptrs.limb 0 * Parameters.addressOfIndex 0) ∧ OqQReg R s cap flags coefs hsp bp w.1 ∧
      (s.final ≠ 1 → OqIn R (terms.limb 0 * Parameters.addressOfIndex 0)))
    (hloop : if 1 + gen ^ N ≠ 0 then
      RelAtInP coreProgram fs cert rd R (fun _ ↦ False) (fp + fs name) m loop
        [1, gen ^ N, if s.base = 1 then positions * gen ^ odd else positions,
          if s.base = 1 then qptrs * gen ^ odd else qptrs, cap, flags, coefs, hsp,
          if s.base = 1 then terms * gen ^ odd else terms] [] kl
      else m = fs (tailKey loop) ∧ kl = []) :
    RelAtInP coreProgram fs cert rd R (fun _ ↦ False) fp (fs name + m) name
      [cap, flags, coefs, hsp, positions, qptrs, terms, gen ^ N, gen ^ odd] [] (oqMainPops s odd w ++ kl) := by
  set D := oqQD s cd 13 true 0 bp cap flags rounds hsv w with hD
  set args : List E := [cap, flags, coefs, hsp, positions, qptrs, terms, gen ^ N, gen ^ odd] with hargs
  obtain ⟨σ, hσ⟩ : ∃ σ : Val, ∀ v : V, σ v = oqMainF s args D [] v.idx := ⟨_, fun _ ↦ rfl⟩
  obtain ⟨hpar, eT, eb1, eodd, hA⟩ := oqMain_at (σ := σ) hs hfin hodd
    (fun h ↦ ⟨(h1 h).1, (h1 h).2.1, (h1 h).2.2.1, (h1 h).2.2.2.1⟩) [] (fun _ ↦ hσ _)
  set k := oqMK s with hk
  have t1 : σ (.n (k + 1)) = 1 + gen ^ N := by rw [eT 1]; simp [oqMainTl, word_one]
  have t2 : σ (.n (k + 2)) = 1 := by rw [eT 2]; simp [oqMainTl, word_one]
  have eP : ∀ i < 9, σ (.n i) = args.getD i 0 := by
    intro i hi
    have := congrArg (·.getD i 0) hpar
    simp only [oqMainParams] at this
    interval_cases i <;> simpa [hargs] using this
  -- the odd query is taken exactly at `odd = 1`
  have hb01 : s.base = 0 ∨ s.base = 1 := by rcases hs with ⟨h, -⟩ | ⟨h, -⟩ <;> omega
  have hodd1 : odd ≤ 1 := by omega
  have h10 : s.base = 1 → (σ (.n 10) = 0 ↔ odd ≠ 1) := fun hb ↦ by
    rw [(eb1 hb).1, gen_pow_add_one hodd1]; omega
  set even : Bool := decide (σ (.n 10) = 0) with heven
  have hodd_even : s.base = 1 → even = false → odd = 1 := fun hb he ↦ by
    by_contra hne
    have := (h10 hb).mpr hne
    simp [heven, this] at he
  -- the body's flat parts
  set ca : Stmt := .callIf (.n (k + 1)) loop (oqCallArgs s) with hca
  set fl := oqStartFlat s even ++ [ca] with hfl
  have hok := oqStart_ok s even
  have hst : BlockOkC anyCall rd σ (oqStartFlat s even) := by
    unfold OqStartOk at hA
    unfold oqStartFlat
    split
    · rename_i hb
      simp only [hb, ↓reduceIte] at hA
      obtain ⟨hpp, -, hn⟩ := hA
      obtain ⟨hpre, hpost⟩ := blockOkC_append.mp hpp
      refine blockOkC_append.mpr ⟨blockOkC_append.mpr ⟨hpre, ?_⟩, hpost⟩
      by_cases h0 : σ (.n 10) = 0
      · simp only [heven, h0, decide_true, ↓reduceIte]; exact fun _ h ↦ absurd h List.not_mem_nil
      · simp only [heven, h0, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hn h0
    · rename_i hb
      simp only [hb, ↓reduceIte] at hA
      exact hA
  have hflF : fl.all Stmt.flatM = true := by
    rw [hfl, List.all_append, hok.flatM]; rfl
  have hmoF : ∀ x ∈ fl, MatchOk σ x := by
    intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact hok.matchOk hst x hx
    · rw [List.mem_singleton] at hx
      subst hx; trivial
  have hFev : ∀ e ∈ fl.flatMap (fmEvs σ), e.Holds rd σ := by
    intro e he
    obtain ⟨x, hx, he⟩ := List.mem_flatMap.mp he
    rcases List.mem_append.mp hx with hx | hx
    · exact hok.evs_holds hst e (List.mem_flatMap.mpr ⟨x, hx, he⟩)
    · rw [List.mem_singleton] at hx
      subst hx
      change e ∈ slEvs σ ca at he
      simp only [hca, slEvs, List.mem_cons, List.not_mem_nil, or_false] at he
      rcases he with rfl | he
      · show IsInK (σ (.n (k + 1)))
        rw [t1, gen_pow_eq_ofK, ← ofK_one, ← ofK_add]; exact ofK_isInK _
      · rw [he]; split <;> trivial
  -- the walk
  have hwalk : ∃ es, walk σ fm.body = .ret es [] ∧
      allocDsts es = allocDsts (fl.flatMap (fmEvs σ)) ∧ allocs σ es = allocs σ (fl.flatMap (fmEvs σ)) ∧
      addrs es = addrs (fl.flatMap (fmEvs σ)) ∧ calls es = calls (fl.flatMap (fmEvs σ)) ∧
      loadAddrs σ es = loadAddrs σ (fl.flatMap (fmEvs σ)) ∧ ∀ e ∈ es, e.Holds rd σ := by
    by_cases hb : s.base = 1
    · have hsf : oqStartFlat s even = oqMainPre ++ (if σ (.n 10) = 0 then oqEvenT else oqOddT s) ++
          oqMainPost s := by
        unfold oqStartFlat
        rw [ite_eq_left hb]
        by_cases h0 : σ (.n 10) = 0
        · rw [show even = true by rw [heven]; exact decide_eq_true h0, ite_eq_left rfl, ite_eq_left h0]
        · rw [show even = false by rw [heven]; exact decide_eq_false h0, ite_eq_right (by decide), ite_eq_right h0]
      have hbody : fm.body = oqMainPre ++ .ite (.n 10) oqEvenT (oqOddT s) ::
          ((oqMainPost s ++ [ca]) ⧺ [.ret []]) := by
        rw [hbm, oqMainT_eq, oqMainA_one hb]
        simp only [List.append_assoc, List.cons_append, ← hk, hca]
        rfl
      have hfl' : fl = oqMainPre ++ (if σ (.n 10) = 0 then oqEvenT else oqOddT s) ++
          (oqMainPost s ++ [ca]) := by rw [hfl, hsf, List.append_assoc]
      have hsub : ∀ x, x ∈ oqMainPre ∨ x ∈ (if σ (.n 10) = 0 then oqEvenT else oqOddT s) ∨
          x ∈ oqMainPost s ++ [ca] → x ∈ fl := by
        intro x hx
        rw [hfl']
        rcases hx with hx | hx | hx
        · exact List.mem_append_left _ (List.mem_append_left _ hx)
        · exact List.mem_append_left _ (List.mem_append_right _ hx)
        · exact List.mem_append_right _ hx
      have hal : ∀ l : List Stmt, (∀ x ∈ l, x ∈ fl) → l.all Stmt.flatM = true ∧ ∀ x ∈ l, MatchOk σ x :=
        fun l hl ↦ ⟨List.all_eq_true.mpr fun x hx ↦ List.all_eq_true.mp hflF x (hl x hx),
          fun x hx ↦ hmoF x (hl x hx)⟩
      obtain ⟨b1, b2⟩ := hal _ fun x hx ↦ hsub x (Or.inr (Or.inl hx))
      obtain ⟨p1, p2⟩ := hal _ fun x hx ↦ hsub x (Or.inr (Or.inr hx))
      obtain ⟨q1, q2⟩ := hal _ fun x hx ↦ hsub x (Or.inl hx)
      have hw := walk_ite_flatM σ (.n 10) oqEvenT (oqOddT s) (oqMainPost s ++ [ca]) [] b1 b2 p1 p2
        oqMainPre q1 q2
      obtain ⟨i1, i2, i3, i4, i5⟩ := ite_parts σ (.n 10) oqMainPre
        (if σ (.n 10) = 0 then oqEvenT else oqOddT s) (oqMainPost s ++ [ca])
      refine ⟨_, by rw [hbody]; exact hw, ?_, ?_, ?_, ?_, ?_, fun e he ↦ ?_⟩
      · rw [i1, hfl']
      · rw [i2, hfl']
      · rw [i3, hfl']
      · rw [i4, hfl']
      · rw [i5, hfl']
      · have hsubE : ∀ e, e ∈ oqMainPre.flatMap (fmEvs σ) ∨
            e ∈ (if σ (.n 10) = 0 then oqEvenT else oqOddT s).flatMap (fmEvs σ) ∨
            e ∈ (oqMainPost s ++ [ca]).flatMap (fmEvs σ) → e ∈ fl.flatMap (fmEvs σ) := by
          intro e h
          rw [hfl', List.flatMap_append, List.flatMap_append]
          rcases h with h | h | h
          · exact List.mem_append_left _ (List.mem_append_left _ h)
          · exact List.mem_append_left _ (List.mem_append_right _ h)
          · exact List.mem_append_right _ h
        rcases List.mem_append.mp he with he | he
        · exact hFev e (hsubE e (Or.inl he))
        · rcases List.mem_cons.mp he with rfl | he
          · show IsInK (σ (.n 10))
            rw [(eb1 hb).1, gen_pow_eq_ofK, ← ofK_one, ← ofK_add]; exact ofK_isInK _
          · rcases List.mem_append.mp he with he | he
            · exact hFev e (hsubE e (Or.inr (Or.inl he)))
            · exact hFev e (hsubE e (Or.inr (Or.inr he)))
    · have hbody : fm.body = fl ⧺ [.ret []] := by
        rw [hbm, oqMainT_eq, hfl, oqStartFlat, ite_eq_right hb]
        simp only [List.append_assoc, List.cons_append, ← hk, hca]
        rfl
      exact ⟨_, by rw [hbody]; exact walk_flatM σ _ fl hflF hmoF, rfl, rfl, rfl, rfl, rfl, hFev⟩
  obtain ⟨es, hw, i1, i2, i3, i4, i5, hev⟩ := hwalk
  obtain ⟨j1, j2, j3, j4⟩ := flatM_parts σ fl hflF
  have hal : fl.filterMap Stmt.allocSz = [] := by
    rw [hfl, List.filterMap_append, hok.allocSz]; rfl
  have hallocs : allocs σ es = [] := by rw [i2, j2, hal]; rfl
  have hcalls : calls es = [⟨loop, oqCallArgs s, [], decide (σ (.n (k + 1)) ≠ 0)⟩] := by
    rw [i4, j4, hfl, List.filterMap_append, oqStart_callS]
    rfl
  -- the pops
  have hps : splice rd σ es [kl] = oqMainPops s odd w ++ kl := by
    have hsel : s.base = 1 → σ (.n 10) ≠ 0 → WinSel σ s (oqCh s 13 true) := fun hb h ↦ by
      have ho : odd = 1 := by by_contra hne; exact h ((h10 hb).mpr hne)
      exact D.winSel (eodd ho).2
    have hx : SplicePops rd σ (oqMainA s ++ [ca]) ([] ++ [kl]) (startPops σ s ++ kl) :=
      (SplicePops.of_fallPops (oqMainA_fallPops s hsel)).append (SplicePops.callIf _ _ _ kl)
    rw [show [kl] = [] ++ [kl] from rfl, splice_of_body (by rw [hbm, oqMainT_eq, List.append_assoc]; rfl)
      hx (show walk σ [.ret []] = .ret [] [] by simp [walk, walk1, Out.seq]) rfl hw]
    simp only [evPops, List.flatMap_nil, List.append_nil]
    unfold startPops oqMainPops
    by_cases ho : odd = 1
    · have hb : s.base = 1 := by omega
      have h10' : σ (.n 10) ≠ 0 := fun h ↦ ((h10 hb).mp h) ho
      rw [ite_eq_left ⟨hb, h10'⟩, ite_eq_left ho, show queryPops σ s 13 true = queryPops σ D.s D.b D.emit from rfl,
        D.queryPops_vals (eodd ho).2, oqQE_eq]
    · rw [ite_eq_right ho, ite_eq_right]
      rintro ⟨hb, h⟩
      exact h ((h10 hb).mpr ho)
  have h := relAtInP_of_walk (P := coreProgram) (fs := fs) (cert := cert) (σ := σ) (rd := rd) hP
    (R := R) (D := fun _ ↦ False) (Dk := fun _ ↦ False) (fp := fp) (N := m + 0)
    (args := args) (rets := []) (pss := [kl])
    hfm (Or.inl (fn_loop_main hfm hbm (by rw [find_name hfm]; exact hne))) (by rw [hpm]; exact hpar) hw rfl hev
    (by rw [i1, j1, hal, hallocs]; rfl)
    (fun q hq ↦ ?_) ?_ (fun A hAl ↦ ?_) (fun _ h ↦ h.elim) hps
  · rw [hallocs] at h; simpa using h
  · -- no frame address
    rw [i3, j3, hfl, List.filterMap_append, hok.addrS] at hq
    simp [hca, Stmt.addrS] at hq
  · -- the loop
    rw [hcalls, hallocs]
    refine ⟨m, 0, R, fun _ ↦ False, by omega, fun i hi ↦ Or.inl (Or.inl hi), ?_, ⟨rfl, fun _ h ↦ h.elim⟩⟩
    · have hargs' : (oqCallArgs s).map σ = [1, gen ^ N, if s.base = 1 then positions * gen ^ odd else positions,
          if s.base = 1 then qptrs * gen ^ odd else qptrs, cap, flags, coefs, hsp,
          if s.base = 1 then terms * gen ^ odd else terms] := by
        by_cases hb : s.base = 1
        · simp only [oqCallArgs, hb, ↓reduceIte, List.map_cons, List.map_nil, ← hk, t2, (eb1 hb).2.1,
            (eb1 hb).2.2.1, (eb1 hb).2.2.2, eP 7 (by omega), eP 0 (by omega), eP 1 (by omega),
            eP 2 (by omega), eP 3 (by omega)]
          rfl
        · simp only [oqCallArgs, hb, ↓reduceIte, List.map_cons, List.map_nil, ← hk, t2,
            eP 7 (by omega), eP 4 (by omega), eP 5 (by omega), eP 6 (by omega), eP 0 (by omega),
            eP 1 (by omega), eP 2 (by omega), eP 3 (by omega)]
          rfl
      by_cases ht : 1 + gen ^ N ≠ 0
      · have htk : decide (σ (.n (k + 1)) ≠ 0) = true := by rw [t1]; exact decide_eq_true ht
        simp only [htk, ↓reduceIte, List.map_nil]
        rw [hargs', List.sum_nil, Nat.add_zero]
        split at hloop
        · exact hloop
        · next h' => exact absurd ht h'
      · have htk : decide (σ (.n (k + 1)) ≠ 0) = false := by rw [t1]; exact decide_eq_false ht
        simp only [htk, Bool.false_eq_true, ↓reduceIte]
        split at hloop
        · next h' => exact absurd h' ht
        · exact hloop
  · -- the loads
    rw [i5, loadAddrs_flatM σ fl hflF] at hAl
    obtain ⟨⟨p, off⟩, hq, rfl⟩ := List.mem_map.mp hAl
    rw [hfl, List.filterMap_append] at hq
    rcases List.mem_append.mp hq with hq | hq
    · obtain ⟨hb1, he, hl | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨hf, rfl, rfl⟩⟩ := hok.load hq
      · have ho := hodd_even hb1 he
        obtain ⟨-, -, -, -, -, -, hreg, -⟩ := h1 ho
        obtain ⟨e12, hvD⟩ := eodd ho
        obtain ⟨i, hi, hr⟩ := oqQLoad_in (R := R) (d := D) hvD (coefs := .n oqMCoefs) (hs := .n oqMHs)
          (bp := .n 12) (by rw [eP 2 (by omega), eP 3 (by omega), e12]; exact hreg) hl
        exact ⟨i, hi, Or.inr (Or.inl hr)⟩
      · obtain ⟨i, hi, hr⟩ := (h1 (hodd_even hb1 he)).2.2.2.2.1
        rw [eP 4 (by omega)]
        exact ⟨i, hi, Or.inr (Or.inl hr)⟩
      · obtain ⟨i, hi, hr⟩ := (h1 (hodd_even hb1 he)).2.2.2.2.2.1
        rw [eP 5 (by omega)]
        exact ⟨i, hi, Or.inr (Or.inl hr)⟩
      · obtain ⟨i, hi, hr⟩ := (h1 (hodd_even hb1 he)).2.2.2.2.2.2.2 hf
        rw [eP 6 (by omega)]
        exact ⟨i, hi, Or.inr (Or.inl hr)⟩
    · simp [hca, stmtLoad?] at hq

/-- **`opening_queries` at level 0, placed, with its pops**: its odd first query's, then its
iterations'. -/
theorem oqMain1_placedP (hP : coreProgram.Wf) (fs : FnId → ℕ) (cert : FnId → V → ℕ)
    {s : Oq} (hs : s.RowShape) (hfin : s.FinOk) (hb1 : s.base = 1) {cd odd : ℕ} (hodd : odd ≤ 1)
    {name loop : FnId} {fm fl : Fn}
    (hfm : coreProgram.find? name = some fm) (hpm : fm.params = oqMainParams)
    (hbm : fm.body = oqMainT s loop)
    (hfl : coreProgram.find? loop = some fl) (hpl : fl.params = oqLoopParams)
    (hbl : fl.body = oqLoop1T s loop) (hlp : coreProgram.loop loop = true)
    {rd : Reader} {R : ℕ → Prop} {fp N : ℕ} (hN : N + 1 < ordG)
    {cap flags coefs hsp positions qptrs terms : E} {rounds : List FoldRound} {hsv : List E}
    {w : QW} {bp : E}
    (h1 : odd = 1 → LoadHolds rd positions 0 (eOfNat w.1) ∧ LoadHolds rd qptrs 0 bp ∧
      (oqQD s cd 13 true 0 bp cap flags rounds hsv w).Ok rd coefs hsp ∧
      (s.final ≠ 1 → LoadHolds rd terms 0 (oqResV s rounds w)) ∧
      OqIn R (positions.limb 0 * Parameters.addressOfIndex 0) ∧
      OqIn R (qptrs.limb 0 * Parameters.addressOfIndex 0) ∧ OqQReg R s cap flags coefs hsp bp w.1 ∧
      (s.final ≠ 1 → OqIn R (terms.limb 0 * Parameters.addressOfIndex 0)))
    {w1 w2 : ℕ → QW} {bp1 bp2 : ℕ → E}
    (hit : ∀ j < N, OqIt1Ok rd R s cd j (positions * gen ^ odd) (qptrs * gen ^ odd) cap flags coefs hsp
      (terms * gen ^ odd) rounds hsv (w1 j) (w2 j) (bp1 j) (bp2 j)) :
    RelAtInP coreProgram fs cert rd R (fun _ ↦ False) fp (fs name + (N * fs loop + fs (tailKey loop)))
      name [cap, flags, coefs, hsp, positions, qptrs, terms, gen ^ N, gen ^ odd] []
      (oqMainPops s odd w ++ (List.range N).flatMap fun j => oqQE s (w1 j) ++ oqQE s (w2 j)) := by
  have hne : loop ≠ name := fun h ↦ by
    subst h
    rw [hfm] at hfl
    cases hfl
    exact (oqMainT_ne_loop s loop s loop).1 (hbm.symm.trans hbl)
  refine oqMain_relAtInP hP fs cert hs hfin (cd := cd) (by omega) hfm hpm hbm hne h1 ?_
  by_cases hN0 : N = 0
  · subst hN0
    have : ¬ (1 + gen ^ 0 ≠ 0) := fun h ↦ (one_add_gen_pow hN).mp h rfl
    split
    · next h => exact absurd h this
    · exact ⟨by ring, by simp⟩
  · have hne : 1 + gen ^ N ≠ 0 := (one_add_gen_pow hN).mpr hN0
    split
    · have := oqLoop1_relAtInP (fp := fp + fs name) hP fs cert hs hfin hfl hpl hbl hlp
        (by omega : N < ordG) hit (by omega)
      simp only [pow_zero] at this ⊢
      exact this
    · next h => exact absurd hne h

/-- **`opening_queries` deeper, placed, with its pops**: its iterations'. -/
theorem oqMain0_placedP (hP : coreProgram.Wf) (fs : FnId → ℕ) (cert : FnId → V → ℕ)
    {s : Oq} (hs : s.RowShape) (hfin : s.FinOk) (hb0 : s.base = 0) {cd : ℕ}
    {name loop : FnId} {fm fl : Fn}
    (hfm : coreProgram.find? name = some fm) (hpm : fm.params = oqMainParams)
    (hbm : fm.body = oqMainT s loop)
    (hfl : coreProgram.find? loop = some fl) (hpl : fl.params = oqLoopParams)
    (hbl : fl.body = oqLoop0T s loop) (hlp : coreProgram.loop loop = true)
    {rd : Reader} {R : ℕ → Prop} {fp N : ℕ} (hN : N + 1 < ordG)
    {cap flags coefs hsp positions qptrs terms : E} {rounds : List FoldRound} {hsv : List E}
    {w : ℕ → QW} {bp : ℕ → E}
    (hit : ∀ j < N, OqIt0Ok rd R s cd j positions qptrs cap flags coefs hsp terms rounds hsv (w j) (bp j)) :
    RelAtInP coreProgram fs cert rd R (fun _ ↦ False) fp (fs name + (N * fs loop + fs (tailKey loop)))
      name [cap, flags, coefs, hsp, positions, qptrs, terms, gen ^ N, gen ^ 0] []
      ((List.range N).flatMap fun j => oqQE s (w j)) := by
  have hne : loop ≠ name := fun h ↦ by
    subst h
    rw [hfm] at hfl
    cases hfl
    exact (oqMainT_ne_loop s loop s loop).2 (hbm.symm.trans hbl)
  have h := oqMain_relAtInP (rd := rd) (fp := fp) (N := N) (R := R) (m := N * fs loop + fs (tailKey loop)) (cap := cap) (flags := flags)
    (coefs := coefs) (hsp := hsp) (positions := positions) (qptrs := qptrs) (terms := terms)
    (rounds := rounds) (hsv := hsv) (w := (0, [], [])) (bp := 0) (cd := cd) (odd := 0)
    (kl := (List.range N).flatMap fun j => oqQE s (w j)) hP fs cert hs
    hfin (by omega) hfm hpm hbm hne (fun h ↦ absurd h (by decide)) ?_
  · rw [show oqMainPops s 0 (0, [], []) = [] from rfl, List.nil_append] at h
    exact h
  by_cases hN0 : N = 0
  · subst hN0
    have : ¬ (1 + gen ^ 0 ≠ 0) := fun h ↦ (one_add_gen_pow hN).mp h rfl
    split
    · next h => exact absurd h this
    · exact ⟨by ring, by simp⟩
  · have hne : 1 + gen ^ N ≠ 0 := (one_add_gen_pow hN).mpr hN0
    split
    · have := oqLoop0_relAtInP (fp := fp + fs name) hP fs cert hs hfin hfl hpl hbl hlp
        (by omega : N < ordG) hit (by omega)
      simp only [pow_zero] at this
      simp only [hb0, show (0 : ℕ) ≠ 1 by decide, ↓reduceIte]
      exact this
    · next h => exact absurd hne h

end
end LeanVM.Guest.B1
