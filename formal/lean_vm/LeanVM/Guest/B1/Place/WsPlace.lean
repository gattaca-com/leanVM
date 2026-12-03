/-
  LeanVM.Guest.B1.Place.WsPlace

  `weighted_sum` complete placed, popping nothing, by a tree of exactly `wsN` words.
-/

module

public import LeanVM.Guest.B1.Place.LrProof
public import LeanVM.Guest.B1.Place.SqAtE
public import LeanVM.Guest.B1.Place.HelperAtP
public import LeanVM.Guest.B1.Main.RelAtInP
public import LeanVM.Guest.B1.Whir.WsSound
public import LeanVM.Guest.B1.Whir.HelperAll
public import LeanVM.Guest.B1.Opening.QueriesPlaced10
import LeanVM.Guest.StmtsAppend

/-!
# `weighted_sum`, placed

* `loopA_relAtInP`: a loop helper whose block before its tail allocates nothing, calls nothing and hints nothing,
  entered at `1` with the bound `g^n`, is placed by `n` frames and its tail's: `n·fs f + fs (tailKey f)` words,
  from each iteration's valuation (`hstep`, as `loop_complete` takes it) and its loads in `R`.
* `ws1_iter`, `ws2_iter`: one iteration of `weighted_sum`'s loops, honestly, on a memory holding the terms and the
  chain's states.
* `ws_completeAtEP`: `weighted_sum` on `[terms, μ, g^(n / resBatch), g^(n % resBatch)]`, its terms in the caller's
  words, at every frame pointer: its chain (`wsW`) at `fp + fs name`, its loops after it, returning `wsFold μ ds n`.
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Guest.B1.Main (Layout MemL RegionL)
open LeanVM.Guest.B1.Whir
open LeanVM.Protocol.Verifier (gen)

@[expose] public section

/-! ## A loop of atoms, placed exactly -/

variable {fs : FnId → ℕ} {cert : FnId → V → ℕ}

/-- **A loop helper of straight atoms, placed by `n` frames and its tail's.** -/
theorem loopA_relAtInP {f : FnId} {fn : Fn} (hf : coreProgram.find? f = some fn) {A : List Stmt}
    (hflat : A.all Stmt.flat = true) (hstr : A.all Main.Stmt.straight = true)
    (hal : A.filterMap Main.Stmt.allocSz = []) (had : A.filterMap Main.Stmt.addrS = [])
    (hcl : A.filterMap Main.Stmt.callS = []) (hhi : A.filterMap hintS = [])
    {c : ℕ} {targs : List V} (hb : fn.body = A ⧺ [.callIf (.n c) f targs, .ret []])
    {N : E} {rest : List E} {n : ℕ} (hn0 : 0 < n) (hno : n < 2 ^ 64 - 1) (hN : N = gen ^ n)
    {rd : Reader} {R : ℕ → Prop}
    (hstep : ∀ j < n, ∃ σ : Val, fn.params.map σ = gen ^ j :: N :: rest ∧
      AllOk (coreProgram.Rel rd) rd σ A ∧ σ (.n c) = gen ^ j * gen + N ∧
      targs.map σ = gen ^ j * gen :: N :: rest ∧
      ∀ q ∈ A.filterMap B1.Stmt.loadS, ∃ i, (σ q.1).limb 0 * addressOfIndex q.2 = addressOfIndex i ∧ R i)
    (fp : ℕ) :
    RelAtInP coreProgram fs cert rd R (fun _ ↦ False) fp (n * fs f + fs (tailKey f)) f (1 :: N :: rest) [] [] := by
  have hid : fn.id = f := by have := List.find?_some hf; simpa using this
  have hloop : coreProgram.loop f = true := by
    rw [Program.loop_of_find? hf, Fn.loop, hb, hid]
    simp
  set pre := A ⧺ [.callIf (.n c) f targs] with hpre
  have hstr' : pre.all Main.Stmt.straight = true := by simp [hpre, hstr, Main.Stmt.straight]
  have hflat' : pre.all Stmt.flat = true := by simp [hpre, hflat, Stmt.flat]
  have hbody : fn.body = pre ⧺ [.ret []] := by rw [hb, hpre]; simp
  have hK : ∀ j, IsInK (gen ^ j * gen + N) := fun j ↦ by
    rw [hN]; exact isInK_add (isInK_mul (gen_pow_isInK j) (by simpa using gen_pow_isInK 1)) (gen_pow_isInK _)
  have step : ∀ j < n, ∀ (Bt fp c' : ℕ),
      (if j + 1 < n then RelAtInCP coreProgram fs cert rd R (fun _ ↦ False) (fp + fs f) c' Bt 0 f
          (gen ^ (j + 1) :: N :: rest) [] []
        else Bt = fs (tailKey f)) →
      RelAtInCP coreProgram fs cert rd R (fun _ ↦ False) fp c' (fs f + Bt) 0 f (gen ^ j :: N :: rest) [] [] := by
    intro j hj Bt fp c' hT
    obtain ⟨σ, hp, hA, hc, ha, hld⟩ := hstep j hj
    have hw : walk σ fn.body = .ret (pre.flatMap (Main.slEvs σ)) [] := by
      rw [hbody]; exact Main.walk_straight σ [] pre hstr'
    set es := pre.flatMap (Main.slEvs σ) with hes
    have hholds : Stmt.HoldsList (fun _ _ _ ↦ True) rd σ fn.body False (fun r ↦ r = []) := by
      rw [hbody, holdsList_flat_ret _ hflat']
      refine ⟨allOk_append.mpr ⟨allOk_mono (fun _ _ _ _ ↦ trivial) hA, ?_⟩, rfl⟩
      exact allOk_cons.mpr ⟨⟨by rw [hc]; exact hK j, fun _ ↦ trivial⟩, allOk_nil⟩
    have hev : ∀ e ∈ es, e.Holds rd σ := by
      have := walk_sat (P := coreProgram) fn.body (coreProgram_wf fn (List.mem_of_find?_eq_some hf)) hholds
      rw [hw] at this
      exact fun e he ↦ (this.1 e he).1
    obtain ⟨i1, i2, i3, i4⟩ := Main.straight_parts σ pre hstr'
    have hal0 : allocs σ es = [] := by rw [i2, hpre, List.filterMap_append, hal]; rfl
    have hcalls : calls es = [] ++ [⟨f, targs, [], decide (σ (.n c) ≠ 0)⟩] := by
      rw [i4, hpre, List.filterMap_append, hcl]; rfl
    have hhi' : pre.filterMap hintS = [] := by rw [hpre, List.filterMap_append, hhi]; rfl
    have hno' := evs_noHint (σ := σ) hhi'
    have h := relAtInP_of_walk_loop (P := coreProgram) (fs := fs) (cert := cert) (σ := σ) (rd := rd)
      coreProgram_wf (R := R) (D := fun _ ↦ False) (Dk := fun _ ↦ False) (Rt := R) (Dt := fun _ ↦ False)
      (fp := fp) (c := c') (Bt := Bt) (m := 0) (N := 0) (args := gen ^ j :: N :: rest) (rets := [])
      (pss := []) (pt := []) (ps := []) hf hloop hp hw rfl hev hcalls ?_
      (by rw [i1, hpre, List.filterMap_append, hal, hal0]; rfl)
      (fun q hq ↦ by rw [i3, hpre, List.filterMap_append, had] at hq; simp [Main.Stmt.addrS] at hq)
      ⟨rfl, fun _ h ↦ h⟩ (fun i h ↦ Or.inl h) ?_ (fun _ h ↦ h.elim)
      (splice_nil_of _ _ (fun e he ↦ (hno' e he).1) (by simp))
    · rw [hal0] at h
      simpa using h
    · by_cases hl : j + 1 < n
      · rw [ite_eq_left hl] at hT
        have hnz : σ (.n c) ≠ 0 := by
          rw [hc, Ne, gen_pow_add_eq_zero_iff, hN]
          intro h
          have := gen_pow_inj hno (by omega) h
          omega
        simp only [hnz, ne_eq, not_false_eq_true, decide_true, ↓reduceIte]
        rw [ha, gen_pow_mul_gen, hal0, List.sum_nil, Nat.add_zero, Nat.add_zero]
        simpa using hT
      · rw [ite_eq_right hl] at hT
        have hz : σ (.n c) = 0 := by
          rw [hc, gen_pow_add_eq_zero_iff, hN]; congr 1; omega
        simp [hz, hT]
    · intro A' hA'
      rw [B1.loadAddrs_straight σ _ hstr', hpre, List.filterMap_append] at hA'
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hA'
      rw [List.mem_append] at hx
      rcases hx with hx | hx
      · obtain ⟨i, hi, hR⟩ := hld x hx
        exact ⟨i, hi, Or.inr (Or.inl hR)⟩
      · simp [B1.Stmt.loadS] at hx
  have key : ∀ t j, j + 1 + t = n → ∀ fp c', RelAtInCP coreProgram fs cert rd R (fun _ ↦ False) fp c'
      ((t + 1) * fs f + fs (tailKey f)) 0 f (gen ^ j :: N :: rest) [] [] := by
    intro t
    induction t with
    | zero =>
      intro j hj fp c'
      have h := step j (by omega) (fs (tailKey f)) fp c' (by rw [ite_eq_right (by omega)])
      rwa [show (0 + 1) * fs f + fs (tailKey f) = fs f + fs (tailKey f) by ring]
    | succ t ih =>
      intro j hj fp c'
      have h := step j (by omega) ((t + 1) * fs f + fs (tailKey f)) fp c'
        (by rw [ite_eq_left (by omega)]; exact ih (j + 1) (by omega) _ _)
      rwa [show (t + 1 + 1) * fs f + fs (tailKey f) = fs f + ((t + 1) * fs f + fs (tailKey f)) by ring]
  have h := key (n - 1) 0 (by omega) fp (fp + ((n - 1 + 1) * fs f + fs (tailKey f)))
  rw [pow_zero] at h
  have h' := RelAtInCP.relAtInP h
  rw [Nat.add_zero, show n - 1 + 1 = n by omega] at h'
  exact h'

/-! ## The loops' iterations -/

theorem wsSteps_ssa (pp mu : ℕ) : ∀ (js : List ℕ) (h k : ℕ), pp < k → mu < k → h < k →
    SsaP k (wsSteps pp mu js h k).1 (wsSteps pp mu js h k).2.2 ∧
      (wsSteps pp mu js h k).2.1 < (wsSteps pp mu js h k).2.2 ∧
      ∀ p o, (p, o) ∈ loadsOf (wsSteps pp mu js h k).1 → p = pp ∧ o ∈ js
  | [], h, k, _, _, hh => ⟨.nil, hh, by simp [wsSteps, loadsOf]⟩
  | j :: js, h, k, hp, hm, hh => by
    obtain ⟨s1, s2, s3⟩ := wsSteps_ssa pp mu js (k + 2) (k + 3) (by omega) (by omega) (by omega)
    refine ⟨.load le_rfl hp (.add (by omega) (by omega) (by omega) (.mul (by omega) (by omega) (by omega) s1)), s2,
      fun p o hpo ↦ ?_⟩
    simp only [wsSteps, osLd, osAdd, osMul, loadsOf, List.mem_cons] at hpo
    rcases hpo with hpo | hpo
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpo
      exact ⟨rfl, List.mem_cons_self⟩
    · obtain ⟨h1, h2⟩ := s3 p o hpo
      exact ⟨h1, List.mem_cons_of_mem _ h2⟩

theorem wsFold_succ (mu : E) (ds : ℕ → E) (n : ℕ) : wsFold mu ds (n + 1) = wsStep mu (wsFold mu ds n) (ds n) := by
  simp [wsFold, List.range_succ, List.foldl_append]

/-- **One iteration of `weighted_sum`'s batches' loop, honestly**, at `x = g^j`: the batch's terms read, the chain
advanced over them. -/
theorem ws1_iter {rd : Reader} {terms chain mu N : E} {ds : ℕ → E} {n j : ℕ} (hj : j < n)
    (hD : ∀ i < resBatch * n, LoadHolds rd terms i (ds i))
    (hW : ∀ i ≤ n, LoadHolds rd chain i (wsFold mu ds (resBatch * i))) :
    ∃ σ : Val, (osParams 5).map σ = [gen ^ j, N, terms, chain, mu] ∧
      AllOk (coreProgram.Rel rd) rd σ (ws1A ++ osLoopTailA (ws1St.2.2 + 1)) ∧
      σ (.n (ws1St.2.2 + 1 + 2)) = gen ^ j * gen + N ∧
      (.n (ws1St.2.2 + 1 + 4) :: (List.range (5 - 1)).map fun i ↦ V.n (i + 1)).map σ =
        gen ^ j * gen :: [N, terms, chain, mu] ∧
      σ (.n (5 + batchLen)) = terms * gen ^ (resBatch * j) ∧ σ (.n (5 + batchLen + 1)) = chain * gen ^ j ∧
      σ (.n ws1St.2.2) = chain * gen ^ j := by
  obtain ⟨hB, hBl⟩ := osBatchPow_ssaP 5 (by omega)
  set y := 5 + batchLen with hy
  have hA0 : SsaP 5 ((osBatchPow 5).1 ++ [osMul y 2 (osBatchPow 5).2, osMul (y + 1) 3 0]) (y + 2) :=
    hB.append (.mul le_rfl (by omega) hBl (.mul (by omega) (by omega) (by omega) .nil))
  have hL : SsaP (y + 2) [osLd (y + 2) (y + 1) 0] (y + 3) := .load le_rfl (by omega) .nil
  obtain ⟨t1, t2, t3⟩ := wsSteps_ssa y 4 (List.range resBatch) (y + 2) (y + 3) (by omega) (by omega) (by omega)
  change SsaP _ ws1St.1 ws1St.2.2 at t1
  change ws1St.2.1 < ws1St.2.2 at t2
  change ∀ p o, (p, o) ∈ loadsOf ws1St.1 → _ at t3
  have ht1 := t1.le
  set St := ws1St with hStd
  set e := St.2.2 with he
  have hM : SsaP e [osMul e 3 0] (e + 1) := .mul le_rfl (by omega) (by omega) .nil
  set A0 : List Stmt := (osBatchPow 5).1 ++ [osMul y 2 (osBatchPow 5).2, osMul (y + 1) 3 0] with hA0d
  set Rr : List Stmt := [osLd (y + 2) (y + 1) 0] ++ (St.1 ++ [osMul e 3 0]) with hRd
  have hRs : SsaP (y + 2) Rr (e + 1) := hL.append (t1.append hM)
  have hPure := hA0.append hRs
  have hT : SsaP (e + 1) (osLoopTailA (e + 1)) (e + 1 + 5) :=
    .const le_rfl (.mul (by omega) (by omega) (by omega) (.add (by omega) (by omega) (by omega)
      (.const (by omega) (.mul (by omega) (by omega) (by omega) .nil))))
  set v0 : ℕ → E := fun i ↦ [gen ^ j, N, terms, chain, mu].getD i 0 with hv0
  set M := rdMem rd with hM
  set σP : ℕ → E := evalV M (fun _ ↦ 0) 5 v0 (A0 ++ Rr) with hσP
  set σ : Val := fun v ↦ evalV M (fun _ ↦ 0) (e + 1) σP (osLoopTailA (e + 1)) v.idx with hσd
  have hσ : ∀ i < e + 1, σ (.n i) = σP i := fun i hi ↦ hT.toSsa.keep σP i hi
  have hv : ∀ i < 5, σ (.n i) = v0 i := fun i hi ↦ (hσ i (by omega)).trans (hPure.toSsa.keep v0 i hi)
  have e0 : σ (.n 0) = gen ^ j := hv 0 (by omega)
  have e2 : σ (.n 2) = terms := hv 2 (by omega)
  have e3 : σ (.n 3) = chain := hv 3 (by omega)
  have e4 : σ (.n 4) = mu := hv 4 (by omega)
  have okA0 : AllOk (coreProgram.Rel rd) rd σ A0 :=
    ssa_allOk (M := M) (Pt := fun _ ↦ 0) hA0.toSsa v0 σ
      (fun i hi ↦ (hσ i (by omega)).trans (hA0.toSsa.evalV_lt hRs.toSsa v0 hi))
      (hA0.sidesOk fun p o hpo ↦ by simp [hA0d, loadsOf_append, osBatchPow_loads, loadsOf] at hpo)
  have okA0' := okA0
  simp only [hA0d, allOk_append, allOk_cons, allOk_nil, and_true, stmtOk_atom, holds_mul, osMul] at okA0'
  obtain ⟨hpw, m1, m2⟩ := okA0'
  have hX : σ (.n y) = terms * gen ^ (resBatch * j) := by
    rw [m1, osBatchPow_val _ hpw, e0, e2, ← pow_mul, Nat.mul_comm j]
  have hC : σ (.n (y + 1)) = chain * gen ^ j := by rw [m2, e3, e0]
  have hQ : resBatch * j + resBatch ≤ resBatch * n := by
    have : resBatch * (j + 1) ≤ resBatch * n := Nat.mul_le_mul_left _ hj
    rw [Nat.mul_add, Nat.mul_one] at this; exact this
  have hpq : ∀ i < resBatch, LoadHolds rd (σ (.n y)) i (ds (resBatch * j + i)) := fun i hi ↦ by
    rw [hX, loadHolds_mul_gen_pow]; exact hD _ (by omega)
  have hc0 : LoadHolds rd (σ (.n (y + 1))) 0 (wsFold mu ds (resBatch * j)) := by
    rw [hC, loadHolds_mul_gen_pow, Nat.add_zero]; exact hW j hj.le
  have okP : AllOk (coreProgram.Rel rd) rd σ (A0 ++ Rr) := by
    refine ssa_allOk (M := M) (Pt := fun _ ↦ 0) hPure.toSsa v0 σ (fun i hi ↦ hσ i hi) (hPure.sidesOk fun p o hpo ↦ ?_)
    simp only [hA0d, hRd, loadsOf_append, osBatchPow_loads, loadsOf, osMul, osLd, List.nil_append,
      List.append_nil, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hpo
    rcases hpo with hpo | hpo
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpo
      exact (rdMem_of hc0).2
    · obtain ⟨rfl, ho⟩ := t3 p o hpo
      exact (rdMem_of (hpq o (List.mem_range.mp ho))).2
  have okPc := okP
  simp only [hRd, allOk_append] at okPc
  obtain ⟨-, l2, hst, okM⟩ := okPc
  simp only [allOk_cons, allOk_nil, and_true, stmtOk_atom, holds_load, holds_mul, osLd, osMul] at l2 okM
  have va : σ (.n (y + 2)) = wsFold mu ds (resBatch * j) := loadHolds_unique l2 hc0
  obtain ⟨ps, hF, hvs⟩ := wsSteps_val (σ := σ) y 4 (List.range resBatch) (y + 2) (y + 3) hst
  obtain ⟨hpl, hpF⟩ := forall₂_range_to _ _ hF
  have eps : ps = (List.range resBatch).map fun i ↦ ds (resBatch * j + i) := by
    refine List.ext_getElem (by simp [hpl]) fun i h1 h2 ↦ ?_
    simp only [List.getElem_map, List.getElem_range]
    have := hpF i (by omega)
    rw [List.getD_eq_getElem _ _ h1] at this
    exact loadHolds_unique this (hpq i (by simpa using h2))
  have hfin : σ (.n St.2.1) = wsFold mu ds (resBatch * (j + 1)) := by
    change σ (.n (wsSteps y 4 (List.range resBatch) (y + 2) (y + 3)).2.1) = _
    rw [hvs, va, e4, eps, show resBatch * (j + 1) = resBatch * j + resBatch by ring]
    unfold wsFold
    rw [List.range_add, List.map_append, List.foldl_append, List.map_map]
    rfl
  have hE : σ (.n e) = chain * gen ^ j := by rw [okM, e3, e0]
  have okW : AllOk (coreProgram.Rel rd) rd σ [osLd St.2.1 e 1] := by
    simp only [allOk_cons, allOk_nil, and_true, stmtOk_atom, holds_load, osLd]
    rw [hE, loadHolds_mul_gen_pow, hfin]
    exact hW (j + 1) hj
  have okT := ssa_allOk hT.toSsa σP σ (fun i _ ↦ rfl)
    (hT.sidesOk (C := coreProgram.Rel rd) (rd := rd) fun p o hpo ↦ by simp [osLoopTailA, loadsOf] at hpo)
  obtain ⟨tr2, tr4⟩ := osLoopTailA_val okT
  refine ⟨σ, ?_, ?_, ?_, ?_, hX, hC, hE⟩
  · simp only [osParams, List.range_succ, List.range_zero, List.map_cons, List.map_nil,
      List.nil_append, List.cons_append]
    rw [hv 0 (by omega), hv 1 (by omega), hv 2 (by omega), hv 3 (by omega), hv 4 (by omega)]
    rfl
  · have hws : ws1A = (A0 ++ Rr) ++ [osLd St.2.1 e 1] := by
      simp only [ws1A, hA0d, hRd, he, hStd, hy, List.append_assoc, List.cons_append, List.nil_append]
    rw [hws, allOk_append, allOk_append]
    exact ⟨⟨okP, okW⟩, okT⟩
  · rw [tr2, hv 0 (by omega), hv 1 (by omega)]; rfl
  · simp only [List.range_succ, List.range_zero, List.map_cons, List.map_nil, List.nil_append,
      List.cons_append, Nat.zero_add, tr4]
    rw [hv 0 (by omega), hv 1 (by omega), hv 2 (by omega), hv 3 (by omega), hv 4 (by omega)]
    rfl

/-- **One iteration of `weighted_sum`'s rest's loop, honestly**, at `x = g^j`: the term at `tail·x`, the chain at
`rest·x` advanced over it. -/
theorem ws2_iter {rd : Reader} {rest tail mu N : E} {a d : ℕ → E} {n j : ℕ} (hj : j < n)
    (hT : ∀ k < n, LoadHolds rd tail k (d k)) (hR : ∀ t ≤ n, LoadHolds rd rest t (a t))
    (hs : ∀ t < n, a (t + 1) = wsStep mu (a t) (d t)) :
    ∃ σ : Val, (osParams 5).map σ = [gen ^ j, N, rest, tail, mu] ∧
      AllOk (coreProgram.Rel rd) rd σ (ws2A ++ osLoopTailA 12) ∧ σ (.n (12 + 2)) = gen ^ j * gen + N ∧
      (.n (12 + 4) :: (List.range (5 - 1)).map fun i ↦ V.n (i + 1)).map σ = gen ^ j * gen :: [N, rest, tail, mu] ∧
      σ (.n 5) = rest * gen ^ j ∧ σ (.n 7) = tail * gen ^ j ∧ σ (.n 11) = rest * gen ^ j := by
  set x := gen ^ j with hx
  have l0 : LoadHolds rd (rest * x) 0 (a j) := by rw [hx, loadHolds_mul_gen_pow, Nat.add_zero]; exact hR j hj.le
  have l1 : LoadHolds rd (rest * x) 1 ((a j + d j) * mu) := by
    rw [hx, loadHolds_mul_gen_pow, show (a j + d j) * mu = a (j + 1) from (hs j hj).symm]; exact hR (j + 1) hj
  have lt : LoadHolds rd (tail * x) 0 (d j) := by rw [hx, loadHolds_mul_gen_pow, Nat.add_zero]; exact hT j hj
  refine ⟨lrFoldVal [x, N, rest, tail, mu, rest * x, a j, tail * x, d j, a j + d j, (a j + d j) * mu, rest * x,
    gen, x * gen, x * gen + N, gen, x * gen], rfl, ?_, rfl, rfl, rfl, rfl, rfl⟩
  simp only [ws2A, osLoopTailA, List.cons_append, List.nil_append, allOk_cons, allOk_nil, and_true,
    stmtOk_atom, holds_mul, holds_load, holds_add, holds_const, osMul, osLd, osAdd, osCst]
  exact ⟨rfl, l0, rfl, lt, rfl, rfl, rfl, l1, rfl, rfl, rfl, rfl, rfl⟩

/-! ## The loops, placed -/

theorem ws1_loads : (ws1A ++ osLoopTailA (ws1St.2.2 + 1)).filterMap B1.Stmt.loadS =
    (.n (5 + batchLen + 1), 0) :: ((List.range resBatch).map fun o ↦ (V.n (5 + batchLen), o)) ++
      [(.n ws1St.2.2, 1)] := rfl

theorem ws2_loads : (ws2A ++ osLoopTailA 12).filterMap B1.Stmt.loadS = [(.n 5, 0), (.n 7, 0), (.n 11, 1)] := rfl

/-- **The batches' loop placed**, `0 < n` iterations, the terms from `et` and the chain from `ec` in `R`. -/
theorem ws1_relAtInP {l1 : FnId} (hl : FnIs l1 (osParams 5) (wsLoop1Body l1)) {rd : Reader} {R : ℕ → Prop}
    {et ec : ℕ} {mu : E} {ds : ℕ → E} {n : ℕ} (hn0 : 0 < n) (hno : n < 2 ^ 64 - 1)
    (hD : ∀ i < resBatch * n, LoadHolds rd (ofK (addressOfIndex et)) i (ds i))
    (hW : ∀ i ≤ n, LoadHolds rd (ofK (addressOfIndex ec)) i (wsFold mu ds (resBatch * i)))
    (hRD : ∀ i < resBatch * n, R (et + i)) (hRW : ∀ i ≤ n, R (ec + i)) (fp : ℕ) :
    RelAtInP coreProgram fs cert rd R (fun _ ↦ False) fp (n * fs l1 + fs (tailKey l1)) l1
      [1, gen ^ n, ofK (addressOfIndex et), ofK (addressOfIndex ec), mu] [] [] := by
  obtain ⟨fn, hf, hps, hb⟩ := hl
  rw [wsLoop1Body_split] at hb
  have hrb : resBatch = 8 := rfl
  refine loopA_relAtInP hf ws1A_flat rfl rfl rfl rfl rfl hb hn0 hno rfl (fun j hj ↦ ?_) fp
  obtain ⟨σ, hp, hA, hc, ht, hX, hC, hE⟩ := ws1_iter (N := gen ^ n) hj hD hW
  refine ⟨σ, by rw [hps]; exact hp, hA, hc, ht, fun x hx ↦ ?_⟩
  rw [ws1_loads] at hx
  simp only [List.cons_append, List.mem_cons, List.mem_append, List.mem_map, List.mem_range,
    List.not_mem_nil, or_false] at hx
  rcases hx with rfl | ⟨o, ho, rfl⟩ | rfl <;> dsimp only
  · exact ⟨ec + j, by rw [hC, lp_addr, Nat.add_zero], hRW j (by omega)⟩
  · exact ⟨et + (resBatch * j + o), by rw [hX, lp_addr, Nat.add_assoc], hRD _ (by rw [hrb] at ho ⊢; omega)⟩
  · exact ⟨ec + (j + 1), by rw [hE, lp_addr, Nat.add_assoc], hRW (j + 1) (by omega)⟩

/-- **The rest's loop placed**, `0 < n` iterations, the chain from `er` and the terms from `et` in `R`. -/
theorem ws2_relAtInP {l2 : FnId} (hl : FnIs l2 (osParams 5) (wsLoop2Body l2)) {rd : Reader} {R : ℕ → Prop}
    {er et : ℕ} {mu : E} {a d : ℕ → E} {n : ℕ} (hn0 : 0 < n) (hno : n < 2 ^ 64 - 1)
    (hT : ∀ k < n, LoadHolds rd (ofK (addressOfIndex et)) k (d k))
    (hR : ∀ t ≤ n, LoadHolds rd (ofK (addressOfIndex er)) t (a t))
    (hs : ∀ t < n, a (t + 1) = wsStep mu (a t) (d t))
    (hRT : ∀ k < n, R (et + k)) (hRR : ∀ t ≤ n, R (er + t)) (fp : ℕ) :
    RelAtInP coreProgram fs cert rd R (fun _ ↦ False) fp (n * fs l2 + fs (tailKey l2)) l2
      [1, gen ^ n, ofK (addressOfIndex er), ofK (addressOfIndex et), mu] [] [] := by
  obtain ⟨fn, hf, hps, hb⟩ := hl
  rw [wsLoop2Body_split] at hb
  refine loopA_relAtInP hf ws2A_flat rfl rfl rfl rfl rfl hb hn0 hno rfl (fun j hj ↦ ?_) fp
  obtain ⟨σ, hp, hA, hc, ht, h5, h7, h11⟩ := ws2_iter (N := gen ^ n) hj hT hR hs
  refine ⟨σ, by rw [hps]; exact hp, hA, hc, ht, fun x hx ↦ ?_⟩
  rw [ws2_loads] at hx
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl <;> dsimp only
  · exact ⟨er + j, by rw [h5, lp_addr, Nat.add_zero], hRR j (by omega)⟩
  · exact ⟨et + j, by rw [h7, lp_addr, Nat.add_zero], hRT j hj⟩
  · exact ⟨er + (j + 1), by rw [h11, lp_addr, Nat.add_assoc], hRR (j + 1) (by omega)⟩

/-! ## `weighted_sum`, placed -/

/-- `weighted_sum`'s chain at `q` terms: the batches' states, then the rest's. -/
def wsW (mu : E) (ds : ℕ → E) (q : ℕ) : List E :=
  (List.range (q / resBatch + q % resBatch + 1)).map fun e ↦ wsFold mu ds (resN q e)

theorem wsW_length (mu : E) (ds : ℕ → E) (q : ℕ) : (wsW mu ds q).length = q / resBatch + q % resBatch + 1 := by
  simp [wsW]

/-- `weighted_sum`'s tree at `q` terms: its frame, its chain, its loops'. -/
def wsN (fs : FnId → ℕ) (name l1 l2 : FnId) (q : ℕ) : ℕ :=
  fs name + (q / resBatch + q % resBatch + 1) +
    (q / resBatch * fs l1 + fs (tailKey l1) + (q % resBatch * fs l2 + fs (tailKey l2)))

theorem wsBodyA_straight (l1 l2 : FnId) : (wsBodyA l1 l2).all Main.Stmt.straight = true := by
  simp [wsBodyA, osLoopCallR, Main.Stmt.straight, os_powSteps_straight]

theorem wsBodyA_allocs (l1 l2 : FnId) : (wsBodyA l1 l2).filterMap Main.Stmt.allocSz = [(.n 7, .inr (.n 6))] := by
  simp only [wsBodyA, List.filterMap_append, fm_pow_nil Main.Stmt.allocSz (fun _ _ _ ↦ rfl)]
  rfl

theorem wsBodyA_addrs (l1 l2 : FnId) : (wsBodyA l1 l2).filterMap Main.Stmt.addrS = [] := by
  simp only [wsBodyA, List.filterMap_append, fm_pow_nil Main.Stmt.addrS (fun _ _ _ ↦ rfl)]
  rfl

theorem wsBodyA_calls (l1 l2 : FnId) :
    (wsBodyA l1 l2).filterMap Main.Stmt.callS =
      [(some (.n 10), l1, [.n 11, .n 2, .n 0, .n 7, .n 1], []),
        (some (.n (13 + osPowLen resBatch + 2)), l2,
          [.n (13 + osPowLen resBatch + 3), .n 3, .n 12, .n (13 + osPowLen resBatch), .n 1], [])] := by
  simp only [wsBodyA, List.filterMap_append, fm_pow_nil Main.Stmt.callS (fun _ _ _ ↦ rfl)]
  rfl

theorem wsBodyA_loads (l1 l2 : FnId) :
    (wsBodyA l1 l2).filterMap B1.Stmt.loadS = [(.n 7, 0), (.n (13 + osPowLen resBatch + 4), 0)] := by
  simp only [wsBodyA, List.filterMap_append, fm_pow_nil B1.Stmt.loadS (fun _ _ _ ↦ rfl)]
  rfl

theorem ws_noWitList_append : ∀ (a b : List Stmt),
    Stmt.noWitList (a ++ b) = (Stmt.noWitList a && Stmt.noWitList b)
  | [], b => by simp [Stmt.noWitList]
  | s :: a, b => by simp [Stmt.noWitList, ws_noWitList_append a b, Bool.and_assoc]

theorem ws_noWitList_of_all : ∀ {l : List Stmt}, (∀ s ∈ l, Stmt.noWit s = true) → Stmt.noWitList l = true
  | [], _ => rfl
  | s :: l, h => by
    simp only [Stmt.noWitList, h s List.mem_cons_self, ws_noWitList_of_all fun t ht ↦ h t (List.mem_cons_of_mem _ ht),
      Bool.and_self]

theorem wsBody_noWit (l1 l2 : FnId) : Stmt.noWitList (wsBody l1 l2) = true := by
  have hp : Stmt.noWitList (osPowSteps 2 (osPowDigits resBatch) 2 13).1 = true :=
    ws_noWitList_of_all fun s hs ↦ by obtain ⟨d, a, b, rfl⟩ := osPowSteps_mem_mul _ _ _ _ s hs; rfl
  rw [wsBody_split]
  simp only [wsBodyA, osLoopCallR, ws_noWitList_append, hp]
  rfl

/-- A loop's call popping nothing, as a callee: entered when its guard is not zero. -/
theorem kidsFromInP_loopCall {rd : Reader} {σ : Val} {R Dacc Rk : ℕ → Prop} {b m n' : ℕ} {f : FnId}
    {args : List V} {cv : V} {cs : List Call} {pss : List (List Pop)} (hRk : ∀ i, Rk i → R i)
    (h : if σ cv ≠ 0 then RelAtInP coreProgram fs cert rd Rk (fun _ ↦ False) b m f (args.map σ) [] []
      else m = fs (tailKey f))
    (hrest : ∀ Dacc', KidsFromInP coreProgram fs cert rd σ R Dacc' cs pss (b + m) n' (fun _ ↦ False)) :
    KidsFromInP coreProgram fs cert rd σ R Dacc (⟨f, args, [], decide (σ cv ≠ 0)⟩ :: cs) ([] :: pss) b (m + n')
      (fun _ ↦ False) := by
  refine ⟨m, n', Rk, fun _ ↦ False, rfl, fun i hi ↦ Or.inl (hRk i hi), ?_, hrest _⟩
  by_cases hc : σ cv = 0
  · simp only [hc, ne_eq, not_true_eq_false, ↓reduceIte, decide_false, Bool.false_eq_true] at h ⊢
    simpa using h
  · simp only [hc, ne_eq, not_false_eq_true, ↓reduceIte, decide_true, List.map_nil] at h ⊢
    exact h

/-- **`weighted_sum` placed** at `fp`: its chain `wsW` at `fp + fs name`, its loops' trees after it, the terms
from `et` in `R`. -/
theorem ws_relAtInP {name l1 l2 : FnId} (hws : FnIs name (osParams 4) (wsBody l1 l2))
    (hl1 : FnIs l1 (osParams 5) (wsLoop1Body l1)) (hl2 : FnIs l2 (osParams 5) (wsLoop2Body l2))
    {q : ℕ} (hq : q < ordG) {rd : Reader} {R : ℕ → Prop} {fp et : ℕ} {mu : E} {ds : ℕ → E}
    (hD : ∀ i < q, LoadHolds rd (ofK (addressOfIndex et)) i (ds i)) (hRD : ∀ i < q, R (et + i))
    (hW : ReadsAt rd (ofK (addressOfIndex (fp + fs name))) (wsW mu ds q)) :
    RelAtInP coreProgram fs cert rd R (fun _ ↦ False) fp (wsN fs name l1 l2 q) name
      [ofK (addressOfIndex et), mu, gen ^ (q / resBatch), gen ^ (q % resBatch)] [wsFold mu ds q] [] := by
  obtain ⟨fn, hf, hps, hb⟩ := hws
  obtain ⟨B, hBd⟩ : ∃ B, q / resBatch = B := ⟨_, rfl⟩
  obtain ⟨r, hrd⟩ : ∃ r, q % resBatch = r := ⟨_, rfl⟩
  have hrb : resBatch = 8 := rfl
  have hO : ordG = 2 ^ 64 - 1 := rfl
  have hU : u128Bound = 2 ^ 128 := rfl
  have hqd : 8 * B + r = q := by rw [← hBd, ← hrd, hrb]; exact Nat.div_add_mod q 8
  have hr8 : r < 8 := by rw [← hrd, hrb]; exact Nat.mod_lt q (by omega)
  have hRB : resBatch * B = 8 * B := by rw [hrb]
  have hN : wsN fs name l1 l2 q = fs name + (B + r + 1) + (B * fs l1 + fs (tailKey l1) +
      (r * fs l2 + fs (tailKey l2) + 0)) := by simp only [wsN, hBd, hrd, Nat.add_zero]
  rw [hN, hBd, hrd]
  have hg0 : gw 0 = 1 := by rw [Whir.gw_eq (by rw [hU]; omega), pow_zero]
  have hg1 : gw 1 = gen := by rw [Whir.gw_eq (by rw [hU]; omega), pow_one]
  set b := fp + fs name with hbd
  set T : E := ofK (addressOfIndex et) with hTd
  set CH : E := ofK (addressOfIndex b) with hCH
  set gB : E := gen ^ B with hgB
  set gr : E := gen ^ r with hgr
  set pl := osPowLen resBatch with hpl
  set A : List E := [T, mu, gB, gr, gB * gr, gw 1, gB * gr * gw 1, CH, word 0 0, gw 0, gw 0 + gB, gw 0,
    CH * gB] with hA
  set PW := lqPowVals gB (osPowDigits resBatch) 1 with hPW
  set Tl : List E := [T * gB ^ resBatch, gw 0, gw 0 + gr, gw 0, CH * gB * gr, wsFold mu ds q] with hTl
  set vals := A ++ (PW ++ Tl) with hvals
  set σ := lrVal vals with hσ
  have hAl : A.length = 13 := rfl
  have hPWl : PW.length = pl := by rw [hPW, lqPowVals_length, hpl, osPowLen]
  have hvA : ∀ i < 13, σ (.n i) = A.getD i 0 := fun i hi ↦ by
    rw [hσ, lrVal_n, hvals, List.getD_append _ _ _ _ (by rw [hAl]; exact hi)]
  have hvW : ∀ j < pl, σ (.n (13 + j)) = PW.getD j 0 := fun j hj ↦ by
    rw [hσ, lrVal_n, hvals, lr_getD_app hAl (by omega), Nat.add_sub_cancel_left,
      List.getD_append _ _ _ _ (by rw [hPWl]; exact hj)]
  have hvT : ∀ j < 6, σ (.n (13 + pl + j)) = Tl.getD j 0 := fun j hj ↦ by
    rw [hσ, lrVal_n, hvals, lr_getD_app hAl (by omega), lr_getD_app hPWl (by omega)]
    congr 1; omega
  have a0 : σ (.n 0) = T := hvA 0 (by omega)
  have a1 : σ (.n 1) = mu := hvA 1 (by omega)
  have a2 : σ (.n 2) = gB := hvA 2 (by omega)
  have a3 : σ (.n 3) = gr := hvA 3 (by omega)
  have a4 : σ (.n 4) = gB * gr := hvA 4 (by omega)
  have a5 : σ (.n 5) = gw 1 := hvA 5 (by omega)
  have a6 : σ (.n 6) = gB * gr * gw 1 := hvA 6 (by omega)
  have a7 : σ (.n 7) = CH := hvA 7 (by omega)
  have a8 : σ (.n 8) = word 0 0 := hvA 8 (by omega)
  have a9 : σ (.n 9) = gw 0 := hvA 9 (by omega)
  have a10 : σ (.n 10) = gw 0 + gB := hvA 10 (by omega)
  have a11 : σ (.n 11) = gw 0 := hvA 11 (by omega)
  have a12 : σ (.n 12) = CH * gB := hvA 12 (by omega)
  have t0 : σ (.n (13 + pl)) = T * gB ^ resBatch := by have := hvT 0 (by omega); rwa [Nat.add_zero] at this
  have t1 : σ (.n (13 + pl + 1)) = gw 0 := hvT 1 (by omega)
  have t2 : σ (.n (13 + pl + 2)) = gw 0 + gr := hvT 2 (by omega)
  have t3 : σ (.n (13 + pl + 3)) = gw 0 := hvT 3 (by omega)
  have t4 : σ (.n (13 + pl + 4)) = CH * gB * gr := hvT 4 (by omega)
  have t5 : σ (.n (13 + pl + 5)) = wsFold mu ds q := hvT 5 (by omega)
  have hpowW := lq_powSteps_complete (C := fun _ _ _ ↦ True) (rd := rd) (σ := σ) 2
    (osPowDigits resBatch) 2 13 1 (by rw [pow_one]) (fun j hj ↦ by
      rw [a2] at hj ⊢; exact hvW j (by rw [← hPWl]; exact hj))
  rw [a2, batch_digits] at hpowW
  -- the chain's cells
  have hWl : (wsW mu ds q).length = B + r + 1 := by rw [wsW_length, hBd, hrd]
  have hld : ∀ e ≤ B + r, LoadHolds rd CH e (wsFold mu ds (resN q e)) := fun e he ↦ by
    have := hW e (by rw [hWl]; omega)
    simpa [wsW] using this
  have hbat : ∀ i ≤ B, resN q i = resBatch * i := fun i hi ↦ resN_batch (by rw [hBd]; exact hi)
  have hrest : ∀ t, resN q (B + t) = resBatch * B + t := fun t ↦ by
    have := resN_rest q t; rwa [hBd] at this
  have hl0 : LoadHolds rd CH 0 (word 0 0) := by
    have := hld 0 (by omega)
    rwa [hbat 0 (by omega), Nat.mul_zero, show wsFold mu ds 0 = 0 from rfl, ← word_zero] at this
  have hE4 : CH * gB * gr = CH * gen ^ (B + r) := by rw [hgB, hgr, pow_add, mul_assoc]
  have hlq : LoadHolds rd (CH * gB * gr) 0 (wsFold mu ds q) := by
    rw [hE4, loadHolds_mul_gen_pow, Nat.add_zero]
    have := hld (B + r) le_rfl
    rwa [hrest, hRB, hqd] at this
  have hok : Whir.AllOk (fun _ _ _ ↦ True) rd σ (wsBodyA l1 l2) := by
    simp only [wsBodyA, osLoopCallR, allOk_append]
    refine ⟨⟨⟨⟨⟨⟨?_, ?_⟩, ?_⟩, hpowW.1⟩, ?_⟩, ?_⟩, ?_⟩
    · refine allOk_cons.mpr ⟨(holds_mul (rd := rd) _ _ _).mpr ?_, allOk_cons.mpr ⟨(holds_const (rd := rd) _ _).mpr a5,
        allOk_cons.mpr ⟨(holds_mul (rd := rd) _ _ _).mpr ?_, allOk_cons.mpr ⟨trivial, allOk_cons.mpr
          ⟨(holds_const (rd := rd) _ _).mpr a8, allOk_cons.mpr ⟨(holds_load (rd := rd) _ _ _).mpr ?_, allOk_nil⟩⟩⟩⟩⟩⟩
      · rw [a4, a2, a3]
      · rw [a6, a4, a5]
      · rw [a7, a8]; exact hl0
    · refine allOk_cons.mpr ⟨(holds_const (rd := rd) _ _).mpr a9, allOk_cons.mpr ⟨(holds_add (rd := rd) _ _ _).mpr ?_,
        allOk_cons.mpr ⟨(holds_const (rd := rd) _ _).mpr a11, allOk_cons.mpr ⟨⟨?_, fun _ ↦ trivial⟩, allOk_nil⟩⟩⟩⟩
      · rw [a10, a9, a2]
      · rw [a10, hg0]; exact isInK_one_add_gen_pow B
    · exact allOk_cons.mpr ⟨(holds_mul (rd := rd) _ _ _).mpr (by rw [a12, a7, a2]), allOk_nil⟩
    · exact allOk_cons.mpr ⟨(holds_mul (rd := rd) _ _ _).mpr (by rw [t0, a0, hpowW.2]), allOk_nil⟩
    · refine allOk_cons.mpr ⟨(holds_const (rd := rd) _ _).mpr t1, allOk_cons.mpr ⟨(holds_add (rd := rd) _ _ _).mpr ?_,
        allOk_cons.mpr ⟨(holds_const (rd := rd) _ _).mpr t3, allOk_cons.mpr ⟨⟨?_, fun _ ↦ trivial⟩, allOk_nil⟩⟩⟩⟩
      · rw [t2, t1, a3]
      · rw [t2, hg0]; exact isInK_one_add_gen_pow r
    · refine allOk_cons.mpr ⟨(holds_mul (rd := rd) _ _ _).mpr (by rw [t4, a12, a3]),
        allOk_cons.mpr ⟨(holds_load (rd := rd) _ _ _).mpr ?_, allOk_nil⟩⟩
      rw [t4, t5]; exact hlq
  have hstr := wsBodyA_straight l1 l2
  have hw := Main.walk_straight σ [.n (13 + pl + 5)] (wsBodyA l1 l2) hstr
  rw [← wsBody_split, ← hb] at hw
  obtain ⟨i1, i2, i3, i4⟩ := Main.straight_parts σ (wsBodyA l1 l2) hstr
  set es := (wsBodyA l1 l2).flatMap (Main.slEvs σ) with hes
  have hsz : B + r + 1 < 2 ^ 64 - 1 := by rw [hO] at hq; omega
  have hallocs : allocs σ es = [B + r + 1] := by
    rw [i2, wsBodyA_allocs]
    simp only [List.map_cons, List.map_nil, Sum.elim_inr, a6, hg1]
    rw [show gB * gr * gen = gen ^ (B + r + 1) by rw [hgB, hgr]; ring, logG_gen_pow hsz]
  have hcalls : calls es = [⟨l1, [.n 11, .n 2, .n 0, .n 7, .n 1], [], decide (σ (.n 10) ≠ 0)⟩,
      ⟨l2, [.n (13 + pl + 3), .n 3, .n 12, .n (13 + pl), .n 1], [], decide (σ (.n (13 + pl + 2)) ≠ 0)⟩] := by
    rw [i4, wsBodyA_calls]
    rfl
  have hown : ∀ i, b ≤ i → i < b + (B + r + 1) → ownData cert fp (fp + fs name) name (allocs σ es) es i :=
    fun i h1 h2 ↦ by
      rw [hallocs]
      exact Or.inl ⟨(B + r + 1, b), by simp [bases, b], h1, h2⟩
  have hnw : ∀ e ∈ es, e.noWit := by
    have := walk_noWit (σ := σ) fn.body (by rw [hb]; exact wsBody_noWit l1 l2)
    rw [hw] at this
    exact this
  have h := relAtInP_of_walk (P := coreProgram) (fs := fs) (cert := cert) (σ := σ) (rd := rd)
    coreProgram_wf (R := R) (D := fun _ ↦ False) (Dk := fun _ ↦ False) (fp := fp)
    (N := B * fs l1 + fs (tailKey l1) + (r * fs l2 + fs (tailKey l2) + 0))
    (args := [T, mu, gB, gr]) (rets := [wsFold mu ds q]) (pss := [[], []]) (ps := [])
    hf (Or.inl (lr_notLoop hf (by simp) (hb.trans (wsBody_split _ _)))) (by
      rw [hps]; simp only [osParams, List.range_succ, List.range_zero, List.map_cons, List.map_nil,
        List.nil_append, List.cons_append]
      rw [a0, a1, a2, a3]) hw (by simp only [List.map_cons, List.map_nil, t5])
    (lr_slEvs_holds (lr_slOk_of_allOk hok))
    (by rw [i1, wsBodyA_allocs, hallocs]; simp [bases, a7, hCH, b])
    (fun q' hq' ↦ by rw [i3, wsBodyA_addrs] at hq'; simp at hq')
    ?_ (fun A' hA' ↦ ?_) (fun _ h ↦ h.elim) (splice_nil_of _ _ hnw (by simp))
  · simp only [hallocs, List.sum_cons, List.sum_nil, Nat.add_zero] at h
    exact h
  · rw [hcalls, hallocs, List.sum_cons, List.sum_nil, Nat.add_zero]
    set Rk : ℕ → Prop := fun i ↦ R i ∨ (b ≤ i ∧ i < b + (B + r + 1)) with hRk
    have hreg : ∀ i, Rk i → R i ∨ ownData cert fp (fp + fs name) name [B + r + 1] es i := by
      intro i hi
      rcases hi with h | h
      · exact Or.inl h
      · exact Or.inr (by rw [← hallocs]; exact hown i h.1 h.2)
    have hargs1 : ([.n 11, .n 2, .n 0, .n 7, .n 1] : List V).map σ =
        [1, gen ^ B, ofK (addressOfIndex et), ofK (addressOfIndex b), mu] := by
      simp only [List.map_cons, List.map_nil]
      rw [a11, a2, a0, a7, a1, hg0]
    have hargs2 : ([.n (13 + pl + 3), .n 3, .n 12, .n (13 + pl), .n 1] : List V).map σ =
        [1, gen ^ r, ofK (addressOfIndex (b + B)), ofK (addressOfIndex (et + resBatch * B)), mu] := by
      simp only [List.map_cons, List.map_nil]
      rw [t3, a3, a12, t0, a1, hg0, hCH, hTd, hgB, lr_addr_mul, ← pow_mul, Nat.mul_comm B resBatch, lr_addr_mul]
    refine kidsFromInP_loopCall (Rk := Rk) hreg ?_ fun _ ↦ kidsFromInP_loopCall (Rk := Rk) hreg ?_ fun _ ↦
      ⟨rfl, fun _ h ↦ h.elim⟩
    · rw [hargs1, a10, hg0]
      by_cases hB0 : B = 0
      · have : ¬ (1 + gB ≠ 0) := fun h ↦ (one_add_gen_pow (by rw [hO]; omega)).mp h hB0
        simp only [this, ↓reduceIte, hB0, Nat.zero_mul, Nat.zero_add]
      · have hne : 1 + gB ≠ 0 := (one_add_gen_pow (by rw [hO]; omega)).mpr hB0
        simp only [hne, ne_eq, not_false_eq_true, ↓reduceIte]
        refine ws1_relAtInP hl1 (by omega) (by omega) (fun i hi ↦ hD i (by rw [hrb] at hi; omega))
          (fun i hi ↦ ?_) (fun i hi ↦ Or.inl (hRD i (by rw [hrb] at hi; omega)))
          (fun i hi ↦ Or.inr ⟨by omega, by omega⟩) _
        have := hld i (by omega)
        rwa [hbat i hi] at this
    · rw [hargs2, t2, hg0]
      by_cases hr0 : r = 0
      · have : ¬ (1 + gr ≠ 0) := fun h ↦ (one_add_gen_pow (by rw [hO]; omega)).mp h hr0
        simp only [this, ↓reduceIte, hr0, Nat.zero_mul, Nat.zero_add]
      · have hne : 1 + gr ≠ 0 := (one_add_gen_pow (by rw [hO]; omega)).mpr hr0
        simp only [hne, ne_eq, not_false_eq_true, ↓reduceIte]
        refine ws2_relAtInP hl2 (by omega) (by omega) (a := fun t ↦ wsFold mu ds (resBatch * B + t))
          (d := fun k ↦ ds (resBatch * B + k)) (fun k hk ↦ ?_) (fun t ht ↦ ?_)
          (fun t _ ↦ by rw [← Nat.add_assoc, wsFold_succ])
          (fun k hk ↦ Or.inl (by rw [Nat.add_assoc]; exact hRD _ (by omega)))
          (fun t ht ↦ Or.inr ⟨by omega, by omega⟩) _
        · rw [← lr_addr_mul, loadHolds_mul_gen_pow]; exact hD _ (by omega)
        · have := hld (B + t) (by omega)
          rwa [hrest, ← loadHolds_mul_gen_pow, lr_addr_mul] at this
  · rw [B1.loadAddrs_straight σ _ hstr] at hA'
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hA'
    rw [wsBodyA_loads] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl <;> dsimp only
    · rw [a7]
      refine ⟨b + 0 + 0, ?_, Or.inl (hown _ (by omega) (by omega))⟩
      rw [← lp_addr, pow_zero, mul_one]
    · rw [t4, hE4]
      exact ⟨b + (B + r) + 0, lp_addr _ _ _, Or.inl (hown _ (by omega) (by omega))⟩

/-- **`weighted_sum` is complete placed, popping nothing, by exactly `wsN` words**: on terms `ds` at `et` in the
caller's words, it returns `wsFold μ ds q`. -/
theorem ws_completeAtEP {name l1 l2 : FnId} (hws : FnIs name (osParams 4) (wsBody l1 l2))
    (hl1 : FnIs l1 (osParams 5) (wsLoop1Body l1)) (hl2 : FnIs l2 (osParams 5) (wsLoop2Body l2))
    (κ : ℕ) {q : ℕ} (hq : q < ordG) (Lin : Layout) (et : ℕ) (mu : E) (ds : ℕ → E)
    (hreg : ∀ i < q, RegionL Lin (et + i))
    (hmem : ∀ rd, LowDef κ rd → MemL rd Lin → ∀ i < q, LoadHolds rd (ofK (addressOfIndex et)) i (ds i)) :
    CompleteAtEP fs cert κ name Lin [ofK (addressOfIndex et), mu, gen ^ (q / resBatch), gen ^ (q % resBatch)]
      (Returns [wsFold mu ds q]) (wsN fs name l1 l2 q) (fun _ ↦ []) := by
  intro fp
  refine ⟨[(fp + fs name, wsW mu ds q)], [wsFold mu ds q], [], ⟨rfl, rfl⟩, ?_, ?_, fun rd hl hm ↦ ?_⟩
  · intro e he
    simp only [List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at he
    subst he
    simp only [wsW_length, wsN]
    omega
  · simp [DisjL]
  · have hm' : MemL rd ([(fp + fs name, wsW mu ds q)] ++ Lin) := by simpa using hm
    obtain ⟨hW, hLin⟩ := Main.memL_append.mp hm'
    have h := ws_relAtInP (fs := fs) (cert := cert) hws hl1 hl2 hq (R := RegionL Lin) (fp := fp)
      (hmem rd hl hLin) hreg (hW _ List.mem_cons_self)
    have hD : RegionL ([] : Layout) = fun _ ↦ False := by funext i; simp [RegionL]
    rw [hD]
    exact h

/-- **The guest's chain of the queries' folds is `weighted_sum`'s** over their count. -/
theorem oqChain_eq_wsFold {odd base : ℕ} (hodd : odd ≤ 1) (hob : base = 1 ∨ odd = 0) (mu : E) (ds : ℕ → E) :
    ∀ N, oqChain odd base mu ds N = wsFold mu ds (oqCount odd base N)
  | 0 => by
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hodd with rfl | rfl
    · by_cases hb : base = 1 <;> simp [oqChain, oqCount, hb, wsFold]
    · rcases hob with hb | h
      · simp [oqChain, oqCount, hb, wsFold, wsStep]
      · omega
  | N + 1 => by
    have ih := oqChain_eq_wsFold hodd hob mu ds N
    by_cases hb : base = 1
    · simp only [oqChain, oqCount, hb, ↓reduceIte] at ih ⊢
      rw [ih, show odd + 2 * (N + 1) = odd + 2 * N + 1 + 1 by ring, wsFold_succ, wsFold_succ]
      rfl
    · have h0 : odd = 0 := hob.resolve_left hb
      simp only [oqChain, oqCount, hb, ↓reduceIte] at ih ⊢
      rw [ih, wsFold_succ]
      rfl


/-- `weighted_sum`'s entry of `wsTable`: its name, its batches' loop and its rest's loop. -/
abbrev wsEntry : FnId × FnId × FnId := wsTable.headD (0, 0, 0)

theorem wsEntry_ok : FnIs wsEntry.1 (osParams 4) (wsBody wsEntry.2.1 wsEntry.2.2) ∧
    FnIs wsEntry.2.1 (osParams 5) (wsLoop1Body wsEntry.2.1) ∧ FnIs wsEntry.2.2 (osParams 5) (wsLoop2Body wsEntry.2.2) :=
  wsTable_ok _ List.mem_cons_self

theorem wsEntry_name : wsEntry.1 = fn_idx% «weighted_sum» := rfl

end
end LeanVM.Guest.B1
