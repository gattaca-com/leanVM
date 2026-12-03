/-
  LeanVM.Guest.B1.Whir.WsSound

  `weighted_sum` (the chain `h ← (h + v)·μ` over a run of terms: the batches' loop, then the
  rest's), soundly.
-/

module

public import LeanVM.Guest.B1.Whir.LrSound
import LeanVM.Guest.StmtsAppend

/-!
# `weighted_sum`, soundly

`MeaningWeightedSum`: on `[terms, mu, g^(n / resBatch), g^(n % resBatch)]`, `n < ord g`, for the
terms `ds` at `terms`, the return is the chain `h ← (h + d)·μ` over `ds 0 .. ds (n - 1)` from `0`
(`wsFold`). `ws_sound`: a call of a function whose body and loops are the templates establishes it.
-/

namespace LeanVM.Guest.B1.Whir

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest LeanVM.Guest.B1
open LeanVM.Guest.Value LeanVM.Protocol LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

variable {P : Program} {rd : Reader}

/-- A step of the chain `h ← (h + d)·μ`. -/
def wsStep (mu h d : E) : E := (h + d) * mu

/-- The chain `h ← (h + d)·μ` over the first `n` terms `ds` from `0`. -/
def wsFold (mu : E) (ds : ℕ → E) (n : ℕ) : E := ((List.range n).map ds).foldl (wsStep mu) 0

/-- **What `weighted_sum` establishes** on `[terms, mu, g^(n / resBatch), g^(n % resBatch)]`. -/
def MeaningWeightedSum (rd : Reader) (args rets : List E) : Prop :=
  ∀ n < ordG, args.getD 2 0 = gen ^ (n / resBatch) → args.getD 3 0 = gen ^ (n % resBatch) →
    ∀ ds : ℕ → E, (∀ k < n, LoadHolds rd (args.getD 0 0) k (ds k)) →
      rets = [wsFold (args.getD 1 0) ds n]

/-- **The chain times `λ^n`**, `λ·μ = 1`: `Σ_k λ^k d_k`. -/
theorem wsFold_mul_pow {lam mu : E} (hlm : lam * mu = 1) (ds : ℕ → E) (n : ℕ) :
    lam ^ n * wsFold mu ds n = ∑ k ∈ Finset.range n, lam ^ k * ds k := by
  have h := chain_mul_pow hlm (fun p ↦ p) ((List.range n).map ds) 0
  simp only [List.length_map, List.length_range, zero_add] at h
  rw [wsFold, show wsStep mu = fun a p ↦ (a + p) * mu from rfl, h]
  refine Finset.sum_congr rfl fun k hk ↦ ?_
  have hk' := Finset.mem_range.mp hk
  simp [List.getD_eq_getElem?_getD, hk']

/-! ## The steps -/

theorem wsSteps_val {C : CallRel} {σ : Val} (pp mu : ℕ) :
    ∀ (js : List ℕ) (h k : ℕ), AllOk C rd σ (wsSteps pp mu js h k).1 →
      ∃ ps : List E, List.Forall₂ (fun j p ↦ LoadHolds rd (σ (.n pp)) j p) js ps ∧
        σ (.n (wsSteps pp mu js h k).2.1) = ps.foldl (wsStep (σ (.n mu))) (σ (.n h))
  | [], _, _, _ => ⟨[], .nil, rfl⟩
  | j :: js, h, k, hok => by
    simp only [wsSteps, allOk_cons, stmtOk_atom, holds_load, holds_add, holds_mul, osLd, osAdd,
      osMul] at hok ⊢
    obtain ⟨l, a, m, hr⟩ := hok
    obtain ⟨ps, hF, hv⟩ := wsSteps_val pp mu js (k + 2) (k + 3) hr
    refine ⟨σ (.n k) :: ps, .cons l hF, ?_⟩
    rw [hv, List.foldl_cons, m, a]
    rfl

theorem wsSteps_flat (pp mu : ℕ) : ∀ (js : List ℕ) (h k : ℕ), (wsSteps pp mu js h k).1.all Stmt.flat = true
  | [], _, _ => rfl
  | j :: js, h, k => by simp [wsSteps, Stmt.flat, wsSteps_flat pp mu js]

/-! ## The batches' loop -/

/-- **One iteration of the batches' loop at `x`**: `resBatch` terms read at `terms·x^resBatch`, the chain at
`chain·x` (cell `0`) advanced over them into cell `1`. -/
def WsIter (rd : Reader) (mu terms chain x : E) : Prop :=
  ∃ (a : E) (ps : List E), ps.length = resBatch ∧
    (∀ i < resBatch, LoadHolds rd (terms * x ^ resBatch) i (ps.getD i 0)) ∧
    LoadHolds rd (chain * x) 0 a ∧ LoadHolds rd (chain * x) 1 (ps.foldl (wsStep mu) a)

/-- The batches' loop's steps. -/
def ws1St : List Stmt × ℕ × ℕ :=
  wsSteps (5 + batchLen) 4 (List.range resBatch) (5 + batchLen + 2) (5 + batchLen + 3)

/-- The batches' loop's body before its tail. -/
def ws1A : List Stmt :=
  (osBatchPow 5).1 ⧺ [osMul (5 + batchLen) 2 (osBatchPow 5).2, osMul (5 + batchLen + 1) 3 0,
    osLd (5 + batchLen + 2) (5 + batchLen + 1) 0] ⧺ ws1St.1 ⧺ [osMul ws1St.2.2 3 0, osLd ws1St.2.1 ws1St.2.2 1]

theorem wsLoop1Body_split (name : FnId) :
    wsLoop1Body name = (ws1A ++ osLoopTailA (ws1St.2.2 + 1)) ⧺
      [.callIf (.n (ws1St.2.2 + 1 + 2)) name
        (.n (ws1St.2.2 + 1 + 4) :: (List.range (5 - 1)).map fun i ↦ .n (i + 1)), .ret []] := by
  simp only [wsLoop1Body, ws1A, ws1St, osLoopTail_split, List.append_assoc]

theorem ws1A_flat : (ws1A ++ osLoopTailA (ws1St.2.2 + 1)).all Stmt.flat = true := by
  simp [ws1A, ws1St, osLoopTailA, wsSteps_flat, osBatchPow, osPowSteps_flat, Stmt.flat]

theorem wsLoop1_step {C : CallRel} (σ : Val) (x N terms chain mu : E)
    (hp : (osParams 5).map σ = [x, N, terms, chain, mu])
    (hA : AllOk C rd σ (ws1A ++ osLoopTailA (ws1St.2.2 + 1))) :
    WsIter rd mu terms chain x ∧ σ (.n (ws1St.2.2 + 1 + 2)) = x * gen + N ∧
      (.n (ws1St.2.2 + 1 + 4) :: (List.range (5 - 1)).map fun i ↦ V.n (i + 1)).map σ =
        x * gen :: [N, terms, chain, mu] := by
  simp only [osParams, List.range_succ, List.range_zero, List.map_cons, List.map_nil,
    List.nil_append, List.cons.injEq, and_true, List.cons_append] at hp
  obtain ⟨h0, h1, h2, h3, h4⟩ := hp
  rw [allOk_append] at hA
  obtain ⟨hA, hT⟩ := hA
  obtain ⟨t2, t4⟩ := osLoopTailA_val hT
  refine ⟨?_, by rw [t2, h0, h1], ?_⟩
  · unfold ws1A at hA
    simp only [allOk_append, allOk_cons, allOk_nil, and_true, stmtOk_atom, holds_mul, holds_load,
      osMul, osLd] at hA
    obtain ⟨⟨⟨hpw, m1, m2, l3⟩, hst⟩, m4, l5⟩ := hA
    have hP : σ (.n (5 + batchLen)) = terms * x ^ resBatch := by
      rw [m1, osBatchPow_val _ hpw, h0, h2]
    obtain ⟨ps, hF, hv⟩ := wsSteps_val (5 + batchLen) 4 (List.range resBatch) (5 + batchLen + 2)
      (5 + batchLen + 3) hst
    obtain ⟨hl, hF⟩ := forall₂_range_to _ _ hF
    rw [hP] at hF
    rw [m2, h3, h0] at l3
    rw [m4, h3, h0] at l5
    have e : σ (.n ws1St.2.1) = ps.foldl (wsStep mu) (σ (.n (5 + batchLen + 2))) := by rw [← h4]; exact hv
    rw [e] at l5
    exact ⟨σ (.n (5 + batchLen + 2)), ps, hl, hF, l3, l5⟩
  · simp only [List.range_succ, List.range_zero, List.map_cons, List.map_nil, List.nil_append,
      List.cons_append, Nat.zero_add, t4, h0, h1, h2, h3, h4]

/-- **The batches' loop, soundly**: entered from `1` with the bound `g^n`, `0 < n < ord g`. -/
theorem wsLoop1_sound {name : FnId} (hl : FnIsP P name (osParams 5) (wsLoop1Body name)) {n : ℕ}
    (hn0 : 0 < n) (hn : n < ordG) (terms chain mu : E)
    (hg : 1 + gen ^ n ≠ 0 → P.Rel rd name [1, gen ^ n, terms, chain, mu] []) :
    ∀ j < n, WsIter rd mu terms chain (gen ^ j) := by
  obtain ⟨fn, hf, hps, hb⟩ := hl
  rw [wsLoop1Body_split] at hb
  refine loop_guarded (rest := [terms, chain, mu]) hn0 hn rfl (loop_sound_flat hf ws1A_flat hb ?_) hg
  intro σ x hp hA
  rw [hps] at hp
  exact wsLoop1_step σ x (gen ^ n) terms chain mu hp hA

/-- **The batches' chain**: from `chain[0] = a0`, after `j ≤ n` iterations `chain[j]` is the chain from `a0` over
the first `resBatch·j` terms `ds` in memory. -/
theorem wsChainF {mu terms chain : E} {n : ℕ} {ds : ℕ → E} {a0 : E}
    (hD : ∀ i < resBatch * n, LoadHolds rd terms i (ds i)) (h0 : LoadHolds rd chain 0 a0)
    (hit : ∀ j < n, WsIter rd mu terms chain (gen ^ j)) :
    ∀ j ≤ n, LoadHolds rd chain j (((List.range (resBatch * j)).map ds).foldl (wsStep mu) a0) := by
  intro j
  induction j with
  | zero => intro _; simpa using h0
  | succ j ih =>
    intro hj
    obtain ⟨a, ps, hl, hps, la, lb⟩ := hit j (by omega)
    have i0 := ih (by omega)
    have hx : (gen ^ j) ^ resBatch = gen ^ (resBatch * j) := by rw [← pow_mul, Nat.mul_comm]
    rw [loadHolds_mul_gen_pow, Nat.add_zero] at la
    rw [loadHolds_mul_gen_pow] at lb
    have ea : a = ((List.range (resBatch * j)).map ds).foldl (wsStep mu) a0 := loadHolds_unique la i0
    have eps : ps = (List.range resBatch).map fun i ↦ ds (resBatch * j + i) := by
      refine List.ext_getElem (by simp [hl]) fun i h1 h2 ↦ ?_
      have := hps i (by omega)
      rw [hx, loadHolds_mul_gen_pow, List.getD_eq_getElem _ _ h1] at this
      simp only [List.getElem_map, List.getElem_range]
      exact loadHolds_unique this (hD (resBatch * j + i) (by simp at h2; nlinarith))
    rw [ea, eps, ← List.foldl_append] at lb
    rw [show resBatch * (j + 1) = resBatch * j + resBatch by ring, List.range_add, List.map_append,
      List.map_map]
    exact lb

/-! ## The rest's loop -/

/-- **One iteration of the rest's loop at `x`**: the term at `tail·x`, the chain at `rest·x` (cell `0`) advanced over
it into cell `1`. -/
def WsRestIter (rd : Reader) (mu tail rest x : E) : Prop :=
  ∃ a p : E, LoadHolds rd (tail * x) 0 p ∧ LoadHolds rd (rest * x) 0 a ∧
    LoadHolds rd (rest * x) 1 (wsStep mu a p)

/-- The rest's loop's body before its tail. -/
def ws2A : List Stmt :=
  [osMul 5 2 0, osLd 6 5 0, osMul 7 3 0, osLd 8 7 0, osAdd 9 6 8, osMul 10 9 4, osMul 11 2 0, osLd 10 11 1]

theorem wsLoop2Body_split (name : FnId) :
    wsLoop2Body name = (ws2A ++ osLoopTailA 12) ⧺
      [.callIf (.n (12 + 2)) name (.n (12 + 4) :: (List.range (5 - 1)).map fun i ↦ .n (i + 1)), .ret []] := by
  simp only [wsLoop2Body, ws2A, osLoopTail_split, List.append_assoc]

theorem ws2A_flat : (ws2A ++ osLoopTailA 12).all Stmt.flat = true := by
  simp [ws2A, osLoopTailA, Stmt.flat]

theorem wsLoop2_step {C : CallRel} (σ : Val) (x N rest tail mu : E)
    (hp : (osParams 5).map σ = [x, N, rest, tail, mu]) (hA : AllOk C rd σ (ws2A ++ osLoopTailA 12)) :
    WsRestIter rd mu tail rest x ∧ σ (.n (12 + 2)) = x * gen + N ∧
      (.n (12 + 4) :: (List.range (5 - 1)).map fun i ↦ V.n (i + 1)).map σ = x * gen :: [N, rest, tail, mu] := by
  simp only [osParams, List.range_succ, List.range_zero, List.map_cons, List.map_nil,
    List.nil_append, List.cons.injEq, and_true, List.cons_append] at hp
  obtain ⟨h0, h1, h2, h3, h4⟩ := hp
  rw [allOk_append] at hA
  obtain ⟨hA, hT⟩ := hA
  obtain ⟨t2, t4⟩ := osLoopTailA_val hT
  refine ⟨?_, by rw [t2, h0, h1], ?_⟩
  · simp only [ws2A, allOk_cons, allOk_nil, and_true, stmtOk_atom, holds_mul, holds_load, holds_add, osMul,
      osLd, osAdd] at hA
    obtain ⟨m5, l6, m7, l8, a9, m10, m11, l10⟩ := hA
    rw [m5, h2, h0] at l6
    rw [m7, h3, h0] at l8
    rw [m11, h2, h0] at l10
    have e : σ (.n 10) = wsStep mu (σ (.n 6)) (σ (.n 8)) := by simp only [wsStep, m10, a9, h4]
    rw [e] at l10
    exact ⟨σ (.n 6), σ (.n 8), l8, l6, l10⟩
  · simp only [List.range_succ, List.range_zero, List.map_cons, List.map_nil, List.nil_append,
      List.cons_append, Nat.zero_add, t4, h0, h1, h2, h3, h4]

/-- **The rest's loop, soundly**: entered from `1` with the bound `g^n`, `0 < n < ord g`. -/
theorem wsLoop2_sound {name : FnId} (hl : FnIsP P name (osParams 5) (wsLoop2Body name)) {n : ℕ}
    (hn0 : 0 < n) (hn : n < ordG) (rest tail mu : E)
    (hg : 1 + gen ^ n ≠ 0 → P.Rel rd name [1, gen ^ n, rest, tail, mu] []) :
    ∀ j < n, WsRestIter rd mu tail rest (gen ^ j) := by
  obtain ⟨fn, hf, hps, hb⟩ := hl
  rw [wsLoop2Body_split] at hb
  refine loop_guarded (rest := [rest, tail, mu]) hn0 hn rfl (loop_sound_flat hf ws2A_flat hb ?_) hg
  intro σ x hp hA
  rw [hps] at hp
  exact wsLoop2_step σ x (gen ^ n) rest tail mu hp hA

/-- **The rest's chain**: from `rest[0] = a`, after `j ≤ n` iterations `rest[j]` is the chain from `a` over the terms
`ds 0 .. ds (j - 1)` at `tail`. -/
theorem wsRestChain {mu tail rest : E} {n : ℕ} {ds : ℕ → E} {a : E}
    (hD : ∀ i < n, LoadHolds rd tail i (ds i)) (h0 : LoadHolds rd rest 0 a)
    (hit : ∀ j < n, WsRestIter rd mu tail rest (gen ^ j)) :
    ∀ j ≤ n, LoadHolds rd rest j (((List.range j).map ds).foldl (wsStep mu) a) := by
  intro j
  induction j with
  | zero => intro _; simpa using h0
  | succ j ih =>
    intro hj
    obtain ⟨b, p, lp, la, lb⟩ := hit j (by omega)
    have i0 := ih (by omega)
    rw [loadHolds_mul_gen_pow, Nat.add_zero] at lp la
    rw [loadHolds_mul_gen_pow] at lb
    rw [loadHolds_unique la i0, loadHolds_unique lp (hD j (by omega))] at lb
    rw [List.range_succ, List.map_append, List.foldl_append]
    simpa using lb

/-! ## `weighted_sum` -/

/-- `weighted_sum`'s body but its return. -/
def wsBodyA (l1 l2 : FnId) : List Stmt :=
  [osMul 4 2 3, osCst 5 (gw 1), osMul 6 4 5, .atom (.hint (.allocDyn (.n 7) (.n 6))), osCst 8 (word 0 0),
    osLd 8 7 0] ⧺
    osLoopCallR l1 0 2 [0, 7, 1] 9 ⧺ [osMul 12 7 2] ⧺ (osPowSteps 2 (osPowDigits resBatch) 2 13).1 ⧺
    [osMul (13 + osPowLen resBatch) 0 (osPowSteps 2 (osPowDigits resBatch) 2 13).2] ⧺
    osLoopCallR l2 0 3 [12, 13 + osPowLen resBatch, 1] (13 + osPowLen resBatch + 1) ⧺
    [osMul (13 + osPowLen resBatch + 4) 12 3, osLd (13 + osPowLen resBatch + 5) (13 + osPowLen resBatch + 4) 0]

theorem wsBody_split (l1 l2 : FnId) :
    wsBody l1 l2 = wsBodyA l1 l2 ⧺ [.ret [.n (13 + osPowLen resBatch + 5)]] := by
  simp [wsBody, wsBodyA, List.append_assoc]

theorem wsBodyA_flat (l1 l2 : FnId) : (wsBodyA l1 l2).all Stmt.flat = true := by
  simp [wsBodyA, osLoopCallR, Stmt.flat, osPowSteps_flat]

/-- **`weighted_sum`, soundly**: a call of a function whose body is `wsBody l1 l2` and whose loops are the
templates establishes `MeaningWeightedSum`. -/
theorem ws_sound {name l1 l2 : FnId} (hf : FnIsP P name (osParams 4) (wsBody l1 l2))
    (hl1 : FnIsP P l1 (osParams 5) (wsLoop1Body l1)) (hl2 : FnIsP P l2 (osParams 5) (wsLoop2Body l2))
    {args rets : List E} (hrel : P.Rel rd name args rets) : MeaningWeightedSum rd args rets := by
  intro n hno hBg hRg ds hD
  obtain ⟨fn, hfind, hps, hb⟩ := hf
  obtain ⟨fn', hf', σ, hp, hh⟩ := (rel_iff P _ _ _).mp hrel
  rw [hfind] at hf'
  cases hf'
  rw [hps] at hp
  have ha : ∀ i < 4, σ (.n i) = args.getD i 0 := by
    intro i hi
    rw [← hp]
    simp [osParams, List.getD_eq_getElem?_getD, hi]
  rw [hb, wsBody_split, holdsList_flat_ret _ (wsBodyA_flat l1 l2)] at hh
  obtain ⟨hok, hret⟩ := hh
  set nb := n / resBatch with hnb
  set r := n % resBatch with hr
  have hnbo : nb < ordG := lt_of_le_of_lt (Nat.div_le_self _ _) hno
  have hro : r < ordG := lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by unfold ordG; norm_num)
  have h2 : σ (.n 2) = gen ^ nb := by rw [ha 2 (by decide)]; exact hBg
  have h3 : σ (.n 3) = gen ^ r := by rw [ha 3 (by decide)]; exact hRg
  have hq : resBatch * nb + r = n := by rw [hnb, hr]; exact Nat.div_add_mod n resBatch
  have hD' : ∀ i < resBatch * nb, LoadHolds rd (σ (.n 0)) i (ds i) := by
    intro i hi; rw [ha 0 (by decide)]; exact hD i (by omega)
  simp only [wsBodyA, allOk_append] at hok
  obtain ⟨⟨⟨⟨⟨⟨hA, hL1⟩, hM⟩, hpwo⟩, hT⟩, hL2⟩, hE⟩ := hok
  simp only [allOk_cons, allOk_nil, and_true, stmtOk_atom, holds_const, holds_load, holds_mul,
    osCst, osLd, osMul] at hA hM hT hE
  obtain ⟨-, -, -, -, c8, z0⟩ := hA
  rw [c8, word_zero] at z0
  -- the batches
  have hit : ∀ j < nb, WsIter rd (σ (.n 1)) (σ (.n 0)) (σ (.n 7)) (gen ^ j) := fun j hj ↦
    wsLoop1_sound hl1 (by omega) hnbo _ _ _ (fun hne ↦ by simpa using osLoopCallR0_val h2 hL1 hne) j hj
  have e0 := wsChainF hD' z0 hit nb le_rfl
  -- the rest
  have h12 : σ (.n 12) = σ (.n 7) * gen ^ nb := by rw [hM, h2]
  have hpow := osPowSteps_val (rd := rd) 2 (osPowDigits resBatch) 2 13 1 (by rw [pow_one]) hpwo
  rw [batch_digits] at hpow
  have htail : σ (.n (13 + osPowLen resBatch)) = σ (.n 0) * gen ^ (resBatch * nb) := by
    rw [hT, hpow, h2, ← pow_mul, Nat.mul_comm nb]
  have hPt : ∀ i < r, LoadHolds rd (σ (.n (13 + osPowLen resBatch))) i (ds (resBatch * nb + i)) := by
    intro i hi
    rw [htail, loadHolds_mul_gen_pow, ha 0 (by decide)]
    exact hD _ (by omega)
  set a8 := ((List.range (resBatch * nb)).map ds).foldl (wsStep (σ (.n 1))) 0 with ha8
  have s0 : LoadHolds rd (σ (.n 12)) 0 a8 := by rw [h12, loadHolds_mul_gen_pow, Nat.add_zero]; exact e0
  have hit2 : ∀ j < r, WsRestIter rd (σ (.n 1)) (σ (.n (13 + osPowLen resBatch))) (σ (.n 12)) (gen ^ j) :=
    fun j hj ↦ wsLoop2_sound hl2 (by omega) hro _ _ _ (fun hne ↦ by simpa using osLoopCallR0_val h3 hL2 hne) j hj
  have f0 := wsRestChain (ds := fun i ↦ ds (resBatch * nb + i)) hPt s0 hit2 r le_rfl
  obtain ⟨m4, l5⟩ := hE
  rw [m4, h12, h3, mul_assoc, ← pow_add, loadHolds_mul_gen_pow, Nat.add_zero] at l5
  rw [h12, loadHolds_mul_gen_pow] at f0
  have hfold : wsFold (σ (.n 1)) ds n =
      ((List.range r).map fun i ↦ ds (resBatch * nb + i)).foldl (wsStep (σ (.n 1))) a8 := by
    rw [wsFold, ha8, ← List.foldl_append, ← hq, List.range_add, List.map_append, List.map_map]
    rfl
  rw [← hret, ← ha 1 (by decide), hfold]
  simp only [List.map_cons, List.map_nil]
  rw [loadHolds_unique l5 f0]

end
end LeanVM.Guest.B1.Whir
