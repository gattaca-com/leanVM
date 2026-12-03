/-
  LeanVM.Guest.B1.Place.LqProofP

  `level_queries` complete placed at every specialization, with its pops: the cap's and the flags' words, then its queries' rows and walks' children.
-/

module

public import LeanVM.Guest.B1.Place.LqProof
public import LeanVM.Guest.B1.Place.LqAtOP
public import LeanVM.Guest.B1.Merkle.CapPops
public import LeanVM.Guest.B1.Merkle.CapBody
public import LeanVM.Guest.B1.Merkle.CapLinksAll
public import LeanVM.Guest.B1.Opening.QueriesPlacedDPAll
public import LeanVM.Guest.B1.Place.LqBound
public import LeanVM.Guest.B1.Opening.CapPlacedE
public import LeanVM.Guest.B1.Place.WsPlace
import LeanVM.Guest.StmtsAppend

/-!
# `level_queries`, placed with its pops

`LqProof`'s proof with `kidsFromInP_of_kidsEP` and `relAtInP_of_walk`: `verify_merkle_cap` pops nothing (`mc_node_pops`, at its body `mcBody`: `mc_body_of_kind`), `opening_queries` its queries' entries (`opening_queries_completeAtEP`), and the body the cap's and the flags' heap words (`lq_splice`, `words_heap_of_reads`).

* `LqAtEP`: `level_queries` at an entry of `lqTable`, placed, popping `lqCapE` then `oqPops` of its `q` queries, by a
  tree of exactly `lqN` words (`toE`);
* `lq_placedEP`, `level_queries_completeAtEP`: every entry of `lqTable`.
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Guest.B1.Main (Layout MemL RegionL)
open LeanVM.Guest.B1.Whir
open LeanVM.Protocol LeanVM.Protocol.KeccakHash
open LeanVM.Protocol.Verifier hiding Layout

@[expose] public section

/-- **`level_queries` at an entry of `lqTable`, placed, popping `lqCapE` then `oqPops` of its `q` queries, by a tree
of exactly `lqN` words.** -/
def LqAtEP (fs : FnId → ℕ) (cert : FnId → V → ℕ) (κ : ℕ) (name : FnId)
    (q base folds leaf d cd mu nhs hbits fin : ℕ) : Prop :=
  let s := lqOqS base folds leaf d cd mu nhs hbits fin
  ∀ (Lin : Layout) (lam lamInv : E) (ecoefs ehs epos eqp : ℕ) (rounds : List FoldRound)
    (hsv : List E) (eb qs : ℕ → ℕ) (rows : ℕ → List K) (sibs : ℕ → List Digest256)
    (capW flW : List E) (r0 r1 : E),
    rounds.length = s.folds → (s.final = 1 → hsv.length = s.nHs) →
    OqStatic s cd rounds hsv qs rows sibs q →
    LqCaps s cd q capW flW r0 r1 qs rows sibs →
    LqReg (RegionL Lin) s cd q ecoefs ehs epos eqp eb →
    (∀ rd, LowDef κ rd → MemL rd Lin → LqMem rd s cd q ecoefs ehs epos eqp rounds hsv eb qs) →
    CompleteAtEP fs cert κ name Lin
      [lam, lamInv, ofK (addressOfIndex ecoefs), ofK (addressOfIndex ehs),
        ofK (addressOfIndex epos), ofK (addressOfIndex eqp)]
      (Returns [r0, r1, lqSum s (Whir.lqOdd q base) (lqIters q base) lamInv rounds qs rows,
        lam ^ q]) (lqN fs name q base folds leaf d cd mu nhs hbits fin)
      (fun _ => lqCapE capW flW ++ oqPops s (oqW qs rows sibs) q)

section
variable {fs : FnId → ℕ} {cert : FnId → V → ℕ} {κ : ℕ} {name : FnId}
  {q base folds leaf d cd mu nhs hbits fin : ℕ}

theorem LqAtEP.toE (h : LqAtEP fs cert κ name q base folds leaf d cd mu nhs hbits fin) :
    LqAtE fs cert κ name q base folds leaf d cd mu nhs hbits fin :=
  fun Lin lam lamInv ecoefs ehs epos eqp rounds hsv eb qs rows sibs capW flW r0 r1 hrl hhs hst hcaps hreg hmem ↦
    (h Lin lam lamInv ecoefs ehs epos eqp rounds hsv eb qs rows sibs capW flW r0 r1 hrl hhs hst hcaps hreg
      hmem).toE

end

/-- A named `verify_merkle_cap` has the body `mcBody`. -/
theorem mc_body_of_kind {f : FnId} {d : ℕ} (hK : osKindOf f = some (.cap d)) :
    ∃ fn L, coreProgram.find? f = some fn ∧ fn.body = mcBody L := by
  have he := osKindEntry_ok hK
  simp only [osKindEntryOk, decide_eq_true_eq, merkleCapNames, List.mem_cons, Prod.mk.injEq, List.not_mem_nil,
    or_false] at he
  rcases he with ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩
  · exact ⟨_, _, find_verify_merkle_cap_L2, verify_merkle_cap_L2_body⟩
  · exact ⟨_, _, find_verify_merkle_cap_L3, verify_merkle_cap_L3_body⟩
  · exact ⟨_, _, find_verify_merkle_cap_L4, verify_merkle_cap_L4_body⟩
  · exact ⟨_, _, find_verify_merkle_cap_L5, verify_merkle_cap_L5_body⟩
  · exact ⟨_, _, find_verify_merkle_cap_L6, verify_merkle_cap_L6_body⟩
  · exact ⟨_, _, find_verify_merkle_cap_L7, verify_merkle_cap_L7_body⟩
  · exact ⟨_, _, find_verify_merkle_cap_L8, verify_merkle_cap_L8_body⟩

/-- **A heap hint's words are the memory's** at its pointer. -/
theorem words_heap_of_reads {rd : Reader} {σ : Val} {p : V} {P : E} {ws : List E} (hp : σ p = P)
    (hr : ReadsAt rd P ws) : Dest.words rd σ (.heap p 0 ws.length) = ws :=
  List.ext_getElem (by simp [Dest.words]) fun k _ h2 => by simp [Dest.words, hp, (hr k h2).2]

/-- **`level_queries`' events pop the cap and its flags, then its callees' entries**, `weighted_sum`'s none. -/
theorem lq_splice {rd : Reader} {σ : Val} {q base folds leaf d cd mu nhs hbits fin : ℕ} {fn : Fn}
    (hb : fn.body = lqBody q base folds leaf d cd mu nhs hbits fin) {es : List Ev} {vs : List V}
    (hw : walk σ fn.body = .ret es vs) (kc ko : List Pop) :
    splice rd σ es ([kc, ko] ++ if fin = 1 then [] else [[]]) = capPops rd σ cd ++ kc ++ ko := by
  have hB : SplicePops rd σ (lqBatchS q fin) (if fin = 1 then [] else [[]]) [] := by
    unfold lqBatchS
    split_ifs
    · exact SplicePops.of_fallPops (fallPops_noWit σ rfl)
    · exact SplicePops.congr_pops (SplicePops.congr_ks
        (((SplicePops.of_fallPops (fallPops_noWit σ rfl) :
          SplicePops rd σ [osCst 20 (gw (q / resBatch)), osCst 21 (gw (q % resBatch))] [] []).append
          (SplicePops.call fn_idx% «weighted_sum» [.n 13, .n 1, .n 20, .n 21] [.n 22] [])).append
          (SplicePops.of_fallPops (fallPops_noWit σ rfl) :
            SplicePops rd σ [osCp 23 10, osCp 24 11, osCp 25 22] [] [])) (ks' := [[]]) (by simp))
        (q := []) (by simp)
  have h : SplicePops rd σ
      ((((((((osHeap (4 * 2 ^ cd) 6 ⧺ [.atom (.hint (.witness "merkle_caps" (.heap (.n 7) 0 (4 * 2 ^ cd))))]) ++
        osHeap (2 ^ cd) 8) ⧺ [.atom (.hint (.witness "merkle_cap_active" (.heap (.n 9) 0 (2 ^ cd))))]) ⧺
        [.call (merkleCapName cd) [.n 7, .n 9] [.n 10, .n 11]]) ++
        (osHeap q 12 ++ [osCst 14 (gw (2 ^ (cd + 1))), osMul 15 7 14, osCst 16 (gw (2 ^ (cd - 1))), osMul 17 9 16,
          osCst 18 (gw (lqIters q base)), osCst 19 (gw (Whir.lqOdd q base))])) ⧺
        [.call (oqName base folds leaf (d - cd) mu nhs hbits fin)
          [.n 15, .n 17, .n 2, .n 3, .n 4, .n 5, .n 13, .n 18, .n 19] []]) ++ lqBatchS q fin) ++
        ((osPowSteps 0 (osPowDigits q) 0 (lqS fin)).1 ++
          [osCp (lqS fin + osPowLen q) (osPowSteps 0 (osPowDigits q) 0 (lqS fin)).2]))
      ([] ++ [] ++ [] ++ [] ++ [kc] ++ [] ++ [ko] ++ (if fin = 1 then [] else [[]]) ++ [])
      ([] ++ [("merkle_caps", Dest.words rd σ (.heap (.n 7) 0 (4 * 2 ^ cd)))] ++ [] ++
        [("merkle_cap_active", Dest.words rd σ (.heap (.n 9) 0 (2 ^ cd)))] ++ kc ++ [] ++ ko ++ [] ++ []) :=
    ((((((((SplicePops.of_fallPops (fallPops_noWit σ rfl)).append (SplicePops.of_fallPops (FallPops.atom _))).append
      (SplicePops.of_fallPops (fallPops_noWit σ rfl))).append (SplicePops.of_fallPops (FallPops.atom _))).append
      (SplicePops.call _ _ _ kc)).append (SplicePops.of_fallPops (fallPops_noWit σ rfl))).append
      (SplicePops.call _ _ _ ko)).append hB).append (SplicePops.of_fallPops (fallPops_noWit σ (by
        rw [noWit_append, osPowSteps_noWit]; rfl)))
  have h' := SplicePops.congr_pops (SplicePops.congr_ks h (ks' := [kc, ko] ++ if fin = 1 then [] else [[]])
    (by simp)) (q := capPops rd σ cd ++ kc ++ ko) (by simp [capPops])
  rw [splice_of_body (ys := [.ret [.n (lqS fin - 3), .n (lqS fin - 2), .n (lqS fin - 1), .n (lqS fin + osPowLen q)]])
    (es' := []) (vs' := [.n (lqS fin - 3), .n (lqS fin - 2), .n (lqS fin - 1), .n (lqS fin + osPowLen q)])
    (by rw [hb, lqBody_split, lqBodyA]; simp [List.append_assoc]) h' (by simp [walk, walk1, Out.seq]) rfl hw]
  exact List.append_nil _

/-- **`level_queries` at one specialization, placed, with its pops, by exactly `lqN` words.** -/
theorem lq_placedEP (fs : FnId → ℕ) (cert : FnId → V → ℕ) {κ : ℕ} {name : FnId}
    {q base folds leaf d cd mu nhs hbits fin : ℕ}
    (hlq : FnIs name (osParams 6) (lqBody q base folds leaf d cd mu nhs hbits fin))
    (hoq : (lqOqN base folds leaf d cd mu nhs hbits fin,
      oqLoopOf (lqOqN base folds leaf d cd mu nhs hbits fin),
      oqShapeOf (lqOqN base folds leaf d cd mu nhs hbits fin)) ∈ openingQueriesLoops)
    (hQ : oqCount (Whir.lqOdd q base) (lqOqS base folds leaf d cd mu nhs hbits fin).base
      (lqIters q base) = q)
    (hN : lqIters q base + 1 < ordG)
    (hodd : Whir.lqOdd q base ≤ (lqOqS base folds leaf d cd mu nhs hbits fin).base)
    (hcd1 : 1 ≤ cd) (hcd8 : cd ≤ 8)
    (hK : osKindOf (merkleCapName cd) = some (.cap cd))
    (hpw : digitsVal (osPowDigits q) 1 = q) (hq : q + 1 < ordG)
    (hfin : (lqOqS base folds leaf d cd mu nhs hbits fin).final = fin)
    (hbase : (lqOqS base folds leaf d cd mu nhs hbits fin).base = base) :
    LqAtEP fs cert κ name q base folds leaf d cd mu nhs hbits fin := by
  unfold LqAtEP
  simp only [lqOqS, lqOqN] at hoq hQ hodd hfin hbase ⊢
  generalize hsh : oqShapeOf (oqName base folds leaf (d - cd) mu nhs hbits fin) = sh at hoq hQ hodd hfin hbase ⊢
  generalize hlp : oqLoopOf (oqName base folds leaf (d - cd) mu nhs hbits fin) = loop at hoq
  have hlp' := hlp
  intro Lin lam lamInv ecoefs ehs epos eqp rounds hsv eb qs rows sibs capW flW r0 r1 hrl hhs hst
    hcaps hreg hmem
  refine CompleteAtEP.of_eq fun fp ↦ ?_
  obtain ⟨fn, hf, hps, hb⟩ := hlq
  have hnl : coreProgram.loop name = false := lq_notLoop hf hb
  obtain ⟨hcapL, hflL, hvmc, hcells⟩ := hcaps
  obtain ⟨fmc, Lmc, hfmc, hbmc⟩ := mc_body_of_kind hK
  obtain ⟨hwsF, hwl1, hwl2⟩ := wsEntry_ok
  set N := lqIters q base with hNdef
  set odd := Whir.lqOdd q base with hodddef
  set oqn := oqName base folds leaf (d - cd) mu nhs hbits fin with hoqn
  set vmcN := merkleCapName cd with hvmcN
  set ds : ℕ → E := fun k ↦ foldRow (lanesOf sh.oq.base (rows k)) (K.ofBits (qs k)) rounds with hds
  set wsv := wsFold lamInv ds q with hwsv
  set sum := lqSum sh.oq odd N lamInv rounds qs rows with hsum
  have hO : ordG = 2 ^ 64 - 1 := rfl
  have hU : u128Bound = 2 ^ 128 := rfl
  have hsumE : sum = if fin = 1 then 0 else wsv := by
    rw [hsum, lqSum, hfin]
    split_ifs
    · rfl
    · have hob : sh.oq.base = 1 ∨ odd = 0 := by
        rw [hbase, hodddef, Whir.lqOdd]; split_ifs <;> simp_all
      have hod1 : odd ≤ 1 := by rw [hodddef, Whir.lqOdd]; split_ifs <;> omega
      rw [oqChain_eq_wsFold hod1 hob, hQ]
  set capE := fp + fs name with hcapE
  set flE := capE + 4 * 2 ^ cd with hflE
  set tE := flE + 2 ^ cd with htE
  set b := tE + q with hbdef
  set ecap := capE + 2 ^ (cd + 1) with hecap
  set eflags := flE + 2 ^ (cd - 1) with heflags
  set CAP : E := ofK (addressOfIndex capE) with hCAP
  set FL : E := ofK (addressOfIndex flE) with hFL
  set TM : E := ofK (addressOfIndex tE) with hTM
  set cP : E := ofK (addressOfIndex ecoefs) with hcP
  set hP : E := ofK (addressOfIndex ehs) with hhP
  set pP : E := ofK (addressOfIndex epos) with hpP
  set qP : E := ofK (addressOfIndex eqp) with hqP
  set ECAP : E := ofK (addressOfIndex ecap) with hECAP
  set EFL : E := ofK (addressOfIndex eflags) with hEFL
  set tW : List E := (List.range q).map ds with htW
  set capsL : Layout := [(capE, capW), (flE, flW)] with hcapsL
  set tL : Layout := [(tE, tW)] with htL
  have htWl : tW.length = q := by simp [htW]
  have h4 : 4 * 2 ^ cd ≤ 1024 := by
    have : 2 ^ cd ≤ 2 ^ 8 := Nat.pow_le_pow_right (by omega) hcd8
    omega
  have hc2 : 2 ^ cd = 2 * 2 ^ (cd - 1) := by
    have e : cd = cd - 1 + 1 := by omega
    conv_lhs => rw [e]
    rw [pow_succ]; ring
  have hCAPm : ECAP = CAP * gen ^ (2 ^ (cd + 1)) := by rw [hCAP, ofK_addr_mul_gen_pow]
  have hFLm : EFL = FL * gen ^ (2 ^ (cd - 1)) := by rw [hFL, ofK_addr_mul_gen_pow]
  have hCAPo' : CAP * gw (2 ^ (cd + 1)) = ECAP := by
    rw [hCAPm, Whir.gw_eq (by rw [hU]; omega)]
  have hFLo' : FL * gw (2 ^ (cd - 1)) = EFL := by
    rw [hFLm, Whir.gw_eq (by rw [hU]; omega)]
  have hTMr : ∀ rd, MemL rd tL → ∀ i < q, LoadHolds rd TM i (ds i) := fun rd hm i hi ↦ by
    have := hm (tE, tW) List.mem_cons_self i (by rw [htWl]; exact hi)
    simpa [htW] using this
  -- the kids
  set kv : Kid := ⟨vmcN, true, [CAP, FL], capsL, Returns [r0, r1]⟩ with hkv
  set ko : Kid := ⟨oqn, true, [ECAP, EFL, cP, hP, pP, qP, TM, gen ^ N, gen ^ odd], Lin ++ capsL ++ tL,
    Returns []⟩ with hko
  set kw : Kid := ⟨wsEntry.1, true, [TM, lamInv, gen ^ (q / resBatch), gen ^ (q % resBatch)], tL,
    Returns [wsv]⟩ with hkw
  have hkvD : CompleteAtE fs cert κ vmcN capsL [CAP, FL] (Returns [r0, r1]) (fs vmcN) := by
    have := verify_merkle_cap_completeAtE_of_kind (fs := fs) (cert := cert) hK κ [CAP, FL] [r0, r1]
      capsL ?_ ?_
    · exact this
    · intro p hp t ht
      simp only [merkleCapSpec, List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl
      · refine ⟨capE + t, Main.addr_ofK _ _, (capE, capW), List.mem_cons_self, by omega, ?_⟩
        simp only at ht ⊢; rw [hcapL]; rw [pow_add] at ht; omega
      · refine ⟨flE + t, Main.addr_ofK _ _, (flE, flW), by simp [hcapsL], by omega, ?_⟩
        simp only at ht ⊢; rw [hflL]; omega
    · intro rd _ hm
      have h1 : ReadsAt rd CAP capW := hm (capE, capW) List.mem_cons_self
      have h2 : ReadsAt rd FL flW := hm (flE, flW) (List.mem_cons_of_mem _ List.mem_cons_self)
      exact hvmc rd CAP FL h1 h2
  have hkvDP : CompleteAtEP fs cert κ vmcN capsL [CAP, FL] (Returns [r0, r1]) (fs vmcN) (fun _ => []) :=
    completeAtEP_of_node hkvD fun _ τ bufs kids => mc_node_pops hfmc hbmc τ bufs kids
  have hkoDP : CompleteAtEP fs cert κ oqn (Lin ++ capsL ++ tL)
      [ECAP, EFL, cP, hP, pP, qP, TM, gen ^ N, gen ^ odd]
      (Returns []) (oqBound fs oqn loop N) (fun _ => oqPops sh.oq (oqW qs rows sibs) q) := by
    have hD := opening_queries_completeAtEP fs cert (oqn, loop, sh) hoq κ (Lin ++ capsL ++ tL)
      N cd odd ecap eflags ecoefs ehs epos eqp tE rounds hsv eb qs rows sibs hcd1 hodd hN hrl hhs
      (by rw [hQ]; exact hst) ?_ ?_
    · rw [hQ] at hD; exact hD
    · rw [hQ]
      obtain ⟨hr1, hr2, hr3⟩ := hreg
      have hL : ∀ i, RegionL Lin i → RegionL (Lin ++ capsL ++ tL) i := fun i ⟨q', hq', h1, h2⟩ ↦
        ⟨q', List.mem_append_left _ (List.mem_append_left _ hq'), h1, h2⟩
      refine ⟨fun l hl ↦ hL _ (hr1 l hl), fun hf l hl ↦ hL _ (hr2 hf l hl), fun k hk ↦ ?_⟩
      obtain ⟨p1, p2, p3⟩ := hr3 k hk
      have hqk := (hst k hk).1
      refine ⟨hL _ p1, hL _ p2, fun i hi ↦ hL _ (p3 i hi), ?_, fun e he ↦ ?_, fun _ ↦ ?_⟩
      · refine ⟨(flE, flW), by simp [hcapsL], Nat.le_add_right_of_le (Nat.le_add_right flE _), ?_⟩
        have := lq_flag_lt (pd := sh.oq.pd) (cd := cd) hcd1 hqk
        simp only [heflags]; rw [hflL]; omega
      · refine ⟨(capE, capW), by simp [hcapsL], Nat.le_add_right_of_le (Nat.le_add_right capE _), ?_⟩
        have := lq_cap_lt (pd := sh.oq.pd) (cd := cd) hqk he
        simp only [hecap]; rw [hcapL]; omega
      · exact ⟨(tE, tW), by simp [htL], by omega, by rw [htWl]; omega⟩
    · intro rd hl hm
      obtain ⟨hmLC, hmT⟩ := Main.memL_append.mp hm
      obtain ⟨hmL, hmC⟩ := Main.memL_append.mp hmLC
      have hC : ReadsAt rd CAP capW := hmC (capE, capW) List.mem_cons_self
      have hF : ReadsAt rd FL flW := hmC (flE, flW) (List.mem_cons_of_mem _ List.mem_cons_self)
      obtain ⟨m1, m2, m3⟩ := hmem rd hl hmL
      rw [hQ]
      refine ⟨m1, m2, fun k hk ↦ ?_⟩
      obtain ⟨n1, n2, n3⟩ := m3 k hk
      obtain ⟨c1, c2, c3⟩ := hcells k hk
      have hqk := (hst k hk).1
      have hx0 := lq_cap_lt (pd := sh.oq.pd) (cd := cd) hqk (e := 0) (by omega)
      have hx1 := lq_cap_lt (pd := sh.oq.pd) (cd := cd) hqk (e := 1) (by omega)
      have hxf := lq_flag_lt (pd := sh.oq.pd) (cd := cd) hcd1 hqk
      refine ⟨n1, n2, n3, ?_, ?_, ?_, fun _ ↦ hTMr rd hmT k hk⟩
      · rw [show ofK (addressOfIndex ecap) = CAP * gen ^ (2 ^ (cd + 1)) from hCAPm, loadHolds_mul_gen_pow, ← c1,
          show 2 ^ (cd + 1) + 2 * (qs k / 2 ^ sh.oq.pd) = 2 * (2 ^ cd + qs k / 2 ^ sh.oq.pd) by
            rw [pow_succ]; ring,
          List.getD_eq_getElem _ _ (by rw [hcapL]; omega)]
        exact hC _ _
      · rw [show ofK (addressOfIndex ecap) = CAP * gen ^ (2 ^ (cd + 1)) from hCAPm, loadHolds_mul_gen_pow, ← c2,
          show 2 ^ (cd + 1) + (2 * (qs k / 2 ^ sh.oq.pd) + 1) =
            2 * (2 ^ cd + qs k / 2 ^ sh.oq.pd) + 1 by rw [pow_succ]; ring,
          List.getD_eq_getElem _ _ (by rw [hcapL]; omega)]
        exact hC _ _
      · rw [show ofK (addressOfIndex eflags) = FL * gen ^ (2 ^ (cd - 1)) from hFLm, loadHolds_mul_gen_pow]
        have := hF (2 ^ (cd - 1) + qs k / 2 ^ (sh.oq.pd + 1)) (by rw [hflL]; exact hxf)
        rw [List.getElem_eq_getD 0, c3] at this
        exact this
  have hkwDP : CompleteAtEP fs cert κ wsEntry.1 tL [TM, lamInv, gen ^ (q / resBatch), gen ^ (q % resBatch)]
      (Returns [wsv]) (wsN fs wsEntry.1 wsEntry.2.1 wsEntry.2.2 q) (fun _ => []) :=
    ws_completeAtEP hwsF hwl1 hwl2 κ (by omega) tL tE lamInv ds
      (fun i hi ↦ ⟨(tE, tW), List.mem_cons_self, by omega, by rw [htWl]; omega⟩)
      (fun rd _ hm ↦ hTMr rd hm)
  -- the kids placed
  set cs0 : List Call := [⟨vmcN, [.n 7, .n 9], [.n 10, .n 11], true⟩,
      ⟨oqn, [.n 15, .n 17, .n 2, .n 3, .n 4, .n 5, .n 13, .n 18, .n 19], [], true⟩] ++
      (if fin = 1 then [] else [⟨fn_idx% «weighted_sum», [.n 13, .n 1, .n 20, .n 21], [.n 22], true⟩]) with hcs0
  set pss0 : List (List Pop) := [[], oqPops sh.oq (oqW qs rows sibs) q] ++ (if fin = 1 then [] else [[]])
    with hpss0
  obtain ⟨LK, NK, hWK, hDK, hNK, hKK⟩ : ∃ (LK : Layout) (NK : ℕ), Within LK b NK ∧ DisjL LK ∧
      NK = fs vmcN + oqBound fs oqn loop N + (if fin = 1 then 0 else wsN fs wsEntry.1 wsEntry.2.1 wsEntry.2.2 q) ∧
      ∀ (rd : Reader) (σ : Val) (R : ℕ → Prop), [σ (.n 7), σ (.n 9)] = [CAP, FL] →
        [σ (.n 10), σ (.n 11)] = [r0, r1] →
        [σ (.n 15), σ (.n 17), σ (.n 2), σ (.n 3), σ (.n 4), σ (.n 5), σ (.n 13), σ (.n 18), σ (.n 19)] =
          [ECAP, EFL, cP, hP, pP, qP, TM, gen ^ N, gen ^ odd] →
        (fin ≠ 1 → [σ (.n 13), σ (.n 1), σ (.n 20), σ (.n 21)] =
          [TM, lamInv, gen ^ (q / resBatch), gen ^ (q % resBatch)] ∧ [σ (.n 22)] = [wsv]) →
        (∀ i, RegionL (Lin ++ capsL ++ tL) i → R i) →
        LowDef κ rd → MemL rd LK → MemL rd Lin → MemL rd capsL → MemL rd tL →
        KidsFromInP coreProgram fs cert rd σ R (fun _ ↦ False) cs0 pss0 b NK (fun _ ↦ False) := by
    have hRin : ∀ (R : ℕ → Prop), (∀ i, RegionL (Lin ++ capsL ++ tL) i → R i) →
        (∀ i, RegionL capsL i → R i) ∧ (∀ i, RegionL tL i → R i) := fun R hR ↦
      ⟨fun i ⟨q', hq', h1, h2⟩ ↦ hR i ⟨q', by simp [hq'], h1, h2⟩,
        fun i ⟨q', hq', h1, h2⟩ ↦ hR i ⟨q', by simp [hq'], h1, h2⟩⟩
    by_cases hfin1 : fin = 1
    · obtain ⟨LK, outs, hOk, hWK, hDK, -, hKK⟩ := kidsFromInP_of_kidsEP (fs := fs) (cert := cert) κ
        (fun k ↦ if k.args.length = 2 then fs vmcN else oqBound fs oqn loop N)
        [kv, ko] [fun _ => [], fun _ => oqPops sh.oq (oqW qs rows sibs) q]
        ⟨fun _ ↦ hkvDP, fun _ _ ↦ rfl, fun _ ↦ hkoDP, fun h ↦ by simp at h, trivial⟩ b
      obtain ⟨o1, o2, rfl⟩ : ∃ o1 o2, outs = [o1, o2] := by
        match outs, hOk with
        | [o1, o2], _ => exact ⟨o1, o2, rfl⟩
      obtain ⟨ho1, ho2, -⟩ := hOk
      obtain ⟨e11, e12⟩ := ho1 rfl
      obtain ⟨e21, e22⟩ := ho2 rfl
      refine ⟨LK, _, hWK, hDK, by simp [kidsN, hkv, hko, hfin1], fun rd σ R h79 h1011 hoa _ hR hlow hLK hLin hCaps
        hTL ↦ ?_⟩
      have hK := hKK rd σ cs0 R (fun _ ↦ False) (by
          rw [hcs0]
          simp only [hfin1, ↓reduceIte, List.append_nil]
          refine ⟨rfl, rfl, fun _ ↦ ⟨?_, ?_⟩, rfl, rfl, fun _ ↦ ⟨?_, ?_⟩, trivial⟩
          · exact h79
          · rw [e11]; exact h1011
          · exact hoa
          · rw [e21]; rfl) hlow hLK (by
          simp only [Kid.lins, List.flatMap_cons, List.flatMap_nil, List.append_nil]
          exact Main.memL_append.mpr ⟨hCaps, Main.memL_append.mpr ⟨Main.memL_append.mpr ⟨hLin, hCaps⟩, hTL⟩⟩)
        ⟨fun _ i hi ↦ Or.inl ((hRin R hR).1 i hi), fun _ i hi ↦ Or.inl (hR i hi), trivial⟩
      have e : pss0 = [[fun _ => [], fun _ => oqPops sh.oq (oqW qs rows sibs) q].map (· rd)].flatten := by
        rw [hpss0]; simp [hfin1]
      rw [e]
      simp only [List.flatten_cons, List.flatten_nil, List.append_nil]
      exact kidsFromInP_dend _ _ _ _ _ (fun _ h ↦ h.elim) hK
    · obtain ⟨LK, outs, hOk, hWK, hDK, -, hKK⟩ := kidsFromInP_of_kidsEP (fs := fs) (cert := cert) κ
        (fun k ↦ if k.args.length = 2 then fs vmcN else if k.args.length = 9 then oqBound fs oqn loop N
          else wsN fs wsEntry.1 wsEntry.2.1 wsEntry.2.2 q)
        [kv, ko, kw] [fun _ => [], fun _ => oqPops sh.oq (oqW qs rows sibs) q, fun _ => []]
        ⟨fun _ ↦ hkvDP, fun _ _ ↦ rfl, fun _ ↦ hkoDP, fun h ↦ by simp at h, fun _ ↦ hkwDP, fun _ _ ↦ rfl,
          trivial⟩ b
      obtain ⟨o1, o2, o3, rfl⟩ : ∃ o1 o2 o3, outs = [o1, o2, o3] := by
        match outs, hOk with
        | [o1, o2, o3], _ => exact ⟨o1, o2, o3, rfl⟩
      obtain ⟨ho1, ho2, ho3, -⟩ := hOk
      obtain ⟨e11, e12⟩ := ho1 rfl
      obtain ⟨e21, e22⟩ := ho2 rfl
      obtain ⟨e31, e32⟩ := ho3 rfl
      refine ⟨LK, _, hWK, hDK, by simp [kidsN, hkv, hko, hkw, hfin1]; ring, fun rd σ R h79 h1011 hoa hwa hR hlow hLK
        hLin hCaps hTL ↦ ?_⟩
      obtain ⟨hw1, hw2⟩ := hwa hfin1
      have hK := hKK rd σ cs0 R (fun _ ↦ False) (by
          rw [hcs0]
          simp only [hfin1, ↓reduceIte, List.cons_append, List.nil_append]
          refine ⟨rfl, rfl, fun _ ↦ ⟨?_, ?_⟩, rfl, rfl, fun _ ↦ ⟨?_, ?_⟩, rfl, rfl, fun _ ↦ ⟨?_, ?_⟩, trivial⟩
          · exact h79
          · rw [e11]; exact h1011
          · exact hoa
          · rw [e21]; rfl
          · exact hw1
          · rw [e31]; exact hw2) hlow hLK (by
          simp only [Kid.lins, List.flatMap_cons, List.flatMap_nil, List.append_nil]
          exact Main.memL_append.mpr ⟨hCaps, Main.memL_append.mpr ⟨Main.memL_append.mpr
            ⟨Main.memL_append.mpr ⟨hLin, hCaps⟩, hTL⟩, hTL⟩⟩)
        ⟨fun _ i hi ↦ Or.inl ((hRin R hR).1 i hi), fun _ i hi ↦ Or.inl (hR i hi),
          fun _ i hi ↦ Or.inl ((hRin R hR).2 i hi), trivial⟩
      have e : pss0 = [[fun _ => [], fun _ => oqPops sh.oq (oqW qs rows sibs) q, fun _ => []].map (· rd)].flatten := by
        rw [hpss0]; simp [hfin1]
      rw [e]
      simp only [List.flatten_cons, List.flatten_nil, List.append_nil]
      exact kidsFromInP_dend _ _ _ _ _ (fun _ h ↦ h.elim) hK
  have hn : lqN fs name q base folds leaf d cd mu nhs hbits fin =
      fs name + (4 * 2 ^ cd + 2 ^ cd + q) + NK := by
    rw [hNK, hvmcN]
    unfold lqN
    simp only [lqOqN]
    rw [← hoqn, hlp', ← hNdef]
    ring
  -- the honest values
  set L := osPowLen q with hL
  set A : List E := [lam, lamInv, cP, hP, pP, qP, gw (4 * 2 ^ cd), CAP, gw (2 ^ cd), FL, r0, r1, gw q, TM,
    gw (2 ^ (cd + 1)), CAP * gw (2 ^ (cd + 1)), gw (2 ^ (cd - 1)), FL * gw (2 ^ (cd - 1)), gw N, gw odd] with hA
  set S : List E := if fin = 1 then [r0, r1, word 0 0] else
    [gw (q / resBatch), gw (q % resBatch), wsv, r0, r1, wsv] with hS
  set PV := lqPowVals lam (osPowDigits q) 1 with hPV
  set vals : List E := A ++ (S ++ (PV ++ [lam ^ q])) with hvals
  set σ : Val := lrVal vals with hσ
  have hAl : A.length = 20 := rfl
  have hSl : 20 + S.length = lqS fin := by rw [hS, lqS]; split_ifs <;> rfl
  have hpl : PV.length = L := by rw [hPV, lqPowVals_length, hL, osPowLen]
  have hvA : ∀ i < 20, σ (.n i) = A.getD i 0 := fun i hi ↦ by
    rw [hσ, lrVal_n, hvals, List.getD_append _ _ _ _ (by rw [hAl]; exact hi)]
  have hvS : ∀ j < S.length, σ (.n (20 + j)) = S.getD j 0 := fun j hj ↦ by
    rw [hσ, lrVal_n, hvals, lr_getD_app hAl (by omega), Nat.add_sub_cancel_left,
      List.getD_append _ _ _ _ hj]
  have hvP : ∀ j < L, σ (.n (lqS fin + j)) = PV.getD j 0 := fun j hj ↦ by
    rw [hσ, lrVal_n, hvals, lr_getD_app hAl (by omega), lr_getD_app rfl (by omega),
      List.getD_append _ _ _ _ (by rw [hpl]; omega)]
    congr 1; omega
  have hvk : σ (.n (lqS fin + L)) = lam ^ q := by
    rw [hσ, lrVal_n, hvals, lr_getD_app hAl (by omega), lr_getD_app rfl (by omega),
      lr_getD_app hpl (by omega)]
    rw [show lqS fin + L - 20 - S.length - L = 0 by omega]
    rfl
  have hv0 : σ (.n 0) = lam := hvA 0 (by omega)
  have hpow : ∀ rd : Reader, AllOk (fun _ _ _ ↦ True) rd σ (osPowSteps 0 (osPowDigits q) 0 (lqS fin)).1 ∧
      σ (.n (osPowSteps 0 (osPowDigits q) 0 (lqS fin)).2) = lam ^ q := fun rd ↦ by
    have h := lq_powSteps_complete (C := fun _ _ _ ↦ True) (rd := rd) (σ := σ) 0
      (osPowDigits q) 0 (lqS fin) 1 (by rw [pow_one]) (fun j hj ↦ by
        rw [hv0] at hj ⊢; exact hvP j (by rw [← hpl]; exact hj))
    rw [hv0, hpw] at h
    exact h
  have hgi : gw N = gen ^ N := Whir.gw_eq (by rw [hU]; rw [hO] at hN; omega)
  have hgo : gw odd = gen ^ odd := Whir.gw_eq (by
    rw [hU, hodddef, Whir.lqOdd]; split_ifs <;> omega)
  have hgq8 : gw (q / resBatch) = gen ^ (q / resBatch) := Whir.gw_eq (by
    rw [hU]; rw [hO] at hq; exact lt_of_le_of_lt (Nat.div_le_self _ _) (by omega))
  have hgr8 : gw (q % resBatch) = gen ^ (q % resBatch) := Whir.gw_eq (by
    rw [hU]; exact lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by decide))
  -- the returns
  have hret3 : ∀ j < 3, σ (.n (lqS fin - 3 + j)) = [r0, r1, if fin = 1 then word 0 0 else wsv].getD j 0 := by
    intro j hj
    have := hvS (S.length - 3 + j) (by rw [hS]; split_ifs <;> simp <;> omega)
    rw [show 20 + (S.length - 3 + j) = lqS fin - 3 + j by rw [hS] at hSl ⊢; split_ifs at hSl ⊢ <;> simp at hSl ⊢ <;>
      omega] at this
    rw [this, hS]
    split_ifs <;> interval_cases j <;> rfl
  have hrets : ([.n (lqS fin - 3), .n (lqS fin - 2), .n (lqS fin - 1), .n (lqS fin + osPowLen q)] : List V).map σ =
      [r0, r1, sum, lam ^ q] := by
    have e0 := hret3 0 (by omega)
    have e1 := hret3 1 (by omega)
    have e2 := hret3 2 (by omega)
    have hs3 : 3 ≤ lqS fin := by rw [lqS]; split_ifs <;> omega
    rw [Nat.add_zero] at e0
    rw [show lqS fin - 3 + 1 = lqS fin - 2 by omega] at e1
    rw [show lqS fin - 3 + 2 = lqS fin - 1 by omega] at e2
    simp only [List.map_cons, List.map_nil, e0, e1, e2, ← hL, hvk, hsumE]
    split_ifs <;> simp [word_zero]
  -- the walk
  have hst' := lqPreB_straight q base folds leaf d cd mu nhs hbits fin
  have hwalk : walk σ fn.body = .ret ((lqPreB q base folds leaf d cd mu nhs hbits fin).flatMap
      (Main.slEvs σ)) [.n (lqS fin - 3), .n (lqS fin - 2), .n (lqS fin - 1), .n (lqS fin + osPowLen q)] := by
    rw [hb, lqBody_pre]; exact Main.walk_straight σ _ _ hst'
  set es := (lqPreB q base folds leaf d cd mu nhs hbits fin).flatMap (Main.slEvs σ) with hes_def
  obtain ⟨i1, i2, i3, i4⟩ := Main.straight_parts σ _ hst'
  have h6 : σ (.n 6) = gw (4 * 2 ^ cd) := hvA 6 (by omega)
  have h7 : σ (.n 7) = CAP := hvA 7 (by omega)
  have h8 : σ (.n 8) = gw (2 ^ cd) := hvA 8 (by omega)
  have h9 : σ (.n 9) = FL := hvA 9 (by omega)
  have h12 : σ (.n 12) = gw q := hvA 12 (by omega)
  have h13 : σ (.n 13) = TM := hvA 13 (by omega)
  have hal : allocs σ es = [4 * 2 ^ cd, 2 ^ cd, q] := by
    rw [i2, lqPreB_allocs]
    simp only [List.map_cons, List.map_nil, Sum.elim_inr, h6, h8, h12]
    rw [lp_logG_gw (by omega), lp_logG_gw (by omega), lp_logG_gw (by rw [hO] at hq; omega)]
  have hcalls : calls es = cs0 := by
    rw [i4, lqPreB_calls, hcs0]
    split_ifs <;> rfl
  have hcLen : capW.length = 4 * 2 ^ cd := hcapL
  have hfLen : flW.length = 2 ^ cd := hflL
  have hown : ∀ i, RegionL (capsL ++ tL) i → ownData cert fp (fp + fs name) name (allocs σ es) es i := by
    intro i ⟨q', hq', h1, h2⟩
    rw [hal]
    simp only [hcapsL, htL, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
      or_false] at hq'
    rcases hq' with rfl | rfl | rfl
    · exact Or.inl ⟨(4 * 2 ^ cd, fp + fs name), by simp [bases], by simp only at h1; omega,
        by simp only at h2 ⊢; omega⟩
    · exact Or.inl ⟨(2 ^ cd, fp + fs name + 4 * 2 ^ cd), by simp [bases], by simp only at h1; omega,
        by simp only at h2 ⊢; omega⟩
    · exact Or.inl ⟨(q, fp + fs name + 4 * 2 ^ cd + 2 ^ cd), by simp [bases], by simp only at h1; omega,
        by simp only at h2 ⊢; omega⟩
  refine ⟨fs name + (4 * 2 ^ cd + 2 ^ cd + q) + NK, capsL ++ tL ++ LK, [r0, r1, sum, lam ^ q], [],
    ⟨rfl, rfl⟩, ?_, ?_, hn.symm, fun rd hlow hLm ↦ ?_⟩
  · intro q' hq'
    simp only [List.nil_append, List.mem_append, hcapsL, htL, List.mem_cons, List.not_mem_nil,
      or_false] at hq'
    rcases hq' with ((rfl | rfl) | rfl) | hq'
    · simp only; omega
    · simp only; omega
    · simp only; omega
    · have := hWK q' hq'; omega
  · have hc : DisjL (capsL ++ tL ++ LK) := by
      unfold DisjL
      refine List.pairwise_append.mpr ⟨?_, hDK, fun x hx y hy ↦ Or.inl ?_⟩
      · simp only [hcapsL, htL, List.cons_append, List.nil_append]
        refine List.Pairwise.cons (fun y hy ↦ ?_) (List.Pairwise.cons (fun y hy ↦ ?_) (List.pairwise_singleton _ _))
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at hy
          rcases hy with rfl | rfl <;> left <;> simp only <;> omega
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at hy
          subst hy; left; simp only; omega
      · have := hWK y hy
        simp only [hcapsL, htL, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
          or_false] at hx
        rcases hx with rfl | rfl | rfl <;> simp only <;> omega
    simpa using hc
  have hLm' : MemL rd (capsL ++ tL ++ LK ++ Lin) := by simpa using hLm
  have hLin : MemL rd Lin := fun q' hq' ↦ hLm' q' (by simp [hq'])
  have hCaps : MemL rd capsL := fun q' hq' ↦ hLm' q' (by simp [hq'])
  have hTL : MemL rd tL := fun q' hq' ↦ hLm' q' (by simp [hq'])
  have hLK : MemL rd LK := fun q' hq' ↦ hLm' q' (by simp [hq'])
  have hS0 := hvS
  have hholds : Stmt.HoldsList (fun _ _ _ ↦ True) rd σ fn.body False
      (fun r ↦ r = [r0, r1, sum, lam ^ q]) := by
    rw [hb, lqBody_pre, holdsList_flat_ret _ (lqPreB_flat _ _ _ _ _ _ _ _ _ _)]
    refine ⟨?_, hrets⟩
    rw [lqPreB, lqBodyA, allOk_append, allOk_append, allOk_append]
    refine ⟨⟨⟨?_, ?_⟩, (hpow rd).1⟩, ?_⟩
    · simp only [osHeap, allOk_append, allOk_cons, allOk_nil, and_true, Whir.StmtOk, Atom.Holds,
        osCst, osMul]
      simp [hvA, hA, hNdef, hodddef]
    · unfold lqBatchS
      split_ifs with hfin1
      · simp only [hS, hfin1, ↓reduceIte] at hS0
        have c20 : σ (.n 20) = r0 := hS0 0 (by simp)
        have c21 : σ (.n 21) = r1 := hS0 1 (by simp)
        have c22 : σ (.n 22) = word 0 0 := hS0 2 (by simp)
        simp only [allOk_cons, allOk_nil, and_true, Whir.StmtOk, Atom.Holds, osCst, osCp]
        exact ⟨by rw [c20, hvA 10 (by omega)]; rfl, by rw [c21, hvA 11 (by omega)]; rfl, c22⟩
      · simp only [hS, hfin1, ↓reduceIte] at hS0
        have c20 : σ (.n 20) = gw (q / resBatch) := hS0 0 (by simp)
        have c21 : σ (.n 21) = gw (q % resBatch) := hS0 1 (by simp)
        have c22 : σ (.n 22) = wsv := hS0 2 (by simp)
        have c23 : σ (.n 23) = r0 := hS0 3 (by simp)
        have c24 : σ (.n 24) = r1 := hS0 4 (by simp)
        have c25 : σ (.n 25) = wsv := hS0 5 (by simp)
        simp only [allOk_cons, allOk_nil, and_true, Whir.StmtOk, Atom.Holds, osCst, osCp]
        exact ⟨c20, c21, trivial, by rw [c23, hvA 10 (by omega)]; rfl, by rw [c24, hvA 11 (by omega)]; rfl,
          by rw [c25, c22]⟩
    · simp only [allOk_cons, allOk_nil, and_true, Whir.StmtOk, Atom.Holds, osCp]
      rw [(hpow rd).2, ← hL, hvk]
  have hes : ∀ e ∈ es, e.Holds rd σ := by
    have := walk_sat (P := coreProgram) fn.body (coreProgram_wf fn (List.mem_of_find?_eq_some hf))
      hholds
    rw [hwalk] at this
    exact fun e he => (this.1 e he).1
  have hK := hKK rd σ (fun i ↦ RegionL Lin i ∨ ownData cert fp (fp + fs name) name (allocs σ es) es i)
    (by rw [h7, h9]) (by rw [hvA 10 (by omega), hvA 11 (by omega)]; rfl)
    (by
      rw [hvA 15 (by omega), hvA 17 (by omega), hvA 2 (by omega), hvA 3 (by omega), hvA 4 (by omega),
        hvA 5 (by omega), hvA 13 (by omega), hvA 18 (by omega), hvA 19 (by omega), ← hgi, ← hgo, ← hCAPo',
        ← hFLo']
      rfl)
    (fun hf1 ↦ by
      have s := hvS
      simp only [hS, hf1, ↓reduceIte] at s
      have c20 : σ (.n 20) = gw (q / resBatch) := s 0 (by simp)
      have c21 : σ (.n 21) = gw (q % resBatch) := s 1 (by simp)
      have c22 : σ (.n 22) = wsv := s 2 (by simp)
      refine ⟨?_, by rw [c22]⟩
      rw [h13, hvA 1 (by omega), c20, c21, hgq8, hgr8]
      rfl)
    (fun i hi ↦ by
      obtain ⟨q', hq', h1, h2⟩ := hi
      rcases List.mem_append.mp hq' with hq' | hq'
      · rcases List.mem_append.mp hq' with hq' | hq'
        · exact Or.inl ⟨q', hq', h1, h2⟩
        · exact Or.inr (hown i ⟨q', List.mem_append_left _ hq', h1, h2⟩)
      · exact Or.inr (hown i ⟨q', List.mem_append_right _ hq', h1, h2⟩))
    hlow hLK hLin hCaps hTL
  have hC : ReadsAt rd CAP capW := hCaps (capE, capW) List.mem_cons_self
  have hF : ReadsAt rd FL flW := hCaps (flE, flW) (List.mem_cons_of_mem _ List.mem_cons_self)
  have hpops : splice rd σ es pss0 = lqCapE capW flW ++ oqPops sh.oq (oqW qs rows sibs) q := by
    rw [hpss0, lq_splice hb hwalk, List.append_nil, capPops, ← hcLen, ← hfLen, words_heap_of_reads h7 hC,
      words_heap_of_reads h9 hF]
    rfl
  have hrel := relAtInP_of_walk (P := coreProgram) (fs := fs) (cert := cert) (σ := σ) (rd := rd)
    (R := RegionL Lin) (D := RegionL []) (Dk := fun _ ↦ False) (N := NK) (fp := fp)
    (args := [lam, lamInv, cP, hP, pP, qP]) (rets := [r0, r1, sum, lam ^ q])
    coreProgram_wf hf (Or.inl hnl)
    (by rw [hps]; simp only [osParams, List.range_succ, List.range_zero, List.map_cons,
      List.map_nil, List.nil_append, List.cons_append]
        rw [hvA 0 (by omega), hvA 1 (by omega), hvA 2 (by omega), hvA 3 (by omega),
          hvA 4 (by omega), hvA 5 (by omega)]
        rfl) hwalk hrets hes
    (by rw [hal, i1, lqPreB_allocs]; simp [bases, h7, h9, h13, hCAP, hFL, hTM, hcapE, hflE, htE])
    (fun q' hq' => by rw [i3, lqPreB_addrs] at hq'; simp at hq')
    (by
      have hb' : fp + fs name + (allocs σ es).sum = b := by
        rw [hal]; simp [hbdef, htE, hflE, hcapE]; omega
      rw [hb', hcalls]
      exact hK)
    (fun A' hA' => by
      rw [loadAddrs_straight σ _ hst', lqPreB_loads] at hA'
      simp at hA')
    (fun i hi => absurd hi (by simp [RegionL])) hpops
  rw [hal, List.sum_cons, List.sum_cons, List.sum_cons, List.sum_nil, Nat.add_zero,
    show 4 * 2 ^ cd + (2 ^ cd + q) = 4 * 2 ^ cd + 2 ^ cd + q by omega] at hrel
  exact hrel

/-- **`level_queries` is complete placed with its pops at every specialization, by exactly `lqN` words.** -/
theorem level_queries_completeAtEP (fs : FnId → ℕ) (cert : FnId → V → ℕ) (κ : ℕ) :
    ∀ e ∈ lqTable,
      LqAtEP fs cert κ e.1 e.2.1 e.2.2.1 e.2.2.2.1 e.2.2.2.2.1 e.2.2.2.2.2.1 e.2.2.2.2.2.2.1
        e.2.2.2.2.2.2.2.1 e.2.2.2.2.2.2.2.2.1 e.2.2.2.2.2.2.2.2.2.1 e.2.2.2.2.2.2.2.2.2.2 := by
  intro e he
  obtain ⟨hoq, hQ, hN, hodd, hcd1, hcd8, hK, hpw, hq, hfin, hbase⟩ := lqTable_facts e he
  exact lq_placedEP fs cert (lqTable_ok e he) (oq_mem_of_entry hoq) hQ hN hodd hcd1 hcd8 hK hpw hq hfin hbase

end
end LeanVM.Guest.B1
