/-
  LeanVM.Guest.B1.Whir.LqSound

  `level_queries` (a level's cap checked to its root, its `opening_queries` call, `λ^q`), unfolded
  at a frame map.
-/

module

public import LeanVM.Guest.B1.Whir.HelperTables
public import LeanVM.Guest.B1.Whir.HelperT
public import LeanVM.Guest.B1.Whir.SqLoop
public import LeanVM.Guest.B1.Main.FramesP
import LeanVM.Guest.StmtsAppend

/-!
# `level_queries`, unfolded

`lq_unfold`: under a call relation `C` unfolding at the frame map `V`, a call of a
specialization whose body is `lqBody q base folds leaf d cd mu nhs hbits fin` on
`[lam, lam_inv, coefs, hs, positions, win_ptrs]`, its valuation `V name args rets`: the cap and
its flags at cells `7`, `9` checked to the root `[σ 10, σ 11]` (`verify_merkle_cap__L{cd}`), the
`opening_queries` call on `[cap·g^(2^(cd+1)), flags·g^(2^(cd-1)), coefs, hs, positions, win_ptrs,
terms, g^iters, g^odd]` (cells `15`, `17` the offset cap and flags, `13` the terms), and the returns
`[root_0, root_1, batched, lam^q]`: at a non-final level `batched` is `weighted_sum`'s on
`[terms, lam_inv, g^(q / resBatch), g^(q % resBatch)]` (cell `22`), at the final level `0`.
-/

namespace LeanVM.Guest.B1.Whir

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest LeanVM.Guest.B1
open LeanVM.Guest.Value LeanVM.Protocol LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

variable {P : Program} {rd : Reader}

/-- The iterations of `opening_queries` at `q` queries of base `base`: pairs at level `0`. -/
def lqIters (q base : ℕ) : ℕ := if base = 1 then q / 2 else q

/-- The odd first query of `opening_queries` at `q` queries of base `base`: at level `0` only. -/
def lqOdd (q base : ℕ) : ℕ := if base = 1 then q % 2 else 0

/-- The first value past `level_queries`' returns but `lam^q`. -/
def lqS (fin : ℕ) : ℕ := if fin = 1 then 23 else 26

/-- `level_queries`' batch: the terms' `weighted_sum` (non-final levels), or `0`, after the root's copies. -/
def lqBatchS (q fin : ℕ) : List Stmt :=
  if fin = 1 then [osCp 20 10, osCp 21 11, osCst 22 (word 0 0)]
  else [osCst 20 (gw (q / resBatch)), osCst 21 (gw (q % resBatch)),
    .call fn_idx% «weighted_sum» [.n 13, .n 1, .n 20, .n 21] [.n 22], osCp 23 10, osCp 24 11, osCp 25 22]

/-- `level_queries`' body but its return. -/
def lqBodyA (q base folds leaf d cd mu nhs hbits fin : ℕ) : List Stmt :=
  osHeap (4 * 2 ^ cd) 6 ⧺
    [.atom (.hint (.witness "merkle_caps" (.heap (.n 7) 0 (4 * 2 ^ cd))))] ⧺
    osHeap (2 ^ cd) 8 ⧺
    [.atom (.hint (.witness "merkle_cap_active" (.heap (.n 9) 0 (2 ^ cd)))),
      .call (merkleCapName cd) [.n 7, .n 9] [.n 10, .n 11]] ⧺
    osHeap q 12 ⧺
    [osCst 14 (gw (2 ^ (cd + 1))), osMul 15 7 14, osCst 16 (gw (2 ^ (cd - 1))), osMul 17 9 16,
      osCst 18 (gw (lqIters q base)), osCst 19 (gw (lqOdd q base)),
      .call (oqName base folds leaf (d - cd) mu nhs hbits fin)
        [.n 15, .n 17, .n 2, .n 3, .n 4, .n 5, .n 13, .n 18, .n 19] []] ⧺
    lqBatchS q fin ⧺
    (osPowSteps 0 (osPowDigits q) 0 (lqS fin)).1 ⧺
    [osCp (lqS fin + osPowLen q) (osPowSteps 0 (osPowDigits q) 0 (lqS fin)).2]

theorem lqBody_split (q base folds leaf d cd mu nhs hbits fin : ℕ) :
    lqBody q base folds leaf d cd mu nhs hbits fin =
      lqBodyA q base folds leaf d cd mu nhs hbits fin ⧺
        [.ret [.n (lqS fin - 3), .n (lqS fin - 2), .n (lqS fin - 1), .n (lqS fin + osPowLen q)]] := by
  simp [lqBody, lqBodyA, lqIters, lqOdd, lqS, lqBatchS]

theorem lqBodyA_flat (q base folds leaf d cd mu nhs hbits fin : ℕ) :
    (lqBodyA q base folds leaf d cd mu nhs hbits fin).all Stmt.flat = true := by
  simp only [lqBodyA, lqBatchS]
  split_ifs <;> simp [osHeap, Stmt.flat, osPowSteps_flat]

/-- **`level_queries`, unfolded at `V`.** -/
theorem lq_unfold {C : CallRel} {V : FrameMap} (hU : UnfoldsVP P rd C V) {name : FnId}
    {q base folds leaf d cd mu nhs hbits fin : ℕ}
    (hf : FnIsP P name (osParams 6) (lqBody q base folds leaf d cd mu nhs hbits fin))
    (hit : lqIters q base < u128Bound) (hodd : lqOdd q base < u128Bound)
    (hc1 : 2 ^ (cd + 1) < u128Bound) (hc2 : 2 ^ (cd - 1) < u128Bound) (hqu : q < u128Bound)
    (hq : digitsVal (osPowDigits q) 1 = q)
    {args rets : List E} (hc : C name args rets) :
    (∀ i < 6, V name args rets (.n i) = args.getD i 0) ∧
      C (merkleCapName cd) [V name args rets (.n 7), V name args rets (.n 9)]
        [V name args rets (.n 10), V name args rets (.n 11)] ∧
      V name args rets (.n 15) = V name args rets (.n 7) * gen ^ 2 ^ (cd + 1) ∧
      V name args rets (.n 17) = V name args rets (.n 9) * gen ^ 2 ^ (cd - 1) ∧
      C (oqName base folds leaf (d - cd) mu nhs hbits fin)
        [V name args rets (.n 15), V name args rets (.n 17), args.getD 2 0, args.getD 3 0,
          args.getD 4 0, args.getD 5 0, V name args rets (.n 13), gen ^ lqIters q base, gen ^ lqOdd q base] [] ∧
      (fin = 1 → rets = [V name args rets (.n 10), V name args rets (.n 11), 0, args.getD 0 0 ^ q]) ∧
      (fin ≠ 1 → C fn_idx% «weighted_sum» [V name args rets (.n 13), args.getD 1 0, gen ^ (q / resBatch),
          gen ^ (q % resBatch)] [V name args rets (.n 22)] ∧
        rets = [V name args rets (.n 10), V name args rets (.n 11), V name args rets (.n 22),
          args.getD 0 0 ^ q]) := by
  obtain ⟨fn, hfind, hps, hb⟩ := hf
  obtain ⟨fn', hf', hp, hh⟩ := hU name args rets hc
  rw [hfind] at hf'
  cases hf'
  set σ := V name args rets
  rw [hps] at hp
  have ha : ∀ i < 6, σ (.n i) = args.getD i 0 := by
    intro i hi
    rw [← hp]
    simp [osParams, List.getD_eq_getElem?_getD, hi]
  rw [hb, lqBody_split, holdsList_flat_ret _ (lqBodyA_flat _ _ _ _ _ _ _ _ _ _)] at hh
  obtain ⟨hok, hret⟩ := hh
  simp only [lqBodyA, allOk_append] at hok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨-, -⟩, -⟩, hcap⟩, -⟩, hmid⟩, hsum⟩, hpw⟩, hcp⟩ := hok
  simp only [allOk_cons, allOk_nil, and_true, stmtOk_call, stmtOk_atom, holds_const, holds_copy,
    holds_mul, osCst, osCp, osMul, List.map_cons, List.map_nil] at hcap hmid hcp
  obtain ⟨-, hvm⟩ := hcap
  obtain ⟨c14, m15, c16, m17, c18, c19, hoq⟩ := hmid
  have hpow := osPowSteps_val (rd := rd) 0 (osPowDigits q) 0 (lqS fin) 1 (by rw [pow_one]) hpw
  rw [hq] at hpow
  have e4 : σ (.n (lqS fin + osPowLen q)) = args.getD 0 0 ^ q := by rw [hcp, hpow, ha 0 (by decide)]
  refine ⟨ha, hvm, by rw [m15, c14, gw_eq hc1], by rw [m17, c16, gw_eq hc2], ?_, fun hfin ↦ ?_, fun hfin ↦ ?_⟩
  · rw [c18, c19, gw_eq hit, gw_eq hodd, ha 2 (by decide), ha 3 (by decide), ha 4 (by decide),
      ha 5 (by decide)] at hoq
    exact hoq
  · simp only [lqBatchS, hfin, ↓reduceIte, allOk_cons, allOk_nil, and_true, stmtOk_atom, holds_const, holds_copy,
      osCst, osCp] at hsum
    obtain ⟨c20, c21, c22⟩ := hsum
    rw [← hret]
    simp only [List.map_cons, List.map_nil]
    rw [e4]
    simp only [lqS, hfin, ↓reduceIte, Nat.reduceSub]
    rw [c20, c21, c22, word_zero]
  · simp only [lqBatchS, hfin, ↓reduceIte, allOk_cons, allOk_nil, and_true, stmtOk_atom, stmtOk_call, holds_const,
      holds_copy, osCst, osCp, List.map_cons, List.map_nil] at hsum
    obtain ⟨c20, c21, hws, c23, c24, c25⟩ := hsum
    have hq8 : q / resBatch < u128Bound := lt_of_le_of_lt (Nat.div_le_self _ _) hqu
    have hr8 : q % resBatch < u128Bound := lt_of_le_of_lt (Nat.mod_le _ _) hqu
    rw [c20, c21, gw_eq hq8, gw_eq hr8, ha 1 (by decide)] at hws
    refine ⟨hws, ?_⟩
    rw [← hret]
    simp only [List.map_cons, List.map_nil]
    rw [e4]
    simp only [lqS, hfin, ↓reduceIte, Nat.reduceSub]
    rw [c23, c24, c25]

end
end LeanVM.Guest.B1.Whir
