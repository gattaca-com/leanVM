/-
  LeanVM.Guest.B1.Main.ChildOffsets

  `child_offsets` and its loop: each child's counts are powers of `g` below `2^32`, and
  `written[x · g] = written[x] · g^ex · g^es`.
-/

module

public import LeanVM.Guest.B1.Main.LoopsC
public import LeanVM.Guest.Data.NameStrings
import LeanVM.Guest.ValRef
import LeanVM.Guest.Data.ValNames.«child_offsets»
import LeanVM.Guest.Data.ValNames.«child_offsets_loop0»
import LeanVM.Guest.B1.Common.Basic
import LeanVM.Guest.B1.Common.Find
import LeanVM.Guest.KernelLit
import LeanVM.Guest.StmtsAppend

/-!
# `child_offsets`

`child_offsets(counts, written, n_children_g)` runs its loop over the children `x = g^k`,
`k < n_children`. An iteration hints the child's two counts at `counts · x^2`, checks each is a
power of `g` below `2^32` (`assert_gpow`, a load through it) and writes
`written[x · g] = written[x] · g^ex · g^es` (`OffStepC`). `coLoopOk` and `coOk` check the loop's
block and the body by evaluation; `child_offsets_sound` gives every iteration's facts from a call
in a relation that unfolds, and `kidStep_of` joins them with `main_loop4`'s (`KidLoadC`) into
`KidStepC`, through the write-once memory.
-/

namespace LeanVM.Guest.B1.Main

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value
open LeanVM.Guest.B1.Digest
open LeanVM.Protocol.Verifier (gen)

@[expose] public section

/-- **Child `x`'s offsets**: its counts `g^ex`, `g^es` at `counts · x^2`, both exponents below
`2^32`, and `written[x · g] = written[x] · g^ex · g^es`. -/
def OffStepC (rd : Reader) (counts written x : E) : Prop :=
  ∃ (w : E) (ex es : ℕ), ex < 2 ^ 32 ∧ es < 2 ^ 32 ∧
    LoadHolds rd (counts * x ^ 2) 0 (gen ^ ex) ∧ LoadHolds rd (counts * x ^ 2) 1 (gen ^ es) ∧
    LoadHolds rd (written * x) 0 w ∧ LoadHolds rd (written * x) 1 (w * (gen ^ ex * gen ^ es))

/-- The loop's block, by evaluation. -/
def coLoopOk (fn : Fn) : Bool :=
  let P := loopPre fn
  let A := atomsIn P
  loopShapeF fn fn_idx% «child_offsets_loop0» &&
  decide (fn.params.length = 4) &&
  isMul A (.n (val% «child_offsets_loop0» "meta~0")) (.n (val% «child_offsets_loop0» "counts")) (.n (val% «child_offsets_loop0» "xc")) &&
  isMul A (.n (val% «child_offsets_loop0» "meta")) (.n (val% «child_offsets_loop0» "meta~0")) (.n (val% «child_offsets_loop0» "xc")) &&
  isLoad A (.n (val% «child_offsets_loop0» "s2#0")) (.n (val% «child_offsets_loop0» "meta")) 0 &&
  isTouch A (.n (val% «child_offsets_loop0» "s2#1")) (.n (val% «child_offsets_loop0» "s2#0")) &&
  isLoad A (.n (val% «child_offsets_loop0» "s3#0")) (.n (val% «child_offsets_loop0» "meta")) 1 &&
  isTouch A (.n (val% «child_offsets_loop0» "s3#1")) (.n (val% «child_offsets_loop0» "s3#0")) &&
  isMul A (.n (val% «child_offsets_loop0» "s4#0")) (.n (val% «child_offsets_loop0» "written")) (.n (val% «child_offsets_loop0» "xc")) &&
  isLoad A (.n (val% «child_offsets_loop0» "s4#1")) (.n (val% «child_offsets_loop0» "s4#0")) 0 &&
  isLoad A (.n (val% «child_offsets_loop0» "s4#2")) (.n (val% «child_offsets_loop0» "meta")) 0 &&
  isMul A (.n (val% «child_offsets_loop0» "s4#3")) (.n (val% «child_offsets_loop0» "s4#1")) (.n (val% «child_offsets_loop0» "s4#2")) &&
  isLoad A (.n (val% «child_offsets_loop0» "s4#4")) (.n (val% «child_offsets_loop0» "meta")) 1 &&
  isMul A (.n (val% «child_offsets_loop0» "s4#5")) (.n (val% «child_offsets_loop0» "s4#3")) (.n (val% «child_offsets_loop0» "s4#4")) &&
  isMul A (.n (val% «child_offsets_loop0» "s4#6")) (.n (val% «child_offsets_loop0» "written")) (.n (val% «child_offsets_loop0» "xc")) &&
  isLoad A (.n (val% «child_offsets_loop0» "s4#5")) (.n (val% «child_offsets_loop0» "s4#6")) 1

set_option maxRecDepth 100000 in
theorem co_loop_ok : coLoopOk (coreProgram.getD idx% «child_offsets_loop0» default) = true := by
  decide +kernel

set_option maxRecDepth 100000 in
theorem co_loop_idx : coreProgram.find? fn_idx% «child_offsets_loop0» =
    some (coreProgram.getD idx% «child_offsets_loop0» default) :=
  find_of_idx

variable {rd : Reader} {C : CallRel}

/-- `child_offsets`' loop's iteration on `[N, counts, written]`. -/
theorem co_stepC (hC : Unfolds rd C) (hm : MemOk rd) {x : E} {ps : List E}
    (h : C fn_idx% «child_offsets_loop0» (x :: ps) []) :
    (∀ N counts written, ps = [N, counts, written] → OffStepC rd counts written x) ∧
      (x * gen + ps.headD 0 ≠ 0 → C fn_idx% «child_offsets_loop0» (x * gen :: ps) []) := by
  have hf := co_loop_idx
  have hok := co_loop_ok
  simp only [coLoopOk, Bool.and_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hshape, hlen⟩, hm0⟩, hmm⟩, hl6⟩, ht7⟩, hl8⟩, ht9⟩, hm10⟩, hl11⟩, hl12⟩,
    hm13⟩, hl14⟩, hm15⟩, hm16⟩, hl15⟩ := hok
  obtain ⟨σ, hx, hps, hall, hnext⟩ := loop_stepC hC hf hshape h
  refine ⟨fun N counts written hN => ?_, hnext⟩
  have hat := atoms_of_flat hall
  have hpar : (coreProgram.getD idx% «child_offsets_loop0» default).params = (List.range 4).map V.n := by
    have hs := hshape
    simp only [loopShapeF, Bool.and_eq_true, decide_eq_true_eq] at hs
    rw [hs.1.2, hlen]
  rw [hpar, hN] at hps
  simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons,
    List.map_nil, List.cons_append, List.tail_cons, List.cons.injEq, and_true] at hps
  obtain ⟨-, hcn, hwr⟩ := hps
  have hmeta : σ (.n (val% «child_offsets_loop0» "meta")) = counts * x ^ 2 := by
    rw [isMul_sound hmm hat, isMul_sound hm0 hat, hcn, hx, sq, mul_assoc]
  obtain ⟨ex, hex, h6⟩ := load_gpow hm (touch_sound ht7 hat)
  obtain ⟨es, hes, h8⟩ := load_gpow hm (touch_sound ht9 hat)
  have l6 := load_sound hl6 hat
  have l8 := load_sound hl8 hat
  have e12 := loadHolds_unique (load_sound hl12 hat) l6
  have e14 := loadHolds_unique (load_sound hl14 hat) l8
  refine ⟨σ (.n (val% «child_offsets_loop0» "s4#1")), ex, es, hex, hes, ?_, ?_, ?_, ?_⟩
  · rwa [hmeta, h6] at l6
  · rwa [hmeta, h8] at l8
  · have := load_sound hl11 hat; rwa [isMul_sound hm10 hat, hwr, hx] at this
  · have := load_sound hl15 hat
    rwa [isMul_sound hm16 hat, isMul_sound hm15 hat, isMul_sound hm13 hat, e12, e14, h6, h8, hwr, hx,
      mul_assoc] at this

/-- `child_offsets`' body: a flat block, then `return`. -/
noncomputable def coPre : List Stmt := (Fn.body fn% «child_offsets»).dropLast

kernel_rfl co_shape : Fn.body fn% «child_offsets» = coPre ⧺ [.ret []]

/-- The block's facts, by evaluation: its parameters and the guarded call of its loop. -/
noncomputable def coOk : Bool :=
  coPre.all Stmt.flat &&
  decide ((fn% «child_offsets»).params = (List.range 3).map V.n) &&
  guardOk coPre (.n (val% «child_offsets» "s0#1")) fn_idx% «child_offsets_loop0» (.n (val% «child_offsets» "s0#2"))
    (.n (val% «child_offsets» "n_children_g")) [.n (val% «child_offsets» "counts"), .n (val% «child_offsets» "written")]

set_option maxRecDepth 100000 in
theorem co_ok : coOk = true := by decide +kernel

theorem find_co : coreProgram.find? fn_idx% «child_offsets» = some fn% «child_offsets» :=
  coreProgram_find?_at (j := idx% «child_offsets») rfl

/-- **`child_offsets`' soundness**: a call on `[counts, written, g^m]` in a relation that unfolds
gives every child's offsets. -/
theorem child_offsets_sound (hC : Unfolds rd C) (hm : MemOk rd) {counts written N : E} {m : ℕ}
    (hmo : m < ordG) (hN : N = gen ^ m) (h : C fn_idx% «child_offsets» [counts, written, N] []) :
    ∀ k < m, OffStepC rd counts written (gen ^ k) := by
  have hok := co_ok
  simp only [coOk, Bool.and_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨hflat, hpar⟩, hguard⟩ := hok
  obtain ⟨fn, σ, hf, hp, hb⟩ := hC _ _ _ h
  rw [find_co] at hf
  cases hf
  rw [hpar] at hp
  simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons, List.map_nil,
    List.cons_append, List.cons.injEq, and_true] at hp
  obtain ⟨hcn, hwr, hn⟩ := hp
  rw [co_shape, holdsList_append] at hb
  obtain ⟨hall, -⟩ := holdsList_flat coPre hflat _ _ hb
  have hg := guard_soundC hguard hall
  refine loop_soundC (C := C) (f := fn_idx% «child_offsets_loop0») (ps := [N, counts, written]) (N := N)
    (B := OffStepC rd counts written) hmo hN (fun x hx => ?_) (fun hne => ?_)
  · obtain ⟨h1, h2⟩ := co_stepC hC hm hx
    exact ⟨h1 _ _ _ rfl, h2⟩
  · have := hg (by rwa [hn])
    simpa [hcn, hwr, hn] using this

/-- **Child `x`'s facts**, from `main_loop4`'s iteration and `child_offsets`' at `x`: the counts
and `written[x]` each read once. -/
theorem kidStep_of {written counts lxt cover lxs lst spc lss carried dadig s0 s1 cpi gsq cfresh x : E}
    (hk : KidLoadC C rd written counts lxt cover lxs lst spc lss carried dadig s0 s1 cpi gsq cfresh x)
    (ho : OffStepC rd counts written x) :
    KidStepC C rd written lxt cover lxs lst spc lss carried dadig s0 s1 cpi gsq cfresh x := by
  obtain ⟨base, nx, ns, cx0, cx1, cs0, cs1, d0, d1, p0, p1, hb, hnx, hns, hcx, hcs, hd0, hd1, hsd,
    hp0, hp1, hvs⟩ := hk
  obtain ⟨w, ex, es, hex, hes, hgx, hgs, hw, hw1⟩ := ho
  obtain rfl := loadHolds_unique hnx hgx
  obtain rfl := loadHolds_unique hns hgs
  obtain rfl := loadHolds_unique hw hb
  exact ⟨w, cx0, cx1, cs0, cs1, d0, d1, p0, p1, ex, es, hb, hex, hes, hcx, hcs, hd0, hd1, hsd, hp0,
    hp1, hvs, hw1⟩

end
end LeanVM.Guest.B1.Main
