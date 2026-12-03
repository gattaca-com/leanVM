/-
  LeanVM.Guest.B1.Place.LrPure

  `level_residual`'s and `weighted_sum`'s loops place nothing and call only themselves, at every row.
-/

module

public import LeanVM.Guest.B1.Whir.HelperT
public import LeanVM.Guest.Memory.Placed

/-!
# The residual and weighted-sum loops are pure

The residual chains' blocks (`osResChain`, `novel_eval`'s levels, `residual_query`, the steps)
are atoms that place nothing; a loop adds its tail, a conditional call of itself. So
`level_residual`'s loops (`lrLoop1_pure`, `lrFold_pure`, `lrLoop2_pure`) and `weighted_sum`'s
(`wsLoop1_pure`, `wsLoop2_pure`) are pure in themselves at every row, by structure.
-/

namespace LeanVM.Guest.B1.Whir

open LeanVM.Guest.Core LeanVM.Guest.Memory

@[expose] public section

variable (S : List FnId)

theorem pureList_eq_all : ∀ ss : List Stmt, Stmt.pureList S ss = ss.all (Stmt.pure S)
  | [] => rfl
  | s :: ss => by rw [Stmt.pureList, pureList_eq_all ss, List.all_cons]

theorem osResChain_pure (bd ro vo ncols : ℕ) : ∀ (f t ch pe : ℕ) (ws : List ℕ) (k : ℕ),
    (osResChain bd ro vo ncols f t ch pe ws k).1.all (Stmt.pure S) = true
  | 0, _, _, _, _, _ => rfl
  | f + 1, t, ch, pe, ws, k => by
    unfold osResChain
    split_ifs <;> simp [Stmt.pure, atomUnplaced, osResChain_pure bd ro vo ncols f]

theorem osNovelLevel_pure (hp ho : ℕ) (ins : Option (List ℕ)) (nIn w : ℕ) :
    ∀ (f k : ℕ), (osNovelLevel hp ho ins nIn w f k).1.all (Stmt.pure S) = true
  | 0, _ => rfl
  | f + 1, k => by
    unfold osNovelLevel
    simp only [List.all_append, osNovelLevel_pure hp ho ins nIn w f, Bool.and_true]
    rcases ins with _ | vs <;> split_ifs <;> simp [Stmt.pure, atomUnplaced]

theorem osNovelLevels_pure (hp ho n nbits : ℕ) (ws : List ℕ) :
    ∀ (f i : ℕ) (ins : Option (List ℕ)) (k : ℕ),
      (osNovelLevels hp ho n nbits ws f i ins k).1.all (Stmt.pure S) = true
  | 0, _, _, _ => rfl
  | f + 1, i, ins, k => by
    unfold osNovelLevels
    simp only [List.all_append, osNovelLevel_pure, osNovelLevels_pure hp ho n nbits ws f,
      Bool.and_self]

theorem osResQuery_pure (pos bd ro hp ho vo ncols nhs hbits k : ℕ) :
    (osResQuery pos bd ro hp ho vo ncols nhs hbits k).1.all (Stmt.pure S) = true := by
  unfold osResQuery osNovelEval
  split_ifs <;> simp [Stmt.pure, atomUnplaced, osResChain_pure, osNovelLevels_pure]

theorem osResSteps_pure (pp bd ro hp ho vo ncols nhs hbits mu : ℕ) :
    ∀ (js : List ℕ) (h hh k : ℕ),
      (osResSteps pp bd ro hp ho vo ncols nhs hbits mu js h hh k).1.all (Stmt.pure S) = true
  | [], _, _, _ => rfl
  | j :: js, h, hh, k => by
    simp [osResSteps, osResStep, Stmt.pure, atomUnplaced, osResQuery_pure,
      osResSteps_pure pp bd ro hp ho vo ncols nhs hbits mu js]

theorem osLoopTail_pure (name : FnId) (n k : ℕ) : (osLoopTail name n k).all (Stmt.pure [name]) = true := by
  simp [osLoopTail, Stmt.pure, atomUnplaced]

theorem osPowSteps_pure (x : ℕ) : ∀ (ds : List Bool) (acc k : ℕ),
    (osPowSteps x ds acc k).1.all (Stmt.pure S) = true
  | [], _, _ => rfl
  | true :: ds, acc, k => by
    simp only [osPowSteps, ↓reduceIte, List.all_cons, osPowSteps_pure x ds (k + 1) (k + 2),
      Bool.and_true]
    simp [Stmt.pure, atomUnplaced]
  | false :: ds, acc, k => by
    simp only [osPowSteps, Bool.false_eq_true, ↓reduceIte, List.all_cons,
      osPowSteps_pure x ds k (k + 1), Bool.and_true]
    simp [Stmt.pure, atomUnplaced]

theorem osResStep0_pure (pp bd ro hp ho vo ncols nhs hbits mu j k : ℕ) :
    (osResStep0 pp bd ro hp ho vo ncols nhs hbits mu j k).1.all (Stmt.pure S) = true := by
  simp [osResStep0, Stmt.pure, atomUnplaced, osResQuery_pure]

/-- **The batches' loop is pure in itself.** -/
theorem lrLoop1_pure (cols nhs hbits : ℕ) (name : FnId) :
    Stmt.pureList [name] (lrLoop1Body cols nhs hbits name) = true := by
  rw [pureList_eq_all]
  simp only [lrLoop1Body, osBatchPow, List.all_append, osPowSteps_pure, osResStep0_pure, Bool.true_and]
  simp [Stmt.pure, atomUnplaced, osResSteps_pure, osLoopTail_pure]

/-- **The parts' fold is pure in itself.** -/
theorem lrFold_pure (name : FnId) : Stmt.pureList [name] (lrFoldBody name) = true := by
  rw [pureList_eq_all]
  simp [lrFoldBody, Stmt.pure, atomUnplaced, osLoopTail_pure]

theorem wsSteps_pure (pp mu : ℕ) : ∀ (js : List ℕ) (h k : ℕ), (wsSteps pp mu js h k).1.all (Stmt.pure S) = true
  | [], _, _ => rfl
  | j :: js, h, k => by
    simp [wsSteps, Stmt.pure, atomUnplaced, wsSteps_pure pp mu js]

/-- **`weighted_sum`'s batches' loop is pure in itself.** -/
theorem wsLoop1_pure (name : FnId) : Stmt.pureList [name] (wsLoop1Body name) = true := by
  rw [pureList_eq_all]
  simp only [wsLoop1Body, osBatchPow, List.all_append, osPowSteps_pure, wsSteps_pure, Bool.true_and]
  simp [Stmt.pure, atomUnplaced, osLoopTail_pure]

/-- **`weighted_sum`'s rest's loop is pure in itself.** -/
theorem wsLoop2_pure (name : FnId) : Stmt.pureList [name] (wsLoop2Body name) = true := by
  rw [pureList_eq_all]
  simp [wsLoop2Body, Stmt.pure, atomUnplaced, osLoopTail_pure]

/-- **The rest's loop is pure in itself.** -/
theorem lrLoop2_pure (cols nhs hbits : ℕ) (name : FnId) :
    Stmt.pureList [name] (lrLoop2Body cols nhs hbits name) = true := by
  rw [pureList_eq_all]
  simp [lrLoop2Body, resLoop2Body, Stmt.pure, atomUnplaced, osResQuery_pure, osLoopTail_pure]

end
end LeanVM.Guest.B1.Whir
