/-
  LeanVM.Guest.B1.Opening.QueriesPlaced9

  `opening_queries`' body in pieces: its start, its loop's call, its return.
-/

module

public import LeanVM.Guest.B1.Opening.QueriesPlaced8
import LeanVM.Guest.StmtsAppend

/-!
# The function's body in pieces

`oqMainT_eq`: the body is its start (`oqMainA`), the loop's call (`oqCallArgs`) and its empty
return. `oqMainT_ne_loop`: it is neither iteration's body. `fn_loop_main`: the function is no loop
unless it calls itself.
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Protocol LeanVM.Protocol.KeccakHash LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

/-- The loop's call's arguments: its start and guard, the positions, windows and terms (at level 0
moved past the odd query), the caller's pointers. -/
def oqCallArgs (s : Oq) : List V :=
  [.n (oqMK s + 2), .n oqMN, .n (if s.base = 1 then oqMK s - 3 else oqMPos),
    .n (if s.base = 1 then oqMK s - 2 else oqMQp), .n oqMCap, .n oqMFlags, .n oqMCoefs, .n oqMHs,
    .n (if s.base = 1 then oqMK s - 1 else oqMTerms)]

/-- The function's first statement: a `const`. -/
theorem oqMainT_head (s : Oq) (loop : FnId) : ∃ d c rest, oqMainT s loop = .atom (.const d c) :: rest := by
  unfold oqMainT oqMainA
  split <;> exact ⟨_, _, _, rfl⟩

/-- The function is neither iteration: their first statements are `mul`s. -/
theorem oqMainT_ne_loop (s : Oq) (loop : FnId) (s' : Oq) (loop' : FnId) :
    oqMainT s loop ≠ oqLoop1T s' loop' ∧ oqMainT s loop ≠ oqLoop0T s' loop' := by
  obtain ⟨d, c, rest, h⟩ := oqMainT_head s loop
  rw [h]
  refine ⟨fun e ↦ ?_, fun e ↦ ?_⟩
  · have := congrArg List.head? e
    simp [oqLoop1T, oqLoop1A] at this
  · have := congrArg List.head? e
    simp [oqLoop0T, oqLoop0A] at this

theorem oqMainT_eq (s : Oq) (loop : FnId) :
    oqMainT s loop = oqMainA s ++ [.callIf (.n (oqMK s + 1)) loop (oqCallArgs s), .ret []] := by
  unfold oqMainT oqCallArgs
  rfl

theorem fn_loop_main {P : Program} {s : Oq} {name loop : FnId} {fm : Fn}
    (hfm : P.find? name = some fm) (hbm : fm.body = oqMainT s loop) (hne : loop ≠ fm.id) :
    P.loop name = false := by
  rw [Program.loop_of_find? hfm, Fn.loop, hbm, oqMainT_eq]
  simp [hne]

end
end LeanVM.Guest.B1
