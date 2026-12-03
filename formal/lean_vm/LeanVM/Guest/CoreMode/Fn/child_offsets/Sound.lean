/-
  LeanVM.Guest.CoreMode.Fn.child_offsets.Sound

  `child_offsets`' own routing facts, sound (`CoreMode/FnReg.lean`): its exponent fact, carried down from its caller
  (`EndExec.expOk_of_carry`).
-/

module

public import LeanVM.Guest.CoreMode.Fam.ResExpC
public import LeanVM.Guest.CoreMode.Fn.child_offsets.Data

namespace LeanVM.Guest.CoreMode.Own.child_offsets

open LeanVM.Guest LeanVM.Guest.Core LeanVM.Guest.EndExec

public section

/-- **Its exponent fact** (`expOk_of_carry`). -/
theorem expFacts_ok : ∀ c ∈ expFacts, ExpOk c := by
  intro c hc
  simp only [expFacts, List.mem_singleton] at hc
  subst hc
  exact expOk_of_carry (FnReg.expCarry_of_child_offsets _ (List.mem_singleton_self _))

end

end LeanVM.Guest.CoreMode.Own.child_offsets
