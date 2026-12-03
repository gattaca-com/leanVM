/-
  LeanVM.Guest.CoreMode.Fn.child_offsets.Data

  `child_offsets`' own routing data (`CoreMode/FnReg.lean`): the exponent bound of its children's count
  `n_children_g`, which `main` range checks, carried down from its caller (`CoreMode.carryExpB`).
-/

module

public meta import LeanVM.Guest.CoreRef
public import LeanVM.Guest.Data.NameStrings
public import LeanVM.Guest.Renumber
public import LeanVM.Guest.CoreMode.Fam.ParamRef
import LeanVM.Guest.Data.Source

namespace LeanVM.Guest.CoreMode.Own.child_offsets

open LeanVM.Guest LeanVM.Guest.Core

@[expose] public section

/-- **Its carried exponent bound**: callee, parameter, lower and upper bound, its call site passing a value its
caller range checks below it (`main`). -/
def expCarry : List (FnId × ℕ × ℕ × ℕ) :=
  [(fn_idx% «child_offsets», param% child_offsets "n_children_g", 0, 268435456)]

/-- **Its exponent fact**, the carried bound's upper one. -/
def expFacts : List (FnId × ℕ × Option ℕ × ℕ) :=
  [(fn_idx% «child_offsets», param% child_offsets "n_children_g", none, 268435456)]

end

end LeanVM.Guest.CoreMode.Own.child_offsets
