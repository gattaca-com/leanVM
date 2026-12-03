/-
  LeanVM.Guest.CoreMode.Fn.weighted_sum.Data

  `weighted_sum`'s own routing data (`CoreMode/FnReg.lean`): the exponent bounds of its term counts `batches_g`, `rest_g`, which `level_queries` passes as constants, carried down from its callers (`CoreMode.carryExpB`).
-/

module

public meta import LeanVM.Guest.CoreRef
public import LeanVM.Guest.Data.NameStrings
public import LeanVM.Guest.Renumber
public import LeanVM.Guest.CoreMode.Fam.ParamRef
import LeanVM.Guest.Data.Source

namespace LeanVM.Guest.CoreMode.Own.weighted_sum

open LeanVM.Guest LeanVM.Guest.Core

@[expose] public section

/-- The functions whose counts are carried. -/
def fns : List FnId :=
  [fn_idx% «weighted_sum»]

/-- **Its carried exponent bounds**: callee, parameter, lower and upper bound, every call site passing a value its
caller pins so (`level_queries`, from its constants). -/
def expCarry : List (FnId × ℕ × ℕ × ℕ) :=
  ((fns).map fun k ↦ (k, param% weighted_sum "batches_g", 0, 268435456)) ++
    ((fns).map fun k ↦ (k, param% weighted_sum "rest_g", 0, 268435456))

/-- **Its exponent facts**, the carried bounds' upper ones. -/
def expFacts : List (FnId × ℕ × Option ℕ × ℕ) :=
  ((fns).map fun k ↦ (k, param% weighted_sum "batches_g", none, 268435456)) ++
    ((fns).map fun k ↦ (k, param% weighted_sum "rest_g", none, 268435456))

end

end LeanVM.Guest.CoreMode.Own.weighted_sum
