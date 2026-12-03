/-
  LeanVM.Guest.B1.Opening.QueriesPlaced8

  `opening_queries`' start by kind: no `HeapBuf`, no `frameAddr`, no call.
-/

module

public import LeanVM.Guest.B1.Opening.QueriesPlaced7
import LeanVM.Guest.StmtsAppend

/-!
# The function's start by kind

`oqStartFlat s even`: the start's statements with level 0's branch taken (`oqEvenT` when `even`,
`oqOddT` otherwise), a flat list. `oqStart_ok`: its atoms by kind: its loads (its odd first
query's, its point and window pointer, its term `terms[0]`), no `HeapBuf`, no `frameAddr`;
`oqStart_callS`: no call.
-/

namespace LeanVM.Guest.B1

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Protocol LeanVM.Protocol.KeccakHash LeanVM.Protocol.Compile LeanVM.Protocol.Verifier

@[expose] public section

/-- The function's start, level 0's branch taken: the even start when `even`, the odd query
otherwise. -/
def oqStartFlat (s : Oq) (even : Bool) : List Stmt :=
  if s.base = 1 then oqMainPre ⧺ (if even then oqEvenT else oqOddT s) ⧺ oqMainPost s else oqMainA s

/-- The loads of the function's own body: its odd first query's, its point `positions[0]`, its
window pointer `qptrs[0]`, its term `terms[0]` (non-final levels). -/
def OqMainL (s : Oq) (even : Bool) (p : V) (off : ℕ) : Prop :=
  s.base = 1 ∧ even = false ∧ (OqQLoad s (.n oqMCoefs) (.n oqMHs) (.n 12) (oqCh s 13 true) p off ∨
    (p = .n oqMPos ∧ off = 0) ∨ (p = .n oqMQp ∧ off = 0) ∨ (s.final ≠ 1 ∧ p = .n oqMTerms ∧ off = 0))

theorem oqStart_ok (s : Oq) (even : Bool) :
    AtomsOk (AtomKind (OqMainL s even) (fun _ _ ↦ False)) (oqStartFlat s even) := by
  unfold oqStartFlat
  split
  · rename_i hb
    refine atomsOk_append (atomsOk_append ?_ ?_) ?_
    · exact atomsOk_cons trivial (atomsOk_cons trivial atomsOk_nil)
    · split
      · exact atomsOk_nil
      · rename_i he
        have he' : even = false := by simpa using he
        refine atomsOk_append (atomsOk_append (atomsOk_cons ⟨hb, he', Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
          (atomsOk_cons ⟨hb, he', Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩ atomsOk_nil)) ?_) ?_
        · exact (oqQuery_atoms_ok _ _ _ _ _ _ _ _ _).mono fun a ha ↦
            AtomKind.mono (fun p off h ↦ ⟨hb, he', Or.inl h⟩) (fun p run h ↦ h) ha
        · split
          · exact atomsOk_nil
          · rename_i hf
            exact atomsOk_cons ⟨hb, he', Or.inr (Or.inr (Or.inr ⟨hf, rfl, rfl⟩))⟩ atomsOk_nil
    · exact atomsOk_cons trivial (atomsOk_cons trivial (atomsOk_cons trivial
        (atomsOk_cons trivial (atomsOk_cons trivial (atomsOk_cons trivial atomsOk_nil)))))
  · rename_i hb
    simp only [oqMainA, hb, ↓reduceIte]
    exact atomsOk_cons trivial (atomsOk_cons trivial (atomsOk_cons trivial atomsOk_nil))

/-- The function's start calls nothing. -/
theorem oqStart_callS (s : Oq) (even : Bool) : (oqStartFlat s even).filterMap Stmt.callS = [] := by
  unfold oqStartFlat
  split
  · rename_i hb
    refine callS_flat (flat_append (flat_append (flat_of_atoms oqMainPre_atoms) ?_)
      (flat_of_atoms (oqMainPost_atoms s)))
    split
    · exact flat_of_atoms oqEvenT_atoms
    · exact oqOddT_flat s
  · rename_i hb
    exact callS_flat (oqMainA_flat hb)

end
end LeanVM.Guest.B1
