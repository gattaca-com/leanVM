/-
  LeanVM.Guest.B1.Main.MainGoalCo

  `child_offsets` on a node's honest run: within its words (`coBnd`), every valid tree popping each child's two
  counts.
-/

module

public import LeanVM.Guest.B1.Main.ChildOffsetsAt
public import LeanVM.Guest.B1.Main.MainGoalsHL5
public import LeanVM.Guest.B1.Main.IterK
public import LeanVM.Guest.Data.NameStrings

/-!
# `child_offsets` on an honest run

`coWords_honest`, `coIn_honest`: `main`'s honest words hold each child's counts (buffer 8) and running offsets
(buffer 9), among `main`'s words. `mainGoalCoB`: `child_offsets` within `coBnd`, its static bound; `mainCo_pops`:
every valid tree pops the children's counts in order (`coPopsH`).
-/

namespace LeanVM.Guest.B1.Main

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Protocol LeanVM.Protocol.Verifier LeanVM.Node
open LeanVM.Guest (GuestLimits)
open LeanVM.Guest.B1 (LowDef CompleteAtDTB Returns)

@[expose] public section

/-- **`child_offsets`' words** on `n` children: its frame, then its loop's run (`iterK` per iteration, the
phantom frame once). -/
def coBnd (fs SK : FnId → ℕ) (n : ℕ) : ℕ :=
  n * iterK fs SK fn_idx% «child_offsets_loop0» + fs fn_idx% «child_offsets_loop0» + fs fn_idx% «child_offsets»

/-- **The children's counts**, as `child_offsets` pops them. -/
def coPopsH (w : NodeWitness) : List Pop :=
  w.children.map fun c => ("child_meta", [gen ^ c.statement.claims.xmss.length, gen ^ c.statement.claims.sphincs.length])

variable {fs : FnId → ℕ} {fp : ℕ} {iv : Digest256} {s : NodeStatement} {w : NodeWitness}

/-! ## `child_offsets` on the honest words -/

/-- **Each child's counts and running offsets**, at `main`'s honest words. -/
theorem coWords_honest (hl : GuestLimits s w) {rd : Reader} (hM : B1.Main.MemL rd (hLmain fs fp iv s w)) :
    ∀ j < w.children.length, CoWords rd (gen ^ hP fs fp iv s w 8) (gen ^ hP fs fp iv s w 9) j := by
  intro j hj
  obtain ⟨-, -, -, -, -, -, r8, r9⟩ := reads_buf fs fp iv s w hM
  have p8 := readsAt_flatMap_of (w := 2) w.children (fun _ _ => rfl) r8 j hj
  have hmem := List.getElem_mem hj
  have hb := hl.childClaimListsBelow2Pow23 _ hmem
  have hex : hEx w j = w.children[j].statement.claims.xmss.length := getD_map_lt _ _ _ hj
  have hes : hEs w j = w.children[j].statement.claims.sphincs.length := getD_map_lt _ _ _ hj
  refine ⟨hEx w j, hEs w j, gen ^ hW s w j, by omega, by omega, ?_, ?_, ?_, ?_⟩
  · rw [mul_assoc, gen_sq', hex]; exact p8 0 (by simp)
  · rw [mul_assoc, gen_sq', hes]; exact p8 1 (by simp)
  · have := loadHolds_getD r9 (k := j) (by simp; omega)
    rw [List.getD_eq_getElem _ _ (by simp; omega), List.getElem_map, List.getElem_range] at this
    rw [loadHolds_mul_gen_pow, Nat.add_zero]; exact this
  · have := loadHolds_getD r9 (k := j + 1) (by simp; omega)
    rw [List.getD_eq_getElem _ _ (by simp; omega), List.getElem_map, List.getElem_range] at this
    rw [loadHolds_mul_gen_pow, ← pow_add, ← pow_add]
    rw [hW, ← Nat.add_assoc] at this
    exact this

/-- **Each child's counts and running offsets lie in `main`'s words.** -/
theorem coIn_honest : ∀ j < w.children.length,
    CoIn (B1.Main.RegionL (hLmain fs fp iv s w)) (gen ^ hP fs fp iv s w 8) (gen ^ hP fs fp iv s w 9) j := by
  intro j hj
  have hlenW : ((hOwn iv s w).getD 9 []).length = w.children.length + 1 := by simp [hOwn]
  have hlenCn : ((hOwn iv s w).getD 8 []).length = 2 * w.children.length := by
    simp only [hOwn, List.getD_cons_succ, List.getD_cons_zero]
    exact kid_length_flatMap_const _ fun _ _ => rfl
  refine ⟨fun k hk => ⟨_, ?_, region_buf fs fp iv s w (i := 8) (k := 2 * j + k) (by omega) (by rw [hlenCn]; omega)⟩,
    fun k hk => ⟨_, ?_, region_buf fs fp iv s w (i := 9) (k := j + k) (by omega) (by rw [hlenW]; omega)⟩⟩
  · rw [mul_assoc, gen_sq', ← pow_add, B1.Da.limb0_gen_pow_mul, Nat.add_assoc]
  · rw [← pow_add, B1.Da.limb0_gen_pow_mul, Nat.add_assoc]

variable (cert : FnId → V → ℕ)

/-- **`child_offsets` on the honest run within `coBnd`.** -/
theorem mainGoalCoB (hl : GuestLimits s w) {SK : FnId → ℕ}
    (hT : TotalLeOn coreProgram fs fn_idx% «child_offsets» (fun a => ∃ n < 2 ^ 34, a.getD 2 0 = gen ^ n)
      (fun a => coBnd fs SK (logG (a.getD 2 0)))) :
    CompleteAtDTB fs cert 23 fn_idx% «child_offsets» (hLmain fs fp iv s w)
      [(hm fs fp iv s w).aCn, (hm fs fp iv s w).a409, gen ^ (hm fs fp iv s w).nc] (Returns []) (fun _ => True)
      (coBnd fs SK (hm fs fp iv s w).nc) := by
  have hnc : w.children.length ≤ 16 := hl.children_le_sixteen
  have e : (hm fs fp iv s w).nc = w.children.length := rfl
  refine co_completeAtDTB fs cert (by omega) (fun rd t rets' hn hv hb => ?_)
    (fun rd _ hL => e ▸ coWords_honest hl hL) (e ▸ coIn_honest)
  have := hT rd t _ rets' hn ⟨_, by omega, rfl⟩ hv hb
  simpa [logG_gen_pow (show (hm fs fp iv s w).nc < 2 ^ 64 - 1 by omega)] using this

/-- **`child_offsets` pops the children's counts** on a memory holding `main`'s words. -/
theorem mainCo_pops (hl : GuestLimits s w) {rd : Reader} (hL : B1.Main.MemL rd (hLmain fs fp iv s w))
    (t : Tree) (rets : List E) (htn : t.name = fn_idx% «child_offsets»)
    (hv : t.Valid coreProgram rd [(hm fs fp iv s w).aCn, (hm fs fp iv s w).a409, gen ^ (hm fs fp iv s w).nc] rets) :
    t.pops coreProgram rd = coPopsH w := by
  have hnc : w.children.length ≤ 16 := hl.children_le_sixteen
  rw [co_pops (n := w.children.length) (by omega) rd _ _ t rets htn hv]
  refine List.ext_getElem (by simp [coPopsH]) fun j h1 h2 => ?_
  simp only [List.length_map, List.length_range'] at h1
  obtain ⟨-, -, -, -, -, -, r8, -⟩ := reads_buf fs fp iv s w hL
  have p8 : ReadsAt rd ((hm fs fp iv s w).aCn * gen ^ (2 * j)) _ :=
    readsAt_flatMap_of (w := 2) w.children (fun _ _ => rfl) r8 j h1
  rw [List.getElem_map, List.getElem_range', coPop, Nat.one_mul, Nat.zero_add]
  simp only [coPopsH, List.getElem_map]
  refine congrArg (Prod.mk "child_meta") (List.ext_getElem (by simp) fun k k1 k2 => ?_)
  simp only [List.length_map, List.length_range] at k1
  rw [List.getElem_map, List.getElem_range, Nat.zero_add, mul_assoc, gen_sq', (p8 k (by simpa using k1)).2,
    Option.getD_some]

end
end LeanVM.Guest.B1.Main
