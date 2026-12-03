/-
  LeanVM.Guest.B1.Main.ChildOffsetsAt

  `child_offsets` and its loop, completely: on a memory holding each child's counts and running offsets, a run
  loading from the caller's words; every valid tree pops its loop's `child_meta` entries.
-/

module

public import LeanVM.Guest.B1.Main.ChildOffsets
public import LeanVM.Guest.B1.Main.RawAtSP
public import LeanVM.Guest.B1.Common.MutePops
public import LeanVM.Guest.B1.Fwd.PureIn
public import LeanVM.Guest.Budget.Bounded
public import LeanVM.Guest.Memory.LoopPre
import LeanVM.Guest.ValRef
import LeanVM.Guest.Data.ValNames.«child_offsets»
import LeanVM.Guest.Data.ValNames.«child_offsets_loop0»
import LeanVM.Guest.StmtsAppend
import LeanVM.Guest.B1.Digest.Range
public import LeanVM.Guest.Data.NameStrings

/-!
# `child_offsets`, completely

`CoWords rd counts written j`: child `j`'s counts `g^ex`, `g^es` (exponents below `2^23`) at `counts · g^(2j)`, and
its running offsets `w`, `w · g^ex · g^es` at `written · g^j`; `CoIn R counts written j`: those cells in `R`.

* `coL_relIn`: the loop runs from every counter below `m`, loading from `R`, one tree per iteration (`coσ`, the
  iteration's valuation, its touches reading the low memory);
* `co_relIn`, `co_completeAtDTB`: `child_offsets` on `[counts, written, g^m]`, placing nothing (`co_pure`);
* `coL_pops`, `co_pops`: a valid tree pops each iteration's two counts (`coPop`), on any memory;
* `co_totalLeOn`: `child_offsets`' words, its frame and its loop's run.
-/

namespace LeanVM.Guest.B1.Main

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Memory
open LeanVM.Protocol.Verifier (gen)
open LeanVM.Guest.B1 (LowDef CompleteAtDTB Returns completeAtDTB_of_relIn)

@[expose] public section

/-! ## The bodies -/

/-- `child_offsets_loop0`'s atoms. -/
def coLA : List Stmt :=
  [.atom (.mul (.n (val% «child_offsets_loop0» "meta~0")) (.n (val% «child_offsets_loop0» "counts")) (.n (val% «child_offsets_loop0» "xc"))),
    .atom (.mul (.n (val% «child_offsets_loop0» "meta")) (.n (val% «child_offsets_loop0» "meta~0")) (.n (val% «child_offsets_loop0» "xc"))),
    .atom (.hint (.witness "child_meta" (.heap (.n (val% «child_offsets_loop0» "meta")) 0 2))),
    .atom (.load (.n (val% «child_offsets_loop0» "s2#0")) (.n (val% «child_offsets_loop0» "meta")) 0),
    .atom (.touch (.n (val% «child_offsets_loop0» "s2#1")) (.n (val% «child_offsets_loop0» "s2#0"))),
    .atom (.load (.n (val% «child_offsets_loop0» "s3#0")) (.n (val% «child_offsets_loop0» "meta")) 1),
    .atom (.touch (.n (val% «child_offsets_loop0» "s3#1")) (.n (val% «child_offsets_loop0» "s3#0"))),
    .atom (.mul (.n (val% «child_offsets_loop0» "s4#0")) (.n (val% «child_offsets_loop0» "written")) (.n (val% «child_offsets_loop0» "xc"))),
    .atom (.load (.n (val% «child_offsets_loop0» "s4#1")) (.n (val% «child_offsets_loop0» "s4#0")) 0),
    .atom (.load (.n (val% «child_offsets_loop0» "s4#2")) (.n (val% «child_offsets_loop0» "meta")) 0),
    .atom (.mul (.n (val% «child_offsets_loop0» "s4#3")) (.n (val% «child_offsets_loop0» "s4#1")) (.n (val% «child_offsets_loop0» "s4#2"))),
    .atom (.load (.n (val% «child_offsets_loop0» "s4#4")) (.n (val% «child_offsets_loop0» "meta")) 1),
    .atom (.mul (.n (val% «child_offsets_loop0» "s4#5")) (.n (val% «child_offsets_loop0» "s4#3")) (.n (val% «child_offsets_loop0» "s4#4"))),
    .atom (.mul (.n (val% «child_offsets_loop0» "s4#6")) (.n (val% «child_offsets_loop0» "written")) (.n (val% «child_offsets_loop0» "xc"))),
    .atom (.load (.n (val% «child_offsets_loop0» "s4#5")) (.n (val% «child_offsets_loop0» "s4#6")) 1),
    .atom (.const (.n (val% «child_offsets_loop0» "s6#0")) (word 2 0)),
    .atom (.mul (.n (val% «child_offsets_loop0» "s6#1")) (.n (val% «child_offsets_loop0» "xc")) (.n (val% «child_offsets_loop0» "s6#0"))),
    .atom (.add (.n (val% «child_offsets_loop0» "s6#2")) (.n (val% «child_offsets_loop0» "s6#1")) (.n (val% «child_offsets_loop0» "bound"))),
    .atom (.const (.n (val% «child_offsets_loop0» "s6#3")) (word 2 0)),
    .atom (.mul (.n (val% «child_offsets_loop0» "s6#4")) (.n (val% «child_offsets_loop0» "xc")) (.n (val% «child_offsets_loop0» "s6#3")))]

/-- `child_offsets_loop0`'s parameters, the arguments of its self-call. -/
def coLArgs : List V :=
  [.n (val% «child_offsets_loop0» "s6#4"), .n (val% «child_offsets_loop0» "bound"), .n (val% «child_offsets_loop0» "counts"),
    .n (val% «child_offsets_loop0» "written")]

/-- `child_offsets_loop0`'s body before its return. -/
def coLPre : List Stmt := coLA ++ [.callIf (.n (val% «child_offsets_loop0» "s6#2")) fn_idx% «child_offsets_loop0» coLArgs]

theorem coL_body : (coreProgram.getD idx% «child_offsets_loop0» default).body = coLPre ++ [.ret []] := by
  rw [show (coreProgram.getD idx% «child_offsets_loop0» default).body = core% «child_offsets_loop0» body from rfl,
    core_eq% «child_offsets_loop0» body]
  rfl

theorem coL_params : (coreProgram.getD idx% «child_offsets_loop0» default).params =
    [.n (val% «child_offsets_loop0» "xc"), .n (val% «child_offsets_loop0» "bound"), .n (val% «child_offsets_loop0» "counts"),
      .n (val% «child_offsets_loop0» "written")] := rfl

/-- `child_offsets`' atoms. -/
def coTA : List Stmt :=
  [.atom (.const (.n (val% «child_offsets» "s0#0")) (word 1 0)),
    .atom (.add (.n (val% «child_offsets» "s0#1")) (.n (val% «child_offsets» "s0#0")) (.n (val% «child_offsets» "n_children_g"))),
    .atom (.const (.n (val% «child_offsets» "s0#2")) (word 1 0))]

/-- `child_offsets`' body before its return. -/
def coTPre : List Stmt :=
  coTA ++ [.callIf (.n (val% «child_offsets» "s0#1")) fn_idx% «child_offsets_loop0»
    [.n (val% «child_offsets» "s0#2"), .n (val% «child_offsets» "n_children_g"), .n (val% «child_offsets» "counts"),
      .n (val% «child_offsets» "written")]]

theorem coT_body : (coreProgram.getD idx% «child_offsets» default).body = coTPre ++ [.ret []] := by
  rw [show (coreProgram.getD idx% «child_offsets» default).body = core% «child_offsets» body from rfl,
    core_eq% «child_offsets» body]
  rfl

theorem coT_params : (coreProgram.getD idx% «child_offsets» default).params =
    [.n (val% «child_offsets» "counts"), .n (val% «child_offsets» "written"), .n (val% «child_offsets» "n_children_g")] :=
  rfl

theorem coT_idx : coreProgram.find? fn_idx% «child_offsets» = some (coreProgram.getD idx% «child_offsets» default) :=
  B1.Digest.find_of_idx

set_option maxRecDepth 100000 in
/-- **`child_offsets` and its loop place nothing.** -/
theorem co_pure : coreProgram.PureIn [fn_idx% «child_offsets», fn_idx% «child_offsets_loop0»] :=
  Tables.pureIn_of_pureInB (by decide +kernel)

/-! ## The run -/

/-- **Child `j`'s words**: its counts `g^ex`, `g^es` at `counts · g^(2j)`, both exponents below `2^23`, and the
running offsets `w`, `w · g^ex · g^es` at `written · g^j`. -/
def CoWords (rd : Reader) (counts written : E) (j : ℕ) : Prop :=
  ∃ (ex es : ℕ) (w : E), ex < 2 ^ 23 ∧ es < 2 ^ 23 ∧
    LoadHolds rd (counts * gen ^ j * gen ^ j) 0 (gen ^ ex) ∧ LoadHolds rd (counts * gen ^ j * gen ^ j) 1 (gen ^ es) ∧
    LoadHolds rd (written * gen ^ j) 0 w ∧ LoadHolds rd (written * gen ^ j) 1 (w * gen ^ ex * gen ^ es)

/-- **Child `j`'s cells in `R`**: the two counts and the two running offsets. -/
def CoIn (R : ℕ → Prop) (counts written : E) (j : ℕ) : Prop :=
  (∀ k < 2, ∃ i, (counts * gen ^ j * gen ^ j).limb 0 * addressOfIndex k = addressOfIndex i ∧ R i) ∧
    ∀ k < 2, ∃ i, (written * gen ^ j).limb 0 * addressOfIndex k = addressOfIndex i ∧ R i

/-- An iteration's valuation at the counter `x`, the touches reading the low memory. -/
noncomputable def coσ (rd : Reader) (x N counts written : E) (ex es : ℕ) (w : E) : Val :=
  B1.Val.ofArgs [x, N, counts, written, counts * x, counts * x * x, gen ^ ex, (rd (addressOfIndex ex)).getD 0,
    gen ^ es, (rd (addressOfIndex es)).getD 0, written * x, w, gen ^ ex, w * gen ^ ex, gen ^ es,
    w * gen ^ ex * gen ^ es, written * x, word 2 0, x * word 2 0, x * word 2 0 + N, word 2 0, x * word 2 0]

set_option maxRecDepth 4096 in
/-- **One iteration of `child_offsets_loop0` loading from `R`**, the next one given. -/
theorem coL_relIn_step {rd : Reader} (hl : LowDef 23 rd) {R : ℕ → Prop} {counts written : E} {m k : ℕ}
    (hk : k < m) (hd : CoWords rd counts written k) (hR : CoIn R counts written k)
    (hnext : k + 1 < m →
      coreProgram.RelIn rd R fn_idx% «child_offsets_loop0» [gen ^ (k + 1), gen ^ m, counts, written] []) :
    coreProgram.RelIn rd R fn_idx% «child_offsets_loop0» [gen ^ k, gen ^ m, counts, written] [] := by
  obtain ⟨ex, es, w, hex, hes, h0, h1, hw0, hw1⟩ := hd
  set σ := coσ rd (gen ^ k) (gen ^ m) counts written ex es w with hσ
  have hw : walk σ (coreProgram.getD idx% «child_offsets_loop0» default).body =
      .ret (coLPre.flatMap (Main.slEvs σ)) [] := by
    rw [coL_body]; exact Main.walk_straight σ [] coLPre rfl
  refine relIn_of_walk coreProgram_wf co_loop_idx (by rw [coL_params]; rfl) hw rfl
    (fun e he => ?_) (fun A hA => ?_) (fun c hc ht => ?_)
  · simp only [coLPre, coLA, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.cons_append,
      List.nil_append, Main.slEvs, List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl
    · rfl
    · rfl
    · trivial
    · exact h0
    · exact low_read hl hex
    · exact h1
    · exact low_read hl hes
    · rfl
    · exact hw0
    · exact h0
    · rfl
    · exact h1
    · rfl
    · rfl
    · exact hw1
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · show IsInK (gen ^ k * word 2 0 + gen ^ m)
      rw [word_gen, gen_pow_mul_gen]
      exact isInK_add (gen_pow_isInK _) (gen_pow_isInK _)
    · split <;> trivial
  · rw [B1.loadAddrs_straight σ _ rfl,
      show coLPre.filterMap B1.Stmt.loadS =
        [(.n (val% «child_offsets_loop0» "meta"), 0), (.n (val% «child_offsets_loop0» "meta"), 1),
          (.n (val% «child_offsets_loop0» "s4#0"), 0), (.n (val% «child_offsets_loop0» "meta"), 0),
          (.n (val% «child_offsets_loop0» "meta"), 1), (.n (val% «child_offsets_loop0» "s4#6"), 1)] from rfl] at hA
    simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hA
    rcases hA with rfl | rfl | rfl | rfl | rfl | rfl
    · exact hR.1 0 (by norm_num)
    · exact hR.1 1 (by norm_num)
    · exact hR.2 0 (by norm_num)
    · exact hR.1 0 (by norm_num)
    · exact hR.1 1 (by norm_num)
    · exact hR.2 1 (by norm_num)
  · rw [(Main.straight_parts σ _ rfl).2.2.2,
      show coLPre.filterMap Main.Stmt.callS =
        [(some (.n (val% «child_offsets_loop0» "s6#2")), fn_idx% «child_offsets_loop0», coLArgs, [])] from rfl] at hc
    simp only [List.map_cons, List.map_nil, List.mem_singleton] at hc
    subst hc
    simp only [Main.mkCall, decide_eq_true_eq] at ht
    have hk1 : k + 1 < m := by
      by_contra hge
      apply ht
      show gen ^ k * word 2 0 + gen ^ m = 0
      rw [word_gen, gen_pow_mul_gen, show k + 1 = m by omega]
      exact e_add_eq_zero_iff.mpr rfl
    show coreProgram.RelIn rd R fn_idx% «child_offsets_loop0» [gen ^ k * word 2 0, gen ^ m, counts, written] []
    rw [word_gen, gen_pow_mul_gen]
    exact hnext hk1

/-- **`child_offsets_loop0` loads from `R`**, from every counter below the count. -/
theorem coL_relIn {rd : Reader} (hl : LowDef 23 rd) {R : ℕ → Prop} {counts written : E} {m : ℕ}
    (hd : ∀ j < m, CoWords rd counts written j) (hR : ∀ j < m, CoIn R counts written j) :
    ∀ k < m, coreProgram.RelIn rd R fn_idx% «child_offsets_loop0» [gen ^ k, gen ^ m, counts, written] [] := by
  have key : ∀ t k, k + 1 + t = m →
      coreProgram.RelIn rd R fn_idx% «child_offsets_loop0» [gen ^ k, gen ^ m, counts, written] [] := by
    intro t
    induction t with
    | zero =>
      intro k hk
      exact coL_relIn_step hl (by omega) (hd k (by omega)) (hR k (by omega)) fun h => absurd h (by omega)
    | succ t ih =>
      intro k hk
      exact coL_relIn_step hl (by omega) (hd k (by omega)) (hR k (by omega)) fun _ => ih (k + 1) (by omega)
  intro k hk
  exact key (m - k - 1) k (by omega)

/-- **`child_offsets` loads from `R`** on `[counts, written, g^m]`, `m < 2^34`. -/
theorem co_relIn {rd : Reader} (hl : LowDef 23 rd) {R : ℕ → Prop} {counts written : E} {m : ℕ}
    (hm : m < 2 ^ 34) (hd : ∀ j < m, CoWords rd counts written j) (hR : ∀ j < m, CoIn R counts written j) :
    coreProgram.RelIn rd R fn_idx% «child_offsets» [counts, written, gen ^ m] [] := by
  set σ := B1.Val.ofArgs [counts, written, gen ^ m, word 1 0, word 1 0 + gen ^ m, word 1 0] with hσ
  have hw : walk σ (coreProgram.getD idx% «child_offsets» default).body =
      .ret (coTPre.flatMap (Main.slEvs σ)) [] := by
    rw [coT_body]; exact Main.walk_straight σ [] coTPre rfl
  refine relIn_of_walk coreProgram_wf coT_idx (by rw [coT_params]; rfl) hw rfl
    (fun e he => ?_) (fun A hA => ?_) (fun c hc ht => ?_)
  · simp only [coTPre, coTA, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.cons_append,
      List.nil_append, Main.slEvs, List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl | rfl | rfl
    · rfl
    · rfl
    · rfl
    · show IsInK (word 1 0 + gen ^ m)
      rw [word_one, ← pow_zero gen]
      exact isInK_add (gen_pow_isInK _) (gen_pow_isInK _)
    · split <;> trivial
  · rw [B1.loadAddrs_straight σ _ rfl, show coTPre.filterMap B1.Stmt.loadS = [] from rfl] at hA
    simp at hA
  · rw [(Main.straight_parts σ _ rfl).2.2.2,
      show coTPre.filterMap Main.Stmt.callS =
        [(some (.n (val% «child_offsets» "s0#1")), fn_idx% «child_offsets_loop0»,
          [.n (val% «child_offsets» "s0#2"), .n (val% «child_offsets» "n_children_g"), .n (val% «child_offsets» "counts"),
            .n (val% «child_offsets» "written")], [])] from rfl] at hc
    simp only [List.map_cons, List.map_nil, List.mem_singleton] at hc
    subst hc
    simp only [Main.mkCall, decide_eq_true_eq] at ht
    have hm0 : 0 < m := by
      rcases Nat.eq_zero_or_pos m with rfl | h
      · exact absurd (show word 1 0 + gen ^ 0 = 0 by rw [word_one, pow_zero]; exact e_add_eq_zero_iff.mpr rfl) ht
      · exact h
    show coreProgram.RelIn rd R fn_idx% «child_offsets_loop0» [word 1 0, gen ^ m, counts, written] []
    rw [word_one, ← pow_zero gen]
    exact coL_relIn hl hd hR 0 hm0

variable (fs : FnId → ℕ) (cert : FnId → V → ℕ)

/-- **`child_offsets` within `B`**, its words and cells among `Lin`'s on every memory defined below `2^23`. -/
theorem co_completeAtDTB {Lin : Layout} {Cn W m B : ℕ} (hm : m < 2 ^ 34)
    (hB : ∀ (rd : Reader) (t : Tree) (rets' : List E), t.name = fn_idx% «child_offsets» →
      t.Valid coreProgram rd [gen ^ Cn, gen ^ W, gen ^ m] rets' → t.BufsOk coreProgram → t.total fs ≤ B)
    (hd : ∀ rd, LowDef 23 rd → MemL rd Lin → ∀ j < m, CoWords rd (gen ^ Cn) (gen ^ W) j)
    (hR : ∀ j < m, CoIn (RegionL Lin) (gen ^ Cn) (gen ^ W) j) :
    CompleteAtDTB fs cert 23 fn_idx% «child_offsets» Lin [gen ^ Cn, gen ^ W, gen ^ m] (Returns [])
      (fun _ => True) B :=
  completeAtDTB_of_relIn co_pure (by simp) hB fun rd hl hL => co_relIn hl hm (hd rd hl hL) hR

/-! ## The pops -/

/-- **Iteration `j`'s entry**: the two words at `counts · g^j · g^j`. -/
def coPop (rd : Reader) (counts : E) (j : ℕ) : Pop :=
  ("child_meta", (List.range 2).map fun k =>
    (rd ((counts * gen ^ j * gen ^ j).limb 0 * addressOfIndex (0 + k))).getD 0)

theorem coLA_atoms : Sig.atomsOnly coLA = true := rfl
theorem coTA_atoms : Sig.atomsOnly coTA = true := rfl

/-- **A valid tree of `child_offsets_loop0`** from the counter `g^j` below `n` pops iterations `j ..< n`'
entries. -/
theorem coL_pops {n : ℕ} (hn : n < 2 ^ 34) (rd : Reader) (counts written : E) :
    ∀ m j, j + m = n → 0 < m → ∀ (t : Tree) rets, t.name = fn_idx% «child_offsets_loop0» →
      t.Valid coreProgram rd [gen ^ j, gen ^ n, counts, written] rets →
      t.pops coreProgram rd = (List.range' j m).map (coPop rd counts) := by
  intro m
  induction m with
  | zero => intro j _ h; exact absurd h (Nat.lt_irrefl 0)
  | succ m ih =>
    intro j hjm _ t rets htn hv
    obtain ⟨f', σ, bufs, kids, rfl⟩ : ∃ f' σ bufs kids, t = .node f' σ bufs kids := by
      cases t with
      | node f' σ bufs kids => exact ⟨f', σ, bufs, kids, rfl⟩
      | phantom => exact hv.elim
    have htn' : fn_idx% «child_offsets_loop0» = f' := htn.symm
    subst htn'
    obtain ⟨fn', hf', hpar, es, vs, hw, -, hev, hkv⟩ := id hv
    rw [co_loop_idx] at hf'
    cases hf'
    rw [coL_params] at hpar
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hpar
    obtain ⟨h0, h1, h2, h3⟩ := hpar
    have hws := Main.walk_straight σ [] coLPre rfl
    rw [← coL_body, hw] at hws
    obtain ⟨rfl, -⟩ := Out.ret.inj hws
    have hA : ∀ x, Stmt.atom x ∈ coLA → x.Holds rd σ := fun x hx =>
      hev (.atom x) (List.mem_flatMap.mpr ⟨.atom x, List.mem_append_left _ hx, List.mem_singleton_self _⟩)
    have hm0 : σ (.n (val% «child_offsets_loop0» "meta~0")) = σ (.n (val% «child_offsets_loop0» "counts")) * σ (.n (val% «child_offsets_loop0» "xc")) :=
      hA (.mul (.n (val% «child_offsets_loop0» "meta~0")) (.n (val% «child_offsets_loop0» "counts")) (.n (val% «child_offsets_loop0» "xc"))) (by simp [coLA])
    have hmm : σ (.n (val% «child_offsets_loop0» "meta")) = σ (.n (val% «child_offsets_loop0» "meta~0")) * σ (.n (val% «child_offsets_loop0» "xc")) :=
      hA (.mul (.n (val% «child_offsets_loop0» "meta")) (.n (val% «child_offsets_loop0» "meta~0")) (.n (val% «child_offsets_loop0» "xc"))) (by simp [coLA])
    have h50 : σ (.n (val% «child_offsets_loop0» "s6#0")) = word 2 0 :=
      hA (.const (.n (val% «child_offsets_loop0» "s6#0")) (word 2 0)) (by simp [coLA])
    have h51 : σ (.n (val% «child_offsets_loop0» "s6#1")) = σ (.n (val% «child_offsets_loop0» "xc")) * σ (.n (val% «child_offsets_loop0» "s6#0")) :=
      hA (.mul (.n (val% «child_offsets_loop0» "s6#1")) (.n (val% «child_offsets_loop0» "xc")) (.n (val% «child_offsets_loop0» "s6#0"))) (by simp [coLA])
    have h52 : σ (.n (val% «child_offsets_loop0» "s6#2")) = σ (.n (val% «child_offsets_loop0» "s6#1")) + σ (.n (val% «child_offsets_loop0» "bound")) :=
      hA (.add (.n (val% «child_offsets_loop0» "s6#2")) (.n (val% «child_offsets_loop0» "s6#1")) (.n (val% «child_offsets_loop0» "bound"))) (by simp [coLA])
    have h53 : σ (.n (val% «child_offsets_loop0» "s6#3")) = word 2 0 :=
      hA (.const (.n (val% «child_offsets_loop0» "s6#3")) (word 2 0)) (by simp [coLA])
    have h54 : σ (.n (val% «child_offsets_loop0» "s6#4")) = σ (.n (val% «child_offsets_loop0» "xc")) * σ (.n (val% «child_offsets_loop0» "s6#3")) :=
      hA (.mul (.n (val% «child_offsets_loop0» "s6#4")) (.n (val% «child_offsets_loop0» "xc")) (.n (val% «child_offsets_loop0» "s6#3"))) (by simp [coLA])
    have hcalls : calls (coLPre.flatMap (Main.slEvs σ)) =
        [⟨fn_idx% «child_offsets_loop0», coLArgs, [], decide (σ (.n (val% «child_offsets_loop0» "s6#2")) ≠ 0)⟩] := by
      rw [(Main.straight_parts σ _ rfl).2.2.2]
      rfl
    rw [hcalls] at hkv
    obtain ⟨k, rfl⟩ : ∃ k, kids = [k] := by
      match kids, hkv with
      | [k], _ => exact ⟨k, rfl⟩
    obtain ⟨hkn, hk, -⟩ := hkv
    have hsp : SplicePops rd σ coLPre [k.pops coreProgram rd]
        (Sig.atomsPops rd σ coLA ++ k.pops coreProgram rd) :=
      (SplicePops.of_fallPops (Sig.fallPops_atoms σ coLA_atoms)).append (splicePops_callIf _ _ _ _)
    have e := Tree.pops_of_prefix (ks' := []) hv co_loop_idx coL_body hsp rfl
      (by rw [Tree.popsKids, Tree.popsKids]; rfl)
    rw [List.flatten_nil, List.append_nil] at e
    rw [e, List.range'_succ, List.map_cons]
    have hpop : Sig.atomsPops rd σ coLA = [coPop rd counts j] := by
      show [("child_meta", (List.range 2).map fun k =>
        (rd ((σ (.n (val% «child_offsets_loop0» "meta"))).limb 0 * addressOfIndex (0 + k))).getD 0)] = _
      rw [hmm, hm0, h0, h2]
      rfl
    rw [hpop, List.singleton_append]
    refine congrArg (coPop rd counts j :: ·) ?_
    have htk : decide (σ (.n (val% «child_offsets_loop0» "s6#2")) ≠ 0) = decide (j + 1 ≠ n) := by
      rw [h52, h51, h50, h0, h1]
      exact guard_taken hn (by omega)
    rw [htk] at hk
    rcases m with _ | m
    · have hn' : j + 1 = n := by omega
      simp only [hn', ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ↓reduceIte] at hk
      obtain ⟨⟨f'', σ', rfl⟩, -⟩ := hk
      rw [Tree.pops]
      rfl
    · have hn' : j + 1 ≠ n := by omega
      simp only [hn', ne_eq, not_false_eq_true, decide_true, ↓reduceIte] at hk
      have ha : coLArgs.map σ = [gen ^ (j + 1), gen ^ n, counts, written] := by
        simp only [coLArgs, List.map_cons, List.map_nil, h54, h53, h0, h1, h2, h3, word_gen, gen_pow_mul_gen]
      rw [ha] at hk
      exact ih (j + 1) (by omega) (by omega) k _ hkn hk

/-- **A valid tree of `child_offsets`** on `[counts, written, g^n]` pops its loop's iterations' entries. -/
theorem co_pops {n : ℕ} (hn : n < 2 ^ 34) (rd : Reader) (counts written : E) (t : Tree) (rets : List E)
    (htn : t.name = fn_idx% «child_offsets») (hv : t.Valid coreProgram rd [counts, written, gen ^ n] rets) :
    t.pops coreProgram rd = (List.range' 0 n).map (coPop rd counts) := by
  obtain ⟨f', σ, bufs, kids, rfl⟩ : ∃ f' σ bufs kids, t = .node f' σ bufs kids := by
    cases t with
    | node f' σ bufs kids => exact ⟨f', σ, bufs, kids, rfl⟩
    | phantom => exact hv.elim
  have htn' : fn_idx% «child_offsets» = f' := htn.symm
  subst htn'
  obtain ⟨fn', hf', hpar, es, vs, hw, -, hev, hkv⟩ := id hv
  rw [coT_idx] at hf'
  cases hf'
  rw [coT_params] at hpar
  simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hpar
  obtain ⟨h0, h1, h2⟩ := hpar
  have hws := Main.walk_straight σ [] coTPre rfl
  rw [← coT_body, hw] at hws
  obtain ⟨rfl, -⟩ := Out.ret.inj hws
  have hA : ∀ x, Stmt.atom x ∈ coTA → x.Holds rd σ := fun x hx =>
    hev (.atom x) (List.mem_flatMap.mpr ⟨.atom x, List.mem_append_left _ hx, List.mem_singleton_self _⟩)
  have c0 : σ (.n (val% «child_offsets» "s0#0")) = word 1 0 :=
    hA (.const (.n (val% «child_offsets» "s0#0")) (word 1 0)) (by simp [coTA])
  have c1 : σ (.n (val% «child_offsets» "s0#1")) = σ (.n (val% «child_offsets» "s0#0")) + σ (.n (val% «child_offsets» "n_children_g")) :=
    hA (.add (.n (val% «child_offsets» "s0#1")) (.n (val% «child_offsets» "s0#0")) (.n (val% «child_offsets» "n_children_g"))) (by simp [coTA])
  have c2 : σ (.n (val% «child_offsets» "s0#2")) = word 1 0 :=
    hA (.const (.n (val% «child_offsets» "s0#2")) (word 1 0)) (by simp [coTA])
  have hcalls : calls (coTPre.flatMap (Main.slEvs σ)) =
      [⟨fn_idx% «child_offsets_loop0», [.n (val% «child_offsets» "s0#2"), .n (val% «child_offsets» "n_children_g"),
        .n (val% «child_offsets» "counts"), .n (val% «child_offsets» "written")], [],
        decide (σ (.n (val% «child_offsets» "s0#1")) ≠ 0)⟩] := by
    rw [(Main.straight_parts σ _ rfl).2.2.2]
    rfl
  rw [hcalls] at hkv
  obtain ⟨k, rfl⟩ : ∃ k, kids = [k] := by
    match kids, hkv with
    | [k], _ => exact ⟨k, rfl⟩
  obtain ⟨hkn, hk, -⟩ := hkv
  have hsp : SplicePops rd σ coTPre [k.pops coreProgram rd] (Sig.atomsPops rd σ coTA ++ k.pops coreProgram rd) :=
    (SplicePops.of_fallPops (Sig.fallPops_atoms σ coTA_atoms)).append (splicePops_callIf _ _ _ _)
  have e := Tree.pops_of_prefix (ks' := []) hv coT_idx coT_body hsp rfl
    (by rw [Tree.popsKids, Tree.popsKids]; rfl)
  rw [List.flatten_nil, List.append_nil, show Sig.atomsPops rd σ coTA = [] from rfl, List.nil_append] at e
  rw [e]
  have htk : decide (σ (.n (val% «child_offsets» "s0#1")) ≠ 0) = decide (n ≠ 0) := by
    rw [c1, c0, h2, word_one, ← pow_zero gen]
    refine decide_eq_decide.mpr ⟨fun h he => h (by rw [he]; exact e_add_eq_zero_iff.mpr rfl), fun h he => h ?_⟩
    exact (B1.Digest.gen_pow_inj' (by omega) (by omega) (e_add_eq_zero_iff.mp he)).symm
  rw [htk] at hk
  rcases Nat.eq_zero_or_pos n with rfl | hpos
  · simp only [ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ↓reduceIte] at hk
    obtain ⟨⟨f'', σ', rfl⟩, -⟩ := hk
    rw [Tree.pops]
    rfl
  · simp only [ne_eq, Nat.pos_iff_ne_zero.mp hpos, not_false_eq_true, decide_true, ↓reduceIte] at hk
    have ha : ([.n (val% «child_offsets» "s0#2"), .n (val% «child_offsets» "n_children_g"), .n (val% «child_offsets» "counts"),
        .n (val% «child_offsets» "written")] : List V).map σ = [gen ^ 0, gen ^ n, counts, written] := by
      simp only [List.map_cons, List.map_nil, c2, h0, h1, h2, word_one, pow_zero]
    rw [ha] at hk
    exact coL_pops hn rd counts written n 0 (by omega) hpos k _ hkn hk

/-! ## The words and the weight -/

/-- **`child_offsets`' tree** on `g^n` children: its node without a buffer, its one callee its loop, a phantom
frame without a child, else a valid run from `g^0` to `g^n`. -/
theorem co_tree {rd : Reader} {t : Tree} {args rets : List E} {n : ℕ} (htn : t.name = fn_idx% «child_offsets»)
    (hv : t.Valid coreProgram rd args rets) (hb : t.BufsOk coreProgram) (hN : args.getD 2 0 = gen ^ n)
    (hn : n < 2 ^ 34) :
    ∃ σ k, t = .node fn_idx% «child_offsets» σ [] [k] ∧
      (n = 0 → ∃ σ', k = .phantom fn_idx% «child_offsets_loop0» σ') ∧
      (n ≠ 0 → k.name = fn_idx% «child_offsets_loop0» ∧ k.BufsOk coreProgram ∧
        ∃ c w, k.Valid coreProgram rd [gen ^ 0, gen ^ n, c, w] []) := by
  obtain ⟨f', σ, bufs, kids, rfl⟩ : ∃ f' σ bufs kids, t = .node f' σ bufs kids := by
    cases t with
    | node f' σ bufs kids => exact ⟨f', σ, bufs, kids, rfl⟩
    | phantom => exact hv.elim
  have htn' : fn_idx% «child_offsets» = f' := htn.symm
  subst htn'
  obtain ⟨fn', hf', hpar, es, vs, hw, -, hev, hkv⟩ := id hv
  rw [coT_idx] at hf'
  cases hf'
  have h2 : σ (.n (val% «child_offsets» "n_children_g")) = gen ^ n := by
    rw [← hN, ← hpar, coT_params]; rfl
  have hws := Main.walk_straight σ [] coTPre rfl
  rw [← coT_body, hw] at hws
  obtain ⟨rfl, -⟩ := Out.ret.inj hws
  have hA : ∀ x, Stmt.atom x ∈ coTA → x.Holds rd σ := fun x hx =>
    hev (.atom x) (List.mem_flatMap.mpr ⟨.atom x, List.mem_append_left _ hx, List.mem_singleton_self _⟩)
  have c0 : σ (.n (val% «child_offsets» "s0#0")) = word 1 0 :=
    hA (.const (.n (val% «child_offsets» "s0#0")) (word 1 0)) (by simp [coTA])
  have c1 : σ (.n (val% «child_offsets» "s0#1")) = σ (.n (val% «child_offsets» "s0#0")) + σ (.n (val% «child_offsets» "n_children_g")) :=
    hA (.add (.n (val% «child_offsets» "s0#1")) (.n (val% «child_offsets» "s0#0")) (.n (val% «child_offsets» "n_children_g"))) (by simp [coTA])
  have c2 : σ (.n (val% «child_offsets» "s0#2")) = word 1 0 :=
    hA (.const (.n (val% «child_offsets» "s0#2")) (word 1 0)) (by simp [coTA])
  have hbufs : bufs = [] := by
    have h := hb.1
    rw [events_node coT_idx hw, (Main.straight_parts σ _ rfl).2.1] at h
    exact h
  subst hbufs
  have hcalls : calls (coTPre.flatMap (Main.slEvs σ)) =
      [⟨fn_idx% «child_offsets_loop0», [.n (val% «child_offsets» "s0#2"), .n (val% «child_offsets» "n_children_g"),
        .n (val% «child_offsets» "counts"), .n (val% «child_offsets» "written")], [],
        decide (σ (.n (val% «child_offsets» "s0#1")) ≠ 0)⟩] := by
    rw [(Main.straight_parts σ _ rfl).2.2.2]
    rfl
  rw [hcalls] at hkv
  obtain ⟨k, rfl⟩ : ∃ k, kids = [k] := by
    match kids, hkv with
    | [k], _ => exact ⟨k, rfl⟩
  obtain ⟨hkn, hk, -⟩ := hkv
  have htk' : decide (σ (.n (val% «child_offsets» "s0#1")) ≠ 0) = decide (n ≠ 0) := by
    rw [c1, c0, h2, word_one, ← pow_zero gen]
    refine decide_eq_decide.mpr ⟨fun h he => h (by rw [he]; exact e_add_eq_zero_iff.mpr rfl), fun h he => h ?_⟩
    exact (B1.Digest.gen_pow_inj' (by omega) (by omega) (e_add_eq_zero_iff.mp he)).symm
  rw [htk'] at hk
  refine ⟨σ, k, rfl, fun h0 => ?_, fun h0 => ⟨hkn, hb.2.1, ?_⟩⟩
  · simp only [h0, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ↓reduceIte] at hk
    obtain ⟨⟨f'', σ', rfl⟩, -⟩ := hk
    simp only [Tree.name] at hkn
    exact ⟨σ', by rw [hkn]⟩
  · simp only [ne_eq, h0, not_false_eq_true, decide_true, ↓reduceIte] at hk
    have ha : ([.n (val% «child_offsets» "s0#2"), .n (val% «child_offsets» "n_children_g"),
        .n (val% «child_offsets» "counts"), .n (val% «child_offsets» "written")] : List V).map σ =
        [gen ^ 0, gen ^ n, σ (.n (val% «child_offsets» "counts")), σ (.n (val% «child_offsets» "written"))] := by
      simp only [List.map_cons, List.map_nil, c2, h2, word_one, pow_zero]
    rw [ha] at hk
    exact ⟨_, _, hk⟩

/-- **`child_offsets`' words** on `g^n` children: its frame, then its loop's run within `K` per iteration and its
phantom frame. -/
theorem co_totalLeOn {fs : FnId → ℕ} {K : ℕ}
    (htk : fs (tailKey fn_idx% «child_offsets_loop0») ≤ fs fn_idx% «child_offsets_loop0»)
    (hL : TotalLeOn coreProgram fs fn_idx% «child_offsets_loop0» LoopPre
      (fun a => logG (a.getD 1 0) * K + fs fn_idx% «child_offsets_loop0»)) :
    TotalLeOn coreProgram fs fn_idx% «child_offsets» (fun a => ∃ n < 2 ^ 34, a.getD 2 0 = gen ^ n)
      (fun a => logG (a.getD 2 0) * K + fs fn_idx% «child_offsets_loop0» + fs fn_idx% «child_offsets») := by
  intro rd t args rets htn ⟨n, hn, hN⟩ hv hb
  obtain ⟨σ, k, rfl, hk0, hk⟩ := co_tree htn hv hb hN hn
  have hkt : k.total fs ≤ n * K + fs fn_idx% «child_offsets_loop0» := by
    rcases Nat.eq_zero_or_pos n with rfl | hpos
    · obtain ⟨σ', rfl⟩ := hk0 rfl
      rw [Tree.total]
      omega
    · obtain ⟨hkn, hkb, c, w, hkv⟩ := hk (by omega)
      have h := hL rd k [gen ^ 0, gen ^ n, c, w] _ hkn ⟨0, n, gen_pow_eq_ofK 0, gen_pow_eq_ofK n, hpos, by omega⟩
        hkv hkb
      simpa [logG_gen_pow (show n < 2 ^ 64 - 1 by omega)] using h
  beta_reduce
  rw [total_node, hN, logG_gen_pow (show n < 2 ^ 64 - 1 by omega)]
  simp only [Tree.totalKids, List.sum_nil]
  omega

/-- **`child_offsets`' weight** on `g^n` children: its frame's, then its loop's within `K` per iteration. -/
theorem co_weight_le {ω : FnId → ℕ} {K : ℕ}
    (hL : ∀ (rd : Reader) (t : Tree) (args rets : List E) (a e : ℕ), t.name = fn_idx% «child_offsets_loop0» →
      t.Valid coreProgram rd args rets → t.BufsOk coreProgram → args.getD 0 0 = ofK (addressOfIndex a) →
      args.getD 1 0 = ofK (addressOfIndex e) → a < e → e < 2 ^ 64 - 1 → t.weight ω ≤ (e - a) * K)
    {rd : Reader} {t : Tree} {args rets : List E} {n : ℕ} (htn : t.name = fn_idx% «child_offsets»)
    (hv : t.Valid coreProgram rd args rets) (hb : t.BufsOk coreProgram) (hN : args.getD 2 0 = gen ^ n)
    (hn : n < 2 ^ 34) : t.weight ω ≤ ω fn_idx% «child_offsets» + n * K := by
  obtain ⟨σ, k, rfl, hk0, hk⟩ := co_tree htn hv hb hN hn
  have hkw : k.weight ω ≤ n * K := by
    rcases Nat.eq_zero_or_pos n with rfl | hpos
    · obtain ⟨σ', rfl⟩ := hk0 rfl
      simp [Tree.weight]
    · obtain ⟨hkn, hkb, c, w, hkv⟩ := hk (by omega)
      simpa using hL rd k _ _ 0 n hkn hkv hkb (gen_pow_eq_ofK 0) (gen_pow_eq_ofK n) hpos (by omega)
  simp only [Tree.weight, Tree.weightKids]
  omega

end
end LeanVM.Guest.B1.Main
