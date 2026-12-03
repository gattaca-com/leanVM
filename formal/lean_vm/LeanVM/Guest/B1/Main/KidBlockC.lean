/-
  LeanVM.Guest.B1.Main.KidBlockC

  `main_loop4`'s block (a child) on its honest valuation: the block evaluated (`Fwd.ev`) on the
  loop's words, the hints and the calls' returns the honest ones; its atoms hold and its words.
-/

module

public import LeanVM.Guest.B1.Main.KidCChk
public import LeanVM.Guest.B1.Da.LevelsComplete
public import LeanVM.Guest.B1.Digest.ChainFilter
public import LeanVM.Guest.B1.Digest.PairComplete
public import LeanVM.Guest.B1.Digest.LoopComplete
public import LeanVM.Guest.B1.Fwd.Eval
public import LeanVM.Guest.B1.Digest.Range
public import LeanVM.Guest.B1.Digest.ClaimListCLast
public import LeanVM.Guest.B1.Da.AtBase
import LeanVM.Guest.ValRef
import LeanVM.Guest.Data.ValNames.«main_loop4»
import LeanVM.Guest.StmtsAppend

/-!
# A child's block, completely

`l5W`: the oracle of the block's calls' returns (the two claim lists' digests, the statement's
digest). `l5_core`: on a memory holding `written[x]`, the child's two counts `g^ex`, `g^es` at
`counts·x²`, its DA digest's two cells at `da_digests·x²` and the statement's digest at
`child_pi_table·x²`, every atom of the block holds on `l5σ`, with its words (`L5Vals`).
-/

namespace LeanVM.Guest.B1.Main

open LeanVM.Parameters LeanVM.Semantics LeanVM.Guest.Core LeanVM.Guest.Value LeanVM.Guest.Value.Keccak
open LeanVM.Protocol LeanVM.Protocol.KeccakHash
open LeanVM.Protocol.Verifier (gen)
open LeanVM.Guest.B1.Digest LeanVM.Guest.B1.Fwd
open LeanVM.Guest.B1.Da (good_mul good_load)

@[expose] public section

/-- The oracle of `main_loop4`'s block. -/
def l5W (cx0 cx1 cs0 cs1 p0 p1 : E) (j : ℕ) : E :=
  if j = 23 then cx0 else if j = 24 then cx1 else if j = 26 then cs0 else if j = 27 then cs1
  else if j = 38 then p0 else if j = 39 then p1
  else 0

/-- `main_loop4`'s body. -/
def l5Body : List Stmt := l5Pre ⧺ [l5Tail, .ret []]

/-- `main_loop4`'s honest valuation. -/
noncomputable def l5σ (rd : Reader) (args : List E) (w : ℕ → E) : Val :=
  B1.Val.ofArgs (ev rd w args l5Body)

/-- **The words of a child's block.** -/
structure L5Vals (rd : Reader) (σ : Val) (args : List E) (c ex es : ℕ)
    (base cx0 cx1 cs0 cs1 d0 d1 p0 p1 : E) : Prop where
  atoms : ∀ a ∈ atomsIn l5Pre, a.Holds rd σ
  par : ∀ i < (val% «main_loop4» "base~0"), σ (.n i) = args.getD i 0
  v16 : σ (.n (val% «main_loop4» "base~0")) = args.getD 2 0 * gen ^ c
  v17 : σ (.n (val% «main_loop4» "base")) = base
  vmeta : σ (.n (val% «main_loop4» "meta")) = args.getD 3 0 * (gen ^ c * gen ^ c)
  vnx : σ (.n (val% «main_loop4» "nsub_x_g")) = gen ^ ex
  vns : σ (.n (val% «main_loop4» "nsub_s_g")) = gen ^ es
  v29 : σ (.n (val% «main_loop4» "cx_0")) = cx0
  v30 : σ (.n (val% «main_loop4» "cx_1")) = cx1
  v31 : σ (.n (val% «main_loop4» "cs_0~2")) = base * gen ^ ex
  v32 : σ (.n (val% «main_loop4» "cs_0")) = cs0
  v33 : σ (.n (val% «main_loop4» "cs_1")) = cs1
  v39 : σ (.n (val% «main_loop4» "carried")) = args.getD 10 0 * gen ^ (24 * c)
  v41 : σ (.n (val% «main_loop4» "child_da")) = args.getD 11 0 * (gen ^ c * gen ^ c)
  v42 : σ (.n (val% «main_loop4» "pi_0~2")) = d0
  v43 : σ (.n (val% «main_loop4» "pi_0~3")) = d1
  v44 : σ (.n (val% «main_loop4» "pi_0")) = p0
  v45 : σ (.n (val% «main_loop4» "pi_1")) = p1
  v47 : σ (.n (val% «main_loop4» "s12#0")) = args.getD 14 0 * (gen ^ c * gen ^ c)
  v48 : σ (.n (val% «main_loop4» "s13#0")) = args.getD 14 0 * (gen ^ c * gen ^ c)
  v54 : σ (.n (val% «main_loop4» "s14#5")) = args.getD 16 0 * gen ^ (24 * c)
  v59 : σ (.n (val% «main_loop4» "s16#2")) = gen ^ (c + 1) + args.getD 1 0
  v61 : σ (.n (val% «main_loop4» "s16#4")) = gen ^ (c + 1)

set_option maxRecDepth 20000 in
/-- **A child's block holds** on its honest valuation. -/
theorem l5_core {rd : Reader} {c : ℕ}
    {N written counts lxt cover lxs lst spc lss carried dadig s0 s1 cpi gsq cfresh : E}
    {ex es : ℕ} {base cx0 cx1 cs0 cs1 d0 d1 p0 p1 : E}
    (hbase : LoadHolds rd (written * gen ^ c) 0 base)
    (hn0 : LoadHolds rd (counts * (gen ^ c * gen ^ c)) 0 (gen ^ ex))
    (hn1 : LoadHolds rd (counts * (gen ^ c * gen ^ c)) 1 (gen ^ es))
    (hda0 : LoadHolds rd (dadig * (gen ^ c * gen ^ c)) 0 d0)
    (hda1 : LoadHolds rd (dadig * (gen ^ c * gen ^ c)) 1 d1)
    (hpi0 : LoadHolds rd (cpi * (gen ^ c * gen ^ c)) 0 p0)
    (hpi1 : LoadHolds rd (cpi * (gen ^ c * gen ^ c)) 1 p1) :
    L5Vals rd (l5σ rd [gen ^ c, N, written, counts, lxt, cover, lxs, lst, spc, lss, carried, dadig,
        s0, s1, cpi, gsq, cfresh] (l5W cx0 cx1 cs0 cs1 p0 p1))
      [gen ^ c, N, written, counts, lxt, cover, lxs, lst, spc, lss, carried, dadig,
        s0, s1, cpi, gsq, cfresh] c ex es base cx0 cx1 cs0 cs1 d0 d1 p0 p1 := by
  have hok := l5c_ok
  unfold l5COk at hok
  simp only [Bool.and_eq_true, Option.isSome_iff_exists, decide_eq_true_eq, List.all_eq_true,
    Bool.or_eq_true, Bool.not_eq_true'] at hok
  obtain ⟨⟨⟨⟨c', hchk⟩, hst⟩, hneeds⟩, hcalls⟩ := hok
  set args : List E := [gen ^ c, N, written, counts, lxt, cover, lxs, lst, spc, lss, carried, dadig,
    s0, s1, cpi, gsq, cfresh] with hargs
  set w := l5W cx0 cx1 cs0 cs1 p0 p1 with hw
  set σ := l5σ rd args w with hσ
  obtain ⟨-, -, hgs⟩ := ev_spec rd w l5Body args hchk
  rw [show args.length = 17 from rfl, show l5Body = l5Pre ++ [l5Tail, .ret []] from rfl, hst] at hgs
  have hg : ∀ a ∈ atomsIn l5Pre, Good rd l5S w σ a := fun a ha =>
    hgs (.atom a) (List.mem_append_left _ (Da.atom_mem_of_atomsIn ha))
  have par : ∀ i < (val% «main_loop4» "base~0"), σ (.n i) = args.getD i 0 := fun i hi =>
    ev_params rd w (l := args) hchk (by simpa [hargs] using hi)
  have hmem : ∀ a : Atom, decide (a ∈ atomsIn l5Pre) = true → Good rd l5S w σ a :=
    fun a ha => hg a (of_decide_eq_true ha)
  have gconst : ∀ {k : ℕ} (hk : k < l5Pre.length), GoodS rd l5S w σ l5Pre[k] :=
    fun hk => hgs _ (List.mem_append_left _ (List.getElem_mem hk))
  -- the words
  have e0 : σ (.n (val% «main_loop4» "xc")) = gen ^ c := par 0 (by omega)
  have p2 : σ (.n (val% «main_loop4» "written")) = written := par 2 (by omega)
  have p3 : σ (.n (val% «main_loop4» "counts")) = counts := par 3 (by omega)
  have p11 : σ (.n (val% «main_loop4» "da_digests")) = dadig := par 11 (by omega)
  have p14 : σ (.n (val% «main_loop4» "child_pi")) = cpi := par 14 (by omega)
  have mul' : ∀ {d x y : ℕ}, x < d → y < d → decide (Atom.mul (.n d) (.n x) (.n y) ∈ atomsIn l5Pre) = true →
      σ (.n d) = σ (.n x) * σ (.n y) := fun hx hy h => good_mul hx hy (hmem _ h)
  have v16 : σ (.n (val% «main_loop4» "base~0")) = written * gen ^ c := by
    rw [mul' (d := 17) (x := 2) (y := 0) (by omega) (by omega) (by decide +kernel), p2, e0]
  have hS17 : Atom.load (.n (val% «main_loop4» "base")) (.n (val% «main_loop4» "base~0")) 0 ∉ l5S := by decide
  have v17 : σ (.n (val% «main_loop4» "base")) = base := by
    rw [good_load hS17 (hmem _ (by decide +kernel)), v16, rdAt_of_load hbase]
  have vmeta : σ (.n (val% «main_loop4» "meta")) = counts * (gen ^ c * gen ^ c) := by
    rw [mul' (d := 20) (x := 19) (y := 0) (by omega) (by omega) (by decide +kernel),
      mul' (d := 19) (x := 3) (y := 0) (by omega) (by omega) (by decide +kernel), p3, e0, mul_assoc]
  have hSx : Atom.load (.n (val% «main_loop4» "nsub_x_g")) (.n (val% «main_loop4» "meta")) 0 ∉ l5S := by decide
  have hSs : Atom.load (.n (val% «main_loop4» "nsub_s_g")) (.n (val% «main_loop4» "meta")) 1 ∉ l5S := by decide
  have vnx : σ (.n (val% «main_loop4» "nsub_x_g")) = gen ^ ex := by
    rw [good_load hSx (hmem _ (by decide +kernel)), vmeta, rdAt_of_load hn0]
  have vns : σ (.n (val% «main_loop4» "nsub_s_g")) = gen ^ es := by
    rw [good_load hSs (hmem _ (by decide +kernel)), vmeta, rdAt_of_load hn1]
  have hcall : ∀ s ∈ l5Calls, GoodS rd l5S w σ s := by
    intro s hs
    obtain ⟨t, ht, he⟩ := List.any_eq_true.mp (hcalls s hs)
    rw [← stmtEqb_sound he]
    exact hgs t (List.mem_append_left _ ht)
  simp only [l5Calls, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq,
    GoodS] at hcall
  obtain ⟨hcx, hcs, hsd⟩ := hcall
  have v29 : σ (.n (val% «main_loop4» "cx_0")) = cx0 := hcx.1
  have v30 : σ (.n (val% «main_loop4» "cx_1")) = cx1 := hcx.2
  have v32 : σ (.n (val% «main_loop4» "cs_0")) = cs0 := hcs.1
  have v33 : σ (.n (val% «main_loop4» "cs_1")) = cs1 := hcs.2
  have v44 : σ (.n (val% «main_loop4» "pi_0")) = p0 := hsd.1
  have v45 : σ (.n (val% «main_loop4» "pi_1")) = p1 := hsd.2
  have v31 : σ (.n (val% «main_loop4» "cs_0~2")) = base * gen ^ ex := by
    rw [mul' (d := 25) (x := 18) (y := 21) (by omega) (by omega) (by decide +kernel), v17, vnx]
  have v34 := mul' (d := 28) (x := 0) (y := 0) (by omega) (by omega) (by decide +kernel)
  have v35 := mul' (d := 29) (x := 28) (y := 0) (by omega) (by omega) (by decide +kernel)
  have v36 := mul' (d := 30) (x := 29) (y := 29) (by omega) (by omega) (by decide +kernel)
  have v37 := mul' (d := 31) (x := 30) (y := 30) (by omega) (by omega) (by decide +kernel)
  have v38 := mul' (d := 32) (x := 31) (y := 31) (by omega) (by omega) (by decide +kernel)
  have v39' := mul' (d := 33) (x := 10) (y := 32) (by omega) (by omega) (by decide +kernel)
  have v40 := mul' (d := 34) (x := 0) (y := 0) (by omega) (by omega) (by decide +kernel)
  have v41' := mul' (d := 35) (x := 11) (y := 34) (by omega) (by omega) (by decide +kernel)
  have v46 := mul' (d := 40) (x := 0) (y := 0) (by omega) (by omega) (by decide +kernel)
  have v47' := mul' (d := 41) (x := 14) (y := 40) (by omega) (by omega) (by decide +kernel)
  have v48' := mul' (d := 42) (x := 14) (y := 40) (by omega) (by omega) (by decide +kernel)
  have v49 := mul' (d := 43) (x := 0) (y := 0) (by omega) (by omega) (by decide +kernel)
  have v50 := mul' (d := 44) (x := 43) (y := 0) (by omega) (by omega) (by decide +kernel)
  have v51 := mul' (d := 45) (x := 44) (y := 44) (by omega) (by omega) (by decide +kernel)
  have v52 := mul' (d := 46) (x := 45) (y := 45) (by omega) (by omega) (by decide +kernel)
  have v53 := mul' (d := 47) (x := 46) (y := 46) (by omega) (by omega) (by decide +kernel)
  have v54' := mul' (d := 48) (x := 16) (y := 47) (by omega) (by omega) (by decide +kernel)
  have v58 := mul' (d := 50) (x := 0) (y := 49) (by omega) (by omega) (by decide +kernel)
  have v61' := mul' (d := 53) (x := 0) (y := 52) (by omega) (by omega) (by decide +kernel)
  have v57 : σ (.n (val% «main_loop4» "s16#0")) = word 2 0 := gconst (k := 34) (by decide)
  have v60 : σ (.n (val% «main_loop4» "s16#3")) = word 2 0 := gconst (k := 37) (by decide)
  have v59 : σ (.n (val% «main_loop4» "s16#2")) = σ (.n (val% «main_loop4» "s16#1")) + σ (.n (val% «main_loop4» "bound")) := hmem (.add (.n (val% «main_loop4» "s16#2")) (.n (val% «main_loop4» "s16#1")) (.n (val% «main_loop4» "bound"))) (by decide +kernel)
  have h24 : σ (.n (val% «main_loop4» "carried~4")) = gen ^ (24 * c) := by
    rw [v38, v37, v36, v35, v34, e0, mul_comm 24 c, pow_mul]; ring
  have h53 : σ (.n (val% «main_loop4» "s14#4")) = gen ^ (24 * c) := by
    rw [v53, v52, v51, v50, v49, e0, mul_comm 24 c, pow_mul]; ring
  have v41 : σ (.n (val% «main_loop4» "child_da")) = dadig * (gen ^ c * gen ^ c) := by rw [v41', v40, p11, e0]
  have hS42 : Atom.load (.n (val% «main_loop4» "pi_0~2")) (.n (val% «main_loop4» "child_da")) 0 ∉ l5S := by decide
  have hS43 : Atom.load (.n (val% «main_loop4» "pi_0~3")) (.n (val% «main_loop4» "child_da")) 1 ∉ l5S := by decide
  have v42 : σ (.n (val% «main_loop4» "pi_0~2")) = d0 := by
    rw [good_load hS42 (hmem _ (by decide +kernel)), v41, rdAt_of_load hda0]
  have v43 : σ (.n (val% «main_loop4» "pi_0~3")) = d1 := by
    rw [good_load hS43 (hmem _ (by decide +kernel)), v41, rdAt_of_load hda1]
  -- the atoms but the stores, then the stores
  have hat : ∀ a ∈ atomsIn l5Pre, a.Holds rd σ := by
    refine atoms_holds_stores (S := l5S) (w := w) hg
      (fun a ha hnS hns => Or.inl ?_) (fun _ a ha haS => ?_)
    · have := hneeds a ha
      simp only [hns, Bool.true_eq_false, false_or] at this
      rcases this with ((((h | h) | h) | h) | h) | h
      · exact absurd h hnS
      · subst h
        exact load_holds_of hnS (hg _ ha) (by rw [v16]; exact hbase)
      · subst h
        exact load_holds_of hnS (hg _ ha) (by have h := hda0; rw [← v42, ← v41] at h; exact h)
      · subst h
        exact load_holds_of hnS (hg _ ha) (by have h := hda1; rw [← v43, ← v41] at h; exact h)
      · subst h
        exact load_holds_of hnS (hg _ ha) (by rw [vmeta]; exact hn0)
      · subst h
        exact load_holds_of hnS (hg _ ha) (by rw [vmeta]; exact hn1)
    · simp only [l5S, List.mem_cons, List.not_mem_nil, or_false] at haS
      rcases haS with rfl | rfl
      · show LoadHolds rd (σ (.n (val% «main_loop4» "s12#0"))) 0 (σ (.n (val% «main_loop4» "pi_0")))
        rw [v47', v46, e0, p14, v44]; exact hpi0
      · show LoadHolds rd (σ (.n (val% «main_loop4» "s13#0"))) 1 (σ (.n (val% «main_loop4» "pi_1")))
        rw [v48', v46, e0, p14, v45]; exact hpi1
  refine ⟨hat, par, v16, v17, vmeta, vnx, vns, v29, v30, v31, v32, v33, ?_, v41, v42, v43,
    v44, v45, by rw [v47', v46, e0, p14]; rfl, by rw [v48', v46, e0, p14]; rfl, ?_, ?_, ?_⟩
  · rw [v39', h24, par 10 (by omega)]
  · rw [v54', h53, par 16 (by omega)]
  · rw [v59, v58, v57, e0, word_gen, gen_pow_mul_gen, par 1 (by omega)]
  · rw [v61', v60, e0, word_gen, gen_pow_mul_gen]

end
end LeanVM.Guest.B1.Main
