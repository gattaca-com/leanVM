/-
  LeanVM.Guest.B1.Whir.HelperT

  The core IR of the helpers `open_stacked`'s dispatches call, generated from their
  specializations' constants as the expansion numbers it: `level_positions`, `level_queries`,
  `level_residual`, `weighted_sum`, and their loops.
-/

module

public import LeanVM.Guest.B1.Whir.Template
import LeanVM.Guest.StmtsAppend

/-!
# The templates of `open_stacked`'s helpers

Each is the body of a specialization at its compile-time constants, value by value as the
expansion numbers it (`lean_ethereum.py`):

* `lpBody d cd loop`: `level_positions(word0, fs0..fs4, positions, win_ptrs, tabs, squeezes_g)`
  of a level of tree depth `d` and cap depth `cd`, the squeezes runtime: the first word decoded,
  then the loop `loop`; `lpLoopBody d cd loop`: the loop's iteration (one squeeze, decoded by
  `decode_query_windows__L{d}_L{cd}`), the pointers already shifted to the level's slots;
* `lqBody q base folds leaf d cd mu nhs hbits fin`: `level_queries(lam, lam_inv, coefs, hs,
  positions, win_ptrs)`: the cap hinted and checked to its root, the `opening_queries`
  specialization writing the terms, their `weighted_sum` (non-final levels), `lam^q`;
* `lrBody loop1 fold loop2`: `level_residual(positions, row_d, hs, mu, batches_g, rest_g)`, the
  query counts runtime: the batches' loop `loop1` (`lrLoop1Body`, `resBatch` inline
  `residual_query`s an iteration from `0`, into the parts), the parts' fold `fold` (`lrFoldBody`),
  then the rest's loop `loop2` (`lrLoop2Body`, one an iteration); the rest's loop's frame
  (`resLoop2Body`) is `level_residual_sum`'s too, with its body (`resBodyA`) and batches' loop
  (`resLoop1Body`) (`Whir/SlowT.lean`);
* `wsBody loop1 loop2`: `weighted_sum(terms, lam_inv, batches_g, rest_g)`, the chain
  `h ← (h + v)·λ⁻¹` over the terms: the batches' loop `loop1` (`wsLoop1Body`, `resBatch` terms an
  iteration), then the rest's loop `loop2` (`wsLoop2Body`, one an iteration).

`Whir/HelperData*.lean` check every specialization's body equal to these by kernel evaluation.
-/

namespace LeanVM.Guest.B1.Whir

open LeanVM.Parameters LeanVM.Guest.Core LeanVM.Guest.B1

@[expose] public section

/-- A loop's entry `for x in mul_range(g^e0, N)` at a runtime bound `N` (value `nv`), from `k`: the
guard `g^e0 + N` at `k + 1`, the loop called at `[g^e0, N] ++ args`. -/
def osLoopCallR (name : FnId) (e0 nv : ℕ) (args : List ℕ) (k : ℕ) : List Stmt :=
  [osCst k (gw e0), osAdd (k + 1) k nv, osCst (k + 2) (gw e0),
    .callIf (.n (k + 1)) name (.n (k + 2) :: .n nv :: args.map V.n)]

/-- `level_positions` at `word0, fs0 .. fs4, positions, win_ptrs, tabs, squeezes_g` (values `0 .. 9`),
`squeezes_g = g^S` runtime: the squeeze run `sqz` (`HeapBuf((squeezes_g·g)^5)` at `15`), the capacity
stored in its row `1`, the first word decoded, the loop over the other squeezes, the last row's
capacity loaded and returned. -/
def lpBody (d cd : ℕ) (loop : FnId) : List Stmt :=
  [osCst 10 (gw 1), osMul 11 9 10, osMul 12 11 11, osMul 13 12 12, osMul 14 13 11,
    .atom (.hint (.allocDyn (.n 15) (.n 14)))] ⧺
    ((List.range 5).map fun i ↦ osLd (1 + i) 15 (5 + i)) ⧺
    [.call (dqwName d cd) [.n 0, .n 6, .n 7, .n 8] []] ⧺
    osLoopCallR loop 1 9 [15, 6, 7, 8] 16 ⧺
    [osMul 19 9 9, osMul 20 19 19, osMul 21 20 9, osMul 22 15 21] ⧺
    ((List.range 5).map fun i ↦ osLd (23 + i) 22 i) ⧺
    ((List.range 5).map fun i ↦ osCp (28 + i) (23 + i)) ⧺
    [.ret ((List.range 5).map fun i ↦ .n (28 + i))]

/-- A row of tree depth `d` and cap depth `cd`, its positions at offset `0`: the row
`level_positions`' loop reads. -/
def lpLv (d cd : ℕ) : OsLv := { (default : OsLv) with depth := d, capDepth := cd }

/-- `level_positions`' loop, at `x, N, sqz, positions, win_ptrs, tabs` (values `0 .. 5`), for a
level of tree depth `d` and cap depth `cd`: the squeeze loop's template (`sqLoopBody`) at offset
`0`: the row `sqz·x^5`, its capacity loaded, one squeeze, the next capacity stored, the decoded
positions and windows at `positions·x^(128/d)` and `win_ptrs·x^(128/d)`, then the loop's tail. -/
def lpLoopBody (d cd : ℕ) (name : FnId) : List Stmt := sqLoopBody (lpLv d cd) name

/-- `level_queries` at `q` queries of a level of base `base` (`1` at level 0), `folds` folds,
`leaf` cells a leaf, tree depth `d` and cap depth `cd` (and the final level's `mu`, `nhs`, `hbits`,
`fin`), at `lam, lam_inv, coefs, hs, positions, win_ptrs` (values `0 .. 5`): the cap (`4·2^cd`
cells) and its flags hinted, the cap checked to its root, the terms (`HeapBuf(g^q)` at `13`), the
queries on the cap and flags offset past the levels above it (`cap·g^(2^(cd+1))`,
`flags·g^(2^(cd-1))`), their iterations `g^iters` and the odd query `g^(q % 2)` at level 0, writing
the terms; then the root, the terms' sum by `weighted_sum` (`0` at the final level, whose queries
write none) and `lam^q` returned. -/
def lqBody (q base folds leaf d cd mu nhs hbits fin : ℕ) : List Stmt :=
  let iters := if base = 1 then q / 2 else q
  let odd := if base = 1 then q % 2 else 0
  let s := if fin = 1 then 23 else 26
  let pw := osPowSteps 0 (osPowDigits q) 0 s
  let k := s + osPowLen q
  osHeap (4 * 2 ^ cd) 6 ⧺
    [.atom (.hint (.witness "merkle_caps" (.heap (.n 7) 0 (4 * 2 ^ cd))))] ⧺
    osHeap (2 ^ cd) 8 ⧺
    [.atom (.hint (.witness "merkle_cap_active" (.heap (.n 9) 0 (2 ^ cd)))),
      .call (merkleCapName cd) [.n 7, .n 9] [.n 10, .n 11]] ⧺
    osHeap q 12 ⧺
    [osCst 14 (gw (2 ^ (cd + 1))), osMul 15 7 14, osCst 16 (gw (2 ^ (cd - 1))), osMul 17 9 16,
      osCst 18 (gw iters), osCst 19 (gw odd),
      .call (oqName base folds leaf (d - cd) mu nhs hbits fin)
        [.n 15, .n 17, .n 2, .n 3, .n 4, .n 5, .n 13, .n 18, .n 19] []] ⧺
    (if fin = 1 then [osCp 20 10, osCp 21 11, osCst 22 (word 0 0)]
     else [osCst 20 (gw (q / resBatch)), osCst 21 (gw (q % resBatch)),
       .call fn_idx% «weighted_sum» [.n 13, .n 1, .n 20, .n 21] [.n 22], osCp 23 10, osCp 24 11, osCp 25 22]) ⧺
    pw.1 ⧺ [osCp k pw.2, .ret [.n (s - 3), .n (s - 2), .n (s - 1), .n k]]

/-- `level_residual`'s and `level_residual_sum`'s body up to the first returned value, at `positions`, two
pointers, `lam`, `batches_g, rest_g` (values `0 .. 5`), `n = b·B + r` queries for `b = resBatch`, `batches_g = g^B`,
`rest_g = g^r`: two chains (`HeapBuf((batches_g·rest_g·g)^2)` at `10`) from `0` and `z`'s value `12`, the batches'
loop `loop1`, the rest's chains `chain·batches_g^2` and positions `positions·batches_g^b`, the rest's loop `loop2`, the
first chain's last value. -/
def resBodyA (z : Stmt) (loop1 loop2 : FnId) : List Stmt :=
  let pw := osPowSteps 4 (osPowDigits resBatch) 4 18
  let k := 18 + osPowLen resBatch
  [osMul 6 4 5, osCst 7 (gw 1), osMul 8 6 7, osMul 9 8 8, .atom (.hint (.allocDyn (.n 10) (.n 9))),
    osCst 11 (word 0 0), osLd 11 10 0, z, osLd 12 10 1] ⧺
    osLoopCallR loop1 0 4 [0, 10, 1, 2, 3] 13 ⧺
    [osMul 16 4 4, osMul 17 10 16] ⧺ pw.1 ⧺ [osMul k 0 pw.2] ⧺
    osLoopCallR loop2 0 5 [17, k, 1, 2, 3] (k + 1) ⧺
    [osMul (k + 4) 5 5, osMul (k + 5) 17 (k + 4), osLd (k + 6) (k + 5) 0]

/-- `level_residual` over a column shape, at `positions, row_d, hs, lam_inv, batches_g, rest_g` (values `0 .. 5`),
`n = b·B + r` queries for `b = resBatch`, `batches_g = g^B`, `rest_g = g^r`: the batches' parts (`HeapBuf(batches_g^2)`
at `7`), two chains (`HeapBuf((batches_g·rest_g·g)^2)` at `12`) from `0, 0`, the batches' loop `loop1` into the parts,
the parts' fold `fold` by `lam_inv^b` into the chains, the rest's chains `chain·batches_g^2` and positions
`positions·batches_g^b`, the rest's loop `loop2`, both chains' last values returned. -/
def lrBody (loop1 fold loop2 : FnId) : List Stmt :=
  let pl := osPowSteps 3 (osPowDigits resBatch) 3 18
  let f := 18 + osPowLen resBatch
  let pw := osPowSteps 4 (osPowDigits resBatch) 4 (f + 5)
  let k := f + 5 + osPowLen resBatch
  [osMul 6 4 4, .atom (.hint (.allocDyn (.n 7) (.n 6))), osMul 8 4 5, osCst 9 (gw 1), osMul 10 8 9,
    osMul 11 10 10, .atom (.hint (.allocDyn (.n 12) (.n 11))), osCst 13 (word 0 0), osLd 13 12 0,
    osCst 14 (word 0 0), osLd 14 12 1] ⧺
    osLoopCallR loop1 0 4 [0, 1, 2, 3, 7] 15 ⧺ pl.1 ⧺
    osLoopCallR fold 0 4 [12, 7, pl.2] f ⧺
    [osMul (f + 3) 4 4, osMul (f + 4) 12 (f + 3)] ⧺ pw.1 ⧺ [osMul k 0 pw.2] ⧺
    osLoopCallR loop2 0 5 [f + 4, k, 1, 2, 3] (k + 1) ⧺
    [osMul (k + 4) 5 5, osMul (k + 5) (f + 4) (k + 4), osLd (k + 6) (k + 5) 0, osLd (k + 7) (k + 5) 1,
      .ret [.n (k + 6), .n (k + 7)]]

/-- A batches' loop at `x, N, positions, chain, ..` (values `0 .. 6`), its steps `st` (statements, the two last
values, the next free value): `x^resBatch` (`osBatchPow`), the batch's positions `positions·x^resBatch`, the chains'
`chain[x]`, the steps, `chain[x·g]`, then the loop's tail. -/
def resLoop1Body (st : List Stmt × ℕ × ℕ × ℕ) (name : FnId) : List Stmt :=
  let y := 7 + batchLen
  (osBatchPow 7).1 ⧺ [osMul y 2 (osBatchPow 7).2, osMul (y + 1) 3 0, osMul (y + 2) (y + 1) 0,
    osLd (y + 3) (y + 2) 0, osLd (y + 4) (y + 2) 1] ⧺ st.1 ⧺
    [osLd st.2.1 (y + 2) 2, osLd st.2.2.1 (y + 2) 3] ⧺
    osLoopTail name 7 st.2.2.2

/-- One query of a residual chain from `h, hh = 0, 0`, its position loaded from `pp·g^j`: `h, hh ← eq·μ, high·μ`. The
statements, the new `h`, `hh` and the next free value. -/
def osResStep0 (pp bd ro hp ho vo ncols nhs hbits mu j k : ℕ) : List Stmt × ℕ × ℕ × ℕ :=
  let q := osResQuery k bd ro hp ho vo ncols nhs hbits (k + 1)
  let e := q.2.2.2
  (osLd k pp j :: q.1 ++ [osMul e q.2.1 mu, osMul (e + 1) q.2.2.1 mu], e, e + 1, e + 2)

/-- `level_residual`'s batches' loop, at `x, N, positions, row_d, hs, mu, parts` (values `0 .. 6`), for `cols` columns
and a high part of `nhs` coefficients and `hbits` bits: `x^resBatch` (`osBatchPow`), the batch's positions
`positions·x^resBatch`, `resBatch` steps `h, hh ← (h + eq)·mu, (hh + high)·mu` from `0, 0` (the first `osResStep0`),
the two last values stored at `parts·x^2`, then the loop's tail. -/
def lrLoop1Body (cols nhs hbits : ℕ) (name : FnId) : List Stmt :=
  let y := 7 + batchLen
  let s0 := osResStep0 y 3 0 4 0 (cols * (cols + 1) / 2) cols nhs hbits 5 0 (y + 1)
  let st := osResSteps y 3 0 4 0 (cols * (cols + 1) / 2) cols nhs hbits 5 ((List.range resBatch).tail) s0.2.1
    s0.2.2.1 s0.2.2.2
  (osBatchPow 7).1 ⧺ [osMul y 2 (osBatchPow 7).2] ⧺ s0.1 ⧺ st.1 ⧺
    [osMul st.2.2.2 6 0, osMul (st.2.2.2 + 1) st.2.2.2 0, osLd st.2.1 (st.2.2.2 + 1) 0,
      osLd st.2.2.1 (st.2.2.2 + 1) 1] ⧺
    osLoopTail name 7 (st.2.2.2 + 2)

/-- `level_residual`'s fold of the batches' parts, at `x, N, chain, parts, mu^resBatch` (values `0 .. 4`): the chains
`chain[x·g] = chain[x]·mu^resBatch + parts[x]` at `chain·x^2`, `parts·x^2`, then the loop's tail. -/
def lrFoldBody (name : FnId) : List Stmt :=
  [osMul 5 2 0, osMul 6 5 0, osMul 7 3 0, osMul 8 7 0, osLd 9 6 0, osMul 10 9 4, osLd 11 8 0, osAdd 12 10 11,
    osLd 12 6 2, osLd 13 6 1, osMul 14 13 4, osLd 15 8 1, osAdd 16 14 15, osLd 16 6 3] ⧺ osLoopTail name 5 17

/-- A rest's loop at `x, N, rest, tail, ..` (values `0 .. 6`), its block `blk` from value `11` to `e`: `rest·x^2`,
the position `tail[x]` at `10`, the block (`rest[x·g]` from `rest[x]` and the position), then the loop's tail. -/
def resLoop2Body (blk : List Stmt) (e : ℕ) (name : FnId) : List Stmt :=
  [osMul 7 2 0, osMul 8 7 0, osMul 9 3 0, osLd 10 9 0] ⧺ blk ⧺ osLoopTail name 7 e

/-- `level_residual`'s rest's loop, at `x, N, rest, tail, row_d, hs, mu`: `resLoop2Body`, its block the position's
inline `residual_query`, `rest[x·g] = (h + eq)·mu, (hh + high)·mu`. -/
def lrLoop2Body (cols nhs hbits : ℕ) (name : FnId) : List Stmt :=
  let q := osResQuery 10 4 0 5 0 (cols * (cols + 1) / 2) cols nhs hbits 11
  let e := q.2.2.2
  resLoop2Body (q.1 ⧺
    [osLd e 8 0, osAdd (e + 1) e q.2.1, osMul (e + 2) (e + 1) 6, osLd (e + 2) 8 2,
      osLd (e + 3) 8 1, osAdd (e + 4) (e + 3) q.2.2.1, osMul (e + 5) (e + 4) 6, osLd (e + 5) 8 3]) (e + 6) name

/-- The steps `h ← (h + v_j)·mu` of the terms `v_j` at `pp·g^j` for the offsets `js`, from `h` and the next free value
`k`: the statements, the last `h` and the next free value. -/
def wsSteps (pp mu : ℕ) : List ℕ → ℕ → ℕ → List Stmt × ℕ × ℕ
  | [], h, k => ([], h, k)
  | j :: js, h, k =>
    let r := wsSteps pp mu js (k + 2) (k + 3)
    (osLd k pp j :: osAdd (k + 1) h k :: osMul (k + 2) (k + 1) mu :: r.1, r.2)

/-- `weighted_sum(terms, lam_inv, batches_g, rest_g)` (values `0 .. 3`), `n = b·B + r` terms for `b = resBatch`,
`batches_g = g^B`, `rest_g = g^r`: a chain (`HeapBuf(batches_g·rest_g·g)` at `7`) from `0`, the batches' loop
`loop1`, the rest's chain `chain·batches_g` and terms `terms·batches_g^b`, the rest's loop `loop2`, the chain's last
value returned. -/
def wsBody (loop1 loop2 : FnId) : List Stmt :=
  let pw := osPowSteps 2 (osPowDigits resBatch) 2 13
  let k := 13 + osPowLen resBatch
  [osMul 4 2 3, osCst 5 (gw 1), osMul 6 4 5, .atom (.hint (.allocDyn (.n 7) (.n 6))), osCst 8 (word 0 0),
    osLd 8 7 0] ⧺
    osLoopCallR loop1 0 2 [0, 7, 1] 9 ⧺ [osMul 12 7 2] ⧺ pw.1 ⧺ [osMul k 0 pw.2] ⧺
    osLoopCallR loop2 0 3 [12, k, 1] (k + 1) ⧺ [osMul (k + 4) 12 3, osLd (k + 5) (k + 4) 0, .ret [.n (k + 5)]]

/-- `weighted_sum`'s batches' loop, at `x, N, terms, chain, mu` (values `0 .. 4`): `x^resBatch` (`osBatchPow`), the
batch's terms `terms·x^resBatch`, `chain[x]`, `resBatch` steps `h ← (h + v)·mu`, `chain[x·g]`, then the loop's tail. -/
def wsLoop1Body (name : FnId) : List Stmt :=
  let y := 5 + batchLen
  let st := wsSteps y 4 (List.range resBatch) (y + 2) (y + 3)
  (osBatchPow 5).1 ⧺ [osMul y 2 (osBatchPow 5).2, osMul (y + 1) 3 0, osLd (y + 2) (y + 1) 0] ⧺ st.1 ⧺
    [osMul st.2.2 3 0, osLd st.2.1 st.2.2 1] ⧺ osLoopTail name 5 (st.2.2 + 1)

/-- `weighted_sum`'s rest's loop, at `x, N, rest, tail, mu` (values `0 .. 4`): `rest[x·g] = (rest[x] + tail[x])·mu`,
then the loop's tail. -/
def wsLoop2Body (name : FnId) : List Stmt :=
  [osMul 5 2 0, osLd 6 5 0, osMul 7 3 0, osLd 8 7 0, osAdd 9 6 8, osMul 10 9 4, osMul 11 2 0, osLd 10 11 1] ⧺
    osLoopTail name 5 12

end
end LeanVM.Guest.B1.Whir
