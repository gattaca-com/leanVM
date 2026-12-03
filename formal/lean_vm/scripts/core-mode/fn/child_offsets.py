"""`child_offsets`' contracts (`sigc.py`)."""
from sigseed import sig, cell, num, ex, run
import fnrules as _R

# its loop `Count/Static.lean` bounds per iteration: order, kind, Lean name (`gen.py static`)
STATIC = {'child_offsets_loop0': (7, 'loop', 'CoL')}


def _runs(c, w, lo, hi):
    """`counts[2i]`, `counts[2i + 1]` (frame cell `c`) and `written[i + 1]` (frame cell `w`), `lo <= i < hi`."""
    return [run(cell(0, [(c, 1)]), lo, hi, 2, d) for d in range(2)] + [run(cell(0, [(w, 1)]), lo, hi, 1, 1)]


# `child_offsets(counts, written, n_children_g)`: from `written[0]`, each child's two hinted counts and its offset
# `written[i + 1]`, below `n_children_g`; its loop `child_offsets_loop0(xc, bound, counts, written)` the same from
# `written[xc]`, from `xc` on.
CONTRACTS = {
    'child_offsets': sig(range(5), None, [], pre=[cell(0, [(3, 1)])], postR=_runs(2, 3, num(0), ex(4))),
    'child_offsets_loop0': sig(range(6), 6, [], pre=[cell(0, [(2, 1), (5, 1)])], term=['(%s, %s)' % (ex(2), ex(3))],
                               postL=_runs(4, 5, ex(2), ex(3))),
}

# its own Lean files beside its B1 proofs' `B1/` modules and its `CoreMode/Fn/<f>/` (`fnreg.own_files`): what a change to
# it alone may change, by hand
OWN = []

# its exponent fact (`Res.expFacts`, `ExpOk`): its children's count's exponent, which its caller range checks, carried
# down (its `expCarry`, `CoreMode.carryExpB`), so its runs' bound is below the memory's size
EXP_FACTS = _R.lean_def('child_offsets', 'Data', 'expFacts')
