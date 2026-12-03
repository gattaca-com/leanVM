"""`weighted_sum`'s contracts (`sigc.py`): the term counts runtime (`batches_g`, `rest_g`, cells 4, 5), the batches'
terms runs up to `batches_g`'s exponent, the rest's from `terms·batches_g^8`."""
from sigseed import sig, cell, num, ex, run

_TERM = ['(%s, %s)' % (ex(2), ex(3))]

CONTRACTS = {
    # `weighted_sum(terms, lam_inv, batches_g, rest_g)`: the terms `[0, RES_BATCH b + r)` read, the batches' strands
    # up to `batches_g`'s exponent, the rest's from `terms·batches_g^8`.
    'weighted_sum': sig(range(6), None, [6],
                        preR=[run(cell(0, [(2, 1)]), num(0), ex(4), 8, d) for d in range(8)] +
                        [run(cell(0, [(2, 1), (4, 8)]), num(0), ex(5), 1, 0)]),
    # its batches' loop (`xr, g^b, terms, chain, lam_inv`): `chain·xr` read at `0`, written at `1`,
    # `terms·xr^8·g^d`, `d < 8`, read.
    'weighted_sum_loop0': sig(range(7), 7, [], pre=[cell(0, [(2, 1), (5, 1)])],
                              preR=[run(cell(0, [(4, 1)]), ex(2), ex(3), 8, d) for d in range(8)], term=_TERM,
                              postL=[run(cell(0, [(5, 1)]), ex(2), ex(3), 1, 1)]),
    # its rest's loop (`xq, g^r, rest, tail, lam_inv`): `rest·xq` read at `0`, written at `1`, `tail·xq` read.
    'weighted_sum_loop1': sig(range(7), 7, [], pre=[cell(0, [(2, 1), (4, 1)])],
                              preR=[run(cell(0, [(5, 1)]), ex(2), ex(3), 1, 0)], term=_TERM,
                              postL=[run(cell(0, [(4, 1)]), ex(2), ex(3), 1, 1)]),
}

# its own Lean files beside its B1 proofs' `B1/` modules and its `CoreMode/Fn/<f>/` (`fnreg.own_files`): what a change to
# it alone may change, by hand
OWN = []


# its exponent facts (`Res.expFacts`, `ExpOk`): its term counts' exponents, carried down from its callers (its
# `expCarry`, `CoreMode.carryExpB`)
import fnrules as _R
EXP_FACTS = _R.lean_def('weighted_sum', 'Data', 'expFacts')
