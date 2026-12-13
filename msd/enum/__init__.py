"""msd.enum: the Gate 1 enumerator (Claude-written, disclosed).

Exact, computer-certified decoding radii on the toric code T_d for

    MS          integer flooding min-sum (prior 1, value-based decision)
    MS-D_k      min-sum with k sequential clamps, rules R_loc and R_guess
    SPL_Delta   unit-splitter ensemble, Delta unit rows, 2^Delta paths
    SC          all-single-clamps ensemble (impulse-style, 2n copies)
    SB          stabiliser-blowup pre-processing + MS (du Crest et al., reference)

Everything in this package was written by Claude for the ISIT 2027 sprint and
is disclosed in the paper's acknowledgments (study log, Standing rules,
amendment of 2026-12-14). Sippakorn's own min-sum (NB2, ``msd/ms.py``) is the
independent cross-check: the two must agree on T_5 and T_7 before any radius
from here goes into the paper.

Conventions are those of ``msd/toric.py`` and ``msd/ms.py`` (edge indexing,
LLR signs, flooding schedule, stopping rule). See README.md in this directory
for every decoder rule, the validation against du Crest-Mhalla-Savin, and the
runtime estimates.

Do not run Python from inside this directory: the package name ``enum``
would shadow the standard-library module of the same name. Run everything
from the repository root (``python scripts/...``).
"""

from .toric import ToricCode
from .ms import MSEngine, CONVERGED, MAXITER, PERIODIC, INFEASIBLE
from .symmetry import canonical_form, orbit_representatives, group_order
from .degeneracy import is_degenerate

__all__ = [
    "ToricCode", "MSEngine", "CONVERGED", "MAXITER", "PERIODIC", "INFEASIBLE",
    "canonical_form", "orbit_representatives", "group_order", "is_degenerate",
]
