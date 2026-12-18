from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

from pybamm.solvers.preconditioners.tree import Node, specification


def get_include() -> str:
    """
    Directory of ``pybamm_block_solver.h``, the C interface of external block
    solver plugins.

    Returns
    -------
    str
    """
    return str(Path(__file__).parent / "include")


def analyse(tree: Node, jacobian_pattern: csc_matrix):
    """
    Analyse a preconditioner tree for the block preconditioner.

    The analysis computes every block's pattern, the Schur complements' structure
    and the incomplete factorisations' fill from the tree and the pattern.

    Parameters
    ----------
    tree : :class:`Leaf`, :class:`Additive`, :class:`Multiplicative` or :class:`Schur`
        The tree, from :func:`pybamm.preconditioners.compile_tree`.
    jacobian_pattern : :class:`scipy.sparse.csc_matrix`
        Pattern of the iteration matrix, in the CSC order of the data the solver
        sets the preconditioner up from.

    Returns
    -------
    :class:`pybamm.rust.BlockAnalysis`
        The analysis. Its ``exact`` attribute says whether applying the tree
        solves the linear system exactly, ``read_entries`` gives the positions of
        the pattern's CSC data that the tree reads, and ``preconditioner()``
        makes a preconditioner applying it.
    """
    from pybamm.rust import BlockAnalysis

    pattern = csc_matrix(jacobian_pattern)
    pattern.sort_indices()
    return BlockAnalysis(
        specification(tree),
        pattern.indptr.astype(np.int64),
        pattern.indices.astype(np.int64),
    )
