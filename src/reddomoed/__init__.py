"""A-optimal sensor placement for Bayesian linear inverse problems, with global optimality certificates.

Built on ngsrng (priors, observation operators, low-rank factorisations, posteriors). Implements C. Aarset, "Global
optimality conditions for sensor placement, with extensions to binary low-rank A-optimal designs", Inverse Problems
41 065013 (2025), https://doi.org/10.1088/1361-6420/add9bf.
"""

import ngsrng  # noqa: F401, I001  (torch before NGSolve: ngsrng known issue 1)

from .baselines import GreedyDesign, RandomSearch, greedy, random_search
from .binary import BinaryDesign, p_continuation
from .certificate import Certificate, certify
from .dc import dc_continuation, dc_threshold
from .dense import DenseAOptimal
from .gram import GramObservations
from .objective import AOptimal
from .relaxed import RelaxedDesign, solve_relaxed

__all__ = [
    "AOptimal",
    "DenseAOptimal",
    "GramObservations",
    "Certificate",
    "certify",
    "RelaxedDesign",
    "solve_relaxed",
    "BinaryDesign",
    "p_continuation",
    "dc_continuation",
    "dc_threshold",
    "GreedyDesign",
    "greedy",
    "RandomSearch",
    "random_search",
]
