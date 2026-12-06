"""M15: optional hand-written extensions (CSP, Genetic Algorithm, A*).

All algorithms are pure Python (stdlib only) and compete with / extend the
core M8 inference engine without modifying its semantics.
"""
from inference.optional.astar import astar_chain, astar_infer, edge_cost
from inference.optional.csp import (CSP, ac3, backtracking_search, csp_infer,
                                    revise, select_mrv)
from inference.optional.genetic import (GAResult, genetic_optimize, hill_climb,
                                        tune_bm25_ga, tune_bm25_hill_climb)

__all__ = [
    "CSP", "ac3", "revise", "select_mrv", "backtracking_search", "csp_infer",
    "GAResult", "genetic_optimize", "hill_climb",
    "tune_bm25_ga", "tune_bm25_hill_climb",
    "edge_cost", "astar_chain", "astar_infer",
]