"""M15: unit tests for the hand-written Genetic Algorithm and Hill Climbing."""
from __future__ import annotations

import pytest

import config
from inference.optional.genetic import (genetic_optimize, hill_climb,
                                        tune_bm25_ga, tune_bm25_hill_climb)
from retrieval.index import RetrievalIndex
from tests.data_utils import load_dataset


def _quadratic(bounds):
    """Unimodal fitness with a known optimum inside the bounds."""
    target = tuple((lo + hi) / 2.0 for lo, hi in bounds)

    def objective(genes):
        return -sum((g - t) ** 2 for g, t in zip(genes, target))
    return objective, target


class TestGeneticOptimize:
    def test_finds_near_optimum(self):
        bounds = ((-5.0, 5.0), (-5.0, 5.0))
        objective, target = _quadratic(bounds)
        result = genetic_optimize(objective, bounds, seed=config.SEED,
                                  generations=40)
        assert result.fitness == pytest.approx(0.0, abs=0.1)
        for g, t in zip(result.genes, target):
            assert abs(g - t) < 0.4

    def test_bounds_respected(self):
        bounds = ((0.0, 1.0), (2.0, 3.0))
        objective, _ = _quadratic(bounds)
        result = genetic_optimize(objective, bounds, seed=7)
        for g, (lo, hi) in zip(result.genes, bounds):
            assert lo <= g <= hi

    def test_deterministic_same_seed(self):
        bounds = ((-2.0, 2.0),)
        objective, _ = _quadratic(bounds)
        r1 = genetic_optimize(objective, bounds, seed=42)
        r2 = genetic_optimize(objective, bounds, seed=42)
        assert r1.genes == r2.genes and r1.history == r2.history

    def test_history_monotone_with_elitism(self):
        bounds = ((-3.0, 3.0),)
        objective, _ = _quadratic(bounds)
        result = genetic_optimize(objective, bounds, seed=11, generations=20)
        assert len(result.history) == 21
        assert all(b >= a - 1e-12 for a, b in
                   zip(result.history, result.history[1:]))
        assert result.evaluations > 0

    def test_initial_population_seeded(self):
        bounds = ((0.0, 10.0),)
        objective, _ = _quadratic(bounds)
        result = genetic_optimize(objective, bounds, seed=3, initial=[(5.0,)])
        assert result.fitness >= objective((5.0,)) - 1e-12

    def test_small_population_persian_error(self):
        with pytest.raises(ValueError, match="جمعیت"):
            genetic_optimize(lambda g: 0.0, ((0.0, 1.0),), population_size=1)


class TestHillClimb:
    def test_unimodal_optimum(self):
        bounds = ((-5.0, 5.0),)
        objective, target = _quadratic(bounds)
        result = hill_climb(objective, (4.0,), bounds, step=0.05)
        assert abs(result.genes[0] - target[0]) <= 0.05 * 10.0 + 1e-9

    def test_stops_at_local_optimum(self):
        # flat landscape: no improving neighbor -> immediate stop
        result = hill_climb(lambda g: 1.0, (0.5,), ((0.0, 1.0),))
        assert result.fitness == 1.0 and result.genes == (0.5,)

    def test_bounds_respected(self):
        bounds = ((0.0, 1.0),)
        result = hill_climb(lambda g: g[0], (0.9,), bounds, step=0.5)
        assert 0.0 <= result.genes[0] <= 1.0
        assert result.genes[0] == pytest.approx(1.0)

    def test_deterministic_same_seed(self):
        bounds = ((-1.0, 1.0),)
        objective, _ = _quadratic(bounds)
        r1 = hill_climb(objective, (0.9,), bounds, seed=5, restarts=2)
        r2 = hill_climb(objective, (0.9,), bounds, seed=5, restarts=2)
        assert r1.genes == r2.genes

    def test_restarts_explore(self):
        bounds = ((-1.0, 1.0),)
        objective, _ = _quadratic(bounds)
        result = hill_climb(objective, (0.9,), bounds, seed=5, restarts=3)
        assert result.evaluations > 1


@pytest.fixture(scope="module")
def small_index_queries():
    data = load_dataset("small")
    return RetrievalIndex(data["clauses"]), data["queries"]


class TestBM25Tuning:
    def test_ga_improves_or_matches_baseline(self, small_index_queries):
        index, queries = small_index_queries
        result = tune_bm25_ga(index, queries, seed=config.SEED)
        assert result["mrr"] >= result["baseline_mrr"]
        assert result["recall_at_10"] >= result["baseline_recall_at_10"] - 1e-9
        lo1, hi1 = config.BM25_TUNE_BOUNDS["k1"]
        lo2, hi2 = config.BM25_TUNE_BOUNDS["b"]
        assert lo1 <= result["k1"] <= hi1 and lo2 <= result["b"] <= hi2
        assert result["evaluations"] > 0
        assert len(result["history"]) == config.GA_GENERATIONS + 1

    def test_hill_climb_improves_or_matches_baseline(self, small_index_queries):
        index, queries = small_index_queries
        result = tune_bm25_hill_climb(index, queries, seed=config.SEED)
        assert result["mrr"] >= result["baseline_mrr"]
        assert result["evaluations"] > 0

    def test_index_parameters_restored(self, small_index_queries):
        index, queries = small_index_queries
        before = (index.k1, index.b)
        tune_bm25_ga(index, queries, seed=config.SEED)
        tune_bm25_hill_climb(index, queries, seed=config.SEED)
        assert (index.k1, index.b) == before

    def test_ga_deterministic_same_seed(self, small_index_queries):
        index, queries = small_index_queries
        r1 = tune_bm25_ga(index, queries, seed=config.SEED)
        r2 = tune_bm25_ga(index, queries, seed=config.SEED)
        assert (r1["k1"], r1["b"], r1["mrr"]) == (r2["k1"], r2["b"], r2["mrr"])

    def test_ga_beats_default_on_small(self, small_index_queries):
        index, queries = small_index_queries
        result = tune_bm25_ga(index, queries, seed=config.SEED)
        assert result["mrr"] > result["baseline_mrr"]