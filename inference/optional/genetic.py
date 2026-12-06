"""M15: hand-written Genetic Algorithm and Hill Climbing (pure stdlib).

Real-valued GA — tournament selection, blend (BLX-0.5) crossover, Gaussian
mutation, elitism — tunes BM25 `k1`/`b` against labeled-query MRR. Hill
climbing is the local-search baseline over the same fitness landscape.
Everything is seeded from config.SEED for reproducibility; no evolutionary
or optimization library is used.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import config


@dataclass
class GAResult:
    genes: tuple[float, ...]
    fitness: float
    history: list[float] = field(default_factory=list)
    evaluations: int = 0


def _clamp(genes: tuple[float, ...],
           bounds: tuple[tuple[float, float], ...]) -> tuple[float, ...]:
    return tuple(min(max(g, lo), hi) for g, (lo, hi) in zip(genes, bounds))


def genetic_optimize(objective, bounds: tuple[tuple[float, float], ...],
                     seed: int = config.SEED,
                     population_size: int = config.GA_POPULATION_SIZE,
                     generations: int = config.GA_GENERATIONS,
                     tournament_k: int = config.GA_TOURNAMENT_K,
                     elitism: int = config.GA_ELITISM,
                     crossover_rate: float = config.GA_CROSSOVER_RATE,
                     mutation_rate: float = config.GA_MUTATION_RATE,
                     mutation_sigma: float = config.GA_MUTATION_SIGMA,
                     initial: list[tuple[float, ...]] | None = None) -> GAResult:
    """Maximize `objective(genes)` over real-valued genes within bounds."""
    if population_size < 2:
        raise ValueError("اندازه جمعیت الگوریتم ژنتیک باید حداقل ۲ باشد.")
    rng = random.Random(seed)
    cache: dict[tuple, float] = {}
    evaluations = 0

    def fitness(genes: tuple[float, ...]) -> float:
        nonlocal evaluations
        key = tuple(round(g, 6) for g in genes)
        if key not in cache:
            cache[key] = float(objective(genes))
            evaluations += 1
        return cache[key]

    def random_genes() -> tuple[float, ...]:
        return tuple(rng.uniform(lo, hi) for lo, hi in bounds)

    def tournament(scored: list[tuple[float, tuple]]) -> tuple[float, ...]:
        contenders = [scored[rng.randrange(len(scored))]
                      for _ in range(min(tournament_k, len(scored)))]
        return max(contenders, key=lambda item: item[0])[1]

    def blend(p1: tuple, p2: tuple) -> tuple[float, ...]:
        child = []
        for a, b in zip(p1, p2):
            lo, hi = min(a, b), max(a, b)
            span = hi - lo
            child.append(rng.uniform(lo - 0.5 * span, hi + 0.5 * span))
        return tuple(child)

    def mutate(genes: tuple[float, ...]) -> tuple[float, ...]:
        out = []
        for g, (lo, hi) in zip(genes, bounds):
            if rng.random() < mutation_rate:
                g += rng.gauss(0.0, mutation_sigma * (hi - lo))
            out.append(g)
        return tuple(out)

    population = [_clamp(g, bounds) for g in (initial or [])]
    while len(population) < population_size:
        population.append(random_genes())
    scored = sorted(((fitness(g), g) for g in population),
                    key=lambda item: (-item[0], item[1]))
    history = [scored[0][0]]
    for _ in range(generations):
        next_pop = [g for _, g in scored[:elitism]]
        while len(next_pop) < population_size:
            p1, p2 = tournament(scored), tournament(scored)
            child = blend(p1, p2) if rng.random() < crossover_rate else p1
            next_pop.append(_clamp(mutate(child), bounds))
        scored = sorted(((fitness(g), g) for g in next_pop),
                        key=lambda item: (-item[0], item[1]))
        history.append(scored[0][0])
    best_fitness, best_genes = scored[0]
    return GAResult(best_genes, best_fitness, history, evaluations)


def hill_climb(objective, start: tuple[float, ...],
               bounds: tuple[tuple[float, float], ...],
               step: float = config.HC_STEP,
               max_steps: int = config.HC_MAX_STEPS,
               seed: int = config.SEED,
               restarts: int = 0) -> GAResult:
    """Steepest-ascent hill climbing with optional random restarts."""
    rng = random.Random(seed)
    cache: dict[tuple, float] = {}
    evaluations = 0

    def fitness(genes: tuple[float, ...]) -> float:
        nonlocal evaluations
        key = tuple(round(g, 6) for g in genes)
        if key not in cache:
            cache[key] = float(objective(genes))
            evaluations += 1
        return cache[key]

    best = _clamp(start, bounds)
    best_f = fitness(best)
    history = [best_f]
    for restart in range(restarts + 1):
        if restart == 0:
            current = best
        else:
            current = tuple(rng.uniform(lo, hi) for lo, hi in bounds)
        cur_f = fitness(current)
        for _ in range(max_steps):
            neighbors = []
            for i, (lo, hi) in enumerate(bounds):
                delta = step * (hi - lo)
                for sign in (+1, -1):
                    cand = list(current)
                    cand[i] = min(max(cand[i] + sign * delta, lo), hi)
                    neighbors.append(tuple(cand))
            nxt = max(neighbors, key=fitness)
            nxt_f = fitness(nxt)
            if nxt_f > cur_f + 1e-12:
                current, cur_f = nxt, nxt_f
            else:
                break
        history.append(cur_f)
        if cur_f > best_f:
            best, best_f = current, cur_f
    return GAResult(best, best_f, history, evaluations)


# ---------------------------------------------------------------------------
# BM25 weight tuning over labeled queries (fitness = mean MRR)
# ---------------------------------------------------------------------------
def _query_metrics(index, queries: list[dict], k: int) -> tuple[float, float]:
    mrr_total, recall_total = 0.0, 0.0
    for q in queries:
        hits = index.search(q["text"], k, "bm25")
        relevant = set(q["relevant_clause_ids"])
        for rank, (cid, _) in enumerate(hits, start=1):
            if cid in relevant:
                mrr_total += 1.0 / rank
                break
        if relevant:
            recall_total += len(relevant & {cid for cid, _ in hits}) / len(relevant)
    n = len(queries) or 1
    return mrr_total / n, recall_total / n


def _tune(index, queries: list[dict], k: int, optimizer, seed: int,
          method: str) -> dict:
    original = (index.k1, index.b)
    bounds = (config.BM25_TUNE_BOUNDS["k1"], config.BM25_TUNE_BOUNDS["b"])

    def objective(genes: tuple[float, ...]) -> float:
        index.k1, index.b = genes
        return _query_metrics(index, queries, k)[0]

    baseline_mrr, baseline_recall = _query_metrics(index, queries, k)
    started = time.perf_counter()
    try:
        result = optimizer(objective, bounds, original, seed)
        index.k1, index.b = result.genes
        mrr, recall = _query_metrics(index, queries, k)
    finally:
        index.k1, index.b = original
    return {
        "method": method,
        "k1": round(result.genes[0], 4),
        "b": round(result.genes[1], 4),
        "mrr": round(mrr, 4),
        "recall_at_10": round(recall, 4),
        "baseline_mrr": round(baseline_mrr, 4),
        "baseline_recall_at_10": round(baseline_recall, 4),
        "evaluations": result.evaluations,
        "runtime_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "history": [round(v, 4) for v in result.history],
    }


def tune_bm25_ga(index, queries: list[dict], k: int = 10,
                 seed: int = config.SEED, **ga_kwargs) -> dict:
    """GA tuning of BM25 k1/b; the default parameters seed the population."""
    def optimizer(objective, bounds, original, seed_):
        return genetic_optimize(objective, bounds, seed=seed_,
                                initial=[original], **ga_kwargs)
    return _tune(index, queries, k, optimizer, seed, "ga")


def tune_bm25_hill_climb(index, queries: list[dict], k: int = 10,
                         seed: int = config.SEED, restarts: int = 0) -> dict:
    """Hill-climbing baseline starting from the default BM25 parameters."""
    def optimizer(objective, bounds, original, seed_):
        return hill_climb(objective, original, bounds, seed=seed_,
                          restarts=restarts)
    return _tune(index, queries, k, optimizer, seed, "hill_climb")