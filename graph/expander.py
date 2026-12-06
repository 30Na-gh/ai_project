"""M7: hand-written graph expansion (pure Python: deque, heapq).

Strategies: none | one_hop | bfs | dfs | bidirectional | best_first.
Validity safety rule: the full reverse closure over incoming edges is ALWAYS
computed (no repealing/amending document may be missed); `node_budget` prunes
only the display/ranking expansion. `as_of=None` disables temporal filtering.
"""
from __future__ import annotations

import heapq
import time
from collections import deque
from functools import lru_cache

import config
from graph.ref_graph import Graph
from schema import jalali_le


class Expander:
    def __init__(self, graph: Graph):
        self.graph = graph

    def _adjacency(self, as_of: str | None) -> tuple[dict, dict]:
        out_adj: dict[str, list[tuple[str, float]]] = {cid: [] for cid in self.graph.clauses}
        in_adj: dict[str, list[tuple[str, float]]] = {cid: [] for cid in self.graph.clauses}
        for edge in self.graph.expanded_edges:
            if as_of is not None and not jalali_le(edge.effective_date or edge.date, as_of):
                continue
            out_adj[edge.source].append((edge.target, edge.confidence))
            in_adj[edge.target].append((edge.source, edge.confidence))
        return out_adj, in_adj

    def expand(self, seeds, strategy: str = "bfs", as_of: str | None = None,
               node_budget: int | None = None) -> tuple[set[str], dict]:
        if strategy not in config.EXPANSION_STRATEGIES:
            raise ValueError(
                f"راهبرد گسترش نامعتبر است: «{strategy}» "
                f"(مجاز: {', '.join(config.EXPANSION_STRATEGIES)})"
            )
        if node_budget is not None and (not isinstance(node_budget, int) or node_budget < 0):
            raise ValueError("بودجه گره باید عددی صحیح و نامنفی باشد")
        started = time.perf_counter()
        graph = self.graph
        seed_list = list(dict.fromkeys(s for s in seeds if s in graph.clauses))
        out_adj, in_adj = self._adjacency(as_of)

        # -- safety phase: full reverse closure, never budget-pruned ----------
        safety: set[str] = set(seed_list)
        queue = deque(seed_list)
        while queue:
            node = queue.popleft()
            for source, _ in in_adj.get(node, ()):
                if source not in safety:
                    safety.add(source)
                    queue.append(source)

        base = set(safety)
        seen: set[str] = set(seed_list)
        display: set[str] = set()
        pruned = False

        def admit(node: str) -> bool:
            """Mark visited; returns False when the display budget is exhausted."""
            nonlocal pruned
            if node in seen:
                return True
            if node not in base:
                if node_budget is not None and len(display) >= node_budget:
                    pruned = True
                    return False
                display.add(node)
            seen.add(node)
            return True

        if strategy == "none":
            pass
        elif strategy == "one_hop":
            for seed in seed_list:
                for target, _ in out_adj.get(seed, ()):
                    if not admit(target):
                        break
        elif strategy == "bfs":
            queue = deque(seed_list)
            while queue:
                node = queue.popleft()
                for target, _ in out_adj.get(node, ()):
                    if target not in seen and admit(target):
                        queue.append(target)
        elif strategy == "dfs":
            stack = list(reversed(seed_list))
            expanded: set[str] = set()
            while stack:
                node = stack.pop()
                if node in expanded:
                    continue
                if node not in seen and not admit(node):
                    continue
                expanded.add(node)
                seen.add(node)
                for target, _ in reversed(out_adj.get(node, ())):
                    if target not in seen:
                        stack.append(target)
        elif strategy == "bidirectional":
            forward = deque(seed_list)
            backward = deque(seed_list)
            f_seen: set[str] = set(seed_list)
            b_seen: set[str] = set(seed_list)
            while forward or backward:
                if forward:
                    node = forward.popleft()
                    for target, _ in out_adj.get(node, ()):
                        if target not in f_seen:
                            f_seen.add(target)
                            if admit(target):
                                forward.append(target)
                if backward:
                    node = backward.popleft()
                    for source, _ in in_adj.get(node, ()):
                        if source not in b_seen:
                            b_seen.add(source)
                            if admit(source):
                                backward.append(source)
                if pruned:
                    break
        elif strategy == "best_first":
            decay = config.EXPANSION_SCORE_DECAY
            counter = 0
            heap: list[tuple[float, int, str]] = []
            for seed in seed_list:
                for target, confidence in out_adj.get(seed, ()):
                    heapq.heappush(heap, (-(decay * confidence), counter, target))
                    counter += 1
            while heap:
                neg_score, _, node = heapq.heappop(heap)
                if node in seen:
                    continue
                if not admit(node):
                    break
                score = -neg_score
                for target, confidence in out_adj.get(node, ()):
                    if target not in seen:
                        heapq.heappush(heap, (-(score * decay * confidence), counter, target))
                        counter += 1

        result = base | display | set(seed_list)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        metrics = {
            "visited_count": len(result),
            "elapsed_ms": elapsed_ms,
            "strategy": strategy,
            "safety_count": len(safety - set(seed_list)),
            "display_count": len(display),
            "budget_pruned": pruned,
        }
        return result, metrics


@lru_cache(maxsize=1)
def _default_graph() -> Graph:
    return Graph.from_dataset("small")


def expand(seeds, strategy: str = "bfs", as_of: str | None = None,
           node_budget: int | None = None, graph: Graph | None = None) -> tuple[set[str], dict]:
    """SPEC §5 contract; `graph` defaults to the small dataset graph."""
    return Expander(graph if graph is not None else _default_graph()).expand(
        seeds, strategy, as_of=as_of, node_budget=node_budget
    )


__all__ = ["Expander", "expand"]