"""M15: hand-written A* search over reference chains with real edge cost.

Cost model: edge_cost(e) = 1 + penalty * (1 - confidence), so every hop costs
at least 1 and low-confidence references are more expensive.

* `astar_chain(graph, start, goal)` — genuine A* (heapq open list, g/h/f,
  closed set, path reconstruction) with an admissible & consistent heuristic:
  reverse-BFS hop distance to the goal times the minimum edge cost.
* `astar_infer(graph)` — naive E4 competitor: multi-source A* with a zero
  heuristic computes the cheapest upstream evidence chain per clause; the
  incoming edge with the cheapest full chain decides the state. Like Greedy,
  it intentionally has no cycle / cascade / same-date-conflict semantics.
"""
from __future__ import annotations

import heapq
from collections import deque

import config
from graph.ref_graph import STATE_CHANGING, Graph
from inference.engine import _make_status, _prepare
from schema import Edge, Status, parse_jalali_tuple


def edge_cost(edge: Edge) -> float:
    return 1.0 + config.ASTAR_CONFIDENCE_PENALTY * (1.0 - edge.confidence)


def _active_adjacency(graph: Graph, as_of: str | None
                      ) -> tuple[dict[str, list[Edge]], dict[str, list[Edge]]]:
    cutoff = parse_jalali_tuple(as_of or config.DEFAULT_AS_OF)
    out: dict[str, list[Edge]] = {cid: [] for cid in graph.clauses}
    inc: dict[str, list[Edge]] = {cid: [] for cid in graph.clauses}
    for e in graph.expanded_edges:
        if e.relation_type not in STATE_CHANGING:
            continue
        if parse_jalali_tuple(e.effective_date) > cutoff:
            continue
        if e.source in out and e.target in inc:
            out[e.source].append(e)
            inc[e.target].append(e)
    return out, inc


def astar_chain(graph: Graph, start: str, goal: str,
                as_of: str | None = None) -> tuple[list[Edge], float] | None:
    """Cheapest active reference chain start -> goal; None if unreachable."""
    if start not in graph.clauses or goal not in graph.clauses:
        return None
    if start == goal:
        return [], 0.0
    out, inc = _active_adjacency(graph, as_of)

    # admissible heuristic: hop distance to goal (each hop costs >= 1)
    hops: dict[str, int] = {goal: 0}
    queue = deque([goal])
    while queue:
        node = queue.popleft()
        for e in inc[node]:
            if e.source not in hops:
                hops[e.source] = hops[node] + 1
                queue.append(e.source)
    if start not in hops:
        return None

    open_heap: list[tuple[float, float, str]] = [(float(hops[start]), 0.0, start)]
    g_score: dict[str, float] = {start: 0.0}
    came_from: dict[str, Edge] = {}
    closed: set[str] = set()
    while open_heap:
        _, g, node = heapq.heappop(open_heap)
        if node in closed:
            continue
        if node == goal:
            path: list[Edge] = []
            cur = goal
            while cur != start:
                e = came_from[cur]
                path.append(e)
                cur = e.source
            path.reverse()
            return path, g
        closed.add(node)
        for e in out[node]:
            nxt = e.target
            if nxt in closed or nxt not in hops:
                continue
            ng = g + edge_cost(e)
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                came_from[nxt] = e
                heapq.heappush(open_heap, (ng + hops[nxt], ng, nxt))
    return None


def _upstream_costs(graph: Graph, active_sc: list[Edge]) -> dict[str, float]:
    """Multi-source A* (zero heuristic) from chain roots over active edges."""
    nodes = set(graph.clauses)
    out: dict[str, list[Edge]] = {cid: [] for cid in nodes}
    has_incoming: set[str] = set()
    for e in active_sc:
        if e.source in nodes and e.target in nodes:
            out[e.source].append(e)
            has_incoming.add(e.target)
    upstream: dict[str, float] = {}
    heap: list[tuple[float, str]] = []
    for cid in sorted(nodes - has_incoming):
        upstream[cid] = 0.0
        heapq.heappush(heap, (0.0, cid))
    while heap:
        g, node = heapq.heappop(heap)
        if g > upstream.get(node, float("inf")):
            continue
        for e in out[node]:
            ng = g + edge_cost(e)
            if ng < upstream.get(e.target, float("inf")):
                upstream[e.target] = ng
                heapq.heappush(heap, (ng, e.target))
    return upstream


def astar_infer(graph: Graph, as_of: str | None = None,
                allow_revival: bool = False) -> dict[str, Status]:
    """Naive competitor: cheapest evidence chain wins (no cascade/cycles).

    `allow_revival` is accepted for signature uniformity and ignored, exactly
    like the Greedy baseline.
    """
    incoming, _, active_sc = _prepare(graph, as_of)
    upstream = _upstream_costs(graph, active_sc)
    statuses: dict[str, Status] = {}
    for cid in graph.clauses:
        clause = graph.clauses[cid]
        events = incoming[cid]
        if not events:
            statuses[cid] = _make_status(graph, cid, "valid", [], clause.text, [])
            continue

        def key(e: Edge) -> tuple:
            y, m, d = parse_jalali_tuple(e.effective_date)
            return (upstream.get(e.source, 0.0) + edge_cost(e),
                    -(y * 10000 + m * 100 + d), graph.origin_index(e))

        e = min(events, key=key)
        if e.relation_type == "repeal":
            state, text, chain = "repealed", clause.text, []
        elif e.relation_type == "amend":
            state = "amended"
            text = e.new_text if e.new_text is not None else clause.text
            chain = ([{"date": clause.date, "text": clause.text, "source": cid},
                      {"date": e.effective_date, "text": text, "source": e.source}]
                     if e.new_text is not None else [])
        else:
            state, text, chain = "superseded", clause.text, []
        statuses[cid] = _make_status(graph, cid, state, [e], text, chain)
    return statuses