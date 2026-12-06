"""Status inference (M8) — hand-written pure Python.

Three methods over the reference graph:
  * Forward Chaining (main): temporal event application + propagation to fixed
    point (cycles, same-date conflicts, tabsera cascade, optional revival).
  * Backward Chaining: goal-driven recursion with memoization, active-path
    cycle detection and a ProofTree per clause.
  * Greedy baseline: newest effective date wins (no cascade / cycle handling).

All semantic rules follow docs/semantics.md (S1-S11). `as_of=None` means
config.DEFAULT_AS_OF; edges with effective_date > as_of are inactive (S11).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import config
from graph.ref_graph import STATE_CHANGING, Graph, strongly_connected_components
from inference import explainer
from schema import Edge, Status, parse_jalali_tuple


@dataclass
class ProofTree:
    clause_id: str
    state: str
    rule: str
    edges: list[Edge] = field(default_factory=list)
    children: list["ProofTree"] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared preprocessing
# ---------------------------------------------------------------------------
def _prepare(graph: Graph, as_of: str | None):
    cutoff = parse_jalali_tuple(as_of or config.DEFAULT_AS_OF)
    incoming: dict[str, list[Edge]] = {cid: [] for cid in graph.clauses}
    exceptions: dict[str, list[Edge]] = {cid: [] for cid in graph.clauses}
    active_sc: list[Edge] = []
    for e in graph.expanded_edges:
        if parse_jalali_tuple(e.effective_date) > cutoff:
            continue
        if e.relation_type in STATE_CHANGING:
            incoming[e.target].append(e)
            active_sc.append(e)
        elif e.relation_type == "exception":
            exceptions[e.target].append(e)
    for events in incoming.values():
        events.sort(key=lambda e: (parse_jalali_tuple(e.effective_date),
                                   graph.origin_index(e)))
    return incoming, exceptions, active_sc


def _dedup_origins(graph: Graph, edges: list[Edge]) -> list[Edge]:
    seen: set[tuple] = set()
    out: list[Edge] = []
    for e in edges:
        origin = graph.origin_of(e)
        key = origin.key()
        if key not in seen:
            seen.add(key)
            out.append(origin)
    return out


def _cycle_reasons(graph: Graph, active_sc: list[Edge], members: set[str]) -> list[Edge]:
    seen: set[tuple] = set()
    out: list[Edge] = []
    for e in active_sc:  # original insertion order (matches gold convention)
        if e.source in members and e.target in members:
            origin = graph.origin_of(e)
            key = origin.key()
            if key not in seen:
                seen.add(key)
                out.append(origin)
    return out


def _apply_events(graph: Graph, cid: str, events: list[Edge]):
    """Chronological application of state-changing events to one clause."""
    clause = graph.clauses[cid]
    repealed = False
    state = "valid"
    amendments: list[Edge] = []
    for e in events:
        if e.relation_type == "repeal":
            repealed = True  # repeal is terminal: later amendments never revive
        elif e.relation_type == "amend":
            amendments.append(e)
            if not repealed:
                state = "amended"
        elif e.relation_type == "supersede":
            if not repealed:
                state = "superseded"
    if repealed:
        return "repealed", list(events), clause.text, []
    if state == "amended":
        chain = [{"date": clause.date, "text": clause.text, "source": cid}]
        last_text = clause.text
        for e in amendments:
            if e.new_text is not None:
                last_text = e.new_text
            chain.append({"date": e.effective_date, "text": last_text, "source": e.source})
        reasons = [e for e in events if e.relation_type in ("amend", "supersede")]
        return "amended", reasons, last_text, chain
    if state == "superseded":
        return "superseded", list(events), clause.text, []
    return "valid", [], clause.text, []


def _make_status(graph: Graph, cid: str, state: str, reason_edges: list[Edge],
                 current_text: str, version_chain: list[dict]) -> Status:
    reasons = _dedup_origins(graph, reason_edges)
    status = Status(
        state=state,
        reason_edges=reasons,
        current_text=current_text,
        version_chain=version_chain,
        confidence=min((e.confidence for e in reasons), default=1.0),
    )
    status.explanation_text = explainer.explain(status, graph, clause_id=cid)["explanation_text"]
    return status


def _unknown_status(graph: Graph, cid: str, origin_reasons: list[Edge]) -> Status:
    status = Status(
        state="unknown",
        reason_edges=origin_reasons,
        current_text=graph.clauses[cid].text,
        confidence=min((e.confidence for e in origin_reasons), default=1.0),
    )
    status.explanation_text = explainer.explain(status, graph, clause_id=cid)["explanation_text"]
    return status


def _status_signature(status: Status) -> tuple:
    return (status.state, status.current_text,
            tuple(e.key() for e in status.reason_edges))


# ---------------------------------------------------------------------------
# Forward Chaining (main method)
# ---------------------------------------------------------------------------
def forward_chain(graph: Graph, as_of: str | None = None,
                  allow_revival: bool = False) -> dict[str, Status]:
    incoming, exceptions, active_sc = _prepare(graph, as_of)
    statuses: dict[str, Status] = {}

    # 1) cycles / same-date mutual repeal -> unknown (S8, S10)
    adj: dict[str, list[str]] = {cid: [] for cid in graph.clauses}
    for e in active_sc:
        adj[e.source].append(e.target)
    cycle_members: set[str] = set()
    for comp in strongly_connected_components(list(graph.clauses), adj):
        if len(comp) > 1 or (comp and comp[0] in adj[comp[0]]):
            members = set(comp)
            cycle_members |= members
            reasons = _cycle_reasons(graph, active_sc, members)
            for cid in comp:
                statuses[cid] = _unknown_status(graph, cid, reasons)

    # 2) propagate unknown to clauses affected by an unknown source
    unknown = set(cycle_members)
    changed = True
    while changed:
        changed = False
        for e in active_sc:
            if e.source in unknown and e.target not in unknown:
                unknown.add(e.target)
                changed = True
    for cid in unknown - cycle_members:
        reasons = _dedup_origins(graph, [e for e in incoming[cid] if e.source in unknown])
        statuses[cid] = _unknown_status(graph, cid, reasons)

    # 3) base temporal application for every remaining clause
    for cid in graph.clauses:
        if cid in unknown:
            continue
        state, reasons, text, chain = _apply_events(graph, cid, incoming[cid])
        statuses[cid] = _make_status(graph, cid, state, reasons, text, chain)

    # 4) optional revival (S4 with allow_revival=True): recompute to fixed point
    if allow_revival:
        for _ in range(len(graph.clauses) + 1):
            changed = False
            for cid in graph.clauses:
                if cid in unknown:
                    continue
                repeals = [e for e in incoming[cid] if e.relation_type == "repeal"]
                drop = bool(repeals) and all(
                    (src := statuses.get(e.source)) is not None and src.state == "repealed"
                    for e in repeals
                )
                events = [e for e in incoming[cid]
                          if not (drop and e.relation_type == "repeal")]
                state, reasons, text, chain = _apply_events(graph, cid, events)
                new = _make_status(graph, cid, state, reasons, text, chain)
                if _status_signature(new) != _status_signature(statuses[cid]):
                    statuses[cid] = new
                    changed = True
            if not changed:
                break

    # 5) tabsera cascade (S6) to fixed point, with exception exemption
    children = graph.children_map()
    cascaded: set[str] = set()
    changed = True
    while changed:
        changed = False
        for parent_id, kids in children.items():
            parent_status = statuses.get(parent_id)
            if parent_status is None or parent_status.state != "repealed":
                continue
            for cid in kids:
                if cid in cascaded or cid in unknown:
                    continue
                if statuses[cid].state in ("repealed", "unknown"):
                    continue
                clause = graph.clauses[cid]
                exc = exceptions.get(cid, [])
                if exc:
                    statuses[cid] = _make_status(
                        graph, cid, "valid",
                        parent_status.reason_edges + exc, clause.text, [])
                else:
                    statuses[cid] = _make_status(
                        graph, cid, "repealed",
                        parent_status.reason_edges, clause.text, [])
                cascaded.add(cid)
                changed = True
    return statuses


# ---------------------------------------------------------------------------
# Backward Chaining (goal-driven, memoized, with ProofTree)
# ---------------------------------------------------------------------------
def backward_chain(graph: Graph, as_of: str | None = None,
                   allow_revival: bool = False) -> tuple[dict[str, Status], dict[str, ProofTree]]:
    incoming, exceptions, active_sc = _prepare(graph, as_of)
    memo: dict[str, Status] = {}
    proofs: dict[str, ProofTree] = {}
    path: list[str] = []
    path_set: set[str] = set()

    def resolve(cid: str) -> Status:
        if cid in memo:
            return memo[cid]
        if cid in path_set:
            # active-path cycle: mark every member unknown (S8 / S10)
            members = set(path[path.index(cid):])
            reasons = _cycle_reasons(graph, active_sc, members)
            for m in members:
                memo[m] = _unknown_status(graph, m, reasons)
                proofs[m] = ProofTree(m, "unknown", "cycle", list(reasons), [])
            return memo[cid]
        path.append(cid)
        path_set.add(cid)
        try:
            child_trees: list[ProofTree] = []
            for e in incoming[cid]:
                resolve(e.source)
                if e.source != cid and e.source in proofs:
                    child_trees.append(proofs[e.source])
            if cid in memo:  # marked by a cycle detected deeper in the recursion
                return memo[cid]

            unknown_edges = [e for e in incoming[cid]
                             if e.source in memo and memo[e.source].state == "unknown"]
            if unknown_edges:
                status = _unknown_status(graph, cid, _dedup_origins(graph, unknown_edges))
                memo[cid] = status
                proofs[cid] = ProofTree(cid, "unknown", "unknown_source",
                                        list(status.reason_edges), child_trees)
                return status

            state, reasons, text, chain = _apply_events(graph, cid, incoming[cid])
            rule = {"valid": "default_valid", "repealed": "repeal",
                    "amended": "amend", "superseded": "supersede"}[state]

            if allow_revival and state == "repealed":
                repeals = [e for e in incoming[cid] if e.relation_type == "repeal"]
                if repeals and all(
                    (src := memo.get(e.source)) is not None and src.state == "repealed"
                    for e in repeals
                ):
                    events = [e for e in incoming[cid] if e.relation_type != "repeal"]
                    state, reasons, text, chain = _apply_events(graph, cid, events)
                    rule = "revival"

            status = _make_status(graph, cid, state, reasons, text, chain)

            parent_id = graph.clauses[cid].parent_clause_id
            if (parent_id and parent_id in graph.clauses
                    and state not in ("repealed", "unknown")):
                parent_status = resolve(parent_id)
                if cid in memo:  # parent recursion hit a cycle involving this clause
                    return memo[cid]
                if parent_status.state == "repealed":
                    clause = graph.clauses[cid]
                    exc = exceptions.get(cid, [])
                    if exc:
                        status = _make_status(graph, cid, "valid",
                                              parent_status.reason_edges + exc,
                                              clause.text, [])
                        rule = "exception"
                    else:
                        status = _make_status(graph, cid, "repealed",
                                              parent_status.reason_edges,
                                              clause.text, [])
                        rule = "cascade"
                    if parent_id in proofs:
                        child_trees.append(proofs[parent_id])

            memo[cid] = status
            proofs[cid] = ProofTree(cid, status.state, rule,
                                    list(status.reason_edges), child_trees)
            return status
        finally:
            path.pop()
            path_set.discard(cid)

    for cid in graph.clauses:
        resolve(cid)
    return memo, proofs


# ---------------------------------------------------------------------------
# Greedy baseline (newest effective date wins; intentionally naive)
# ---------------------------------------------------------------------------
def greedy(graph: Graph, as_of: str | None = None,
           allow_revival: bool = False) -> dict[str, Status]:
    """Baseline: only the newest incoming state-changing edge decides the state.

    No cycle handling, no tabsera cascade, no revival logic — this is the
    comparison baseline for E4/E5, not a semantically complete method.
    """
    incoming, _, _ = _prepare(graph, as_of)
    statuses: dict[str, Status] = {}
    for cid, events in incoming.items():
        clause = graph.clauses[cid]
        if not events:
            statuses[cid] = _make_status(graph, cid, "valid", [], clause.text, [])
            continue
        e = events[-1]  # chronologically sorted; newest wins (stable on ties)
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


# ---------------------------------------------------------------------------
# Unified entry point (SPEC section 5 contract)
# ---------------------------------------------------------------------------
def infer(subgraph: Graph, method: str = "forward", as_of: str | None = None,
          allow_revival: bool = config.ALLOW_REVIVAL_DEFAULT) -> dict[str, Status]:
    if method in ("forward", "forward_chaining"):
        return forward_chain(subgraph, as_of=as_of, allow_revival=allow_revival)
    if method in ("backward", "backward_chaining"):
        statuses, _ = backward_chain(subgraph, as_of=as_of, allow_revival=allow_revival)
        return statuses
    if method == "greedy":
        return greedy(subgraph, as_of=as_of, allow_revival=allow_revival)
    if method == "csp":
        from inference.optional.csp import csp_infer
        return csp_infer(subgraph, as_of=as_of, allow_revival=allow_revival)
    if method == "astar":
        from inference.optional.astar import astar_infer
        return astar_infer(subgraph, as_of=as_of, allow_revival=allow_revival)
    raise ValueError(f"روش استنتاج نامعتبر است: «{method}» "
                     f"(مجاز: forward، backward، greedy، csp، astar)")