"""M15: hand-written CSP solver (Backtracking + MRV + AC-3), an M8 competitor.

Status inference is encoded as a binary constraint satisfaction problem:
  * variables   = clause ids
  * domains     = candidate validity states
  * constraints = tabsera cascade / exception rules (S6)

Temporal base states (S1-S3, S5, S7, S11), cycle / same-date conflict
detection (S8/S10) and the optional revival fixed point (S4) are shared
preprocessing with the forward-chaining engine; the final state assignment
is produced by AC-3 arc consistency followed by MRV-ordered backtracking
with forward checking. Results match forward chaining exactly.
"""
from __future__ import annotations

from collections import deque
from typing import Callable

import config
from graph.ref_graph import Graph, strongly_connected_components
from inference.engine import (_apply_events, _cycle_reasons, _dedup_origins,
                              _make_status, _prepare, _status_signature,
                              _unknown_status)
from schema import Edge, Status


class CSP:
    """Binary CSP with ordered domains and symmetric binary constraints."""

    def __init__(self, variables: list[str], domains: dict[str, list[str]]):
        self.variables = list(variables)
        self.domains = {v: list(domains[v]) for v in self.variables}
        self.constraints: dict[tuple[str, str], Callable[[str, str], bool]] = {}
        self.neighbors: dict[str, set[str]] = {v: set() for v in self.variables}

    def add_constraint(self, a: str, b: str,
                       predicate: Callable[[str, str], bool]) -> None:
        self.constraints[(a, b)] = predicate
        self.constraints[(b, a)] = lambda y, x: predicate(x, y)
        self.neighbors[a].add(b)
        self.neighbors[b].add(a)


def revise(domains: dict[str, list[str]], xi: str, xj: str,
           predicate: Callable[[str, str], bool]) -> bool:
    """Remove values of xi without support in xj; True if anything removed."""
    removed = False
    for x in list(domains[xi]):
        if not any(predicate(x, y) for y in domains[xj]):
            domains[xi].remove(x)
            removed = True
    return removed


def ac3(csp: CSP, domains: dict[str, list[str]],
        arcs: list[tuple[str, str]] | None = None) -> bool:
    """AC-3 arc consistency; False if any domain is wiped out."""
    queue = deque(arcs if arcs is not None else list(csp.constraints))
    while queue:
        xi, xj = queue.popleft()
        predicate = csp.constraints.get((xi, xj))
        if predicate is None:
            continue
        if revise(domains, xi, xj, predicate):
            if not domains[xi]:
                return False
            for xk in csp.neighbors[xi]:
                if xk != xj:
                    queue.append((xk, xi))
    return True


def select_mrv(csp: CSP, assignment: dict[str, str],
               domains: dict[str, list[str]]) -> str:
    """Minimum-remaining-values variable; ties: higher degree, then id."""
    unassigned = [v for v in csp.variables if v not in assignment]
    return min(unassigned,
               key=lambda v: (len(domains[v]), -len(csp.neighbors[v]), v))


def backtracking_search(csp: CSP,
                        value_order: dict[str, dict[str, int]] | None = None
                        ) -> dict[str, str] | None:
    """AC-3, then MRV backtracking with forward checking (None if unsat)."""
    domains = {v: list(vs) for v, vs in csp.domains.items()}
    if not ac3(csp, domains):
        return None
    assignment: dict[str, str] = {}
    # arc-consistent singleton domains are forced: assign them without search
    for v in csp.variables:
        if len(domains[v]) == 1:
            assignment[v] = domains[v][0]

    def consistent(var: str, value: str) -> bool:
        for other, assigned in assignment.items():
            predicate = csp.constraints.get((var, other))
            if predicate is not None and not predicate(value, assigned):
                return False
        return True

    def search(assignment: dict[str, str],
               domains: dict[str, list[str]]) -> dict[str, str] | None:
        if len(assignment) == len(csp.variables):
            return dict(assignment)
        var = select_mrv(csp, assignment, domains)
        values = list(domains[var])
        if value_order and var in value_order:
            preferred = value_order[var]
            values.sort(key=lambda x: preferred.get(x, len(preferred)))
        for value in values:
            if not consistent(var, value):
                continue
            assignment[var] = value
            saved = {n: list(domains[n]) for n in csp.neighbors[var]
                     if n not in assignment}
            domains[var] = [value]
            ok = True
            for n in saved:  # forward checking
                predicate = csp.constraints.get((n, var))
                if predicate is not None and revise(domains, n, var, predicate):
                    if not domains[n]:
                        ok = False
                        break
            if ok:
                result = search(assignment, domains)
                if result is not None:
                    return result
            del assignment[var]
            domains[var] = values
            for n, saved_domain in saved.items():
                domains[n] = saved_domain
        return None

    return search(assignment, domains)


def _cascade_predicate(base_state: str, forced: str) -> Callable[[str, str], bool]:
    def predicate(parent_value: str, child_value: str) -> bool:
        if parent_value == "repealed":
            return child_value == forced
        return child_value == base_state
    return predicate


def csp_infer(graph: Graph, as_of: str | None = None,
              allow_revival: bool = config.ALLOW_REVIVAL_DEFAULT) -> dict[str, Status]:
    """CSP competitor of M8: same semantics as forward chaining (exact match)."""
    incoming, exceptions, active_sc = _prepare(graph, as_of)

    # 1) cycles / same-date mutual repeal -> unknown (S8/S10) + unknown closure
    adj: dict[str, list[str]] = {cid: [] for cid in graph.clauses}
    for e in active_sc:
        adj[e.source].append(e.target)
    cycle_members: set[str] = set()
    cycle_reasons: dict[str, list[Edge]] = {}
    for comp in strongly_connected_components(list(graph.clauses), adj):
        if len(comp) > 1 or (comp and comp[0] in adj[comp[0]]):
            members = set(comp)
            cycle_members |= members
            reasons = _cycle_reasons(graph, active_sc, members)
            for cid in comp:
                cycle_reasons[cid] = reasons
    unknown = set(cycle_members)
    changed = True
    while changed:
        changed = False
        for e in active_sc:
            if e.source in unknown and e.target not in unknown:
                unknown.add(e.target)
                changed = True

    # 2) temporal base states (+ optional revival fixed point, S4)
    base: dict[str, tuple] = {}
    for cid in graph.clauses:
        if cid not in unknown:
            base[cid] = _apply_events(graph, cid, incoming[cid])
    if allow_revival:
        tmp: dict[str, Status] = {}
        for cid in graph.clauses:
            if cid in cycle_members:
                tmp[cid] = _unknown_status(graph, cid, cycle_reasons[cid])
            elif cid in unknown:
                reasons = _dedup_origins(
                    graph, [e for e in incoming[cid] if e.source in unknown])
                tmp[cid] = _unknown_status(graph, cid, reasons)
            else:
                tmp[cid] = _make_status(graph, cid, *base[cid])
        for _ in range(len(graph.clauses) + 1):
            changed = False
            for cid in graph.clauses:
                if cid in unknown:
                    continue
                repeals = [e for e in incoming[cid] if e.relation_type == "repeal"]
                drop = bool(repeals) and all(
                    (src := tmp.get(e.source)) is not None and src.state == "repealed"
                    for e in repeals
                )
                events = [e for e in incoming[cid]
                          if not (drop and e.relation_type == "repeal")]
                new_base = _apply_events(graph, cid, events)
                new = _make_status(graph, cid, *new_base)
                if _status_signature(new) != _status_signature(tmp[cid]):
                    tmp[cid] = new
                    base[cid] = new_base
                    changed = True
            if not changed:
                break

    # 3) CSP encoding: cascade-eligible tabsera children get multi-value domains
    children = graph.children_map()
    cascade_forced: dict[str, str] = {}
    domains: dict[str, list[str]] = {}
    for cid in graph.clauses:
        domains[cid] = ["unknown"] if cid in unknown else [base[cid][0]]
    for parent_id, kids in children.items():
        for cid in kids:
            if cid in unknown:
                continue
            b = base[cid][0]
            if b in ("repealed", "unknown"):
                continue
            forced = "valid" if exceptions.get(cid) else "repealed"
            cascade_forced[cid] = forced
            if forced != b:
                domains[cid] = [b, forced]
    csp = CSP(list(graph.clauses), domains)
    for parent_id, kids in children.items():
        for cid in kids:
            if cid in cascade_forced:
                csp.add_constraint(parent_id, cid,
                                   _cascade_predicate(base[cid][0],
                                                      cascade_forced[cid]))

    # 4) solve (prefer the base state when a domain offers a choice)
    value_order = {cid: {base[cid][0]: 0} for cid in base}
    assignment = backtracking_search(csp, value_order)
    if assignment is None:
        raise ValueError("مسئله CSP وضعیت‌ها جواب ندارد؛ گراف ارجاع ناسازگار است.")

    # 5) build Status objects with the gold reason/text conventions
    final: dict[str, Status] = {}

    def build(cid: str) -> Status:
        if cid in final:
            return final[cid]
        if cid in unknown:
            if cid in cycle_members:
                status = _unknown_status(graph, cid, cycle_reasons[cid])
            else:
                reasons = _dedup_origins(
                    graph, [e for e in incoming[cid] if e.source in unknown])
                status = _unknown_status(graph, cid, reasons)
        elif cid in cascade_forced:
            parent_id = graph.clauses[cid].parent_clause_id
            if parent_id and assignment.get(parent_id) == "repealed":
                parent_status = build(parent_id)
                clause = graph.clauses[cid]
                exc = exceptions.get(cid, [])
                if exc:
                    status = _make_status(graph, cid, "valid",
                                          parent_status.reason_edges + exc,
                                          clause.text, [])
                else:
                    status = _make_status(graph, cid, "repealed",
                                          parent_status.reason_edges,
                                          clause.text, [])
            else:
                status = _make_status(graph, cid, *base[cid])
        else:
            status = _make_status(graph, cid, *base[cid])
        final[cid] = status
        return status

    for cid in graph.clauses:
        build(cid)
    return final