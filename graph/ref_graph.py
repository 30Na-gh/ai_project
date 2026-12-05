"""Hand-written reference graph (M5) — pure Python dataclass, no graph libraries.

Adjacency dicts `out_edges` / `in_edges` hold *expanded* edges: a repeal edge
targeting a `doc_id` (full-circular repeal, S2) is expanded into one edge per
clause of that circular. Every expanded edge keeps a link to its original
edge (`origin_of`) so reasoning paths cite the real source document.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import config
from schema import Clause, Edge, validate_jalali_date

# Relations that can change a clause's validity state (drive cycles / chains).
STATE_CHANGING = ("repeal", "amend", "supersede")


def strongly_connected_components(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Iterative Tarjan SCC (hand-written; safe for 10k+ nodes, no recursion)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    result: list[list[str]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work: list[tuple[str, object]] = [(root, iter(adj.get(root, ())))]
        while work:
            node, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(adj.get(w, ()))))
                    advanced = True
                    break
                if w in on_stack:
                    low[node] = min(low[node], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                result.append(comp)
    return result


@dataclass
class Graph:
    clauses: dict[str, Clause] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)  # original edges, insertion order
    out_edges: dict[str, list[Edge]] = field(default_factory=dict)
    in_edges: dict[str, list[Edge]] = field(default_factory=dict)
    doc_clauses: dict[str, list[str]] = field(default_factory=dict)
    expanded_edges: list[Edge] = field(default_factory=list)
    _origin_by_id: dict[int, Edge] = field(default_factory=dict)
    _order_by_id: dict[int, int] = field(default_factory=dict)
    _dangling: list[tuple[Edge, str]] = field(default_factory=list)

    # -- construction --------------------------------------------------------
    @classmethod
    def load(cls, clauses_path: Path | str, edges_path: Path | str) -> "Graph":
        with open(clauses_path, encoding="utf-8") as fh:
            clause_rows = json.load(fh)
        with open(edges_path, encoding="utf-8") as fh:
            edge_rows = json.load(fh)
        graph = cls()
        graph.add_document([Clause(**row) for row in clause_rows],
                           [Edge(**row) for row in edge_rows])
        return graph

    @classmethod
    def from_dataset(cls, name: str) -> "Graph":
        directory = config.DATASET_DIRS[name]
        return cls.load(directory / config.CLAUSES_FILE, directory / config.EDGES_FILE)

    def save(self, clauses_path: Path | str, edges_path: Path | str) -> None:
        with open(clauses_path, "w", encoding="utf-8") as fh:
            json.dump([c.model_dump(mode="json") for c in self.clauses.values()],
                      fh, ensure_ascii=False, indent=1)
        with open(edges_path, "w", encoding="utf-8") as fh:
            json.dump([e.model_dump(mode="json") for e in self.edges],
                      fh, ensure_ascii=False, indent=1)

    # -- incremental mutation ------------------------------------------------
    def add_document(self, clauses: list, edges: list | None = None) -> list[str]:
        """Add clauses (Clause models or dicts) and optional edges; re-index."""
        added: list[str] = []
        for row in clauses:
            clause = row if isinstance(row, Clause) else Clause(**row)
            self.clauses[clause.clause_id] = clause
            added.append(clause.clause_id)
        for row in edges or []:
            self.edges.append(row if isinstance(row, Edge) else Edge(**row))
        self._rebuild()
        return added

    def remove_document(self, doc_id: str) -> list[str]:
        """Remove a circular's clauses and all edges sourced from / targeting it."""
        removed = [cid for cid, c in self.clauses.items() if c.doc_id == doc_id]
        removed_set = set(removed)
        for cid in removed:
            del self.clauses[cid]
        self.edges = [
            e for e in self.edges
            if e.source not in removed_set
            and e.target != doc_id and e.target not in removed_set
        ]
        self._rebuild()
        return removed

    def _rebuild(self) -> None:
        self.doc_clauses = {}
        for cid, clause in self.clauses.items():
            self.doc_clauses.setdefault(clause.doc_id, []).append(cid)
        self.out_edges = {cid: [] for cid in self.clauses}
        self.in_edges = {cid: [] for cid in self.clauses}
        self.expanded_edges = []
        self._origin_by_id = {}
        self._order_by_id = {}
        self._dangling = []
        for order, edge in enumerate(self.edges):
            self._order_by_id[id(edge)] = order
            if edge.source not in self.clauses:
                self._dangling.append((edge, "مبدأ یافت نشد"))
                continue
            if edge.target in self.clauses:
                targets = [edge.target]
            elif edge.target in self.doc_clauses:
                targets = self.doc_clauses[edge.target]
            else:
                self._dangling.append((edge, "هدف یافت نشد"))
                continue
            for target in targets:
                expanded = edge if target == edge.target else edge.model_copy(update={"target": target})
                self._origin_by_id[id(expanded)] = edge
                self.out_edges[edge.source].append(expanded)
                self.in_edges[target].append(expanded)
                self.expanded_edges.append(expanded)

    # -- edge provenance ------------------------------------------------------
    def origin_of(self, edge: Edge) -> Edge:
        """Original (possibly doc-level) edge behind an expanded edge."""
        return self._origin_by_id.get(id(edge), edge)

    def origin_index(self, edge: Edge) -> int:
        return self._order_by_id.get(id(self.origin_of(edge)), 0)

    def children_map(self) -> dict[str, list[str]]:
        children: dict[str, list[str]] = {}
        for cid, clause in self.clauses.items():
            if clause.parent_clause_id and clause.parent_clause_id in self.clauses:
                children.setdefault(clause.parent_clause_id, []).append(cid)
        return children

    # -- health & stats --------------------------------------------------------
    def _state_changing_adj(self) -> dict[str, list[str]]:
        adj: dict[str, list[str]] = {cid: [] for cid in self.clauses}
        for e in self.expanded_edges:
            if e.relation_type in STATE_CHANGING:
                adj[e.source].append(e.target)
        return adj

    def find_cycles(self) -> list[list[str]]:
        """Clause-id groups forming cycles over state-changing edges (S10)."""
        adj = self._state_changing_adj()
        cycles = []
        for comp in strongly_connected_components(list(self.clauses), adj):
            if len(comp) > 1 or (comp and comp[0] in adj[comp[0]]):
                cycles.append(sorted(comp))
        return cycles

    def validate_health(self) -> dict:
        """Report dangling edges (S9), cycles (S10) and invalid Jalali dates."""
        invalid_dates: list[dict] = []
        for cid, clause in self.clauses.items():
            try:
                validate_jalali_date(clause.date)
            except ValueError as exc:
                invalid_dates.append({"kind": "clause", "id": cid,
                                      "field": "date", "value": clause.date,
                                      "error": str(exc)})
        for i, edge in enumerate(self.edges):
            for fname in ("date", "effective_date"):
                value = getattr(edge, fname)
                if value is None:
                    continue
                try:
                    validate_jalali_date(value)
                except ValueError as exc:
                    invalid_dates.append({"kind": "edge", "id": i,
                                          "field": fname, "value": value,
                                          "error": str(exc)})
        dangling = [{"edge": e.model_dump(mode="json"), "reason": reason}
                    for e, reason in self._dangling]
        cycles = self.find_cycles()
        return {
            "ok": not dangling and not cycles and not invalid_dates,
            "dangling_edges": dangling,
            "cycles": cycles,
            "invalid_dates": invalid_dates,
        }

    def stats(self) -> dict:
        """Node/edge counts, relation distribution, max/average chain length.

        Chain length = number of edges on the longest simple state-changing
        reference chain (SCC-condensation DAG; a cycle contributes its member
        count as internal chain nodes).
        """
        adj = self._state_changing_adj()
        comps = strongly_connected_components(list(self.clauses), adj)
        comp_of: dict[str, int] = {}
        for i, comp in enumerate(comps):
            for cid in comp:
                comp_of[cid] = i
        cyclic = [len(c) > 1 or (c and c[0] in adj[c[0]]) for c in comps]
        weight = [len(c) if cyclic[i] else 1 for i, c in enumerate(comps)]
        succ: list[set[int]] = [set() for _ in comps]
        indeg = [0] * len(comps)
        for src, targets in adj.items():
            for tgt in targets:
                a, b = comp_of[src], comp_of[tgt]
                if a != b and b not in succ[a]:
                    succ[a].add(b)
                    indeg[b] += 1
        # Kahn topological order over the condensation DAG, then longest-path DP.
        queue = [i for i in range(len(comps)) if indeg[i] == 0]
        topo: list[int] = []
        while queue:
            node = queue.pop()
            topo.append(node)
            for nxt in succ[node]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
        dp = list(weight)
        for node in reversed(topo):
            for nxt in succ[node]:
                dp[node] = max(dp[node], weight[node] + dp[nxt])
        per_clause = {cid: dp[comp_of[cid]] - 1 for cid in self.clauses}
        distribution = {rel: 0 for rel in config.RELATION_TYPES}
        for e in self.edges:
            distribution[e.relation_type] += 1
        lengths = list(per_clause.values())
        return {
            "node_count": len(self.clauses),
            "edge_count": len(self.edges),
            "expanded_edge_count": len(self.expanded_edges),
            "dangling_edge_count": len(self._dangling),
            "doc_count": len(self.doc_clauses),
            "relation_distribution": distribution,
            "max_chain_length": max(lengths, default=0),
            "avg_chain_length": (sum(lengths) / len(lengths)) if lengths else 0.0,
        }