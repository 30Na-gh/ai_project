"""M15: unit tests for the hand-written CSP solver and csp_infer competitor."""
from __future__ import annotations

import pytest

import config
from eval import metrics as M
from graph.ref_graph import Graph
from inference.engine import forward_chain, infer
from inference.optional.csp import (CSP, ac3, backtracking_search, csp_infer,
                                    revise, select_mrv)
from tests.data_utils import load_dataset, make_clause, make_edge


def _graph(clauses: list[dict], edges: list[dict]) -> Graph:
    g = Graph()
    g.add_document(clauses, edges)
    return g


def _signature(status):
    return (status.state, status.current_text,
            tuple(e.key() for e in status.reason_edges),
            tuple(tuple(sorted(v.items())) for v in status.version_chain))


# ---------------------------------------------------------------------------
# Generic solver machinery (Backtracking + MRV + AC-3)
# ---------------------------------------------------------------------------
class TestGenericCSP:
    def _coloring(self) -> CSP:
        csp = CSP(["a", "b", "c"],
                  {v: ["red", "green", "blue"] for v in ("a", "b", "c")})
        neq = lambda x, y: x != y
        csp.add_constraint("a", "b", neq)
        csp.add_constraint("b", "c", neq)
        csp.add_constraint("a", "c", neq)
        return csp

    def test_backtracking_finds_valid_coloring(self):
        csp = self._coloring()
        solution = backtracking_search(csp)
        assert solution is not None
        assert len(set(solution.values())) == 3
        for (a, b), predicate in csp.constraints.items():
            assert predicate(solution[a], solution[b])

    def test_ac3_prunes_forced_chain(self):
        csp = CSP(["x", "y"], {"x": ["only"], "y": ["only", "other"]})
        csp.add_constraint("x", "y", lambda xv, yv: xv == yv)
        domains = {v: list(d) for v, d in csp.domains.items()}
        assert ac3(csp, domains)
        assert domains["y"] == ["only"]

    def test_revise_removes_unsupported(self):
        domains = {"x": ["1", "2", "3"], "y": ["2"]}
        removed = revise(domains, "x", "y", lambda xv, yv: xv == yv)
        assert removed and domains["x"] == ["2"]

    def test_unsatisfiable_returns_none(self):
        csp = CSP(["x", "y"], {"x": ["a"], "y": ["a"]})
        csp.add_constraint("x", "y", lambda xv, yv: xv != yv)
        assert backtracking_search(csp) is None

    def test_mrv_prefers_smallest_domain(self):
        csp = CSP(["big", "small", "mid"],
                  {"big": ["1", "2", "3"], "small": ["1"], "mid": ["1", "2"]})
        assert select_mrv(csp, {}, csp.domains) == "small"
        assert select_mrv(csp, {"small": "1"}, csp.domains) == "mid"

    def test_search_without_ac3_singleton_shortcut(self):
        # under-constrained: AC-3 leaves every domain intact, search must choose
        csp = CSP(["a", "b"], {"a": ["x", "y"], "b": ["x", "y"]})
        csp.add_constraint("a", "b", lambda av, bv: av != bv)
        solution = backtracking_search(csp)
        assert solution is not None and solution["a"] != solution["b"]

    def test_value_order_preference(self):
        csp = CSP(["a"], {"a": ["x", "y"]})
        solution = backtracking_search(csp, value_order={"a": {"y": 0}})
        assert solution == {"a": "y"}

    def test_empty_domain_unsatisfiable(self):
        csp = CSP(["a"], {"a": []})
        assert backtracking_search(csp) is None


# ---------------------------------------------------------------------------
# csp_infer semantics on crafted graphs
# ---------------------------------------------------------------------------
class TestCSPInferSemantics:
    def test_explicit_repeal(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01")],
                   [make_edge("b", "a", "repeal", "1402/01/01")])
        statuses = csp_infer(g)
        assert statuses["a"].state == "repealed"
        assert statuses["b"].state == "valid"

    def test_amendment_chain_current_text(self):
        g = _graph(
            [make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01"),
             make_clause("c", "d3", date="1403/01/01")],
            [make_edge("b", "a", "amend", "1402/01/01", scope="partial",
                       new_text="نسخه یک"),
             make_edge("c", "a", "amend", "1403/01/01", scope="partial",
                       new_text="نسخه دو")])
        status = csp_infer(g)["a"]
        assert status.state == "amended"
        assert status.current_text == "نسخه دو"
        assert len(status.version_chain) == 3

    def test_tabsera_cascade(self):
        g = _graph(
            [make_clause("p", "d1"),
             make_clause("t", "d1", parent="p", ctype="تبصره"),
             make_clause("x", "d2", date="1402/01/01")],
            [make_edge("x", "p", "repeal", "1402/01/01")])
        statuses = csp_infer(g)
        assert statuses["p"].state == "repealed"
        assert statuses["t"].state == "repealed"
        assert [e.key() for e in statuses["t"].reason_edges] == \
               [e.key() for e in statuses["p"].reason_edges]

    def test_exception_exempts_tabsera(self):
        g = _graph(
            [make_clause("p", "d1"),
             make_clause("t", "d1", parent="p", ctype="تبصره"),
             make_clause("x", "d2", date="1402/01/01"),
             make_clause("y", "d3", date="1402/02/01")],
            [make_edge("x", "p", "repeal", "1402/01/01"),
             make_edge("y", "t", "exception", "1402/02/01")])
        statuses = csp_infer(g)
        assert statuses["t"].state == "valid"

    def test_cycle_unknown(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2")],
                   [make_edge("a", "b", "repeal", "1401/01/01"),
                    make_edge("b", "a", "repeal", "1401/01/01")])
        statuses = csp_infer(g)
        assert statuses["a"].state == "unknown"
        assert statuses["b"].state == "unknown"

    def test_future_effective_date_inactive(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2", date="1405/01/01")],
                   [make_edge("b", "a", "repeal", "1405/01/01",
                              effective_date="1405/06/01")])
        assert csp_infer(g)["a"].state == "valid"
        assert csp_infer(g, as_of="1405/07/01")["a"].state == "repealed"

    def test_no_revival_default_and_toggle(self):
        g = _graph(
            [make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01"),
             make_clause("c", "d3", date="1403/01/01")],
            [make_edge("b", "a", "repeal", "1402/01/01"),
             make_edge("c", "b", "repeal", "1403/01/01")])
        assert csp_infer(g)["a"].state == "repealed"
        assert csp_infer(g, allow_revival=True)["a"].state == "valid"

    def test_infer_dispatch_csp(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01")],
                   [make_edge("b", "a", "repeal", "1402/01/01")])
        assert infer(g, "csp")["a"].state == "repealed"

    def test_empty_graph(self):
        assert csp_infer(Graph()) == {}


# ---------------------------------------------------------------------------
# Exact equivalence with forward chaining on every real dataset
# ---------------------------------------------------------------------------
class TestCSPForwardEquivalence:
    @pytest.mark.parametrize("dataset", ["small", "medium", "large", "manual_20"])
    @pytest.mark.parametrize("allow_revival", [False, True])
    def test_exact_match_with_forward(self, dataset, allow_revival):
        data = load_dataset(dataset)
        g = _graph(data["clauses"], data["edges"])
        fwd = forward_chain(g, allow_revival=allow_revival)
        csp = csp_infer(g, allow_revival=allow_revival)
        assert set(csp) == set(fwd)
        for cid in fwd:
            assert _signature(csp[cid]) == _signature(fwd[cid]), cid

    @pytest.mark.parametrize("dataset", ["small", "medium", "large", "manual_20"])
    def test_gold_macro_f1_one(self, dataset):
        data = load_dataset(dataset)
        g = _graph(data["clauses"], data["edges"])
        statuses = csp_infer(g)
        clause_ids = sorted(g.clauses)
        y_true = [data["gold"][cid]["state"] for cid in clause_ids]
        y_pred = [statuses[cid].state for cid in clause_ids]
        assert M.macro_f1(y_true, y_pred) == 1.0
        assert all(s.state in config.STATUS_STATES for s in statuses.values())