"""M15: unit tests for hand-written A* chain search and the astar_infer competitor."""
from __future__ import annotations

import pytest

import config
from graph.ref_graph import Graph
from inference.engine import forward_chain, infer
from inference.optional.astar import astar_chain, astar_infer, edge_cost
from tests.data_utils import load_dataset, make_clause, make_edge


def _graph(clauses: list[dict], edges: list[dict]) -> Graph:
    g = Graph()
    g.add_document(clauses, edges)
    return g


def _chain_graph() -> Graph:
    return _graph(
        [make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01"),
         make_clause("c", "d3", date="1403/01/01")],
        [make_edge("a", "b", "supersede", "1402/01/01"),
         make_edge("b", "c", "repeal", "1403/01/01")])


class TestEdgeCost:
    def test_full_confidence_costs_one(self):
        e = make_edge("a", "b", "repeal", "1402/01/01", confidence=1.0)
        from schema import Edge
        assert edge_cost(Edge(**e)) == 1.0

    def test_low_confidence_costs_more(self):
        from schema import Edge
        e = Edge(**make_edge("a", "b", "repeal", "1402/01/01", confidence=0.5))
        assert edge_cost(e) == 1.0 + 0.5 * config.ASTAR_CONFIDENCE_PENALTY
        assert edge_cost(e) > 1.0


class TestAstarChain:
    def test_two_hop_chain_path_and_cost(self):
        g = _chain_graph()
        path, cost = astar_chain(g, "a", "c")
        assert [(e.source, e.target) for e in path] == [("a", "b"), ("b", "c")]
        assert cost == pytest.approx(sum(edge_cost(e) for e in path))
        assert cost == pytest.approx(2.0)

    def test_start_equals_goal(self):
        assert astar_chain(_chain_graph(), "a", "a") == ([], 0.0)

    def test_unreachable_returns_none(self):
        g = _chain_graph()
        assert astar_chain(g, "c", "a") is None

    def test_unknown_nodes_return_none(self):
        g = _chain_graph()
        assert astar_chain(g, "missing", "a") is None
        assert astar_chain(g, "a", "missing") is None

    def test_future_edge_inactive(self):
        g = _graph(
            [make_clause("a", "d1"), make_clause("b", "d2", date="1405/01/01")],
            [make_edge("a", "b", "repeal", "1405/01/01",
                       effective_date="1405/06/01")])
        assert astar_chain(g, "a", "b") is None
        path, cost = astar_chain(g, "a", "b", as_of="1405/07/01")
        assert len(path) == 1 and cost == 1.0

    def test_prefers_cheaper_multi_hop_over_low_confidence_direct(self, monkeypatch):
        monkeypatch.setattr(config, "ASTAR_CONFIDENCE_PENALTY", 5.0)
        g = _graph(
            [make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01"),
             make_clause("c", "d3", date="1403/01/01")],
            [make_edge("a", "c", "repeal", "1403/01/01", confidence=0.0),
             make_edge("a", "b", "supersede", "1402/01/01"),
             make_edge("b", "c", "repeal", "1403/01/01")])
        path, cost = astar_chain(g, "a", "c")
        assert [(e.source, e.target) for e in path] == [("a", "b"), ("b", "c")]
        assert cost == pytest.approx(2.0)  # direct edge would cost 6.0

    def test_supplement_edges_not_traversable(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2")],
                   [make_edge("a", "b", "supplement", "1402/01/01")])
        assert astar_chain(g, "a", "b") is None

    def test_cycle_terminates(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2")],
                   [make_edge("a", "b", "repeal", "1401/01/01"),
                    make_edge("b", "a", "repeal", "1401/01/01")])
        path, cost = astar_chain(g, "a", "b")
        assert len(path) == 1 and cost == 1.0


class TestAstarInfer:
    def test_repeal_detected(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01")],
                   [make_edge("b", "a", "repeal", "1402/01/01")])
        assert astar_infer(g)["a"].state == "repealed"

    def test_naive_no_cascade(self):
        g = _graph(
            [make_clause("p", "d1"),
             make_clause("t", "d1", parent="p", ctype="تبصره"),
             make_clause("x", "d2", date="1402/01/01")],
            [make_edge("x", "p", "repeal", "1402/01/01")])
        statuses = astar_infer(g)
        assert statuses["p"].state == "repealed"
        assert statuses["t"].state == "valid"  # naive: cascade is ignored

    def test_naive_no_cycle_unknown(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2")],
                   [make_edge("a", "b", "repeal", "1401/01/01"),
                    make_edge("b", "a", "repeal", "1401/01/01")])
        statuses = astar_infer(g)
        assert statuses["a"].state != "unknown"
        assert statuses["b"].state != "unknown"

    def test_infer_dispatch_astar(self):
        g = _graph([make_clause("a", "d1"), make_clause("b", "d2", date="1402/01/01")],
                   [make_edge("b", "a", "repeal", "1402/01/01")])
        assert infer(g, "astar")["a"].state == "repealed"

    def test_empty_graph(self):
        assert astar_infer(Graph()) == {}

    @pytest.mark.parametrize("dataset", ["small", "medium", "manual_20"])
    def test_dataset_states_valid_and_deterministic(self, dataset):
        data = load_dataset(dataset)
        g = _graph(data["clauses"], data["edges"])
        first = astar_infer(g)
        second = astar_infer(g)
        assert set(first) == set(g.clauses)
        for cid in first:
            assert first[cid].state in config.STATUS_STATES
            assert first[cid].state == second[cid].state

    def test_small_accuracy_below_forward_but_nontrivial(self):
        data = load_dataset("small")
        g = _graph(data["clauses"], data["edges"])
        fwd = forward_chain(g)
        ast = astar_infer(g)
        acc = sum(ast[c].state == fwd[c].state for c in fwd) / len(fwd)
        assert 0.5 < acc < 1.0  # naive competitor: better than chance, not optimal