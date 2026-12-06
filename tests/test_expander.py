"""M7 unit tests: graph expansion strategies, safety rule, budget, as_of."""
import pytest

from graph.expander import Expander, expand
from graph.ref_graph import Graph
from tests.data_utils import make_clause, make_edge

A, B, C, D, E, F = "a_c01", "b_c01", "c_c01", "d_c01", "e_c01", "f_c01"


def crafted_graph() -> Graph:
    """Reverse chain C->B->A (repeals) + forward tree A->{D,F}, D->E."""
    clauses = [
        make_clause(A, "a", date="1400/01/01"),
        make_clause(B, "b", date="1400/06/01"),
        make_clause(C, "c", date="1401/01/01"),
        make_clause(D, "d", date="1400/01/01"),
        make_clause(E, "e", date="1400/02/01"),
        make_clause(F, "f", date="1400/01/01"),
    ]
    edges = [
        make_edge(B, A, "repeal", "1400/06/01"),
        make_edge(C, B, "repeal", "1401/01/01"),
        make_edge(A, D, "amend", "1400/01/01", scope="partial", new_text="متن جدید"),
        make_edge(D, E, "amend", "1400/02/01", scope="partial", new_text="متن جدیدتر"),
        make_edge(A, F, "supplement", "1400/01/01", scope="partial", confidence=0.5),
    ]
    # D confidence 1.0 (default) vs F 0.5 for best-first ordering tests.
    graph = Graph()
    graph.add_document(clauses, edges)
    return graph


@pytest.fixture(scope="module")
def graph():
    return crafted_graph()


@pytest.fixture(scope="module")
def expander(graph):
    return Expander(graph)


class TestSafetyRule:
    def test_none_still_full_reverse_closure(self, expander):
        nodes, metrics = expander.expand([A], "none")
        assert nodes == {A, B, C}
        assert metrics["display_count"] == 0
        assert metrics["safety_count"] == 2

    def test_budget_never_prunes_safety(self, expander):
        nodes, metrics = expander.expand([A], "bfs", node_budget=0)
        assert {A, B, C} <= nodes
        assert metrics["budget_pruned"] is True
        assert metrics["display_count"] == 0

    def test_transitive_reverse_chain(self, expander):
        nodes, _ = expander.expand([A], "none")
        assert C in nodes  # C repeals B which repeals A


class TestStrategies:
    def test_one_hop_forward_neighbors_only(self, expander):
        nodes, _ = expander.expand([A], "one_hop")
        assert nodes == {A, B, C, D, F}
        assert E not in nodes

    @pytest.mark.parametrize("strategy", ["bfs", "dfs", "bidirectional", "best_first"])
    def test_full_strategies_reach_everything(self, expander, strategy):
        nodes, metrics = expander.expand([A], strategy)
        assert nodes == {A, B, C, D, E, F}
        assert metrics["visited_count"] == 6

    def test_best_first_prefers_high_confidence(self, expander):
        nodes, metrics = expander.expand([A], "best_first", node_budget=1)
        assert D in nodes and F not in nodes  # conf 1.0 beats 0.5
        assert metrics["budget_pruned"] is True

    def test_bfs_budget_prunes_display_only(self, expander):
        nodes, metrics = expander.expand([A], "bfs", node_budget=1)
        assert nodes == {A, B, C, D}
        assert metrics["display_count"] == 1

    def test_unknown_strategy_persian_error(self, expander):
        with pytest.raises(ValueError, match="راهبرد گسترش نامعتبر"):
            expander.expand([A], "teleport")

    @pytest.mark.parametrize("budget", [-1, 1.5])
    def test_invalid_budget_persian_error(self, expander, budget):
        with pytest.raises(ValueError, match="بودجه"):
            expander.expand([A], "bfs", node_budget=budget)


class TestAsOf:
    def test_future_repeal_excluded(self, expander):
        nodes, _ = expander.expand([A], "none", as_of="1400/07/01")
        assert nodes == {A, B}  # C->B effective 1401/01/01 is inactive

    def test_as_of_none_disables_filtering(self, expander):
        nodes, _ = expander.expand([A], "none", as_of=None)
        assert C in nodes

    def test_future_effective_date_edge_inactive(self):
        graph = Graph()
        graph.add_document(
            [make_clause(A, "a", date="1400/01/01"),
             make_clause(B, "b", date="1400/06/01")],
            [make_edge(B, A, "repeal", "1400/06/01", effective_date="1405/06/01")],
        )
        nodes, _ = Expander(graph).expand([A], "bfs", as_of="1404/09/30")
        assert nodes == {A}
        nodes, _ = Expander(graph).expand([A], "bfs", as_of="1405/06/01")
        assert nodes == {A, B}


class TestRobustness:
    def test_cycle_terminates(self):
        graph = Graph()
        graph.add_document(
            [make_clause("x_c01", "x"), make_clause("y_c01", "y")],
            [make_edge("x_c01", "y_c01", "repeal", "1400/01/01"),
             make_edge("y_c01", "x_c01", "repeal", "1400/01/01")],
        )
        for strategy in ("bfs", "dfs", "bidirectional", "best_first"):
            nodes, _ = Expander(graph).expand(["x_c01"], strategy)
            assert nodes == {"x_c01", "y_c01"}

    def test_unknown_seed_ignored(self, expander):
        nodes, metrics = expander.expand(["ghost_c01"], "bfs")
        assert nodes == set() and metrics["visited_count"] == 0

    def test_empty_seeds(self, expander):
        nodes, metrics = expander.expand([], "best_first")
        assert nodes == set() and metrics["visited_count"] == 0

    def test_duplicate_seeds_deduplicated(self, expander):
        nodes, _ = expander.expand([A, A], "none")
        assert nodes == {A, B, C}

    def test_metrics_shape(self, expander):
        nodes, metrics = expander.expand([A], "dfs")
        assert metrics["visited_count"] == len(nodes)
        assert metrics["elapsed_ms"] >= 0.0
        assert metrics["strategy"] == "dfs"
        assert set(metrics) == {"visited_count", "elapsed_ms", "strategy",
                                "safety_count", "display_count", "budget_pruned"}


class TestModuleContract:
    def test_expand_with_explicit_graph(self, graph):
        nodes, metrics = expand([A], "one_hop", graph=graph)
        assert nodes == {A, B, C, D, F}

    def test_expand_default_graph_small_dataset(self):
        nodes, _ = expand(["doc_00001_c01"], "none")
        assert "doc_00002_c01" in nodes  # its repealer, via safety closure

    def test_expand_spec_signature_positional(self, graph):
        nodes, metrics = expand([A], "bfs", None, None, graph)
        assert nodes == {A, B, C, D, E, F}