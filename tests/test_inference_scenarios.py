"""Parameterized S1-S14 suite on M8: exact Gold match + Macro-F1 = 1.0.

Covers every scenario tag on every dataset for BOTH Forward and Backward
Chaining, plus full-dataset agreement and forward/backward equivalence.
"""
from __future__ import annotations

import pytest

import config
from graph.ref_graph import Graph
from inference.engine import infer
from schema import Edge
from tests.data_utils import load_dataset

DATASETS = ["small", "medium", "large", "manual_20"]
METHODS = ["forward", "backward"]


@pytest.fixture(scope="session")
def graphs() -> dict[str, Graph]:
    return {name: Graph.from_dataset(name) for name in DATASETS}


@pytest.fixture(scope="session")
def inferred(graphs) -> dict[tuple[str, str], dict]:
    return {(name, method): infer(graphs[name], method)
            for name in DATASETS for method in METHODS}


def macro_f1(gold_states: list[str], pred_states: list[str]) -> float:
    """Hand-written macro F1 (pure Python, no ML libraries)."""
    labels = sorted(set(gold_states) | set(pred_states))
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold_states, pred_states))
        fp = sum(g != label and p == label for g, p in zip(gold_states, pred_states))
        fn = sum(g == label and p != label for g, p in zip(gold_states, pred_states))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall)
                      if precision + recall else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def _assert_entry_matches(pred, entry: dict, cid: str) -> None:
    assert pred.state == entry["state"], f"{cid}: state {pred.state} != {entry['state']}"
    assert pred.current_text == entry["current_text"], f"{cid}: current_text mismatch"
    assert [e.key() for e in pred.reason_edges] == \
           [Edge(**e).key() for e in entry["reason_edges"]], f"{cid}: reason_edges mismatch"
    assert pred.version_chain == entry["version_chain"], f"{cid}: version_chain mismatch"


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("tag", config.SCENARIO_TAGS)
def test_scenario_f1_and_exact_gold(dataset, method, tag, inferred):
    data = load_dataset(dataset)
    subset = {cid: e for cid, e in data["gold"].items() if e["scenario_tag"] == tag}
    assert subset, f"{dataset} has no {tag} samples"
    preds = inferred[(dataset, method)]
    gold_states = [e["state"] for e in subset.values()]
    pred_states = [preds[cid].state for cid in subset]
    assert macro_f1(gold_states, pred_states) == 1.0, f"{dataset}/{method}/{tag}"
    for cid, entry in subset.items():
        _assert_entry_matches(preds[cid], entry, cid)


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("method", METHODS)
def test_full_dataset_exact_gold(dataset, method, inferred):
    data = load_dataset(dataset)
    preds = inferred[(dataset, method)]
    assert set(preds) == set(data["gold"])
    gold_states = [e["state"] for e in data["gold"].values()]
    pred_states = [preds[cid].state for cid in data["gold"]]
    assert macro_f1(gold_states, pred_states) == 1.0
    for cid, entry in data["gold"].items():
        _assert_entry_matches(preds[cid], entry, cid)


@pytest.mark.parametrize("dataset", DATASETS)
def test_forward_backward_agree(dataset, inferred):
    fwd = inferred[(dataset, "forward")]
    bwd = inferred[(dataset, "backward")]
    assert set(fwd) == set(bwd)
    for cid in fwd:
        assert fwd[cid].state == bwd[cid].state, cid
        assert fwd[cid].current_text == bwd[cid].current_text, cid
        assert [e.key() for e in fwd[cid].reason_edges] == \
               [e.key() for e in bwd[cid].reason_edges], cid
        assert fwd[cid].version_chain == bwd[cid].version_chain, cid


@pytest.mark.parametrize("method", METHODS)
def test_s8_same_date_mutual_repeal_unknown(method, inferred):
    data = load_dataset("small")
    preds = inferred[("small", method)]
    s8 = {cid: e for cid, e in data["gold"].items() if e["scenario_tag"] == "S8"}
    assert len(s8) == 2
    for cid in s8:
        assert preds[cid].state == "unknown"
        assert len(preds[cid].reason_edges) == 2
        assert "تعارض" in preds[cid].explanation_text


@pytest.mark.parametrize("method", METHODS)
def test_s9_dangling_no_crash_source_valid(method, inferred):
    data = load_dataset("small")
    preds = inferred[("small", method)]
    s9 = {cid: e for cid, e in data["gold"].items() if e["scenario_tag"] == "S9"}
    assert s9
    for cid in s9:
        assert preds[cid].state == "valid"
        assert preds[cid].reason_edges == []


@pytest.mark.parametrize("method", METHODS)
def test_s10_cycle_members_unknown(method, inferred):
    data = load_dataset("small")
    preds = inferred[("small", method)]
    s10 = {cid: e for cid, e in data["gold"].items() if e["scenario_tag"] == "S10"}
    assert len(s10) == 3
    for cid in s10:
        assert preds[cid].state == "unknown"
        assert len(preds[cid].reason_edges) == 3


@pytest.mark.parametrize("method", METHODS)
def test_s11_as_of_filtering(method, graphs):
    data = load_dataset("small")
    targets = [cid for cid, e in data["gold"].items() if e["scenario_tag"] == "S11"]
    assert targets
    now = infer(graphs["small"], method, as_of=config.DEFAULT_AS_OF)
    future = infer(graphs["small"], method, as_of="1405/06/01")
    for cid in targets:
        assert now[cid].state == "valid"
        assert now[cid].reason_edges == []
        assert future[cid].state == "repealed"
        assert len(future[cid].reason_edges) == 1


@pytest.mark.parametrize("method", METHODS)
def test_s2_reason_edges_stay_doc_level(method, inferred):
    data = load_dataset("small")
    preds = inferred[("small", method)]
    s2 = {cid: e for cid, e in data["gold"].items() if e["scenario_tag"] == "S2"}
    assert len(s2) >= 4
    for cid in s2:
        assert preds[cid].state == "repealed"
        assert len(preds[cid].reason_edges) == 1
        reason = preds[cid].reason_edges[0]
        assert reason.target not in {c["clause_id"] for c in data["clauses"]}


@pytest.mark.parametrize("method", METHODS)
def test_s5_multi_step_amendment_chain(method, inferred):
    data = load_dataset("medium")
    preds = inferred[("medium", method)]
    amended = {cid: e for cid, e in data["gold"].items()
               if e["scenario_tag"] == "S5" and e["state"] == "amended"}
    assert amended
    for cid, entry in amended.items():
        pred = preds[cid]
        assert pred.current_text == entry["version_chain"][-1]["text"]
        assert len(pred.version_chain) == 3
        assert [v["date"] for v in pred.version_chain] == \
               sorted(v["date"] for v in pred.version_chain)