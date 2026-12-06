"""M13: end-to-end pipeline tests (Phase 5).

Covers the full chain validate -> retrieve -> expand -> infer -> explain in
BOTH modes: no-LLM (default, fully offline) and LLM-cached (mocked Ollama
transport writes a real disk cache, then the cache is read fully offline).
Also exercises cross-endpoint API flows and incremental validity updates.
"""
from __future__ import annotations

import json
import re
import urllib.error

import pytest
from fastapi.testclient import TestClient

import config
from api import services
from api.app import create_app
from data_gen import templates as T
from eval.run_experiments import graph_of
from extract import llm_extractor
from extract.preprocess import to_latin_digits
from extract.regex_extractor import ReferenceRegistry
from graph.ref_graph import Graph
from inference.engine import infer
from inference.explainer import explain
from retrieval.index import RetrievalIndex
from retrieval.validator import validate_search
from api.services import induced_subgraph, validity_closure
from tests.data_utils import has_persian, load_dataset

AS_OF = config.DEFAULT_AS_OF
GOOD_QUERY = "مرخصی استحقاقی کارکنان"


@pytest.fixture(scope="module")
def small() -> dict:
    return load_dataset("small")


@pytest.fixture(scope="module")
def graph(small) -> Graph:
    return graph_of(small)


@pytest.fixture(scope="module")
def index(small) -> RetrievalIndex:
    return RetrievalIndex(small["clauses"])


@pytest.fixture()
def client():
    with TestClient(create_app("small")) as test_client:
        yield test_client


def doc_number_of(clause: dict) -> str:
    return re.search(r"شماره (\d{4}/\d+)", to_latin_digits(clause["title"])).group(1)


def clause_query(clause: dict) -> str:
    return (f"وضعیت اعتبار {clause['clause_type']} "
            f"{T.to_persian_digits(clause['number'])} بخشنامه "
            f"{T.to_persian_digits(doc_number_of(clause))}")


def pipeline_statuses(graph, index, query, as_of=AS_OF, inference="forward"):
    validation = validate_search(query, 10, "bm25", None)
    assert validation.ok
    hits = index.search(query, 10, "bm25")
    seeds = [cid for cid, _ in hits]
    ids = validity_closure(graph, seeds, as_of)
    sub = induced_subgraph(graph, ids)
    statuses = infer(sub, inference, as_of=as_of)
    return hits, statuses


# ---------------------------------------------------------------------------
# No-LLM mode (default): full offline pipeline
# ---------------------------------------------------------------------------
class TestNoLlmEndToEnd:
    def test_every_query_pipeline_matches_gold(self, small, graph, index):
        for q in small["queries"]:
            hits, statuses = pipeline_statuses(graph, index, q["text"])
            assert hits, f"query {q['query_id']} returned no hits"
            for cid, _ in hits:
                gold = small["gold"][cid]
                assert statuses[cid].state == gold["state"], (q["query_id"], cid)
                assert statuses[cid].current_text == gold["current_text"]

    def test_repealed_card_reasoning_and_citation(self, small, graph, index):
        repealed = [cid for cid, e in small["gold"].items()
                    if e["state"] == "repealed" and e["reason_edges"]]
        cid = repealed[0]
        clause = graph.clauses[cid]
        hits, statuses = pipeline_statuses(graph, index, clause_query(clause.model_dump()))
        assert cid in statuses
        status = statuses[cid]
        assert status.state == "repealed"
        assert has_persian(status.explanation_text)
        payload = explain(status, graph, cid)
        assert payload["citations"]
        gold_keys = {(e["source"], e["target"], e["relation_type"],
                      e["effective_date"])
                     for e in small["gold"][cid]["reason_edges"]}
        assert {e.key() for e in status.reason_edges} == gold_keys

    def test_amended_card_version_chain(self, small, graph, index):
        amended = [cid for cid, e in small["gold"].items()
                   if e["state"] == "amended" and e["version_chain"]]
        assert amended
        cid = amended[0]
        clause = graph.clauses[cid].model_dump()
        _, statuses = pipeline_statuses(graph, index, clause_query(clause))
        status = statuses[cid]
        assert status.state == "amended"
        assert status.version_chain == small["gold"][cid]["version_chain"]
        assert status.current_text == small["gold"][cid]["current_text"]

    def test_s11_future_repeal_flips_with_as_of(self, small, graph, index):
        tagged = [cid for cid, e in small["gold"].items()
                  if e["scenario_tag"] == "S11"]
        assert tagged
        cid = tagged[0]
        clause = graph.clauses[cid].model_dump()
        query = clause_query(clause)
        _, now = pipeline_statuses(graph, index, query, as_of=AS_OF)
        _, later = pipeline_statuses(graph, index, query, as_of="1405/06/01")
        assert now[cid].state == "valid"
        assert later[cid].state == "repealed"

    def test_invalid_query_stops_pipeline(self):
        state = services.AppState("small")
        out = services.run_search(state, "اب", 10, "bm25", "no_llm",
                                  None, "bfs", "forward")
        assert out["results"] == []
        assert has_persian(out["error_fa"])

    def test_backward_agrees_with_forward_end_to_end(self, small, graph, index):
        for q in small["queries"][:10]:
            hits, forward = pipeline_statuses(graph, index, q["text"])
            _, backward = pipeline_statuses(graph, index, q["text"],
                                            inference="backward")
            for cid, _ in hits:
                assert forward[cid].state == backward[cid].state


# ---------------------------------------------------------------------------
# LLM-cached mode: mocked transport -> real disk cache -> offline replay
# ---------------------------------------------------------------------------
def _s1_pair(small: dict) -> tuple[dict, dict, dict]:
    """Return (source clause, target clause, gold edge) of an S1 repeal."""
    target_id = next(cid for cid, e in small["gold"].items()
                     if e["scenario_tag"] == "S1")
    edge = next(e for e in small["edges"] if e["target"] == target_id)
    by_id = {c["clause_id"]: c for c in small["clauses"]}
    return by_id[edge["source"]], by_id[target_id], edge


def _model_response(target: dict) -> dict:
    return {"relations": [{
        "relation_type": "repeal", "target_level": "clause",
        "clause_type": target["clause_type"], "clause_number": target["number"],
        "doc_number": doc_number_of(target), "doc_date": target["date"],
        "new_text": None, "scope": "full", "confidence": 0.95,
    }]}


class TestLlmCachedEndToEnd:
    def test_cache_write_then_offline_replay(self, small, tmp_path, monkeypatch):
        source, target, edge = _s1_pair(small)
        registry = ReferenceRegistry(small["clauses"])
        response = _model_response(target)

        def online_http(url, payload, timeout):
            if url.endswith("/api/tags"):
                return {"models": [{"name": config.OLLAMA_MODELS[0]}]}
            return {"message": {"content": json.dumps(response, ensure_ascii=False)}}

        monkeypatch.setattr(llm_extractor, "_http_json", online_http)
        edges, status = llm_extractor.extract_llm(
            [source], registry=registry, cache_dir=tmp_path)
        assert not status["offline"] and status["cache_misses"] == 1
        assert [(e.source, e.target, e.relation_type) for e in edges] == [
            (edge["source"], edge["target"], edge["relation_type"])]
        assert list(tmp_path.glob("*.json")), "disk cache must be written"

        def offline_http(url, payload, timeout):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(llm_extractor, "_http_json", offline_http)
        edges2, status2 = llm_extractor.extract_llm(
            [source], registry=registry, cache_dir=tmp_path)
        assert status2["cache_hits"] == 1 and not status2["offline"]
        assert [e.key() for e in edges2] == [e.key() for e in edges]

    def test_llm_mode_api_with_warm_cache(self, small, client, tmp_path, monkeypatch):
        registry = ReferenceRegistry(small["clauses"])
        by_id = {c["clause_id"]: c for c in small["clauses"]}
        doc_of = {c["doc_id"]: c for c in small["clauses"]}
        responses: dict[str, dict] = {c["text"]: {"relations": []}
                                      for c in small["clauses"]}
        for edge in small["edges"]:
            source = by_id.get(edge["source"])
            if source is None:
                continue
            if edge["target"] in by_id:
                target = by_id[edge["target"]]
                item = {
                    "relation_type": edge["relation_type"],
                    "target_level": "clause",
                    "clause_type": target["clause_type"],
                    "clause_number": target["number"],
                    "doc_number": doc_number_of(target),
                    "doc_date": target["date"],
                    "new_text": edge["new_text"], "scope": edge["scope"],
                    "confidence": 0.95,
                }
            elif edge["target"] in doc_of:
                target = doc_of[edge["target"]]
                item = {
                    "relation_type": edge["relation_type"],
                    "target_level": "document",
                    "clause_type": None, "clause_number": None,
                    "doc_number": doc_number_of(target),
                    "doc_date": target["date"],
                    "new_text": None, "scope": "full", "confidence": 0.95,
                }
            else:
                continue  # dangling S9 target: not resolvable from text
            responses[source["text"]]["relations"].append(item)

        def online_http(url, payload, timeout):
            if url.endswith("/api/tags"):
                return {"models": [{"name": config.OLLAMA_MODELS[0]}]}
            text = payload["messages"][-1]["content"]
            return {"message": {"content": json.dumps(responses[text],
                                                      ensure_ascii=False)}}

        monkeypatch.setattr(llm_extractor, "_http_json", online_http)
        _, warm_status = llm_extractor.extract_llm(
            small["clauses"], registry=registry, cache_dir=tmp_path)
        assert not warm_status["offline"]
        # S14 noise twins share a normalized cache key -> hits during warm-up
        assert (warm_status["cache_misses"] + warm_status["cache_hits"]
                == len(small["clauses"]))

        def offline_http(url, payload, timeout):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(llm_extractor, "_http_json", offline_http)
        real_extract = llm_extractor.extract_llm

        def cached_extract(clauses, registry=None, **kwargs):
            return real_extract(clauses, registry=registry, cache_dir=tmp_path)

        monkeypatch.setattr(services, "extract_llm", cached_extract)
        target = next(c for c in small["clauses"]
                      if small["gold"][c["clause_id"]]["scenario_tag"] == "S1")
        body = client.post("/search", json={
            "query": clause_query(target), "mode": "llm"}).json()
        assert body["error_fa"] is None and body["results"]
        assert body["llm_status"] is not None
        assert body["llm_status"]["offline"] is False  # served from cache
        assert body["llm_status"]["cache_hits"] >= 1
        by_card = {card["clause_id"]: card for card in body["results"]}
        assert by_card[target["clause_id"]]["state"] == "repealed"

    def test_llm_mode_offline_empty_cache_graceful(self, client, tmp_path, monkeypatch):
        def offline_http(url, payload, timeout):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(llm_extractor, "_http_json", offline_http)
        real_extract = llm_extractor.extract_llm

        def empty_cache_extract(clauses, registry=None, **kwargs):
            return real_extract(clauses, registry=registry, cache_dir=tmp_path)

        monkeypatch.setattr(services, "extract_llm", empty_cache_extract)
        body = client.post("/search", json={
            "query": GOOD_QUERY, "mode": "llm"}).json()
        assert body["error_fa"] is None and body["results"]
        assert body["llm_status"]["offline"] is True
        assert has_persian(body["llm_status"]["message_fa"])
        for card in body["results"]:
            assert card["state"] in config.STATUS_STATES


# ---------------------------------------------------------------------------
# Cross-endpoint API flows
# ---------------------------------------------------------------------------
class TestApiEndToEndFlows:
    def test_search_clause_graph_flow(self, client, small):
        body = client.post("/search", json={"query": GOOD_QUERY, "k": 5}).json()
        assert body["error_fa"] is None and body["results"]
        card = body["results"][0]
        detail = client.get(f"/clause/{card['clause_id']}").json()
        assert detail["state"] == card["state"]
        assert detail["current_text"] == card["current_text"]
        ids = [card["clause_id"]] + [e["source"] for e in card["reason_edges"]]
        view = client.get("/graph", params={"ids": ",".join(ids)}).json()
        assert card["clause_id"] in {n["id"] for n in view["nodes"]}
        assert view["error_fa"] is None

    def test_incremental_repeal_updates_without_retraining(self, client, small):
        state = client.app.state.core
        size_before = state.index.size
        target = next(c for c in small["clauses"]
                      if small["gold"][c["clause_id"]]["state"] == "valid"
                      and not small["gold"][c["clause_id"]]["reason_edges"])
        ref = T.clause_ref_phrase(target["clause_type"], target["number"],
                                  doc_number_of(target), target["date"])
        payload = {
            "title": f"بخشنامه شماره {T.to_persian_digits('1404/700')} درباره اصلاح مقررات",
            "date": "1404/09/20",
            "clauses": [{"number": "1", "clause_type": "بند",
                         "text": f"{ref} به‌طور کامل لغو می‌گردد."}],
        }
        res = client.post("/documents", json=payload).json()
        assert res["error_fa"] is None and res["added_edges"]
        assert state.index.size == size_before + 1  # incremental, no retrain
        detail = client.get(f"/clause/{target['clause_id']}").json()
        assert detail["state"] == "repealed"
        new_ids = set(res["added_clause_ids"])
        assert any(e["source"] in new_ids for e in detail["reason_edges"])
        assert has_persian(detail["explanation_text"])

    def test_no_revival_after_repealing_the_repealer(self, client, small):
        target = next(c for c in small["clauses"]
                      if small["gold"][c["clause_id"]]["state"] == "valid"
                      and not small["gold"][c["clause_id"]]["reason_edges"])
        ref = T.clause_ref_phrase(target["clause_type"], target["number"],
                                  doc_number_of(target), target["date"])
        first = client.post("/documents", json={
            "title": f"بخشنامه شماره {T.to_persian_digits('1404/701')} درباره لغو",
            "date": "1404/09/20",
            "clauses": [{"number": "1", "text": f"{ref} به‌طور کامل لغو می‌گردد."}],
        }).json()
        repealer = first["added_clause_ids"][0]
        repealer_clause = client.get(f"/clause/{repealer}").json()
        ref2 = T.clause_ref_phrase(
            repealer_clause["clause_type"], repealer_clause["number"],
            doc_number_of(repealer_clause), repealer_clause["date"])
        client.post("/documents", json={
            "title": f"بخشنامه شماره {T.to_persian_digits('1404/702')} درباره لغو",
            "date": "1404/09/25",
            "clauses": [{"number": "1", "text": f"{ref2} به‌طور کامل لغو می‌گردد."}],
        })
        detail = client.get(f"/clause/{target['clause_id']}").json()
        assert detail["state"] == "repealed"  # no revival by default

    def test_compare_flow_full_matches_gold(self, client, small):
        body = client.post("/compare", json={"query": GOOD_QUERY, "k": 10}).json()
        assert body["error_fa"] is None
        assert body["baseline"]["results"] and body["full"]["results"]
        for card in body["full"]["results"]:
            assert card["state"] == small["gold"][card["clause_id"]]["state"]