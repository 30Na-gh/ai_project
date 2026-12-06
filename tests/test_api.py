"""M16 integration tests: FastAPI TestClient over all endpoints (Phase 4).

Covers: search (valid/invalid/threshold/modes/strategies), clause detail vs
gold, subgraph JSON, baseline-vs-full compare, incremental POST /documents
(immediate validity update WITHOUT retraining), eval results, static RTL UI
and OpenAPI docs.
"""
import json
import re

import pytest
from fastapi.testclient import TestClient

import config
from api.app import create_app
from data_gen import templates as T
from extract.preprocess import to_latin_digits
from tests.data_utils import has_persian, load_dataset

GOOD_QUERY = "مرخصی استحقاقی کارکنان"
NEW_DOC_NUMBER = "1404/600"


@pytest.fixture()
def client():
    with TestClient(create_app("small")) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def small():
    return load_dataset("small")


def doc_number_of(clause: dict) -> str:
    return re.search(r"شماره (\d{4}/\d+)", to_latin_digits(clause["title"])).group(1)


def repeal_payload(target: dict, doc_number: str = NEW_DOC_NUMBER,
                   date: str = "1404/09/15") -> dict:
    ref = T.clause_ref_phrase(target["clause_type"], target["number"],
                              doc_number_of(target), target["date"])
    return {
        "title": f"بخشنامه شماره {T.to_persian_digits(doc_number)} درباره اصلاح مقررات",
        "date": date,
        "clauses": [{"number": "1", "clause_type": "بند",
                     "text": f"{ref} به‌طور کامل لغو می‌گردد."}],
    }


class TestSearch:
    def test_valid_query_returns_cards(self, client):
        res = client.post("/search", json={"query": GOOD_QUERY})
        assert res.status_code == 200
        body = res.json()
        assert body["error_fa"] is None and body["results"]
        card = body["results"][0]
        for key in ("clause_id", "score", "title", "text", "state", "state_label_fa",
                    "current_text", "version_chain", "explanation_text",
                    "reason_edges", "citations", "confidence"):
            assert key in card
        assert card["state"] in config.STATUS_STATES
        assert has_persian(card["state_label_fa"])

    def test_result_states_match_gold(self, client, small):
        body = client.post("/search", json={"query": GOOD_QUERY, "k": 20}).json()
        assert body["results"]
        for card in body["results"]:
            assert card["state"] == small["gold"][card["clause_id"]]["state"]

    @pytest.mark.parametrize("payload", [
        {"query": ""},
        {"query": "   "},
        {"query": "اب"},
        {"query": "hello world search"},
        {"query": "سسسسسسسسسسسس"},
        {"query": GOOD_QUERY, "method": "magic"},
        {"query": GOOD_QUERY, "k": 0},
        {"query": GOOD_QUERY, "k": 101},
        {"query": GOOD_QUERY, "as_of": "1404/13/01"},
        {"query": GOOD_QUERY, "as_of": "1404/07/31"},
        {"query": GOOD_QUERY, "as_of": "not-a-date"},
        {"query": GOOD_QUERY, "mode": "gpt"},
    ])
    def test_invalid_input_returns_empty_with_persian_error(self, client, payload):
        res = client.post("/search", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["results"] == []
        assert body["error_fa"] and has_persian(body["error_fa"])

    def test_below_threshold_returns_empty_with_persian_error(self, client):
        body = client.post("/search", json={"query": "فضاپیما کهکشان راه شیری"}).json()
        assert body["results"] == []
        assert body["error_fa"] and has_persian(body["error_fa"])

    @pytest.mark.parametrize("strategy", config.EXPANSION_STRATEGIES)
    def test_expansion_strategies(self, client, strategy):
        body = client.post("/search", json={"query": GOOD_QUERY,
                                            "expansion": strategy}).json()
        assert body["error_fa"] is None and body["results"]
        assert body["expansion"]["strategy"] == strategy
        assert body["expansion"]["visited_count"] >= 1

    def test_invalid_expansion_persian_error(self, client):
        res = client.post("/search", json={"query": GOOD_QUERY, "expansion": "quantum"})
        assert res.status_code == 400
        assert has_persian(res.json()["error_fa"])

    @pytest.mark.parametrize("method", ["forward", "backward", "greedy"])
    def test_inference_methods(self, client, method):
        body = client.post("/search", json={"query": GOOD_QUERY,
                                            "inference": method}).json()
        assert body["error_fa"] is None and body["results"]

    @pytest.mark.parametrize("method", config.RETRIEVAL_METHODS)
    def test_retrieval_methods(self, client, method):
        res = client.post("/search", json={"query": GOOD_QUERY, "method": method})
        assert res.status_code == 200
        assert res.json()["error_fa"] is None

    def test_as_of_echoed(self, client):
        body = client.post("/search", json={"query": GOOD_QUERY,
                                            "as_of": "1404/01/01"}).json()
        assert body["as_of"] == "1404/01/01"

    def test_llm_mode_offline_graceful(self, client, monkeypatch):
        monkeypatch.setattr("extract.llm_extractor.ollama_available",
                            lambda *a, **k: False)
        res = client.post("/search", json={"query": GOOD_QUERY, "mode": "llm"})
        assert res.status_code == 200
        body = res.json()
        assert body["results"] and body["error_fa"] is None
        assert body["llm_status"]["offline"] is True
        assert has_persian(body["llm_status"]["message_fa"])

    def test_no_llm_mode_has_no_llm_status(self, client):
        body = client.post("/search", json={"query": GOOD_QUERY}).json()
        assert body["mode"] == "no_llm" and body["llm_status"] is None


class TestClause:
    @pytest.mark.parametrize("clause_id,tag", [
        ("doc_00001_c01", "S1"), ("doc_00003_c05", "S2"),
        ("doc_00005_c01", "S3"), ("doc_00014_c02", "S6"),
        ("doc_00018_c01", "S8"), ("doc_00021_c01", "S10"),
        ("doc_00024_c01", "S11"),
    ])
    def test_scenario_states_match_gold(self, client, small, clause_id, tag):
        res = client.get(f"/clause/{clause_id}")
        assert res.status_code == 200
        body = res.json()
        entry = small["gold"][clause_id]
        assert entry["scenario_tag"] == tag
        assert body["state"] == entry["state"]
        assert body["current_text"] == entry["current_text"]
        assert body["version_chain"] == entry["version_chain"]

    def test_all_small_clauses_match_gold(self, client, small):
        for clause_id, entry in small["gold"].items():
            body = client.get(f"/clause/{clause_id}").json()
            assert body["state"] == entry["state"], clause_id
            assert body["current_text"] == entry["current_text"], clause_id

    def test_unknown_clause_404_persian(self, client):
        res = client.get("/clause/does_not_exist")
        assert res.status_code == 404
        assert has_persian(res.json()["error_fa"])

    def test_as_of_future_repeal_s11(self, client):
        assert client.get("/clause/doc_00024_c01").json()["state"] == "valid"
        late = client.get("/clause/doc_00024_c01", params={"as_of": "1405/06/01"})
        assert late.json()["state"] == "repealed"

    def test_amended_current_text_and_chain(self, client, small):
        body = client.get("/clause/doc_00005_c01").json()
        assert body["state"] == "amended"
        assert len(body["version_chain"]) >= 2
        assert body["current_text"] == small["gold"]["doc_00005_c01"]["current_text"]
        assert body["citations"]


class TestGraph:
    def test_nodes_and_edges(self, client, small):
        res = client.get("/graph", params={"ids": "doc_00001_c01,doc_00002_c01"})
        assert res.status_code == 200
        body = res.json()
        assert {n["id"] for n in body["nodes"]} == {"doc_00001_c01", "doc_00002_c01"}
        assert body["edges"]
        edge = body["edges"][0]
        assert edge["relation_type"] == "repeal"
        assert edge["relation_label_fa"] == config.RELATION_LABELS_FA["repeal"]
        states = {n["id"]: n["state"] for n in body["nodes"]}
        assert states["doc_00001_c01"] == small["gold"]["doc_00001_c01"]["state"]

    def test_unknown_ids_ignored(self, client):
        body = client.get("/graph", params={"ids": "doc_00001_c01,nonexistent"}).json()
        assert [n["id"] for n in body["nodes"]] == ["doc_00001_c01"]

    def test_missing_ids_400_persian(self, client):
        res = client.get("/graph")
        assert res.status_code == 400
        assert has_persian(res.json()["error_fa"])

    def test_blank_ids_400(self, client):
        assert client.get("/graph", params={"ids": " , "}).status_code == 400


class TestCompare:
    def test_side_by_side_structure(self, client):
        res = client.post("/compare", json={"query": GOOD_QUERY})
        assert res.status_code == 200
        body = res.json()
        assert body["error_fa"] is None
        assert body["baseline"]["results"] and body["full"]["results"]
        assert body["baseline"]["inference"] == "greedy"
        assert body["full"]["inference"] == "forward"
        assert has_persian(body["baseline"]["label_fa"])
        assert has_persian(body["full"]["label_fa"])

    def test_invalid_query_empty_panels(self, client):
        body = client.post("/compare", json={"query": ""}).json()
        assert body["error_fa"] and has_persian(body["error_fa"])
        assert body["baseline"] is None and body["full"] is None

    def test_full_system_detects_same_date_conflict(self, client):
        body = client.post("/compare", json={
            "query": "وضعیت اعتبار بند ۱ بخشنامه ۱۴۰۰/۱۱۸"}).json()
        full = {c["clause_id"]: c for c in body["full"]["results"]}
        assert full["doc_00018_c01"]["state"] == "unknown"
        baseline = {c["clause_id"]: c for c in body["baseline"]["results"]}
        assert baseline["doc_00018_c01"]["state"] != "unknown"


class TestDocuments:
    def test_incremental_repeal_without_retraining(self, client, small):
        target_id = next(cid for cid, e in small["gold"].items()
                         if e["state"] == "valid")
        target = next(c for c in small["clauses"] if c["clause_id"] == target_id)
        core = client.app.state.core
        index_before = core.index
        size_before = core.index.size
        assert client.get(f"/clause/{target_id}").json()["state"] == "valid"
        res = client.post("/documents", json=repeal_payload(target))
        assert res.status_code == 200
        body = res.json()
        new_id = body["added_clause_ids"][0]
        assert len(body["added_edges"]) == 1
        assert body["added_edges"][0]["target"] == target_id
        assert has_persian(body["message_fa"])
        after = client.get(f"/clause/{target_id}").json()
        assert after["state"] == "repealed"
        assert any(e["source"] == new_id for e in after["reason_edges"])
        assert core.index is index_before  # same index object: no retraining
        assert core.index.size == size_before + 1
        found = client.post("/search", json={
            "query": f"بخشنامه شماره {T.to_persian_digits(NEW_DOC_NUMBER)}"}).json()
        assert any(c["clause_id"] == new_id for c in found["results"])

    def test_incremental_amendment_updates_current_text(self, client, small):
        target_id = next(cid for cid, e in small["gold"].items()
                         if e["state"] == "valid")
        target = next(c for c in small["clauses"] if c["clause_id"] == target_id)
        ref = T.clause_ref_phrase(target["clause_type"], target["number"],
                                  doc_number_of(target), target["date"])
        new_text = "سقف جدید با تأیید کمیسیون مربوط تعیین می‌شود."
        res = client.post("/documents", json={
            "title": "بخشنامه شماره ۱۴۰۴/۶۰۲ درباره اصلاح",
            "date": "1404/09/15",
            "clauses": [{"number": "1", "text":
                         f"{ref} به شرح زیر اصلاح می‌شود: «{new_text}»"}],
        })
        assert res.status_code == 200
        after = client.get(f"/clause/{target_id}").json()
        assert after["state"] == "amended"
        assert after["current_text"] == new_text
        assert len(after["version_chain"]) >= 2

    def test_no_revival_after_repealing_repealer(self, client):
        clauses = {c["clause_id"]: c for c in load_dataset("small")["clauses"]}
        repealer = clauses["doc_00002_c01"]  # repeals doc_00001_c01 (S1)
        res = client.post("/documents", json=repeal_payload(repealer, "1404/601"))
        assert res.status_code == 200
        assert client.get("/clause/doc_00002_c01").json()["state"] == "repealed"
        assert client.get("/clause/doc_00001_c01").json()["state"] == "repealed"

    def test_auto_doc_ids_unique(self, client, small):
        target = small["clauses"][0]
        first = client.post("/documents", json=repeal_payload(target)).json()
        second = client.post("/documents", json=repeal_payload(target)).json()
        assert first["doc_id"] != second["doc_id"]

    def test_tabsera_parent_link(self, client):
        res = client.post("/documents", json={
            "title": "بخشنامه شماره ۱۴۰۴/۶۰۳ درباره نمونه",
            "date": "1404/09/15",
            "clauses": [
                {"number": "1", "clause_type": "بند", "text": "متن نمونه بند یک."},
                {"number": "1", "clause_type": "تبصره", "parent_number": "1",
                 "text": "متن نمونه تبصره یک."},
            ],
        })
        assert res.status_code == 200
        ids = res.json()["added_clause_ids"]
        tabsera = client.get(f"/clause/{ids[1]}").json()
        assert tabsera["parent_clause_id"] == ids[0]

    @pytest.mark.parametrize("mutation", [
        {"date": "1404/13/01"},
        {"date": "1404/07/31"},
        {"date": "not-a-date"},
        {"title": ""},
        {"clauses": []},
        {"clauses": [{"number": "1", "text": ""}]},
        {"mode": "magic"},
        {"clauses": [{"number": "1", "clause_type": "پاراگراف", "text": "متن نمونه"}]},
    ])
    def test_invalid_payload_400_persian(self, client, small, mutation):
        payload = repeal_payload(small["clauses"][0])
        payload.update(mutation)
        res = client.post("/documents", json=payload)
        assert res.status_code == 400
        assert has_persian(res.json()["error_fa"])

    def test_duplicate_doc_id_400(self, client, small):
        payload = repeal_payload(small["clauses"][0])
        payload["doc_id"] = "doc_00001"
        res = client.post("/documents", json=payload)
        assert res.status_code == 400
        assert has_persian(res.json()["error_fa"])


class TestEvalResults:
    def test_empty_results_message(self, client, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "EVAL_RESULTS_DIR", tmp_path)
        body = client.get("/eval/results").json()
        assert body["tables"] == [] and body["charts"] == []
        assert body["error_analysis"] is None
        assert has_persian(body["message_fa"])

    def test_tables_charts_and_error_analysis(self, client, monkeypatch, tmp_path):
        (tmp_path / "e2_retrieval.csv").write_text(
            "method,recall_at_10,mrr\nbm25,0.92,0.81\ntfidf,0.88,0.77\n",
            encoding="utf-8")
        (tmp_path / "e4_scaling.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        (tmp_path / "error_analysis.json").write_text(json.dumps({
            "cases": [{"category": "retrieval", "description": "نمونه خطای بازیابی"}],
        }, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(config, "EVAL_RESULTS_DIR", tmp_path)
        body = client.get("/eval/results").json()
        assert body["message_fa"] is None
        table = body["tables"][0]
        assert table["name"] == "e2_retrieval"
        assert table["columns"] == ["method", "recall_at_10", "mrr"]
        assert table["rows"][0] == ["bm25", "0.92", "0.81"]
        chart = body["charts"][0]
        assert chart["name"] == "e4_scaling"
        assert chart["url"] == "/eval/files/e4_scaling.png"
        assert body["error_analysis"]["cases"][0]["category"] == "retrieval"


class TestStaticAndDocs:
    def test_index_served_rtl_persian(self, client):
        res = client.get("/")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert 'dir="rtl"' in res.text and 'lang="fa"' in res.text

    @pytest.mark.parametrize("asset", ["styles.css", "app.js", "graph.js"])
    def test_assets_served(self, client, asset):
        assert client.get(f"/{asset}").status_code == 200

    def test_zero_external_asset_links(self):
        pattern = re.compile(r"(?:src|href)\s*=\s*[\"']https?://|url\(\s*[\"']?https?://|@import")
        for path in config.UI_STATIC_DIR.iterdir():
            if path.suffix in (".html", ".css", ".js"):
                text = path.read_text(encoding="utf-8")
                assert not pattern.search(text), path.name

    def test_openapi_lists_all_endpoints(self, client):
        res = client.get("/openapi.json")
        assert res.status_code == 200
        paths = res.json()["paths"]
        for endpoint in ("/search", "/clause/{clause_id}", "/graph",
                         "/compare", "/documents", "/eval/results"):
            assert endpoint in paths

    def test_docs_served(self, client):
        assert client.get("/docs").status_code == 200