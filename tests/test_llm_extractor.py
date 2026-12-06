"""M4 unit tests: LLM extractor (Ollama client, schema, cache, offline fallback).

All network access is mocked; no real Ollama server is required.
"""
import json
import urllib.error

import pytest

import config
from extract import llm_extractor as L
from extract.regex_extractor import ReferenceRegistry
from tests.data_utils import make_clause

TARGET = make_clause("d1_c01", "d1", date="1400/02/02", number="2")
TARGET["title"] = "بخشنامه شماره 1400/201 درباره تسهیلات بانکی"
REGISTRY = ReferenceRegistry([TARGET])

SOURCE_TEXT = ("متن پایه بند. بند ۲ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ "
               "به‌طور کامل لغو می‌گردد.")


def source_clause(text=SOURCE_TEXT):
    row = make_clause("d2_c01", "d2", date="1401/05/10", text=text)
    row["title"] = "بخشنامه شماره 1401/305 درباره تسهیلات بانکی"
    return row


def llm_response(relations):
    return {"message": {"content": json.dumps({"relations": relations}, ensure_ascii=False)}}


REPEAL_ITEM = {
    "relation_type": "repeal", "target_level": "clause",
    "clause_type": "بند", "clause_number": "2",
    "doc_number": "1400/201", "doc_date": "1400/02/02",
    "new_text": None, "scope": "full", "confidence": 0.9,
}


@pytest.fixture
def online(monkeypatch):
    calls = []

    def fake_http(url, payload, timeout):
        calls.append({"url": url, "payload": payload, "timeout": timeout})
        return llm_response([REPEAL_ITEM])

    monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
    monkeypatch.setattr(L, "_http_json", fake_http)
    return calls


class TestOnlineExtraction:
    def test_edges_resolved(self, online, tmp_path):
        edges, status = L.extract_llm([source_clause()], REGISTRY,
                                      cache_dir=tmp_path)
        assert len(edges) == 1
        assert (edges[0].source, edges[0].target, edges[0].relation_type) == (
            "d2_c01", "d1_c01", "repeal")
        assert edges[0].date == "1401/05/10"
        assert status["offline"] is False and status["cache_misses"] == 1

    def test_payload_schema_and_temperature(self, online, tmp_path):
        L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        payload = online[0]["payload"]
        assert payload["options"]["temperature"] == 0.0
        assert payload["format"] == L.LLM_RESPONSE_SCHEMA
        assert payload["stream"] is False
        assert payload["model"] == config.OLLAMA_MODELS[0]
        roles = [m["role"] for m in payload["messages"]]
        assert roles[0] == "system" and "user" in roles and "assistant" in roles
        assert any("\u0600" <= ch <= "\u06ff" for ch in payload["messages"][0]["content"])

    def test_second_model_supported(self, online, tmp_path):
        model = config.OLLAMA_MODELS[1]
        edges, status = L.extract_llm([source_clause()], REGISTRY, model=model,
                                      cache_dir=tmp_path)
        assert online[0]["payload"]["model"] == model
        assert status["model"] == model and len(edges) == 1

    def test_unknown_model_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="پشتیبانی"):
            L.extract_llm([source_clause()], REGISTRY, model="unknown:1b",
                          cache_dir=tmp_path)

    def test_register_extra_model(self, online, tmp_path):
        L.register_model("local-test:3b")
        _, status = L.extract_llm([source_clause()], REGISTRY, model="local-test:3b",
                                  cache_dir=tmp_path)
        assert status["model"] == "local-test:3b"


class TestCache:
    def test_cache_written_then_hit_without_network(self, online, tmp_path, monkeypatch):
        L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert len(list(tmp_path.glob("*.json"))) == 1

        def no_network(*a, **k):
            raise AssertionError("cache hit must not call the network")

        monkeypatch.setattr(L, "_http_json", no_network)
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: False)
        edges, status = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert len(edges) == 1
        assert status["cache_hits"] == 1 and status["offline"] is False

    def test_models_have_distinct_cache_keys(self, online, tmp_path):
        L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        L.extract_llm([source_clause()], REGISTRY, model=config.OLLAMA_MODELS[1],
                      cache_dir=tmp_path)
        assert len(list(tmp_path.glob("*.json"))) == 2

    def test_cache_key_ignores_orthographic_noise(self):
        import random
        from data_gen import templates as T
        noisy = T.apply_orthographic_noise(SOURCE_TEXT, random.Random(2))
        assert L.cache_key(SOURCE_TEXT, "m") == L.cache_key(noisy, "m")
        assert L.cache_key(SOURCE_TEXT, "m1") != L.cache_key(SOURCE_TEXT, "m2")

    def test_corrupt_cache_treated_as_miss(self, online, tmp_path):
        L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        path = next(tmp_path.glob("*.json"))
        path.write_text("{corrupt", encoding="utf-8")
        edges, status = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert status["cache_misses"] == 1 and len(edges) == 1


class TestOfflineFallback:
    def test_offline_no_cache_returns_empty_with_persian_message(self, monkeypatch, tmp_path):
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: False)
        edges, status = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert edges == []
        assert status["offline"] is True
        assert "آفلاین" in status["message_fa"]
        assert any("\u0600" <= ch <= "\u06ff" for ch in status["message_fa"])

    def test_offline_with_cache_uses_cache(self, online, tmp_path, monkeypatch):
        L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: False)
        edges, status = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert len(edges) == 1 and status["offline"] is False

    def test_mid_call_network_failure_is_graceful(self, online, tmp_path, monkeypatch):
        L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        calls = {"n": 0}

        def fail_second(url, payload, timeout):
            calls["n"] += 1
            raise urllib.error.URLError("connection refused")

        monkeypatch.setattr(L, "_http_json", fail_second)
        other = source_clause("متن دیگر. بند ۲ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ لغو می‌گردد.")
        other["clause_id"] = "d3_c01"
        edges, status = L.extract_llm([source_clause(), other], REGISTRY, cache_dir=tmp_path)
        assert len(edges) == 1  # cached clause survives
        assert status["offline"] is True

    def test_health_probe_failure_means_unavailable(self, monkeypatch):
        def refuse(*a, **k):
            raise urllib.error.URLError("refused")

        monkeypatch.setattr(L, "_http_json", refuse)
        assert L.ollama_available() is False


class TestSchemaValidation:
    def test_malformed_json_counted(self, monkeypatch, tmp_path):
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
        monkeypatch.setattr(L, "_http_json",
                            lambda *a: {"message": {"content": "not json at all"}})
        edges, status = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert edges == [] and status["malformed"] == 1

    def test_invalid_relation_enum_filtered(self, monkeypatch, tmp_path):
        bad = dict(REPEAL_ITEM, relation_type="destroy")
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
        monkeypatch.setattr(L, "_http_json", lambda *a: llm_response([bad, REPEAL_ITEM]))
        edges, status = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert len(edges) == 1 and status["malformed"] == 1

    def test_missing_doc_number_filtered(self, monkeypatch, tmp_path):
        bad = {k: v for k, v in REPEAL_ITEM.items() if k != "doc_number"}
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
        monkeypatch.setattr(L, "_http_json", lambda *a: llm_response([bad]))
        edges, status = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert edges == [] and status["malformed"] == 1

    def test_none_relation_yields_no_edge(self, monkeypatch, tmp_path):
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
        monkeypatch.setattr(L, "_http_json",
                            lambda *a: llm_response([dict(REPEAL_ITEM, relation_type="none")]))
        edges, _ = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert edges == []

    def test_document_level_target(self, monkeypatch, tmp_path):
        item = dict(REPEAL_ITEM, target_level="document", clause_type=None, clause_number=None)
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
        monkeypatch.setattr(L, "_http_json", lambda *a: llm_response([item]))
        edges, _ = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert edges[0].target == "d1"

    def test_invalid_confidence_defaults(self, monkeypatch, tmp_path):
        item = dict(REPEAL_ITEM, confidence=7.5)
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
        monkeypatch.setattr(L, "_http_json", lambda *a: llm_response([item]))
        edges, _ = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert edges[0].confidence == pytest.approx(0.8)

    def test_amend_new_text_from_response(self, monkeypatch, tmp_path):
        item = dict(REPEAL_ITEM, relation_type="amend", scope="partial",
                    new_text="متن جایگزین جدید")
        monkeypatch.setattr(L, "ollama_available", lambda *a, **k: True)
        monkeypatch.setattr(L, "_http_json", lambda *a: llm_response([item]))
        edges, _ = L.extract_llm([source_clause()], REGISTRY, cache_dir=tmp_path)
        assert edges[0].new_text == "متن جایگزین جدید" and edges[0].scope == "partial"