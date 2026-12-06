"""M6 unit tests: TF-IDF, BM25, LSA, Embedding (fallback), RRF, incremental."""
import math

import numpy as np
import pytest

import config
from retrieval.index import RetrievalIndex, search
from tests.data_utils import load_dataset, make_clause


def crafted_corpus():
    rows = [
        make_clause("a_c01", "a", text="سقف تسهیلات وام بانکی ۵۰۰ میلیون ریال است."),
        make_clause("b_c01", "b", text="سقف مرخصی استحقاقی کارکنان ۳۰ روز است."),
        make_clause("c_c01", "c", text="حداکثر واحد درسی هر ترم ۲۰ واحد است."),
        make_clause("d_c01", "d", text="جریمه تأخیر مالیات ۱۰ درصد مبلغ اصلی است."),
    ]
    rows[0]["title"] = "بخشنامه شماره 1400/201 درباره تسهیلات بانکی"
    rows[1]["title"] = "بخشنامه شماره 1400/202 درباره مرخصی کارکنان"
    rows[2]["title"] = "بخشنامه شماره 1400/203 درباره مقررات آموزشی"
    rows[3]["title"] = "بخشنامه شماره 1400/204 درباره مالیات"
    return rows


@pytest.fixture(scope="module")
def index():
    return RetrievalIndex(crafted_corpus())


class FakeBackend:
    """Duck-typed embedding backend (no torch / no network)."""

    def __init__(self, vectors=None, available=True):
        self.vectors = vectors
        self._available = available
        self.error_fa = "مدل در دسترس نیست."
        self.encode_calls = 0

    @property
    def available(self):
        return self._available

    def corpus_vectors(self, texts):
        if not self._available:
            return None
        return self.vectors[: len(texts)]

    def encode(self, texts, is_query=False):
        if not self._available:
            return None
        self.encode_calls += 1
        return self.vectors[-len(texts):]


class TestTfidf:
    def test_exact_topic_ranks_first(self, index):
        results = index.search("مرخصی استحقاقی کارکنان", 3, "tfidf")
        assert results[0][0] == "b_c01"

    def test_cosine_scores_bounded(self, index):
        results = index.search("وام بانکی", 4, "tfidf")
        assert all(0.0 < score <= 1.0 + 1e-9 for _, score in results)

    def test_empty_query_returns_empty(self, index):
        assert index.search("", 5, "tfidf") == []
        assert index.search("از به در را", 5, "tfidf") == []

    def test_no_match_returns_empty(self, index):
        assert index.search("فضاپیما کهکشان", 5, "tfidf") == []


class TestBm25:
    def test_exact_topic_ranks_first(self, index):
        assert index.search("وام تسهیلات بانکی", 3, "bm25")[0][0] == "a_c01"

    def test_hand_computed_single_term(self):
        rows = [make_clause("x_c01", "x", text="وام وام وام"),
                make_clause("y_c01", "y", text="وام مرخصی")]
        for r in rows:
            r["title"] = "بخشنامه"
        idx = RetrievalIndex(rows, k1=1.5, b=0.75)
        # tokens: x=[وام×3] (title stopword-free? بخشنامه kept), y=[وام, مرخصی]
        n = 2
        df = 2
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        dl_x = sum(idx.doc_terms[0].values())
        dl_y = sum(idx.doc_terms[1].values())
        avgdl = (dl_x + dl_y) / 2
        tf = 3
        expected = idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl_x / avgdl))
        results = idx.search("وام", 2, "bm25")
        got = dict(results)["x_c01"]
        assert got == pytest.approx(expected, rel=1e-9)

    def test_k1_b_configurable(self):
        rows = crafted_corpus()
        a = RetrievalIndex(rows, k1=1.2, b=0.3).search("وام", 1, "bm25")
        b = RetrievalIndex(rows, k1=2.0, b=1.0).search("وام", 1, "bm25")
        assert a[0][1] != b[0][1]

    def test_title_context_indexed(self, index):
        # «مقررات آموزشی» appears only in the title of c_c01
        results = index.search("مقررات آموزشی", 3, "bm25")
        assert results and results[0][0] == "c_c01"


class TestLsa:
    def test_ranks_relevant_first(self):
        data = load_dataset("small")
        idx = RetrievalIndex(data["clauses"])
        results = idx.search("گرنت پژوهشی هیئت علمی", 3, "lsa")
        assert results
        top = idx.clauses[results[0][0]]
        assert top.topic == "گرنت پژوهشی"
        assert all(idx.clauses[cid].doc_id == top.doc_id for cid, _ in results)

    def test_tiny_corpus_still_returns_matches(self, index):
        results = index.search("مالیات جریمه تأخیر", 3, "lsa")
        assert "d_c01" in {cid for cid, _ in results}

    def test_degenerate_single_doc_falls_back(self):
        idx = RetrievalIndex([crafted_corpus()[0]])
        results = idx.search("وام", 1, "lsa")
        assert results and idx.last_status.get("lsa") == "degenerate->tfidf"

    def test_svd_used(self, index):
        factors = index._lsa_factors()
        assert factors is not None
        doc_factors, vt_r, term_idx = factors
        assert doc_factors.shape[0] == 4
        assert vt_r.shape[0] <= config.LSA_COMPONENTS


class TestEmbedding:
    def test_offline_fallback_to_tfidf(self):
        idx = RetrievalIndex(crafted_corpus(), embedding_backend=FakeBackend(available=False))
        results = idx.search("مرخصی کارکنان", 3, "embedding")
        assert results[0][0] == "b_c01"
        assert idx.last_status["embedding"] == "offline->tfidf"

    def test_manual_cosine_with_fake_vectors(self):
        vectors = np.array([
            [1.0, 0.0],   # a
            [0.0, 1.0],   # b
            [0.6, 0.8],   # c
            [-1.0, 0.0],  # d
            [0.0, 1.0],   # query (last row)
        ], dtype=np.float32)
        idx = RetrievalIndex(crafted_corpus(),
                             embedding_backend=FakeBackend(vectors=vectors))
        results = idx.search("هر پرس‌وجوی فارسی", 4, "embedding")
        scores = dict(results)
        assert results[0][0] == "b_c01"
        assert scores["b_c01"] == pytest.approx(1.0)
        assert scores["c_c01"] == pytest.approx(0.8)
        assert "d_c01" not in scores  # negative cosine excluded

    def test_real_backend_graceful_without_weights(self, monkeypatch):
        from retrieval.embedding import EmbeddingBackend
        backend = EmbeddingBackend()
        monkeypatch.setattr(backend, "_probe", lambda: setattr(backend, "_available", False))
        idx = RetrievalIndex(crafted_corpus(), embedding_backend=backend)
        assert idx.search("وام", 2, "embedding")


class TestRrf:
    def test_fusion_ranks_consistent_doc_first(self, index):
        results = index.search("وام تسهیلات بانکی", 3, "rrf")
        assert results[0][0] == "a_c01"

    def test_rrf_score_formula(self, index):
        results = index.search("وام", 3, "rrf")
        cid, score = results[0]
        ranks = []
        for method in config.RRF_FUSION_METHODS:
            ranked = [c for c, _ in index.search("وام", 50, method)]
            ranks.append(ranked.index(cid) + 1)
        expected = sum(1.0 / (config.RRF_C + r) for r in ranks)
        assert score == pytest.approx(expected)

    def test_custom_fusion_methods(self, index):
        results = index.search("مرخصی", 3, "rrf", fuse=("tfidf", "lsa"))
        assert results[0][0] == "b_c01"


class TestIncremental:
    def test_new_clause_searchable_without_rebuild(self, index):
        idx = RetrievalIndex(crafted_corpus())
        new = make_clause("z_c01", "z", text="سقف وام مسکن ۹۰۰ میلیون ریال برای زوجین است.")
        new["title"] = "بخشنامه شماره 1404/500 درباره وام مسکن"
        idx.add_clauses([new])
        assert idx.search("وام مسکن زوجین", 1, "bm25")[0][0] == "z_c01"
        assert idx.search("وام مسکن زوجین", 1, "tfidf")[0][0] == "z_c01"

    def test_update_existing_clause_reindexes(self):
        idx = RetrievalIndex(crafted_corpus())
        updated = make_clause("a_c01", "a", text="سقف مرخصی استعلاجی ۴۵ روز است.")
        updated["title"] = "بخشنامه شماره 1400/201 درباره مرخصی"
        idx.add_clauses([updated])
        assert idx.search("استعلاجی", 1, "bm25")[0][0] == "a_c01"
        assert all(cid != "a_c01" for cid, _ in idx.search("تسهیلات بانکی", 4, "bm25"))
        assert idx.size == 4

    def test_lsa_refreshes_after_addition(self):
        idx = RetrievalIndex(crafted_corpus())
        idx.search("وام", 2, "lsa")
        new = make_clause("z_c01", "z", text="سقف وام مسکن ۹۰۰ میلیون ریال است.")
        new["title"] = "بخشنامه شماره 1404/500 درباره وام مسکن"
        idx.add_clauses([new])
        results = idx.search("وام مسکن", 2, "lsa")
        assert results[0][0] == "z_c01"


class TestRealEmbedding:
    """Runs only when model weights are already cached locally (no network)."""

    @staticmethod
    def _model_cached():
        try:
            from pathlib import Path
            from huggingface_hub.constants import HF_HUB_CACHE
            slug = "models--" + config.EMBEDDING_MODEL_NAME.replace("/", "--")
            return (Path(HF_HUB_CACHE) / slug / "refs" / "main").exists()
        except Exception:
            return False

    def test_real_model_end_to_end_with_npy_cache(self, tmp_path):
        if not self._model_cached():
            pytest.skip("embedding weights not cached offline")
        from retrieval.embedding import EmbeddingBackend
        backend = EmbeddingBackend(cache_dir=tmp_path)
        if not backend.available:
            pytest.skip("embedding weights incomplete")
        idx = RetrievalIndex(crafted_corpus(), embedding_backend=backend)
        results = idx.search("مرخصی استحقاقی کارکنان", 3, "embedding")
        assert results[0][0] == "b_c01"
        assert len(list(tmp_path.glob("*.npy"))) == 4
        # a fresh backend must reuse the .npy cache (no re-encoding)
        backend2 = EmbeddingBackend(cache_dir=tmp_path)
        idx2 = RetrievalIndex(crafted_corpus(), embedding_backend=backend2)
        assert idx2.search("مرخصی استحقاقی کارکنان", 3, "embedding") == results
        assert "embedding" not in idx2.last_status  # no fallback happened

    def test_real_model_incremental_encodes_only_new_doc(self, tmp_path):
        if not self._model_cached():
            pytest.skip("embedding weights not cached offline")
        from retrieval.embedding import EmbeddingBackend
        backend = EmbeddingBackend(cache_dir=tmp_path)
        if not backend.available:
            pytest.skip("embedding weights incomplete")
        idx = RetrievalIndex(crafted_corpus(), embedding_backend=backend)
        idx.search("وام", 2, "embedding")
        new = make_clause("z_c01", "z", text="سقف وام مسکن ۹۰۰ میلیون ریال برای زوجین است.")
        new["title"] = "بخشنامه شماره 1404/500 درباره وام مسکن"
        idx.add_clauses([new])
        results = idx.search("وام مسکن زوجین", 2, "embedding")
        assert results[0][0] == "z_c01"
        assert len(list(tmp_path.glob("*.npy"))) == 5


class TestContract:
    def test_invalid_method_persian_error(self, index):
        with pytest.raises(ValueError, match="روش بازیابی نامعتبر"):
            index.search("وام", 5, "magic")

    def test_k_zero_returns_empty(self, index):
        assert index.search("وام", 0, "bm25") == []

    def test_deterministic_order(self, index):
        a = index.search("وام بانکی", 4, "bm25")
        b = index.search("وام بانکی", 4, "bm25")
        assert a == b

    def test_module_level_search_default_index(self):
        results = search("تسهیلات بانکی", 5, "bm25")
        assert results and all(isinstance(cid, str) and isinstance(s, float)
                               for cid, s in results)

    def test_small_dataset_queries_recall(self):
        data = load_dataset("small")
        idx = RetrievalIndex(data["clauses"])
        hits = 0
        for q in data["queries"]:
            ids = {cid for cid, _ in idx.search(q["text"], 10, "bm25")}
            if ids & set(q["relevant_clause_ids"]):
                hits += 1
        assert hits / len(data["queries"]) >= 0.9

    def test_empty_index_returns_empty(self):
        assert RetrievalIndex().search("وام", 5, "bm25") == []