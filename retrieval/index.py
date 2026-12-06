"""M6: hand-written retrieval index (TF-IDF, BM25, LSA, Embedding, RRF).

Clause-level indexing over parent circular title (context) + clause text.
Pure Python + numpy (SVD via numpy.linalg.svd); inverted index; incremental
document addition without retraining. No retrieval/ML library is used.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache

import numpy as np

import config
from extract.preprocess import tokenize
from retrieval.embedding import EmbeddingBackend
from schema import Clause

logger = config.get_logger(__name__)


def _as_clause(row) -> Clause:
    return row if isinstance(row, Clause) else Clause(**row)


def doc_text(clause: Clause) -> str:
    return f"{clause.title} {clause.text}"


class RetrievalIndex:
    def __init__(self, clauses: list | None = None,
                 k1: float = config.BM25_K1, b: float = config.BM25_B,
                 lsa_components: int = config.LSA_COMPONENTS,
                 lsa_max_terms: int = config.LSA_MAX_TERMS,
                 rrf_c: int = config.RRF_C,
                 embedding_backend: EmbeddingBackend | None = None):
        self.k1 = k1
        self.b = b
        self.lsa_components = lsa_components
        self.lsa_max_terms = lsa_max_terms
        self.rrf_c = rrf_c
        self.clause_ids: list[str] = []
        self.clauses: dict[str, Clause] = {}
        self._id_to_idx: dict[str, int] = {}
        self.doc_terms: list[Counter] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, dict[int, int]] = {}
        self.df: dict[str, int] = {}
        self._version = 0
        self._norm_cache: dict[int, tuple[int, float]] = {}
        self._lsa_cache: tuple | None = None
        self._embed_backend = embedding_backend
        self._corpus_vectors: tuple[int, np.ndarray] | None = None
        self.last_status: dict = {}
        if clauses:
            self.add_clauses(clauses)

    # -- incremental indexing -------------------------------------------------
    def add_clauses(self, clauses: list) -> list[str]:
        """Add (or update) clauses; postings/df/lengths update in place."""
        added: list[str] = []
        for row in clauses:
            clause = _as_clause(row)
            counts = Counter(tokenize(doc_text(clause)))
            if clause.clause_id in self._id_to_idx:
                idx = self._id_to_idx[clause.clause_id]
                for term, tf in self.doc_terms[idx].items():
                    del self.postings[term][idx]
                    self.df[term] -= 1
                    if self.df[term] == 0:
                        del self.df[term]
                        del self.postings[term]
            else:
                idx = len(self.clause_ids)
                self.clause_ids.append(clause.clause_id)
                self._id_to_idx[clause.clause_id] = idx
                self.doc_terms.append(Counter())
                self.doc_len.append(0)
                added.append(clause.clause_id)
            self.clauses[clause.clause_id] = clause
            self.doc_terms[idx] = counts
            self.doc_len[idx] = sum(counts.values())
            for term, tf in counts.items():
                self.postings.setdefault(term, {})[idx] = tf
                self.df[term] = self.df.get(term, 0) + 1
            self._version += 1
        return added

    @property
    def size(self) -> int:
        return len(self.clause_ids)

    def _candidates(self, q_tokens: list[str]) -> set[int]:
        found: set[int] = set()
        for term in set(q_tokens):
            found.update(self.postings.get(term, {}))
        return found

    def _idf_tfidf(self, term: str) -> float:
        return math.log((self.size + 1) / (self.df.get(term, 0) + 1)) + 1.0

    def _doc_norm(self, idx: int) -> float:
        cached = self._norm_cache.get(idx)
        if cached and cached[0] == self._version:
            return cached[1]
        total = 0.0
        for term, tf in self.doc_terms[idx].items():
            w = (1.0 + math.log(tf)) * self._idf_tfidf(term)
            total += w * w
        norm = math.sqrt(total)
        self._norm_cache[idx] = (self._version, norm)
        return norm

    # -- methods ---------------------------------------------------------------
    def _tfidf(self, q_tokens: list[str], k: int) -> list[tuple[str, float]]:
        q_counts = Counter(q_tokens)
        q_weights = {t: (1.0 + math.log(c)) * self._idf_tfidf(t)
                     for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        if q_norm == 0:
            return []
        scores: dict[int, float] = {}
        for idx in self._candidates(q_tokens):
            dot = 0.0
            terms = self.doc_terms[idx]
            for term, qw in q_weights.items():
                tf = terms.get(term, 0)
                if tf:
                    dot += qw * (1.0 + math.log(tf)) * self._idf_tfidf(term)
            norm = self._doc_norm(idx)
            if norm > 0:
                scores[idx] = dot / (q_norm * norm)
        return self._top(scores, k)

    def _bm25(self, q_tokens: list[str], k: int) -> list[tuple[str, float]]:
        n = self.size
        avgdl = (sum(self.doc_len) / n) if n else 0.0
        scores: dict[int, float] = {}
        for term, qtf in Counter(q_tokens).items():
            posting = self.postings.get(term)
            if not posting:
                continue
            df = self.df[term]
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for idx, tf in posting.items():
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                scores[idx] = scores.get(idx, 0.0) + qtf * idf * tf * (self.k1 + 1.0) / denom
        return self._top(scores, k)

    def _lsa_factors(self) -> tuple | None:
        if self._lsa_cache and self._lsa_cache[0] == self._version:
            return self._lsa_cache[1]
        n = self.size
        if n < 2:
            return None
        vocab = sorted(self.df, key=lambda t: (-self.df[t], t))[: self.lsa_max_terms]
        if len(vocab) < 2:
            return None
        term_idx = {t: j for j, t in enumerate(vocab)}
        matrix = np.zeros((n, len(vocab)), dtype=np.float32)
        for i, counts in enumerate(self.doc_terms):
            for term, tf in counts.items():
                j = term_idx.get(term)
                if j is not None:
                    matrix[i, j] = (1.0 + math.log(tf)) * self._idf_tfidf(term)
        r = min(self.lsa_components, min(n, len(vocab)) - 1)
        if r < 1:
            return None
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        factors = (matrix @ vt[:r].T, vt[:r], term_idx)
        self._lsa_cache = (self._version, factors)
        return factors

    def _lsa(self, q_tokens: list[str], k: int) -> list[tuple[str, float]]:
        factors = self._lsa_factors()
        if factors is None:
            self.last_status["lsa"] = "degenerate->tfidf"
            return self._tfidf(q_tokens, k)
        doc_factors, vt_r, term_idx = factors
        q = np.zeros(len(term_idx), dtype=np.float32)
        for term, qtf in Counter(q_tokens).items():
            j = term_idx.get(term)
            if j is not None:
                q[j] = (1.0 + math.log(qtf)) * self._idf_tfidf(term)
        proj = q @ vt_r.T
        return self._cosine_top(doc_factors, proj, k)

    def _get_embedding_backend(self) -> EmbeddingBackend:
        if self._embed_backend is None:
            self._embed_backend = EmbeddingBackend()
        return self._embed_backend

    def _embedding(self, query: str, q_tokens: list[str], k: int) -> list[tuple[str, float]]:
        backend = self._get_embedding_backend()
        texts = [doc_text(self.clauses[cid]) for cid in self.clause_ids]
        vectors = backend.corpus_vectors(texts)
        q_vec = backend.encode([query], is_query=True) if vectors is not None else None
        if vectors is None or q_vec is None:
            self.last_status["embedding"] = "offline->tfidf"
            logger.warning(backend.error_fa or "بازگشت از Embedding به TF-IDF.")
            return self._tfidf(q_tokens, k)
        return self._cosine_top(vectors, q_vec[0], k)

    def _rrf(self, query: str, q_tokens: list[str], k: int,
             fuse: tuple[str, ...] | None) -> list[tuple[str, float]]:
        methods = fuse or config.RRF_FUSION_METHODS
        depth = max(50, k * 5)
        fused: dict[str, float] = {}
        for method in methods:
            ranked = self.search(query, k=depth, method=method)
            for rank, (cid, _) in enumerate(ranked, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_c + rank)
        ordered = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
        return [(cid, fused[cid]) for cid in ordered]

    # -- shared helpers ---------------------------------------------------------
    def _cosine_top(self, doc_vectors: np.ndarray, q_vector: np.ndarray,
                    k: int) -> list[tuple[str, float]]:
        """Manual numpy cosine similarity (no library similarity calls)."""
        q_norm = float(np.linalg.norm(q_vector))
        if q_norm == 0:
            return []
        dots = doc_vectors @ q_vector
        norms = np.linalg.norm(doc_vectors, axis=1)
        scores: dict[int, float] = {}
        for i in range(len(self.clause_ids)):
            if norms[i] > 0:
                value = float(dots[i]) / (float(norms[i]) * q_norm)
                if value > 0:
                    scores[i] = value
        return self._top(scores, k)

    def _top(self, scores: dict[int, float], k: int) -> list[tuple[str, float]]:
        ordered = sorted(scores, key=lambda i: (-scores[i], self.clause_ids[i]))
        return [(self.clause_ids[i], scores[i]) for i in ordered[:k] if scores[i] > 0]

    # -- unified entry point -----------------------------------------------------
    def search(self, query: str, k: int = 10, method: str = "bm25",
               fuse: tuple[str, ...] | None = None) -> list[tuple[str, float]]:
        if method not in config.RETRIEVAL_METHODS:
            raise ValueError(
                f"روش بازیابی نامعتبر است: «{method}» "
                f"(مجاز: {', '.join(config.RETRIEVAL_METHODS)})"
            )
        self.last_status = {}
        q_tokens = tokenize(query)
        if not q_tokens or self.size == 0 or k <= 0:
            return []
        if method == "tfidf":
            return self._tfidf(q_tokens, k)
        if method == "bm25":
            return self._bm25(q_tokens, k)
        if method == "lsa":
            return self._lsa(q_tokens, k)
        if method == "embedding":
            return self._embedding(query, q_tokens, k)
        return self._rrf(query, q_tokens, k, fuse)


@lru_cache(maxsize=4)
def get_default_index(dataset: str = "small") -> RetrievalIndex:
    directory = config.DATASET_DIRS[dataset]
    with open(directory / config.CLAUSES_FILE, encoding="utf-8") as fh:
        rows = json.load(fh)
    return RetrievalIndex(rows)


def search(query: str, k: int = 10, method: str = "bm25",
           index: RetrievalIndex | None = None) -> list[tuple[str, float]]:
    """SPEC §5 contract: [(clause_id, score), ...] over the default index."""
    return (index if index is not None else get_default_index()).search(query, k, method)


__all__ = ["RetrievalIndex", "search", "get_default_index", "doc_text"]