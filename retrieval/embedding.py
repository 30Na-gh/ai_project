"""M6: dense embedding backend (sentence-transformers ONLY for vectors).

Cosine similarity is computed manually with numpy in retrieval/index.py.
Vectors are cached per document in cache/embeddings/*.npy. If the library or
model weights are not available offline, `available` stays False and the
index gracefully falls back (Persian status message, no crash).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

import config

logger = config.get_logger(__name__)


class EmbeddingBackend:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME,
                 cache_dir: Path = config.CACHE_EMBEDDINGS_DIR):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self._model = None
        self._probed = False
        self._available = False
        self.error_fa = ""

    @property
    def available(self) -> bool:
        if not self._probed:
            self._probe()
        return self._available

    def _probe(self) -> None:
        self._probed = True
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                self.model_name, device="cpu",
                model_kwargs={"local_files_only": True},
                processor_kwargs={"local_files_only": True},
                config_kwargs={"local_files_only": True},
            )
            self._available = True
        except Exception as exc:  # offline / missing weights / missing library
            self._available = False
            self.error_fa = (
                "مدل تعبیه‌گذاری به‌صورت آفلاین در دسترس نیست؛ "
                "از روش جایگزین TF-IDF استفاده می‌شود."
            )
            logger.warning("%s (%s)", self.error_fa, exc)

    def _prefix(self, text: str, is_query: bool) -> str:
        if "e5" in self.model_name.lower():
            return ("query: " if is_query else "passage: ") + text
        return text

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray | None:
        if not self.available or not texts:
            return None
        try:
            vectors = self._model.encode(
                [self._prefix(t, is_query) for t in texts],
                convert_to_numpy=True, normalize_embeddings=False,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            self._available = False
            self.error_fa = "خطا در محاسبه بردارهای تعبیه؛ بازگشت به روش جایگزین."
            logger.warning("%s (%s)", self.error_fa, exc)
            return None

    def _doc_cache_path(self, text: str) -> Path:
        digest = hashlib.sha256(
            f"{self.model_name}|{text}".encode("utf-8")
        ).hexdigest()
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.model_name)
        return self.cache_dir / f"{slug}_{digest}.npy"

    def corpus_vectors(self, texts: list[str]) -> np.ndarray | None:
        """Per-document .npy cache: only uncached texts are encoded (incremental)."""
        if not self.available or not texts:
            return None
        rows: list[np.ndarray] = []
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for i, text in enumerate(texts):
            path = self._doc_cache_path(text)
            if path.exists():
                try:
                    rows.append(np.load(path))
                    continue
                except (OSError, ValueError):
                    pass
            rows.append(None)
            missing_indices.append(i)
            missing_texts.append(text)
        if missing_texts:
            encoded = self.encode(missing_texts)
            if encoded is None:
                return None
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            for j, i in enumerate(missing_indices):
                rows[i] = encoded[j]
                np.save(self._doc_cache_path(texts[i]), encoded[j])
        return np.vstack(rows)


__all__ = ["EmbeddingBackend"]