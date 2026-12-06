"""Centralized configuration: paths, fixed SEED, parameters, logging.

All modules MUST import paths and parameters from here (single source of truth).
Target runtime: Python 3.11+ (code is 3.11-compatible).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
DATA_SMALL_DIR = DATA_DIR / "small"
DATA_MEDIUM_DIR = DATA_DIR / "medium"
DATA_LARGE_DIR = DATA_DIR / "large"
DATA_MANUAL_DIR = DATA_DIR / "manual_20"

CACHE_DIR = ROOT_DIR / "cache"
CACHE_EXTRACT_DIR = CACHE_DIR / "extract"
CACHE_EMBEDDINGS_DIR = CACHE_DIR / "embeddings"

EVAL_DIR = ROOT_DIR / "eval"
EVAL_RESULTS_DIR = EVAL_DIR / "results"

UI_DIR = ROOT_DIR / "ui"
UI_STATIC_DIR = UI_DIR / "static"

DOCS_DIR = ROOT_DIR / "docs"

DATASET_DIRS = {
    "small": DATA_SMALL_DIR,
    "medium": DATA_MEDIUM_DIR,
    "large": DATA_LARGE_DIR,
    "manual_20": DATA_MANUAL_DIR,
}

CLAUSES_FILE = "clauses.json"
EDGES_FILE = "edges.json"
GOLD_FILE = "gold.json"
QUERIES_FILE = "queries.json"
META_FILE = "meta.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 1404  # fixed master seed for data generation and all experiments
DATASET_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Dataset parameters
# ---------------------------------------------------------------------------
DATASET_TARGET_CLAUSES = {
    "small": 100,
    "medium": 1000,
    "large": 10000,
}
MANUAL_DOC_COUNT = 20

# Scenario instances per scenario tag (S1..S14) per dataset.
SCENARIO_INSTANCES = {
    "small": 1,
    "medium": 8,
    "large": 40,
}
SCENARIO_TAGS = [f"S{i}" for i in range(1, 15)]
MIN_SCENARIO_SAMPLES_MEDIUM = 5

QUERY_COUNTS = {
    "small": 40,
    "medium": 50,
    "large": 60,
}

# Default reference date ("today") used for gold computation and as_of filtering.
DEFAULT_AS_OF = "1404/09/30"

# ---------------------------------------------------------------------------
# Semantic / inference parameters
# ---------------------------------------------------------------------------
ALLOW_REVIVAL_DEFAULT = False

RELATION_TYPES = ("repeal", "amend", "supplement", "exception", "supersede")
SCOPE_TYPES = ("full", "partial")
CLAUSE_TYPES = ("بند", "تبصره", "ماده")
STATUS_STATES = ("valid", "repealed", "amended", "superseded", "unknown")

# Persian status labels (UI / explanations)
STATUS_LABELS_FA = {
    "valid": "معتبر",
    "repealed": "منسوخ",
    "amended": "اصلاح‌شده",
    "superseded": "جایگزین‌شده",
    "unknown": "نامشخص",
}

# Persian relation labels (explanations / UI)
RELATION_LABELS_FA = {
    "repeal": "لغو",
    "amend": "اصلاح",
    "supplement": "الحاق",
    "exception": "استثنا",
    "supersede": "جایگزینی",
}

# Retrieval defaults (used by M6, centralized here for reproducibility)
RETRIEVAL_METHODS = ("tfidf", "bm25", "lsa", "embedding", "rrf")
BM25_K1 = 1.5
BM25_B = 0.75
LSA_COMPONENTS = 64
LSA_MAX_TERMS = 4096  # vocabulary cap for the dense LSA matrix (memory bound)
RRF_C = 60
RRF_FUSION_METHODS = ("tfidf", "bm25")
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_FALLBACK_METHOD = "tfidf"  # graceful offline fallback when weights absent

# M10 validation thresholds (calibrated by E2: Youden's J over positive labeled
# queries vs unrelated Persian negatives; see eval/results/e2_threshold_calibration.json)
MIN_QUERY_CHARS = 3
SIMILARITY_THRESHOLDS = {
    "tfidf": 0.10435,
    "bm25": 2.887534,
    "lsa": 0.213211,
    "embedding": 0.842762,
    "rrf": 0.016133,
}

# M7 graph expansion
EXPANSION_STRATEGIES = ("none", "one_hop", "bfs", "dfs", "bidirectional", "best_first")
EXPANSION_SCORE_DECAY = 0.85  # best-first score decay per hop

# Ollama (M4 / M15) — local only, graceful fallback when unavailable
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODELS = ("qwen2.5:7b", "gemma3:4b")
LLM_TEMPERATURE = 0.0
OLLAMA_HEALTH_TIMEOUT = 2.0  # seconds; short probe so offline fallback is fast
OLLAMA_REQUEST_TIMEOUT = 120.0

# M15 optional extensions (inference/optional/)
GA_POPULATION_SIZE = 12
GA_GENERATIONS = 15
GA_TOURNAMENT_K = 3
GA_ELITISM = 2
GA_CROSSOVER_RATE = 0.9
GA_MUTATION_RATE = 0.25
GA_MUTATION_SIGMA = 0.15  # Gaussian sigma as a fraction of the gene range
BM25_TUNE_BOUNDS = {"k1": (0.2, 3.0), "b": (0.0, 1.0)}
HC_STEP = 0.1  # neighbor step as a fraction of the gene range
HC_MAX_STEPS = 60
ASTAR_CONFIDENCE_PENALTY = 1.0  # edge cost = 1 + penalty * (1 - confidence)

# M4 extraction
EXTRACTION_MODES = ("regex", "nb", "regex_nb", "llm", "hybrid")
NB_LAPLACE_ALPHA = 1.0
NB_MIN_CONFIDENCE = 0.35  # below this, NB abstains (returns "none")
REGEX_CONFIDENCE = 0.95

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_LEVEL = logging.INFO


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a single shared stream handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(LOG_LEVEL)
        logger.propagate = False
    return logger