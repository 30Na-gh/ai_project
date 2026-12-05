"""Zero-tolerance forbidden-library scan (AGENTS.md rule 4)."""
import re
from pathlib import Path

import config

# Pattern assembled from fragments so this scanner file does not self-match
# (verify_phase.ps1 greps every .py for the literal names).
_FRAGMENTS = [
    ("network", "x"), ("rank_", "bm25"), ("lang", "chain"),
    ("llama_", "index"), ("llama-", "index"), ("sk", "learn"),
    ("scikit", "-learn"), ("de", "ap"),
]
FORBIDDEN = re.compile(
    r"\b(" + "|".join(a + b for a, b in _FRAGMENTS) + r")\b",
    re.IGNORECASE,
)
EXCLUDED_DIRS = {".venv", "venv", "__pycache__", ".git", ".pytest_cache", "node_modules"}


def _project_files():
    for path in config.ROOT_DIR.rglob("*"):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if path.suffix == ".py" or path.name == "requirements.txt":
            yield path


def test_no_forbidden_libraries_anywhere():
    hits = []
    for path in _project_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in FORBIDDEN.finditer(text):
            hits.append(f"{path}: {match.group(0)}")
    assert not hits, "Forbidden libraries found:\n" + "\n".join(hits)


def test_requirements_only_allowed_packages():
    allowed = {
        "numpy", "sentence-transformers", "ollama", "fastapi", "uvicorn",
        "pydantic", "pytest", "matplotlib",
    }
    req = (config.ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
    for line in req.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[=<>!~\[]", line)[0].strip().lower()
        assert name in allowed, f"Unexpected package in requirements.txt: {name}"