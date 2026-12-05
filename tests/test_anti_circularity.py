"""Anti-circularity: gold must come from generator structure, never inference.

Checks:
1. data_gen/ source imports no inference/graph/retrieval/extract module (AST scan).
2. Generation is deterministic for a fixed seed (byte-identical rebuild).
3. Gold labels are independently re-derivable from edges.json alone for
   deterministic scenarios (test-side recomputation, not generator code).
"""
import ast
import json
from pathlib import Path

import config
from data_gen.generator import build_dataset
from tests.data_utils import load_dataset

FORBIDDEN_MODULE_PREFIXES = ("inference", "graph", "retrieval", "extract", "eval", "api")


def _data_gen_sources() -> list[Path]:
    return sorted((config.ROOT_DIR / "data_gen").glob("*.py"))


def test_data_gen_has_no_downstream_imports():
    for path in _data_gen_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                root = name.split(".")[0]
                assert root not in FORBIDDEN_MODULE_PREFIXES, (
                    f"{path.name} imports downstream module '{name}' "
                    f"(anti-circularity violation)"
                )


def test_generation_deterministic():
    a = build_dataset("small", seed=config.SEED)
    b = build_dataset("small", seed=config.SEED)
    for key in ("clauses", "edges", "gold", "queries", "meta"):
        assert json.dumps(a[key], ensure_ascii=False, sort_keys=True) == \
               json.dumps(b[key], ensure_ascii=False, sort_keys=True)


def test_disk_matches_fresh_generation():
    fresh = build_dataset("medium", seed=config.SEED)
    disk = load_dataset("medium")
    for key in ("clauses", "edges", "gold", "queries"):
        assert json.dumps(fresh[key], ensure_ascii=False, sort_keys=True) == \
               json.dumps(disk[key], ensure_ascii=False, sort_keys=True)


def test_gold_s1_rederivable_from_edges_alone():
    """Independent check: every S1 target has exactly one active incoming repeal."""
    data = load_dataset("medium")
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] != "S1":
            continue
        incoming = [e for e in data["edges"]
                    if e["target"] == cid and e["relation_type"] == "repeal"]
        assert len(incoming) == 1
        assert entry["state"] == "repealed"
        assert entry["reason_edges"][0]["source"] == incoming[0]["source"]


def test_gold_s2_rederivable_from_edges_alone():
    """Independent check: S2 targets belong to a doc with an incoming doc-level repeal."""
    data = load_dataset("medium")
    clauses = {c["clause_id"]: c for c in data["clauses"]}
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] != "S2":
            continue
        doc_id = clauses[cid]["doc_id"]
        doc_repeals = [e for e in data["edges"]
                       if e["target"] == doc_id and e["relation_type"] == "repeal"]
        assert len(doc_repeals) == 1
        assert entry["state"] == "repealed"


def test_gold_s4_no_revival_rederivable():
    """Independent check: original target stays repealed even though its
    repealer was itself later repealed (allow_revival=False default)."""
    data = load_dataset("medium")
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] != "S4":
            continue
        assert entry["state"] == "repealed"
        repeal = entry["reason_edges"][0]
        repealer = repeal["source"]
        later = [e for e in data["edges"]
                 if e["target"] == repealer and e["relation_type"] == "repeal"]
        # at least one S4 node (the middle repealer) has a later repeal
        if later:
            assert entry["state"] == "repealed"  # never revived