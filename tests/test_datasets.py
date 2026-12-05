"""Dataset integrity, sizes, S1-S14 coverage and gold consistency (M2)."""
import pytest

import config
from schema import Clause, Edge, Gold, Query, compare_jalali
from tests.data_utils import has_persian, load_dataset

SYNTHETIC = ["small", "medium", "large"]
ALL_DATASETS = SYNTHETIC + ["manual_20"]


@pytest.mark.parametrize("name", ALL_DATASETS)
class TestDatasetIntegrity:
    def test_files_exist_and_parse(self, name):
        data = load_dataset(name)
        assert data["clauses"] and data["gold"] and data["meta"]

    def test_clauses_validate(self, name):
        for raw in load_dataset(name)["clauses"]:
            Clause(**raw)

    def test_edges_validate(self, name):
        for raw in load_dataset(name)["edges"]:
            Edge(**raw)

    def test_queries_validate(self, name):
        for raw in load_dataset(name)["queries"]:
            Query(**raw)

    def test_gold_validate(self, name):
        Gold(load_dataset(name)["gold"])

    def test_clause_ids_unique(self, name):
        ids = [c["clause_id"] for c in load_dataset(name)["clauses"]]
        assert len(ids) == len(set(ids))

    def test_gold_covers_every_clause(self, name):
        data = load_dataset(name)
        assert set(data["gold"]) == {c["clause_id"] for c in data["clauses"]}

    def test_edge_sources_exist(self, name):
        data = load_dataset(name)
        ids = {c["clause_id"] for c in data["clauses"]}
        assert all(e["source"] in ids for e in data["edges"])

    def test_dangling_targets_only_s9(self, name):
        data = load_dataset(name)
        known = {c["clause_id"] for c in data["clauses"]} | {
            c["doc_id"] for c in data["clauses"]}
        for e in data["edges"]:
            if e["target"] not in known:
                assert e["target"].startswith("doc_missing")

    def test_gold_reason_edges_subset_of_edges(self, name):
        data = load_dataset(name)
        edge_keys = {Edge(**e).key() for e in data["edges"]}
        for entry in data["gold"].values():
            for e in entry["reason_edges"]:
                assert Edge(**e).key() in edge_keys

    def test_query_relevant_ids_exist(self, name):
        data = load_dataset(name)
        ids = {c["clause_id"] for c in data["clauses"]}
        for q in data["queries"]:
            assert q["relevant_clause_ids"]
            assert all(cid in ids for cid in q["relevant_clause_ids"])

    def test_query_text_is_persian(self, name):
        for q in load_dataset(name)["queries"]:
            assert has_persian(q["text"])

    def test_clause_text_is_persian(self, name):
        for c in load_dataset(name)["clauses"]:
            assert has_persian(c["text"])

    def test_meta_counts_match(self, name):
        data = load_dataset(name)
        meta = data["meta"]
        assert meta["clause_count"] == len(data["clauses"])
        assert meta["edge_count"] == len(data["edges"])
        assert meta["query_count"] == len(data["queries"])
        assert meta["version"] == config.DATASET_VERSION


@pytest.mark.parametrize("name", SYNTHETIC)
def test_dataset_sizes(name):
    data = load_dataset(name)
    assert len(data["clauses"]) == config.DATASET_TARGET_CLAUSES[name]


def test_manual_20_has_20_documents():
    data = load_dataset("manual_20")
    docs = {c["doc_id"] for c in data["clauses"]}
    assert len(docs) == config.MANUAL_DOC_COUNT
    assert data["meta"]["manual"] is True


@pytest.mark.parametrize("tag", config.SCENARIO_TAGS)
def test_medium_scenario_coverage_at_least_5(tag):
    gold = load_dataset("medium")["gold"]
    count = sum(1 for e in gold.values() if e["scenario_tag"] == tag)
    assert count >= config.MIN_SCENARIO_SAMPLES_MEDIUM, f"{tag}: {count} < 5"


@pytest.mark.parametrize("tag", config.SCENARIO_TAGS)
def test_manual_20_covers_every_scenario(tag):
    gold = load_dataset("manual_20")["gold"]
    assert any(e["scenario_tag"] == tag for e in gold.values())


def test_medium_query_count_in_range():
    queries = load_dataset("medium")["queries"]
    assert 40 <= len(queries) <= 60


@pytest.mark.parametrize("name", SYNTHETIC)
def test_scenario_state_expectations(name):
    data = load_dataset(name)
    gold, clauses = data["gold"], {c["clause_id"]: c for c in data["clauses"]}
    for cid, entry in gold.items():
        tag, state = entry["scenario_tag"], entry["state"]
        if tag in ("S1", "S2", "S14"):
            assert state == "repealed"
        elif tag == "S3":
            assert state == "amended"
        elif tag in ("S8", "S10"):
            assert state == "unknown"
        elif tag in ("S7", "S9", "S11", "S12", "S13"):
            assert state == "valid"
        elif tag == "S4":
            assert state == "repealed"  # no revival: both chain nodes repealed
        elif tag == "S5":
            assert state in ("amended", "repealed")
        elif tag == "S6":
            assert state in ("repealed", "valid")  # cascade or exception
        if state == "valid" and not entry["reason_edges"]:
            assert entry["current_text"] == clauses[cid]["text"]


def test_s5_amended_current_text_is_last_amendment():
    """Independent recomputation from edges only (test-side, not generator)."""
    data = load_dataset("medium")
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] == "S5" and entry["state"] == "amended":
            amends = [e for e in data["edges"]
                      if e["target"] == cid and e["relation_type"] == "amend"]
            amends.sort(key=lambda e: tuple(map(int, e["effective_date"].split("/"))))
            assert entry["current_text"] == amends[-1]["new_text"]
            assert len(entry["version_chain"]) == len(amends) + 1
            assert entry["version_chain"][-1]["text"] == amends[-1]["new_text"]


def test_s11_future_effective_dates_inactive_at_default_as_of():
    data = load_dataset("medium")
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] == "S11":
            assert entry["state"] == "valid"
            incoming = [e for e in data["edges"] if e["target"] == cid]
            assert incoming
            for e in incoming:
                assert compare_jalali(e["effective_date"], config.DEFAULT_AS_OF) > 0


def test_s8_mutual_repeal_same_date():
    data = load_dataset("medium")
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] == "S8":
            assert entry["state"] == "unknown"
            assert len(entry["reason_edges"]) == 2
            dates = {e["effective_date"] for e in entry["reason_edges"]}
            assert len(dates) == 1


def test_s6_tabsara_cascade_cites_parent_repeal():
    data = load_dataset("medium")
    clauses = {c["clause_id"]: c for c in data["clauses"]}
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] == "S6" and clauses[cid]["clause_type"] == "تبصره":
            parent = clauses[cid]["parent_clause_id"]
            assert parent is not None
            parent_repeals = [e for e in entry["reason_edges"]
                              if e["target"] == parent and e["relation_type"] == "repeal"]
            assert parent_repeals, "tabsera must cite the parent repeal"


def test_s14_noise_present_in_text():
    data = load_dataset("medium")
    clauses = {c["clause_id"]: c for c in data["clauses"]}
    noisy_chars = set("يك٠١٢٣٤٥٦٧٨٩َُِ")
    found = 0
    for cid, entry in data["gold"].items():
        if entry["scenario_tag"] == "S14":
            text = clauses[cid]["text"]
            if noisy_chars & set(text):
                found += 1
    assert found >= 5


def test_supplement_never_in_reason_edges():
    for name in ALL_DATASETS:
        for entry in load_dataset(name)["gold"].values():
            assert all(e["relation_type"] != "supplement"
                       for e in entry["reason_edges"])