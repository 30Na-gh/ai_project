# Project Progress Tracker

> Every agent session MUST read this file before starting and update its section upon completing a phase.

## Status Summary
- [x] Phase 1: Infrastructure, Schema & Synthetic Data Generator (M0, M1, M2)
- [x] Phase 2: Reference Graph, Status Inference & Explanations (M5, M8, M9 + S1–S14)
- [ ] Phase 3: Preprocessing, Extraction, Retrieval, Graph Expansion & Validation (M3, M4, M6, M7, M10)
- [ ] Phase 4: Thin FastAPI Layer & Offline RTL Web UI (M16, M11)
- [ ] Phase 5: Evaluation Suite E1–E6, E2E Tests & Final Docs (M12, M13, M14)
- [ ] Phase 6 (Optional): CSP, Genetic Algorithm & A* (M15)
- [ ] Phase 7: Final Strict QA Audit

---

## Phase 1 Log
- Status: COMPLETE (2026-12-05) — `pytest -v`: **184 passed, 0 failed, 0 errors**; `verify_phase.ps1`: all PASS (zero forbidden libraries, zero CDN links).
- Environment note: Python 3.11 is not installed on this machine; `.venv` rebuilt with **Python 3.12.10** (closest available). All code is strictly 3.11-compatible. Installed for Phase 1: `numpy==2.5.5`, `pydantic==2.14.4`, `pytest==9.2.0`. Remaining pinned packages in `requirements.txt` (sentence-transformers, ollama, fastapi, uvicorn, matplotlib) are installed in their respective later phases.
- Files created:
  - `config.py` — paths (`ROOT_DIR`, `DATASET_DIRS`, `CACHE_*`, `EVAL_RESULTS_DIR`, `UI_STATIC_DIR`), `SEED=1404`, `DATASET_VERSION="1.0.0"`, `DATASET_TARGET_CLAUSES={small:100, medium:1000, large:10000}`, `SCENARIO_INSTANCES={small:1, medium:8, large:40}`, `QUERY_COUNTS={small:40, medium:50, large:60}`, `DEFAULT_AS_OF="1404/09/30"`, `ALLOW_REVIVAL_DEFAULT=False`, relation/scope/clause-type/state constants, `STATUS_LABELS_FA`, BM25/LSA/RRF/embedding/Ollama parameters, `get_logger(name)`.
  - `schema.py` — Pydantic models `Clause`, `Edge` (effective_date defaults to date; `Edge.key() -> (source, target, relation_type, effective_date)`), `Query`, `GoldEntry`, `Gold` (RootModel mapping with `.entry(cid)` / `.by_scenario(tag)`), `Status`. Jalali helpers: `is_jalali_leap_year(year)` (33-year cycle), `jalali_month_length(year, month)`, `validate_jalali_date(date_str)` (strict, Persian errors), `parse_jalali_tuple(date_str) -> tuple[int,int,int]`, `compare_jalali(a,b) -> -1|0|1`, `jalali_le`, `jalali_lt`.
  - `requirements.txt` — pinned allowed packages only; zero forbidden libraries.
  - `docs/semantics.md` — authoritative S1–S14 rules table + gold conventions (current_text rules, version_chain format `{date,text,source}`, reason_edges policy: supplement never included; S2 gold keeps doc-level edge; S11 gold computed at `DEFAULT_AS_OF`; no-revival default).
  - `data_gen/__init__.py`, `data_gen/templates.py` (12 Persian topics, body/relation templates, `to_persian_digits`, `to_arabic_digits`, `clause_ref_phrase`, `doc_ref_phrase`, `apply_orthographic_noise` for S14), `data_gen/generator.py`, `data_gen/manual_20.py`, `data_gen/__main__.py` (CLI: `python -m data_gen`).
  - Full M0 directory skeleton: `api/`, `extract/`, `graph/`, `inference/`, `retrieval/`, `ui/static/`, `cache/extract/`, `cache/embeddings/`, `eval/results/`, `tests/`, `docs/`, `data/{small,medium,large,manual_20}/`.
  - Generated datasets (UTF-8 JSON, on disk): `data/small/` (48 docs, 100 clauses, 18 edges, 40 queries), `data/medium/` (415 docs, 1000 clauses, 142 edges, 50 queries), `data/large/` (3187 docs, 10000 clauses, 711 edges, 60 queries), `data/manual_20/` (20 hand-crafted docs, 32 clauses, 18 edges, 20 queries). Each dir: `clauses.json`, `edges.json`, `gold.json`, `queries.json`, `meta.json` (version/seed/counts/scenario_counts).
  - Tests: `tests/conftest.py`, `tests/data_utils.py`, `tests/test_jalali.py`, `tests/test_schema.py`, `tests/test_config.py`, `tests/test_datasets.py`, `tests/test_anti_circularity.py`, `tests/test_manual_20.py`, `tests/test_forbidden.py`.
- Key interfaces / paths:
  - `data_gen.generator.GroundTruthBuilder(seed)` — scenario builders `s1()`…`s14()`, `new_doc(topic, date, n_clauses, with_tabsara=False)`, `add_edge(source, target, relation, date, effective_date=None, scope="full", new_text=None)`, `set_gold(...)`, `filler_doc(n)`.
  - `data_gen.generator.build_dataset(name, seed=config.SEED) -> dict` (keys: clauses/edges/gold/queries/meta); `write_dataset(data, out_dir)`; `generate_all() -> dict[str, dict]`; `add_jalali_days(date_str, days) -> str`; `build_queries(builder, count, seed) -> list[dict]`.
  - `data_gen.manual_20.build_manual_dataset() -> dict` — fully hand-written docs/edges/gold (independent of generator RNG).
- Anti-circularity: gold recorded directly at ground-truth construction time; AST test proves `data_gen/` imports no `inference/graph/retrieval/extract/eval/api` module; determinism tests (same-seed rebuild byte-identical; disk == fresh generation); independent test-side re-derivation of S1/S2/S4/S5 gold from `edges.json` alone.
- Scenario coverage (gold tag counts, medium): S1=8, S2=40, S3=8, S4=16, S5=8, S6=16, S7=8, S8=16, S9=8, S10=24, S11=8, S12=8, S13=29, S14=8 — all ≥ 5. manual_20 covers all 14 tags.
- Test summary: 184 tests — test_jalali 34, test_schema 29, test_config 7, test_datasets 98, test_anti_circularity 6, test_manual_20 8, test_forbidden 2.
- Phase 2 NOT started (strict phase isolation respected).

## Phase 2 Log
- Status: COMPLETE (2026-12-05) — `pytest -v`: **387 passed, 0 failed, 0 errors** (184 Phase 1 + 203 new); `verify_phase.ps1`: all PASS (zero forbidden libraries, zero CDN links).
- Files created:
  - `graph/__init__.py`, `graph/ref_graph.py` (M5) — hand-written `@dataclass Graph` (NO graph libraries): adjacency dicts `out_edges`/`in_edges` over **expanded** edges; UTF-8 JSON load/save; S2 full-circular repeal auto-expansion to every clause with provenance link back to the original doc-level edge; incremental `add_document()`/`remove_document()` (re-indexes, resolves previously dangling targets); `validate_health()` (dangling S9, cycles S10, invalid Jalali dates with Persian errors); `stats()` (node/edge counts, relation distribution, max/avg chain length via SCC-condensation longest-path DP). Includes hand-written **iterative Tarjan SCC** `strongly_connected_components(nodes, adj)` (safe for 10k+ nodes, reused by M8).
  - `inference/__init__.py`, `inference/engine.py` (M8) — pure Python: temporal **Forward Chaining** to fixed point (main), goal-driven **Backward Chaining** with memoization + active-path cycle detection + `ProofTree`, and **Greedy** baseline (newest effective date wins; intentionally no cycle/cascade logic). Enforces all `docs/semantics.md` rules: S1 explicit repeal, S2 expansion (reasons stay doc-level), S3/S5 chronological amendments (`current_text` + `version_chain`, later repeal overrides), S4 no-revival default (`allow_revival` toggle recomputes to fixed point), S6 tabsera cascade + exception exemption (cites parent repeal), S7 supplement neutrality (never in reasons), S8 same-date mutual repeal → `unknown`, S9 dangling ignored without crash, S10 cycles → `unknown` (SCC; also propagated to affected dependents), S11 `as_of` filtering (`as_of=None` → `config.DEFAULT_AS_OF`). Repeal is terminal (later amendments never revive).
  - `inference/explainer.py` (M9) — `explain(status, graph, clause_id=None) -> dict`: Persian reason sentences per state (direct repeal citation, doc-level repeal, tabsera cascade «به تبع لغو بند والد», exception exemption, amendment with last-date, supersede, same-date conflict «تعارض», cycle «ارجاع حلقوی»), `version_chain`, structured `citations` + serialized `reason_edges` for UI; `fa_digits()` helper. Engine fills `Status.explanation_text` from it.
  - Tests: `tests/test_ref_graph.py` (17), `tests/test_explainer.py` (14), `tests/test_inference_unit.py` (36), `tests/test_inference_scenarios.py` (136).
- Files modified:
  - `config.py` — added `RELATION_LABELS_FA` (Persian relation labels for M9/UI).
  - `tests/data_utils.py` — added crafted-graph helpers `make_clause(...)`, `make_edge(...)` for unit tests.
- Key interfaces / paths:
  - `graph.ref_graph.Graph` — fields `clauses: dict[str, Clause]`, `edges: list[Edge]` (original order), `out_edges`/`in_edges: dict[str, list[Edge]]`, `doc_clauses`, `expanded_edges`; methods `load(clauses_path, edges_path)`, `from_dataset(name)`, `save(clauses_path, edges_path)`, `add_document(clauses, edges=None) -> list[str]`, `remove_document(doc_id) -> list[str]`, `origin_of(edge) -> Edge`, `origin_index(edge) -> int`, `children_map()`, `find_cycles()`, `validate_health() -> dict`, `stats() -> dict`. Constant `STATE_CHANGING = ("repeal", "amend", "supersede")`.
  - `inference.engine.infer(subgraph, method="forward", as_of=None, allow_revival=config.ALLOW_REVIVAL_DEFAULT) -> dict[str, Status]` (SPEC §5 contract; methods: `forward`/`forward_chaining`, `backward`/`backward_chaining`, `greedy`; invalid method → Persian `ValueError`).
  - `inference.engine.forward_chain(graph, as_of=None, allow_revival=False) -> dict[str, Status]`; `backward_chain(graph, as_of=None, allow_revival=False) -> tuple[dict[str, Status], dict[str, ProofTree]]`; `greedy(graph, as_of=None, allow_revival=False) -> dict[str, Status]`; `@dataclass ProofTree(clause_id, state, rule, edges, children)` (rules: `default_valid`, `repeal`, `amend`, `supersede`, `cycle`, `unknown_source`, `revival`, `cascade`, `exception`).
  - `inference.explainer.explain(status, graph, clause_id=None) -> dict` (keys: `clause_id`, `state`, `state_label_fa`, `explanation_text`, `current_text`, `version_chain`, `confidence`, `reason_edges`, `citations`).
- F1 verification: parameterized suite asserts hand-written **Macro-F1 = 1.0** AND exact per-clause match (state, `current_text`, ordered `reason_edges` keys, `version_chain`) for **every S1–S14 tag × {forward, backward} × {small, medium, large, manual_20}** (112 tests), plus full-dataset exact-gold match (8 tests) and forward/backward equivalence (4 tests). S8/S9/S10 exact defined behavior, S11 `as_of` toggle, and S2 doc-level reason convention explicitly re-tested.
- Test summary: 387 total — Phase 1: 184; Phase 2: test_ref_graph 17, test_explainer 14, test_inference_unit 36 (revival fixed point incl. 8-chain forward/backward agreement, supersede, multi-level cascade, greedy naivety, ProofTree rules, confidence, invalid method), test_inference_scenarios 136.
- Phase 3 NOT started (strict phase isolation respected).

## Phase 3 Log
- Status: Pending
- Files created:
- Key interfaces / paths:
- Test summary:

## Phase 4 Log
- Status: Pending
- Files created:
- Key interfaces / paths:
- Test summary:

## Phase 5 Log
- Status: Pending
- Files created:
- Key interfaces / paths:
- Test summary:

## Phase 6 Log (Optional)
- Status: Pending
- Files created:
- Key interfaces / paths:
- Test summary:

## Phase 7 QA Audit Log
- Status: Pending
- Findings & fixes:
