# موتور جستجوی بخشنامه با تشخیص اعتبار — Circular Search Engine with Validity Detection

A 100% offline Persian circular (بخشنامه) search engine that shows, for every
clause: a color-coded **validity status**, the **current effective text** of
amended clauses, an **exact citation** to the repealing/amending document, and a
transparent **reasoning path** — powered by hand-written Forward/Backward
Chaining over a reference graph. No GPU, no internet, no CDN, no ML frameworks.

- **Default mode (بدون LLM):** Regex + hand-written Naive Bayes extraction — fully standalone.
- **Optional mode (با LLM):** local Ollama (`qwen2.5:7b` / `gemma3:4b`) with a persistent disk cache; when Ollama is offline the app reads the cache or falls back gracefully with a clear Persian status message — it never crashes.

## Quick start (one line)

```bash
bash run.sh          # Linux / macOS / Git Bash
```

```bat
run.bat              Windows (cmd)
```

Then open **http://127.0.0.1:8000** (RTL Persian UI). API docs: `/docs`.

## Setup (first time only)

Python 3.11+ (tested on 3.12). All packages are pinned in `requirements.txt`
(allowed list only — zero `networkx` / `rank_bm25` / `langchain` / `llama_index` /
`scikit-learn` / `DEAP`):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # Linux/macOS
```

Datasets (`data/`), embedding vectors (`cache/embeddings/*.npy`) and experiment
results (`eval/results/`) are bundled — nothing needs to be downloaded to run.

To regenerate datasets: `python -m data_gen`
To re-run all experiments E1–E6: `python -m eval.run_experiments`
To run the full test suite: `python -m pytest -v`

## Offline checklist

- [x] Zero CDN / external HTTP links in `ui/` (local CSS/JS/SVG graph renderer, local font stack).
- [x] Embedding vectors cached on disk (`cache/embeddings/`, e5-small); manual numpy cosine.
- [x] LLM extraction cache in `cache/extract/` (content-hash + model keyed); offline → cache → graceful Regex+NB fallback.
- [x] No GPU required (CPU-only torch for embeddings; everything else pure Python/numpy).
- [x] Fixed `SEED=1404` in `config.py` for data generation and all multi-seed experiments.
- [x] One-line launch via `run.sh` / `run.bat` (uvicorn on 127.0.0.1:8000).

## Architecture

```text
config.py / schema.py      Central config + Pydantic models + Jalali date helpers
data_gen/                  Synthetic generator (S1–S14) + manual_20; gold from ground truth (anti-circular)
extract/                   M3 preprocessing, M4 Regex / Naive Bayes / Ollama LLM / hybrid extraction
graph/                     M5 reference graph (S2 expansion, health, stats) + M7 expansion (6 strategies)
inference/                 M8 Forward / Backward Chaining / Greedy + M9 Persian explainer
retrieval/                 M6 TF-IDF / BM25 / LSA (numpy SVD) / Embedding / RRF + M10 validator
api/                       M16 thin FastAPI layer (/search /clause /graph /compare /documents /eval/results)
ui/static/                 M11 offline RTL UI: search, side-by-side compare, evaluation views
eval/                      M12 hand-written metrics + E1–E6 runner; results/ CSVs, PNGs, error analysis
tests/                     M13 unit + S1–S14 + invalid-input + API + E2E (no-LLM & LLM-cached)
docs/                      semantics.md (authoritative rules) + report_template.md (final report)
```

Semantic rules (S1–S14: repeal, full-circular repeal, partial/multi-step
amendment, no-revival default, tabsera cascade + exception, supplement
neutrality, same-date conflict → نامشخص, dangling refs, cycles → نامشخص,
future effective dates / `as_of`, implicit references, distractors,
orthographic noise) are documented in [docs/semantics.md](docs/semantics.md).

## Demo guide (سناریوی نمایش)

1. **Search view (جستجو):** click a sample query, e.g. «مرخصی استحقاقی کارکنان»
   or «وام تسهیلات بانکی». Cards show status badges:
   سبز=معتبر، قرمز=منسوخ، زرد=اصلاح‌شده، خاکستری=جایگزین‌شده، بنفش=نامشخص.
   - Expand a red card: Persian reason sentence + exact citation (e.g. «لغو شده
     توسط بند ۱ بخشنامه شماره … مورخ …»).
   - Expand a yellow card: `current_text` + full version chain (زنجیره نسخه‌ها).
   - Click «نمایش زیرگراف» for the interactive SVG reasoning graph (drag/zoom).
2. **Validity over time:** set `as_of` to `1405/06/01` and re-search an S11
   clause — a future-dated repeal flips معتبر → منسوخ.
3. **Add a circular (افزودن بخشنامه):** open the form, enter a title/date and a
   clause text such as «بند ۱ بخشنامه شماره ۱۴۰۰/۱۰۱ مورخ ۱۴۰۰/۰۱/۰۱ به‌طور کامل
   لغو می‌گردد.» — the target clause turns red immediately (graph + index update
   incrementally, **no retraining**).
4. **Compare view (مقایسه):** same query, Baseline (BM25 + حریصانه) vs Full
   System (زنجیره پیشرو) side by side — e.g. on same-date mutual repeals the
   baseline says منسوخ while the full system correctly says نامشخص.
5. **Evaluation view (نتایج ارزیابی):** real E1–E6 tables, PNG charts and the
   categorized error analysis loaded from `GET /eval/results`.
6. **LLM mode:** switch to «با LLM». Without a local Ollama server the UI shows
   a clear Persian offline status and results remain correct (cache/fallback).

## Experiments (M12)

`python -m eval.run_experiments` runs E1–E6 across fixed seeds (1404, 2404,
3404) and writes real measurements to `eval/results/`:

| Experiment | Comparison | Outputs |
| --- | --- | --- |
| E1 | Regex / NB / Regex+NB / LLM extraction | `e1_extraction.csv`, `e1_extraction_f1.png` |
| E2 | TF-IDF / BM25 / LSA / Embedding / RRF + M10 threshold calibration | `e2_retrieval.csv`, `e2_threshold_calibration.*`, `e2_retrieval.png` |
| E3 | none / one_hop / BFS / DFS / bidirectional / Best-First expansion | `e3_expansion.csv`, `e3_expansion.png` |
| E4 | Forward / Backward / Greedy + scaling 100→10,000 clauses (F1=1.0 asserted) | `e4_inference.csv`, `e4_scaling.csv`, `e4_scaling.png`, `e4_status_f1.png` |
| E5 | BM25 only / BM25+Greedy / Full (no-LLM) end-to-end | `e5_end_to_end.csv`, `e5_end_to_end.png` |
| E6 | With/Without-LLM + ablation (−expansion, −temporal, −partial amendment) + runtime/memory | `e6_ablation.csv`, `e6_ablation.png`, `e6_runtime_memory.png` |

Plus `summary.csv` (mean ± std over seeds) and `error_analysis.json` / `.md`
(≥ 10 categorized real error cases with root causes).

## Tests (M13)

```bash
python -m pytest -v
```

Unit tests for every module, parameterized S1–S14 semantic tests (Macro-F1 = 1.0
for Forward & Backward on deterministic gold), a dedicated invalid-input suite
(empty result + Persian error hard rule), API integration tests, incremental
add-document tests, and end-to-end pipeline tests in **both** no-LLM and
LLM-cached modes.

## Limitations & Future Work

See the Limitations section of [docs/report_template.md](docs/report_template.md):
synthetic/templated data, implicit references («کلیه مقررات مغایر ملغی است»)
handled only partially, and the default no-revival assumption.
«ورودی شرایط متقاضی» (Applicant Conditions Input) is **out of scope** and listed
strictly as Future Work.