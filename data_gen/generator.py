"""Synthetic dataset generator (M2) — pure Python, random.Random(SEED).

Anti-circularity: the ground-truth structure (documents, clauses, edges) is built
FIRST, Persian text is rendered from templates, and gold labels are recorded
directly at construction time. This module NEVER imports inference/ or graph/.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import config
from schema import jalali_month_length, parse_jalali_tuple
from data_gen import templates as T


def add_jalali_days(date_str: str, days: int) -> str:
    """Shift a Jalali date forward by N days (pure tuple arithmetic)."""
    y, m, d = parse_jalali_tuple(date_str)
    d += days
    while d > jalali_month_length(y, m):
        d -= jalali_month_length(y, m)
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return f"{y:04d}/{m:02d}/{d:02d}"


class GroundTruthBuilder:
    """Builds documents/clauses/edges and records gold labels from structure."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.clauses: list[dict] = []
        self.edges: list[dict] = []
        self.gold: dict[str, dict] = {}
        self.docs: dict[str, dict] = {}
        self._clause_index: dict[str, dict] = {}
        self._doc_seq = 0

    # -- low-level construction --------------------------------------------
    def _rand_date(self) -> str:
        y = self.rng.randint(1398, 1402)
        m = self.rng.randint(1, 12)
        d = self.rng.randint(1, 28)
        return f"{y:04d}/{m:02d}/{d:02d}"

    def new_doc(self, topic: dict, date: str, n_clauses: int,
                with_tabsara: bool = False) -> tuple[str, list[str]]:
        self._doc_seq += 1
        doc_id = f"doc_{self._doc_seq:05d}"
        year = int(date[:4])
        number = f"{year}/{100 + self._doc_seq}"
        title = T.render_doc_title(self.rng, topic, number)
        clause_ids: list[str] = []
        regular = n_clauses - 1 if with_tabsara and n_clauses >= 2 else n_clauses
        for j in range(1, regular + 1):
            ctype = "ماده" if j == 1 and self.rng.random() < 0.3 else "بند"
            cid = self._add_clause(doc_id, title, number, date, topic,
                                   ctype, str(j), None, j)
            clause_ids.append(cid)
        if with_tabsara and n_clauses >= 2:
            cid = self._add_clause(doc_id, title, number, date, topic,
                                   "تبصره", "1", clause_ids[0], regular + 1)
            clause_ids.append(cid)
        self.docs[doc_id] = {
            "doc_id": doc_id, "number": number, "date": date,
            "title": title, "topic_key": topic["key"], "topic_fa": topic["fa"],
            "clause_ids": clause_ids,
        }
        return doc_id, clause_ids

    def _add_clause(self, doc_id: str, title: str, number: str, date: str,
                    topic: dict, ctype: str, cnumber: str,
                    parent: str | None, seq: int) -> str:
        cid = f"{doc_id}_c{seq:02d}"
        text = T.render_body(self.rng, topic)
        clause = {
            "clause_id": cid, "doc_id": doc_id, "title": title,
            "number": cnumber, "date": date, "topic": topic["fa"],
            "clause_type": ctype, "parent_clause_id": parent, "text": text,
        }
        self.clauses.append(clause)
        self._clause_index[cid] = clause
        self.gold[cid] = {
            "state": "valid", "current_text": text, "reason_edges": [],
            "scenario_tag": None, "version_chain": [],
        }
        return cid

    def filler_doc(self, n_clauses: int) -> str:
        topic = self.rng.choice(T.TOPICS)
        doc_id, _ = self.new_doc(topic, self._rand_date(), n_clauses,
                                 with_tabsara=n_clauses >= 3 and self.rng.random() < 0.25)
        return doc_id

    def mutate_text(self, cid: str, new_text: str) -> None:
        self._clause_index[cid]["text"] = new_text
        if self.gold[cid]["state"] != "amended":
            self.gold[cid]["current_text"] = new_text

    def append_text(self, cid: str, extra: str) -> None:
        self.mutate_text(cid, self._clause_index[cid]["text"] + " " + extra)

    def add_edge(self, source: str, target: str, relation: str, date: str,
                 effective_date: str | None = None, scope: str = "full",
                 new_text: str | None = None) -> dict:
        edge = {
            "source": source, "target": target, "relation_type": relation,
            "date": date, "effective_date": effective_date or date,
            "scope": scope, "new_text": new_text,
            "confidence": 1.0, "low_confidence_flag": False,
        }
        self.edges.append(edge)
        return edge

    def set_gold(self, cid: str, state: str, reason_edges: list[dict],
                 tag: str, current_text: str | None = None,
                 version_chain: list[dict] | None = None) -> None:
        entry = self.gold[cid]
        entry["state"] = state
        entry["reason_edges"] = reason_edges
        entry["scenario_tag"] = tag
        if current_text is not None:
            entry["current_text"] = current_text
        entry["version_chain"] = version_chain or []

    def _ref(self, cid: str) -> str:
        c = self._clause_index[cid]
        doc = self.docs[c["doc_id"]]
        return T.clause_ref_phrase(c["clause_type"], c["number"],
                                   doc["number"], doc["date"])

    def _doc_ref(self, doc_id: str) -> str:
        doc = self.docs[doc_id]
        return T.doc_ref_phrase(doc["number"], doc["date"])

    def _version_entry(self, date: str, text: str, source: str) -> dict:
        return {"date": date, "text": text, "source": source}

    # -- scenario builders (gold recorded directly from structure) ----------
    def s1(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, olds = self.new_doc(topic, d0, 1)
        a = olds[0]
        d1 = add_jalali_days(d0, self.rng.randint(40, 200))
        _, news = self.new_doc(topic, d1, 1)
        b = news[0]
        self.append_text(b, T.repeal_clause_sentence(self._ref(a)))
        e = self.add_edge(b, a, "repeal", d1)
        self.set_gold(a, "repealed", [e], "S1")

    def s2(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        old_doc, olds = self.new_doc(topic, d0, self.rng.randint(4, 6))
        d1 = add_jalali_days(d0, self.rng.randint(40, 200))
        _, news = self.new_doc(topic, d1, 1)
        b = news[0]
        self.append_text(b, T.repeal_doc_sentence(self._doc_ref(old_doc)))
        e = self.add_edge(b, old_doc, "repeal", d1, scope="full")
        for cid in olds:
            self.set_gold(cid, "repealed", [e], "S2")

    def s3(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, olds = self.new_doc(topic, d0, 1)
        a = olds[0]
        orig = self._clause_index[a]["text"]
        d1 = add_jalali_days(d0, self.rng.randint(40, 200))
        _, news = self.new_doc(topic, d1, 1)
        b = news[0]
        nt = T.render_body(self.rng, topic)
        self.append_text(b, T.amend_sentence(self._ref(a), nt))
        e = self.add_edge(b, a, "amend", d1, scope="partial", new_text=nt)
        chain = [self._version_entry(d0, orig, a), self._version_entry(d1, nt, b)]
        self.set_gold(a, "amended", [e], "S3", current_text=nt, version_chain=chain)

    def s4(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, ca = self.new_doc(topic, d0, 1)
        d1 = add_jalali_days(d0, self.rng.randint(40, 150))
        _, cb = self.new_doc(topic, d1, 1)
        d2 = add_jalali_days(d1, self.rng.randint(40, 150))
        _, cc = self.new_doc(topic, d2, 1)
        a, b, c = ca[0], cb[0], cc[0]
        self.append_text(b, T.repeal_clause_sentence(self._ref(a)))
        self.append_text(c, T.repeal_clause_sentence(self._ref(b)))
        e1 = self.add_edge(b, a, "repeal", d1)
        e2 = self.add_edge(c, b, "repeal", d2)
        self.set_gold(a, "repealed", [e1], "S4")  # no revival
        self.set_gold(b, "repealed", [e2], "S4")

    def s5(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, ca = self.new_doc(topic, d0, 1)
        a = ca[0]
        orig = self._clause_index[a]["text"]
        d1 = add_jalali_days(d0, self.rng.randint(40, 150))
        _, cb = self.new_doc(topic, d1, 1)
        d2 = add_jalali_days(d1, self.rng.randint(40, 150))
        _, cc = self.new_doc(topic, d2, 1)
        b, c = cb[0], cc[0]
        nt1 = T.render_body(self.rng, topic)
        nt2 = T.render_body(self.rng, topic)
        self.append_text(b, T.amend_sentence(self._ref(a), nt1))
        self.append_text(c, T.amend_sentence(self._ref(a), nt2))
        e1 = self.add_edge(b, a, "amend", d1, scope="partial", new_text=nt1)
        e2 = self.add_edge(c, a, "amend", d2, scope="partial", new_text=nt2)
        chain = [self._version_entry(d0, orig, a),
                 self._version_entry(d1, nt1, b),
                 self._version_entry(d2, nt2, c)]
        if self.rng.random() < 0.3:
            d3 = add_jalali_days(d2, self.rng.randint(40, 150))
            _, cd = self.new_doc(topic, d3, 1)
            d = cd[0]
            self.append_text(d, T.repeal_clause_sentence(self._ref(a)))
            e3 = self.add_edge(d, a, "repeal", d3)
            self.set_gold(a, "repealed", [e1, e2, e3], "S5", current_text=orig)
        else:
            self.set_gold(a, "amended", [e1, e2], "S5",
                          current_text=nt2, version_chain=chain)

    def s6(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, olds = self.new_doc(topic, d0, 2, with_tabsara=True)
        parent, tabsera = olds[0], olds[1]
        d1 = add_jalali_days(d0, self.rng.randint(40, 200))
        exempt = self.rng.random() < 0.4
        _, news = self.new_doc(topic, d1, 2 if exempt else 1)
        b = news[0]
        self.append_text(b, T.repeal_clause_sentence(self._ref(parent)))
        e1 = self.add_edge(b, parent, "repeal", d1)
        self.set_gold(parent, "repealed", [e1], "S6")
        if exempt:
            b2 = news[1]
            self.append_text(b2, T.exception_sentence(self._ref(tabsera)))
            e2 = self.add_edge(b2, tabsera, "exception", d1)
            self.set_gold(tabsera, "valid", [e1, e2], "S6")
        else:
            self.set_gold(tabsera, "repealed", [e1], "S6")  # cascade

    def s7(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, olds = self.new_doc(topic, d0, 1)
        a = olds[0]
        d1 = add_jalali_days(d0, self.rng.randint(40, 200))
        _, news = self.new_doc(topic, d1, 1)
        b = news[0]
        self.append_text(b, T.supplement_sentence(self._ref(a)))
        self.add_edge(b, a, "supplement", d1, scope="partial")
        self.set_gold(a, "valid", [], "S7")

    def s8(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, ca = self.new_doc(topic, d0, 1)
        _, cb = self.new_doc(topic, d0, 1)  # identical date
        a, b = ca[0], cb[0]
        self.append_text(a, T.repeal_clause_sentence(self._ref(b)))
        self.append_text(b, T.repeal_clause_sentence(self._ref(a)))
        e1 = self.add_edge(a, b, "repeal", d0)
        e2 = self.add_edge(b, a, "repeal", d0)
        self.set_gold(a, "unknown", [e1, e2], "S8")
        self.set_gold(b, "unknown", [e1, e2], "S8")

    def s9(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, news = self.new_doc(topic, d0, 1)
        b = news[0]
        missing = f"doc_missing_{self._doc_seq:05d}"
        fake_ref = T.clause_ref_phrase("بند", "1", "9999/999", "1400/01/01")
        self.append_text(b, T.repeal_clause_sentence(fake_ref))
        self.add_edge(b, missing, "repeal", d0)
        self.set_gold(b, "valid", [], "S9")

    def s10(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        d1 = add_jalali_days(d0, self.rng.randint(40, 150))
        d2 = add_jalali_days(d1, self.rng.randint(40, 150))
        _, ca = self.new_doc(topic, d0, 1)
        _, cb = self.new_doc(topic, d1, 1)
        _, cc = self.new_doc(topic, d2, 1)
        a, b, c = ca[0], cb[0], cc[0]
        self.append_text(a, T.repeal_clause_sentence(self._ref(b)))
        self.append_text(b, T.repeal_clause_sentence(self._ref(c)))
        self.append_text(c, T.repeal_clause_sentence(self._ref(a)))
        e1 = self.add_edge(a, b, "repeal", d0)
        e2 = self.add_edge(b, c, "repeal", d1)
        e3 = self.add_edge(c, a, "repeal", d2)
        for cid in (a, b, c):
            self.set_gold(cid, "unknown", [e1, e2, e3], "S10")

    def s11(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, olds = self.new_doc(topic, d0, 1)
        a = olds[0]
        d1 = add_jalali_days(d0, self.rng.randint(40, 200))
        _, news = self.new_doc(topic, d1, 1)
        b = news[0]
        self.append_text(b, T.repeal_clause_sentence(self._ref(a)))
        eff = f"1405/{self.rng.randint(1, 6):02d}/{self.rng.randint(1, 28):02d}"
        self.add_edge(b, a, "repeal", d1, effective_date=eff)
        self.set_gold(a, "valid", [], "S11")  # inactive as of DEFAULT_AS_OF

    def s12(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        self.new_doc(topic, d0, 1)
        self.new_doc(topic, add_jalali_days(d0, self.rng.randint(10, 60)), 1)
        d2 = add_jalali_days(d0, self.rng.randint(120, 300))
        _, news = self.new_doc(topic, d2, 1)
        b = news[0]
        self.append_text(b, T.IMPLICIT_PHRASE)
        self.set_gold(b, "valid", [], "S12")  # implicit refs unresolved without LLM

    def s13(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        shared_text = T.render_body(self.rng, topic)
        d0 = self._rand_date()
        for k in range(self.rng.randint(3, 4)):
            date = add_jalali_days(d0, 30 * k)
            doc_id, cids = self.new_doc(topic, date, 1)
            for cid in cids:
                self.mutate_text(cid, shared_text)
                self.set_gold(cid, "valid", [], "S13")

    def s14(self) -> None:
        topic = self.rng.choice(T.TOPICS)
        d0 = self._rand_date()
        _, olds = self.new_doc(topic, d0, 1)
        a = olds[0]
        d1 = add_jalali_days(d0, self.rng.randint(40, 200))
        _, news = self.new_doc(topic, d1, 1)
        b = news[0]
        self.append_text(b, T.repeal_clause_sentence(self._ref(a)))
        e = self.add_edge(b, a, "repeal", d1)
        self.set_gold(a, "repealed", [e], "S14")
        for cid in (a, b):
            noisy = T.apply_orthographic_noise(self._clause_index[cid]["text"], self.rng)
            self.mutate_text(cid, noisy)


def build_queries(builder: GroundTruthBuilder, count: int, seed: int) -> list[dict]:
    """Labeled Persian queries derived from the ground-truth document registry."""
    rng = random.Random(seed + 1)
    doc_ids = list(builder.docs.keys())
    tagged_docs = [
        did for did in doc_ids
        if any(builder.gold[c]["scenario_tag"] for c in builder.docs[did]["clause_ids"])
    ]
    rng.shuffle(tagged_docs)
    rng.shuffle(doc_ids)
    ordered = tagged_docs + doc_ids
    queries: list[dict] = []
    for i in range(count):
        doc_id = ordered[i % len(ordered)]
        doc = builder.docs[doc_id]
        num_fa = T.to_persian_digits(doc["number"])
        cids = doc["clause_ids"]
        kind = rng.choice(["doc", "clause", "topic"])
        if kind == "clause":
            cid = rng.choice(cids)
            c = builder._clause_index[cid]
            text = (f"وضعیت اعتبار {c['clause_type']} "
                    f"{T.to_persian_digits(c['number'])} بخشنامه {num_fa}")
            relevant = [cid]
        elif kind == "topic":
            text = f"مقررات {doc['topic_fa']} موضوع بخشنامه شماره {num_fa}"
            relevant = list(cids)
        else:
            text = f"بخشنامه شماره {num_fa} درباره {doc['topic_fa']}"
            relevant = list(cids)
        tag = next((builder.gold[c]["scenario_tag"] for c in relevant
                    if builder.gold[c]["scenario_tag"]), None)
        as_of = None
        if tag == "S11" and i % 2 == 0:
            as_of = "1405/06/01"  # after the future effective date
        queries.append({
            "query_id": f"q_{i + 1:03d}", "text": text, "as_of": as_of,
            "relevant_clause_ids": relevant, "scenario_tag": tag,
        })
    return queries


def _scenario_counts(gold: dict[str, dict]) -> dict[str, int]:
    counts = {tag: 0 for tag in config.SCENARIO_TAGS}
    for entry in gold.values():
        tag = entry.get("scenario_tag")
        if tag in counts:
            counts[tag] += 1
    return counts


def build_dataset(name: str, seed: int = config.SEED) -> dict:
    """Build a full synthetic dataset dict (clauses/edges/gold/queries/meta)."""
    builder = GroundTruthBuilder(seed)
    for tag in config.SCENARIO_TAGS:
        for _ in range(config.SCENARIO_INSTANCES[name]):
            getattr(builder, tag.lower())()
    target = config.DATASET_TARGET_CLAUSES[name]
    while len(builder.clauses) < target:
        remaining = target - len(builder.clauses)
        builder.filler_doc(min(builder.rng.randint(3, 6), remaining))
    queries = build_queries(builder, config.QUERY_COUNTS[name], seed)
    meta = {
        "dataset": name,
        "version": config.DATASET_VERSION,
        "seed": seed,
        "as_of": config.DEFAULT_AS_OF,
        "doc_count": len(builder.docs),
        "clause_count": len(builder.clauses),
        "edge_count": len(builder.edges),
        "query_count": len(queries),
        "scenario_counts": _scenario_counts(builder.gold),
    }
    return {"clauses": builder.clauses, "edges": builder.edges,
            "gold": builder.gold, "queries": queries, "meta": meta}


def write_dataset(data: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in (
        ("clauses", config.CLAUSES_FILE), ("edges", config.EDGES_FILE),
        ("gold", config.GOLD_FILE), ("queries", config.QUERIES_FILE),
        ("meta", config.META_FILE),
    ):
        with open(out_dir / filename, "w", encoding="utf-8") as fh:
            json.dump(data[key], fh, ensure_ascii=False, indent=1)


def generate_all() -> dict[str, dict]:
    """Generate small/medium/large + manual_20 and write them to data/."""
    from data_gen.manual_20 import build_manual_dataset

    results: dict[str, dict] = {}
    for name in ("small", "medium", "large"):
        data = build_dataset(name)
        write_dataset(data, config.DATASET_DIRS[name])
        results[name] = data
    manual = build_manual_dataset()
    write_dataset(manual, config.DATA_MANUAL_DIR)
    results["manual_20"] = manual
    return results