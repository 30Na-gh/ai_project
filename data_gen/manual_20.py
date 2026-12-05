"""Independent validation set: 20 manually crafted Persian circulars (manual_20).

All texts, dates, edges and gold labels below are hand-written — independent of
the synthetic generator and of any inference code (anti-circularity).
"""
from __future__ import annotations

import config
from data_gen.templates import to_persian_digits

# (doc_id, number, date, topic_fa, [(clause_id, number, clause_type, parent, text)])
_DOCS = [
    ("m_doc_01", "1400/301", "1400/03/10", "تسهیلات بانکی", [
        ("m_doc_01_c01", "1", "بند", None,
         "سقف تسهیلات ۵۰۰ میلیون ریال برای متقاضیان واجد شرایط تعیین می‌شود."),
        ("m_doc_01_c02", "2", "بند", None,
         "نرخ سود تسهیلات ۱۸ درصد و بازپرداخت آن حداکثر ۳۶ ماه است."),
        ("m_doc_01_c03", "3", "بند", None,
         "ارائه ۲ ضامن معتبر برای دریافت وام الزامی است."),
    ]),
    ("m_doc_02", "1401/302", "1401/07/05", "تسهیلات بانکی", [
        ("m_doc_02_c01", "1", "بند", None,
         "بند ۱ بخشنامه شماره ١٤٠٠/٣٠١ مورخ ١٤٠٠/٠٣/١٠ به‌طور كامل لغو مي‌گردد."),
        ("m_doc_02_c02", "2", "بند", None,
         "بند ۲ بخشنامه شماره ۱۴۰۰/۳۰۳ مورخ ۱۴۰۰/۰۵/۲۲ به‌طور کامل لغو می‌گردد."),
    ]),
    ("m_doc_03", "1400/303", "1400/05/22", "تسهیلات بانکی", [
        ("m_doc_03_c01", "1", "بند", None,
         "سقف تسهیلات ۵۰۰ میلیون ریال برای متقاضیان واجد شرایط تعیین می‌شود."),
        ("m_doc_03_c02", "2", "بند", None,
         "نرخ سود تسهیلات ۱۸ درصد و بازپرداخت آن حداکثر ۳۶ ماه است."),
        ("m_doc_03_c03", "3", "بند", None,
         "ارائه ۲ ضامن معتبر برای دریافت وام الزامی است."),
    ]),
    ("m_doc_04", "1399/304", "1399/11/02", "مرخصی کارکنان", [
        ("m_doc_04_c01", "1", "بند", None,
         "سقف مرخصی استحقاقی سالانه کارکنان ۳۰ روز کاری است."),
        ("m_doc_04_c02", "2", "بند", None,
         "مرخصی استعلاجی بیش از ۱۵ روز منوط به تأیید کمیسیون پزشکی است."),
        ("m_doc_04_c03", "3", "بند", None,
         "درخواست مرخصی باید ۳ روز پیش از شروع به تصویب مدیر برسد."),
    ]),
    ("m_doc_05", "1402/305", "1402/02/15", "مرخصی کارکنان", [
        ("m_doc_05_c01", "1", "بند", None,
         "بخشنامه شماره ۱۳۹۹/۳۰۴ مورخ ۱۳۹۹/۱۱/۰۲ و کلیه بندهای آن به‌طور کامل لغو می‌گردد. "
         "کلیه مقررات مغایر با این بخشنامه ملغی است."),
    ]),
    ("m_doc_06", "1400/306", "1400/09/01", "گرنت پژوهشی", [
        ("m_doc_06_c01", "1", "بند", None,
         "سقف گرنت پژوهشی سالانه اعضای هیئت علمی ۲۰۰ میلیون ریال است."),
    ]),
    ("m_doc_07", "1401/307", "1401/12/10", "گرنت پژوهشی", [
        ("m_doc_07_c01", "1", "بند", None,
         "بند ۱ بخشنامه شماره ۱۴۰۰/۳۰۶ مورخ ۱۴۰۰/۰۹/۰۱ به شرح زیر اصلاح می‌شود: "
         "«سقف گرنت پژوهشی سالانه اعضای هیئت علمی ۳۵۰ میلیون ریال است.»"),
    ]),
    ("m_doc_08", "1400/308", "1400/04/18", "تدارکات و خرید", [
        ("m_doc_08_c01", "1", "بند", None,
         "خریدهای بالای ۱۰۰۰ میلیون ریال باید از طریق مناقصه عمومی انجام شود."),
    ]),
    ("m_doc_09", "1401/309", "1401/08/20", "تدارکات و خرید", [
        ("m_doc_09_c01", "1", "بند", None,
         "بند ۱ بخشنامه شماره ۱۴۰۰/۳۰۸ مورخ ۱۴۰۰/۰۴/۱۸ به‌طور کامل لغو می‌گردد."),
    ]),
    ("m_doc_10", "1402/310", "1402/06/05", "تدارکات و خرید", [
        ("m_doc_10_c01", "1", "بند", None,
         "بند ۱ بخشنامه شماره ۱۴۰۱/۳۰۹ مورخ ۱۴۰۱/۰۸/۲۰ به‌طور کامل لغو می‌گردد."),
        ("m_doc_10_c02", "2", "بند", None,
         "بند ۱ بخشنامه شماره ۹۹۹۹/۹۹۹ مورخ ۱۴۰۰/۰۱/۰۱ به‌طور کامل لغو می‌گردد."),
    ]),
    ("m_doc_11", "1399/311", "1399/06/30", "حقوق و دستمزد", [
        ("m_doc_11_c01", "1", "بند", None,
         "سقف اضافه‌کاری ماهانه کارکنان ۶۰ ساعت است."),
    ]),
    ("m_doc_12", "1401/312", "1401/03/22", "حقوق و دستمزد", [
        ("m_doc_12_c01", "1", "بند", None,
         "بند ۱ بخشنامه شماره ۱۳۹۹/۳۱۱ مورخ ۱۳۹۹/۰۶/۳۰ به شرح زیر اصلاح می‌شود: "
         "«سقف اضافه‌کاری ماهانه کارکنان ۷۰ ساعت است.»"),
    ]),
    ("m_doc_13", "1402/313", "1402/11/08", "حقوق و دستمزد", [
        ("m_doc_13_c01", "1", "بند", None,
         "بند ۱ بخشنامه شماره ۱۳۹۹/۳۱۱ مورخ ۱۳۹۹/۰۶/۳۰ به شرح زیر اصلاح می‌شود: "
         "«سقف اضافه‌کاری ماهانه کارکنان ۸۰ ساعت است.»"),
        ("m_doc_13_c02", "2", "بند", None,
         "این بند به‌عنوان الحاقیه به بند ۱ بخشنامه شماره ۱۴۰۰/۳۰۳ مورخ ۱۴۰۰/۰۵/۲۲ "
         "اضافه می‌شود و اعتبار آن را تغییر نمی‌دهد."),
    ]),
    ("m_doc_14", "1400/314", "1400/01/15", "مقررات آموزشی", [
        ("m_doc_14_c01", "1", "ماده", None,
         "حداکثر واحد قابل اخذ در هر ترم ۲۰ واحد درسی است."),
        ("m_doc_14_c02", "1", "تبصره", "m_doc_14_c01",
         "دانشجویان ممتاز با تأیید گروه آموزشی تا ۲۴ واحد مجاز به اخذ درس هستند."),
    ]),
    ("m_doc_15", "1402/315", "1402/04/12", "مقررات آموزشی", [
        ("m_doc_15_c01", "1", "بند", None,
         "ماده ۱ بخشنامه شماره ۱۴۰۰/۳۱۴ مورخ ۱۴۰۰/۰۱/۱۵ به‌طور کامل لغو می‌گردد."),
        ("m_doc_15_c02", "2", "بند", None,
         "تبصره ۱ بخشنامه شماره ۱۴۰۰/۳۱۴ مورخ ۱۴۰۰/۰۱/۱۵ از شمول لغو مستثنا است "
         "و همچنان معتبر باقی می‌ماند."),
    ]),
    ("m_doc_16", "1401/316", "1401/05/05", "رفاه و بیمه", [
        ("m_doc_16_c01", "1", "بند", None,
         "سقف پوشش بیمه درمان تکمیلی ۱۰۰ میلیون ریال در سال است. "
         "بند ۲ بخشنامه شماره ۱۴۰۱/۳۱۶ مورخ ۱۴۰۱/۰۵/۰۵ به‌طور کامل لغو می‌گردد."),
        ("m_doc_16_c02", "2", "بند", None,
         "حق بیمه سهم کارمند ۷ درصد حقوق مبنا است. "
         "بند ۱ بخشنامه شماره ۱۴۰۱/۳۱۶ مورخ ۱۴۰۱/۰۵/۰۵ به‌طور کامل لغو می‌گردد."),
    ]),
    ("m_doc_17", "1400/317", "1400/08/08", "امنیت فناوری اطلاعات", [
        ("m_doc_17_c01", "1", "بند", None,
         "رمز عبور سامانه‌ها باید هر ۹۰ روز یک‌بار تغییر کند. "
         "بند ۱ بخشنامه شماره ۱۴۰۱/۳۱۸ مورخ ۱۴۰۱/۰۹/۰۹ به‌طور کامل لغو می‌گردد."),
    ]),
    ("m_doc_18", "1401/318", "1401/09/09", "امنیت فناوری اطلاعات", [
        ("m_doc_18_c01", "1", "بند", None,
         "حداقل طول رمز عبور ۸ نویسه است. "
         "بند ۱ بخشنامه شماره ۱۴۰۲/۳۱۹ مورخ ۱۴۰۲/۱۰/۱۰ به‌طور کامل لغو می‌گردد."),
    ]),
    ("m_doc_19", "1402/319", "1402/10/10", "امنیت فناوری اطلاعات", [
        ("m_doc_19_c01", "1", "بند", None,
         "دسترسی سطح ۳ تنها با تأیید مدیر فناوری اطلاعات مجاز است. "
         "بند ۱ بخشنامه شماره ۱۴۰۰/۳۱۷ مورخ ۱۴۰۰/۰۸/۰۸ به‌طور کامل لغو می‌گردد."),
    ]),
    ("m_doc_20", "1403/320", "1403/02/20", "مالیات", [
        ("m_doc_20_c01", "1", "بند", None,
         "بند ۲ بخشنامه شماره ۱۴۰۰/۳۰۱ مورخ ۱۴۰۰/۰۳/۱۰ از تاریخ ۱۴۰۵/۰۱/۰۱ لغو می‌گردد."),
    ]),
]

# Hand-written edges: (source, target, relation, date, effective_date, scope, new_text)
_EDGES = [
    ("m_doc_02_c01", "m_doc_01_c01", "repeal", "1401/07/05", None, "full", None),      # 0 S14
    ("m_doc_02_c02", "m_doc_03_c02", "repeal", "1401/07/05", None, "full", None),      # 1 S1
    ("m_doc_05_c01", "m_doc_04", "repeal", "1402/02/15", None, "full", None),          # 2 S2
    ("m_doc_07_c01", "m_doc_06_c01", "amend", "1401/12/10", None, "partial",
     "سقف گرنت پژوهشی سالانه اعضای هیئت علمی ۳۵۰ میلیون ریال است."),                    # 3 S3
    ("m_doc_09_c01", "m_doc_08_c01", "repeal", "1401/08/20", None, "full", None),      # 4 S4
    ("m_doc_10_c01", "m_doc_09_c01", "repeal", "1402/06/05", None, "full", None),      # 5 S4
    ("m_doc_12_c01", "m_doc_11_c01", "amend", "1401/03/22", None, "partial",
     "سقف اضافه‌کاری ماهانه کارکنان ۷۰ ساعت است."),                                    # 6 S5
    ("m_doc_13_c01", "m_doc_11_c01", "amend", "1402/11/08", None, "partial",
     "سقف اضافه‌کاری ماهانه کارکنان ۸۰ ساعت است."),                                    # 7 S5
    ("m_doc_15_c01", "m_doc_14_c01", "repeal", "1402/04/12", None, "full", None),      # 8 S6
    ("m_doc_15_c02", "m_doc_14_c02", "exception", "1402/04/12", None, "full", None),   # 9 S6
    ("m_doc_16_c01", "m_doc_16_c02", "repeal", "1401/05/05", None, "full", None),      # 10 S8
    ("m_doc_16_c02", "m_doc_16_c01", "repeal", "1401/05/05", None, "full", None),      # 11 S8
    ("m_doc_17_c01", "m_doc_18_c01", "repeal", "1400/08/08", None, "full", None),      # 12 S10
    ("m_doc_18_c01", "m_doc_19_c01", "repeal", "1401/09/09", None, "full", None),      # 13 S10
    ("m_doc_19_c01", "m_doc_17_c01", "repeal", "1402/10/10", None, "full", None),      # 14 S10
    ("m_doc_20_c01", "m_doc_01_c02", "repeal", "1403/02/20", "1405/01/01", "full", None),  # 15 S11
    ("m_doc_10_c02", "doc_missing_manual", "repeal", "1402/06/05", None, "full", None),    # 16 S9
    ("m_doc_13_c02", "m_doc_03_c01", "supplement", "1402/11/08", None, "partial", None),   # 17 S7
]

# Hand-written gold overrides: clause_id -> (state, reason edge indices, scenario_tag)
_GOLD_OVERRIDES = {
    "m_doc_01_c01": ("repealed", [0], "S14"),
    "m_doc_01_c02": ("valid", [], "S11"),
    "m_doc_01_c03": ("valid", [], "S13"),
    "m_doc_03_c01": ("valid", [], "S7"),
    "m_doc_03_c02": ("repealed", [1], "S1"),
    "m_doc_03_c03": ("valid", [], "S13"),
    "m_doc_04_c01": ("repealed", [2], "S2"),
    "m_doc_04_c02": ("repealed", [2], "S2"),
    "m_doc_04_c03": ("repealed", [2], "S2"),
    "m_doc_05_c01": ("valid", [], "S12"),
    "m_doc_06_c01": ("amended", [3], "S3"),
    "m_doc_08_c01": ("repealed", [4], "S4"),
    "m_doc_09_c01": ("repealed", [5], "S4"),
    "m_doc_10_c02": ("valid", [], "S9"),
    "m_doc_11_c01": ("amended", [6, 7], "S5"),
    "m_doc_14_c01": ("repealed", [8], "S6"),
    "m_doc_14_c02": ("valid", [8, 9], "S6"),
    "m_doc_16_c01": ("unknown", [10, 11], "S8"),
    "m_doc_16_c02": ("unknown", [10, 11], "S8"),
    "m_doc_17_c01": ("unknown", [12, 13, 14], "S10"),
    "m_doc_18_c01": ("unknown", [12, 13, 14], "S10"),
    "m_doc_19_c01": ("unknown", [12, 13, 14], "S10"),
}

# Hand-written version chains for amended clauses.
_VERSION_CHAINS = {
    "m_doc_06_c01": [
        {"date": "1400/09/01", "text": "سقف گرنت پژوهشی سالانه اعضای هیئت علمی ۲۰۰ میلیون ریال است.",
         "source": "m_doc_06_c01"},
        {"date": "1401/12/10", "text": "سقف گرنت پژوهشی سالانه اعضای هیئت علمی ۳۵۰ میلیون ریال است.",
         "source": "m_doc_07_c01"},
    ],
    "m_doc_11_c01": [
        {"date": "1399/06/30", "text": "سقف اضافه‌کاری ماهانه کارکنان ۶۰ ساعت است.",
         "source": "m_doc_11_c01"},
        {"date": "1401/03/22", "text": "سقف اضافه‌کاری ماهانه کارکنان ۷۰ ساعت است.",
         "source": "m_doc_12_c01"},
        {"date": "1402/11/08", "text": "سقف اضافه‌کاری ماهانه کارکنان ۸۰ ساعت است.",
         "source": "m_doc_13_c01"},
    ],
}


def build_manual_dataset() -> dict:
    clauses: list[dict] = []
    gold: dict[str, dict] = {}
    doc_registry: dict[str, dict] = {}
    for doc_id, number, date, topic_fa, clause_rows in _DOCS:
        title = f"بخشنامه شماره {to_persian_digits(number)} درباره {topic_fa}"
        cids = []
        for cid, cnumber, ctype, parent, text in clause_rows:
            clauses.append({
                "clause_id": cid, "doc_id": doc_id, "title": title,
                "number": cnumber, "date": date, "topic": topic_fa,
                "clause_type": ctype, "parent_clause_id": parent, "text": text,
            })
            gold[cid] = {"state": "valid", "current_text": text,
                         "reason_edges": [], "scenario_tag": None, "version_chain": []}
            cids.append(cid)
        doc_registry[doc_id] = {"number": number, "date": date,
                                "topic_fa": topic_fa, "clause_ids": cids}

    edges = []
    for source, target, relation, date, eff, scope, new_text in _EDGES:
        edges.append({
            "source": source, "target": target, "relation_type": relation,
            "date": date, "effective_date": eff or date, "scope": scope,
            "new_text": new_text, "confidence": 1.0, "low_confidence_flag": False,
        })

    for cid, (state, edge_indices, tag) in _GOLD_OVERRIDES.items():
        gold[cid]["state"] = state
        gold[cid]["reason_edges"] = [edges[i] for i in edge_indices]
        gold[cid]["scenario_tag"] = tag
    for cid, chain in _VERSION_CHAINS.items():
        gold[cid]["version_chain"] = chain
        gold[cid]["current_text"] = chain[-1]["text"]

    queries = []
    for i, (doc_id, info) in enumerate(doc_registry.items(), start=1):
        tag = next((gold[c]["scenario_tag"] for c in info["clause_ids"]
                    if gold[c]["scenario_tag"]), None)
        queries.append({
            "query_id": f"mq_{i:03d}",
            "text": f"بخشنامه شماره {to_persian_digits(info['number'])} درباره {info['topic_fa']}",
            "as_of": None,
            "relevant_clause_ids": list(info["clause_ids"]),
            "scenario_tag": tag,
        })

    scenario_counts = {tag: 0 for tag in config.SCENARIO_TAGS}
    for entry in gold.values():
        if entry["scenario_tag"] in scenario_counts:
            scenario_counts[entry["scenario_tag"]] += 1

    meta = {
        "dataset": "manual_20",
        "version": config.DATASET_VERSION,
        "seed": None,
        "manual": True,
        "as_of": config.DEFAULT_AS_OF,
        "doc_count": len(doc_registry),
        "clause_count": len(clauses),
        "edge_count": len(edges),
        "query_count": len(queries),
        "scenario_counts": scenario_counts,
    }
    return {"clauses": clauses, "edges": edges, "gold": gold,
            "queries": queries, "meta": meta}