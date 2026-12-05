"""Independent manual validation set: hand-written labels must hold (M2)."""
from tests.data_utils import load_dataset


def test_manual_key_labels():
    gold = load_dataset("manual_20")["gold"]
    expected = {
        "m_doc_01_c01": "repealed",   # S14 noisy repeal
        "m_doc_01_c02": "valid",      # S11 future effective date
        "m_doc_03_c02": "repealed",   # S1 explicit repeal
        "m_doc_04_c01": "repealed",   # S2 full circular repeal
        "m_doc_04_c02": "repealed",
        "m_doc_04_c03": "repealed",
        "m_doc_06_c01": "amended",    # S3 partial amendment
        "m_doc_08_c01": "repealed",   # S4 no revival
        "m_doc_09_c01": "repealed",
        "m_doc_11_c01": "amended",    # S5 multi-step amendment
        "m_doc_14_c01": "repealed",   # S6 parent repeal
        "m_doc_14_c02": "valid",      # S6 exempted tabsera
        "m_doc_16_c01": "unknown",    # S8 same-date mutual repeal
        "m_doc_16_c02": "unknown",
        "m_doc_17_c01": "unknown",    # S10 cycle
        "m_doc_18_c01": "unknown",
        "m_doc_19_c01": "unknown",
        "m_doc_10_c02": "valid",      # S9 dangling reference
        "m_doc_05_c01": "valid",      # S12 implicit phrase
        "m_doc_03_c01": "valid",      # S7 supplement target
    }
    for cid, state in expected.items():
        assert gold[cid]["state"] == state, cid


def test_manual_s5_final_text_and_chain():
    entry = load_dataset("manual_20")["gold"]["m_doc_11_c01"]
    assert entry["current_text"] == "سقف اضافه‌کاری ماهانه کارکنان ۸۰ ساعت است."
    assert len(entry["version_chain"]) == 3
    assert [v["text"] for v in entry["version_chain"]] == [
        "سقف اضافه‌کاری ماهانه کارکنان ۶۰ ساعت است.",
        "سقف اضافه‌کاری ماهانه کارکنان ۷۰ ساعت است.",
        "سقف اضافه‌کاری ماهانه کارکنان ۸۰ ساعت است.",
    ]


def test_manual_s3_current_text():
    entry = load_dataset("manual_20")["gold"]["m_doc_06_c01"]
    assert entry["current_text"] == "سقف گرنت پژوهشی سالانه اعضای هیئت علمی ۳۵۰ میلیون ریال است."


def test_manual_s14_noise_glyphs():
    clauses = {c["clause_id"]: c for c in load_dataset("manual_20")["clauses"]}
    text = clauses["m_doc_02_c01"]["text"]
    assert "ك" in text or "ي" in text
    assert any(ch in text for ch in "٠١٢٣٤٥٦٧٨٩")


def test_manual_tabsara_parent_link():
    clauses = {c["clause_id"]: c for c in load_dataset("manual_20")["clauses"]}
    tabsera = clauses["m_doc_14_c02"]
    assert tabsera["clause_type"] == "تبصره"
    assert tabsera["parent_clause_id"] == "m_doc_14_c01"


def test_manual_dangling_edge_target():
    edges = load_dataset("manual_20")["edges"]
    dangling = [e for e in edges if e["target"] == "doc_missing_manual"]
    assert len(dangling) == 1
    assert dangling[0]["source"] == "m_doc_10_c02"


def test_manual_future_effective_date():
    edges = load_dataset("manual_20")["edges"]
    future = [e for e in edges if e["source"] == "m_doc_20_c01"]
    assert future[0]["effective_date"] == "1405/01/01"
    assert future[0]["date"] == "1403/02/20"


def test_manual_queries():
    data = load_dataset("manual_20")
    assert len(data["queries"]) == 20
    ids = {c["clause_id"] for c in data["clauses"]}
    for q in data["queries"]:
        assert all(cid in ids for cid in q["relevant_clause_ids"])