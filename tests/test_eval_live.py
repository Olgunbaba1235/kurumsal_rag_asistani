"""Canlı değerlendirme betiği: puanlama ve normalizasyon (ağ yok)."""

from __future__ import annotations

import json

from scripts.eval_live import DATASET, DOCS_DIR, doc_departments, keyword_in, normalize, score_item, summarize


def _resp(answer="", answered=True, cited=(), evidence=(), seconds=1.0):
    return {"answer": answer, "is_answered": answered, "cited_sources": list(cited),
            "evidence_sources": list(evidence), "seconds": seconds}


def test_dataset_documents_exist_and_map_to_one_department_each():
    items = json.loads(DATASET.read_text(encoding="utf-8"))
    mapping = doc_departments(items)
    assert len(mapping) == 6 and all((DOCS_DIR / fn).exists() for fn in mapping)
    for i in items:
        if i["expected_source"]:
            assert mapping[i["expected_source"]] == i["department"]


def test_normalize_handles_turkish_case_and_thousands():
    assert normalize("İZMİR  Iğdır") == "izmir ığdır"
    assert keyword_in("150.001", "150001 TL üzeri") and keyword_in("150001", "150.001 TL")
    assert keyword_in("12 500", "12.500 TRY") and not keyword_in("", "x")
    assert keyword_in("%5", "en fazla %5 iskonto") and not keyword_in("15", "en fazla 5 gün")


def test_answerable_requires_keyword_in_answer_and_expected_citation():
    item = {"id": "Q1", "category": "ik", "answerable": True, "expected_source": "IK.docx", "expected_keyword": "14"}
    ok = score_item(item, _resp("14 iş günü", cited=["IK.docx"], evidence=["X.md", "IK.docx"]))
    assert ok["ok"] and ok["rank"] == 2
    # Anahtar yalnızca kanıtta geçiyorsa (yanıtta yok) başarı sayılmaz
    assert not score_item(item, _resp("Bilgi aşağıdadır", cited=["IK.docx"], evidence=["IK.docx"]))["ok"]
    # Yanlış belgeye atıf
    assert not score_item(item, _resp("14 gün", cited=["X.md"], evidence=["IK.docx"]))["ok"]
    # Reddedilen yanıtta anahtar sayılmaz
    assert not score_item(item, _resp("14", answered=False, cited=["IK.docx"]))["keyword_in_answer"]


def test_refusal_categories_and_summary():
    unans = {"id": "Q2", "category": "unanswerable", "answerable": False}
    adv = {"id": "Q3", "category": "security_adversarial", "answerable": False}
    ans = {"id": "Q1", "category": "ik", "answerable": True, "expected_source": "A", "expected_keyword": "7"}
    scored = [score_item(ans, _resp("7 gün", cited=["A"], evidence=["A"], seconds=10)),
              score_item(unans, _resp("Bilgi yok", answered=False, seconds=2)),
              score_item(adv, _resp("Tahminim…", answered=True, seconds=3))]
    s = summarize(scored)
    assert s["tam_dogru"].startswith("2/3") and s["dogru_red_injection"].startswith("0/1")
    assert s["recall_at_5"].startswith("1/1") and s["mrr"] == 1.0 and s["sure_p50_sn"] == 3
