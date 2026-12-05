"""RAGAS değerlendirme betiği: veri seti biçimi, atıf temizliği, çağrı bütçesi (ağ ve model çağrısı yok)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.eval_ragas import DATASET, SAMPLES, budget, main, strip_citations

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_is_well_formed():
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    items = data["items"]
    assert 10 <= len(items) <= 15 and len({i["id"] for i in items}) == len(items)
    for i in items:
        assert i["question"].strip()
        assert bool(i["reference"].strip()) == i["answerable"]
    assert sum(not i["answerable"] for i in items) >= 2
    for fn in data["departments"]:
        assert (SAMPLES / fn).exists()


def test_strip_citations_keeps_content():
    text = "Yıllık izin 14 iş günüdür [IK_Izin_ve_Calisma_Yonetmeligi.md - Sayfa 2]. Ek +2 gün [x.pdf - Sayfa 1]."
    assert strip_citations(text) == "Yıllık izin 14 iş günüdür. Ek +2 gün."


def test_budget_and_dry_run(capsys):
    items = json.loads(DATASET.read_text(encoding="utf-8"))["items"]
    b = budget(items)
    assert b["ana_model_yanit"] == len(items) and b["hizli_model_hakem"] == 7 * b["cevaplanabilir"]
    assert main(["--dry-run"]) == 0
    assert "çağrı bütçesi" in capsys.readouterr().out


def test_requirements_pin_langchain_03_line():
    # ragas 0.2.x, langchain-community 0.4'te kaldırılan modülü import eder (gerçek kurulumda görüldü)
    req = (ROOT / "requirements-eval.txt").read_text(encoding="utf-8")
    assert "langchain-community>=0.3,<0.4" in req and "langchain-google-genai>=2.1,<3" in req
