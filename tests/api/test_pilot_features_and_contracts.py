"""Pilot özellikleri (önizleme, kullanım/maliyet, denetim, departmanlar) + Ekosistem sözleşme testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.api.conftest import create_tenant


def _register_and_login(client, slug: str, email: str, password: str = "GucluParola2026!"):
    r = client.post(
        "/api/v1/auth/register",
        json={
            "company": {
                "name": f"Şirket {slug}",
                "slug": slug,
                "departments": ["İnsan Kaynakları", "Finans", "Satın Alma", "Satış"],
            },
            "full_name": "Kurucu Yönetici",
            "email": email,
            "password": password,
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def test_document_preview_usage_audit_and_departments_with_rbac(client) -> None:
    # Tenant A kurucu kaydı
    reg = _register_and_login(client, "ege-pilot-a", "owner@egepilota.test")
    owner_hdr = {"Authorization": f"Bearer {reg['token']}"}

    # Standart kullanıcı (yalnızca İnsan Kaynakları departmanı)
    inv = client.post(
        "/api/v1/company/invitations",
        headers=owner_hdr,
        json={"email": "user@egepilota.test", "role": "user", "departments": ["İnsan Kaynakları"]},
    )
    assert inv.status_code == 201, inv.text
    acc = client.post(
        "/api/v1/auth/accept-invitation",
        json={
            "token": inv.json()["token"],
            "email": "user@egepilota.test",
            "full_name": "İK Uzmanı",
            "password": "KullaniciParola2026!",
        },
    )
    assert acc.status_code == 201, acc.text
    user_hdr = {"Authorization": f"Bearer {acc.json()['token']}"}

    # Finans departmanına belge yükle
    up = client.post(
        "/api/v1/documents/upload",
        headers=owner_hdr,
        params={"wait": "true"},
        files={"file": ("Finans_Test.md", "# Finans\n\nÖdeme vadesi 45 gündür.\n".encode(), "text/markdown")},
        data={"department": "Finans"},
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["document"]["id"]

    # Yönetici önizleyebilir; yalnızca İK yetkili kullanıcı 404 alır (departman RLS!)
    prev_ok = client.get(f"/api/v1/documents/{doc_id}/preview", headers=owner_hdr)
    assert prev_ok.status_code == 200, prev_ok.text
    assert prev_ok.json()["document"]["filename"] == "Finans_Test.md"
    assert any("45 gün" in p["text"] for p in prev_ok.json()["pages"])

    prev_denied = client.get(f"/api/v1/documents/{doc_id}/preview", headers=user_hdr)
    assert prev_denied.status_code == 404

    # Bir sohbet sorgusu çalıştır -> usage_logs kaydı oluşmalı
    q = client.post(
        "/api/v1/chat/query",
        headers=owner_hdr,
        json={"question": "Ödeme vadesi kaç gündür?", "departments": ["Finans"], "suggest": False},
    )
    assert q.status_code == 200, q.text

    # Kullanım ve maliyet: admin 200, user 403
    u_ok = client.get("/api/v1/company/usage", headers=owner_hdr)
    assert u_ok.status_code == 200, u_ok.text
    assert u_ok.json()["queries"] >= 1
    assert "estimated_cost_usd" in u_ok.json()
    assert client.get("/api/v1/company/usage", headers=user_hdr).status_code == 403

    # Denetim kayıtları: admin 200, user 403
    a_ok = client.get("/api/v1/company/audit", headers=owner_hdr)
    assert a_ok.status_code == 200, a_ok.text
    assert any(item["action"] == "document.upload" for item in a_ok.json()["items"])
    assert client.get("/api/v1/company/audit", headers=user_hdr).status_code == 403

    # Departman yönetimi: user 403, admin 200
    assert (
        client.patch(
            "/api/v1/company/departments",
            headers=user_hdr,
            json={"departments": ["İnsan Kaynakları", "Yeni"]},
        ).status_code
        == 403
    )
    d_ok = client.patch(
        "/api/v1/company/departments",
        headers=owner_hdr,
        json={"departments": ["İnsan Kaynakları", "Finans", "Satın Alma", "Satış", "Kalite"]},
    )
    assert d_ok.status_code == 200, d_ok.text
    assert "Kalite" in d_ok.json()["departments"]

    # Tenant B izolasyonu: Tenant B, Tenant A'nın belgesini, kullanımını ve denetimini göremez
    reg_b = _register_and_login(client, "ege-pilot-b", "owner@egepilotb.test")
    hdr_b = {"Authorization": f"Bearer {reg_b['token']}"}
    assert client.get(f"/api/v1/documents/{doc_id}/preview", headers=hdr_b).status_code == 404
    assert client.get("/api/v1/company/usage", headers=hdr_b).json()["queries"] == 0
    assert client.get("/api/v1/company/audit", headers=hdr_b).json()["total"] == 0


def test_ecosystem_ajanflow_rag_source_and_b2b_sales_ingest_contract(client, monkeypatch) -> None:
    """FAZ 4: ECOSYSTEM.md + AjanFlow RagSource (ADR-052/053) + b2b-sales-intelligence ingest sözleşmesi."""
    # 1. b2b-sales-intelligence ile contract dosyası birebir aynı mı kontrol et (salt okunur)
    rag_contract = Path(__file__).resolve().parent / "contract" / "rag_ingest_request.json"
    b2b_contract = rag_contract.parents[4] / "b2b-sales-intelligence/tests/contract/rag_ingest_request.json"
    if b2b_contract.exists():
        assert rag_contract.read_text(encoding="utf-8") == b2b_contract.read_text(encoding="utf-8")

    # 2. b2b-sales-intelligence sözleşme gövdesiyle /documents/ingest çağrısı
    payload = json.loads(rag_contract.read_text(encoding="utf-8"))
    tenant_a = create_tenant(client, "ajanflow-eko-test", "AjanFlow Eko A.Ş.", departments=["Genel", "Satış"])
    hdr = {"X-API-Key": tenant_a["api_key"]}
    first = client.post("/api/v1/documents/ingest", headers=hdr, params={"wait": "true"}, json=payload)
    assert first.status_code == 200, first.text
    assert first.json()["accepted"] == len(payload["documents"])
    assert first.json()["failed"] == 0

    # Aynı gövde tekrar gönderilince idempotent duplicate dönmeli
    second = client.post("/api/v1/documents/ingest", headers=hdr, params={"wait": "true"}, json=payload)
    assert second.status_code == 200, second.text
    assert second.json()["duplicates"] == len(payload["documents"])

    # 3. AjanFlow RagSource (backend/app/platform/rag_source.py) birebir istek/yanıt şeması
    ajanflow_req = {
        "question": "İzmir tekstil firmasının fırsat skoru ve analizi nedir?",
        "departments": [payload["department"]],
        "history": [],
        "top_k": 5,
        "suggest": False,
    }
    monkeypatch.setattr(client.app.state.container.rag, "llm", None)
    monkeypatch.setattr(client.app.state.container.settings, "offline_extract", True)
    resp = client.post("/api/v1/chat/query", headers=hdr, json=ajanflow_req)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    # AjanFlow _Answer sözleşme alanları: is_answered, departments, citations[{source, page, department, evidence}]
    assert isinstance(body["is_answered"], bool)
    assert set(body["departments"]) <= {payload["department"]}
    assert body["is_answered"] and body["citations"]
    for c in body["citations"]:
        assert {"source", "page", "department", "evidence"} <= set(c.keys())
        assert c["department"] == payload["department"]
