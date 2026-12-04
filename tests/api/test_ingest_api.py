"""POST /api/v1/documents/ingest — servisler arası metin aktarımı.

Bu dosya aynı zamanda b2b-sales-intelligence ile **sözleşme testidir**: oradaki
`tests/contract/rag_ingest_request.json` örneği burada birebir kabul edilmelidir
(ECOSYSTEM.md → "RAG metin aktarımı"). Örnek değişirse iki taraf birlikte güncellenir.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from tests.api.conftest import create_tenant

INGEST = "/api/v1/documents/ingest"

# b2b-sales-intelligence/tests/contract/rag_ingest_request.json ile aynı içerik
CONTRACT_SAMPLE = json.loads((Path(__file__).parent / "contract" / "rag_ingest_request.json").read_text("utf-8"))


def h(t: dict) -> dict:
    return {"X-API-Key": t["api_key"]}


def _sales_tenant(client, slug: str) -> dict:
    return create_tenant(client, slug, f"{slug} A.Ş.", departments=["Genel", "Satış"])


def test_contract_sample_from_b2b_is_accepted_and_searchable(client):
    t = _sales_tenant(client, "sozlesme-co")
    r = client.post(INGEST, params={"wait": "true"}, json=CONTRACT_SAMPLE, headers=h(t))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["failed"] == 0 and body["accepted"] == len(CONTRACT_SAMPLE["documents"])
    assert all(i["outcome"] == "indexed" for i in body["items"])

    docs = client.get("/api/v1/documents", params={"department": "Satış"}, headers=h(t)).json()["items"]
    names = {d["filename"] for d in docs}
    assert "b2b-sales-intelligence__t1_lead-insight_11111111-1111-1111-1111-111111111111.md" in names


def test_same_id_same_content_is_duplicate_and_changed_content_replaces(client):
    t = _sales_tenant(client, "upsert-co")
    doc = {"id": "lead-1", "title": "Ege Tekstil", "text": "İlk analiz: dijital katalog eksik.", "metadata": {"city": "İzmir"}}
    body = {"department": "Satış", "source": "b2b-sales-intelligence", "documents": [doc]}

    assert client.post(INGEST, params={"wait": "true"}, json=body, headers=h(t)).json()["items"][0]["outcome"] == "indexed"
    assert client.post(INGEST, params={"wait": "true"}, json=body, headers=h(t)).json()["items"][0]["outcome"] == "duplicate"

    body["documents"][0] = {**doc, "text": "Güncel analiz: e-ihracat altyapısı da eksik."}
    assert client.post(INGEST, params={"wait": "true"}, json=body, headers=h(t)).json()["items"][0]["outcome"] == "indexed"

    docs = client.get("/api/v1/documents", params={"department": "Satış"}, headers=h(t)).json()["items"]
    assert len([d for d in docs if d["status"] == "ready"]) == 1  # eski sürüm atomik olarak değişti


def test_background_ingest_becomes_ready(client):
    t = _sales_tenant(client, "arkaplan-ingest-co")
    body = {"department": "Satış", "documents": [{"id": "x-1", "text": "Arka planda işlenecek yeterince uzun bir analiz metni."}]}
    r = client.post(INGEST, json=body, headers=h(t))
    assert r.status_code == 202 and r.json()["items"][0]["outcome"] == "accepted"
    doc_id = r.json()["items"][0]["document_id"]
    for _ in range(20):
        status = client.get(f"/api/v1/documents/{doc_id}", headers=h(t)).json()["status"]
        if status != "processing":
            break
        time.sleep(0.1)
    assert status == "ready"


def test_unknown_department_rejects_whole_request(client):
    t = create_tenant(client, "satissiz-co", "Satışsız Co")  # varsayılan departmanlarda "Satış" yok
    body = {"department": "Satış", "documents": [{"id": "a", "text": "metin"}]}
    r = client.post(INGEST, json=body, headers=h(t))
    assert r.status_code == 422 and "Geçersiz departman" in r.json()["detail"]


def test_validation_rules(client):
    t = _sales_tenant(client, "dogrulama-ingest-co")
    bad_bodies = [
        {"department": "Satış", "documents": []},
        {"department": "Satış", "documents": [{"id": "../etc/passwd", "text": "x"}]},
        {"department": "Satış", "documents": [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}]},
        {"department": "Satış", "documents": [{"id": "a", "text": "x", "metadata": {"nested": {"a": 1}}}]},
        {"department": "Satış", "collection": "eski-alan", "documents": [{"id": "a", "text": "x"}]},
        {"department": "Satış", "documents": [{"id": f"d{i}", "text": "x"} for i in range(51)]},
    ]
    for body in bad_bodies:
        assert client.post(INGEST, json=body, headers=h(t)).status_code == 422, body


def test_auth_required_and_bearer_api_key_is_not_accepted(client):
    t = _sales_tenant(client, "kimlik-ingest-co")
    body = {"department": "Satış", "documents": [{"id": "a", "text": "metin"}]}
    assert client.post(INGEST, json=body).status_code == 401
    # Eski b2b istemcisinin hatası: API anahtarını Bearer olarak göndermek
    assert client.post(INGEST, json=body, headers={"Authorization": f"Bearer {t['api_key']}"}).status_code == 401


def test_tenant_isolation(client):
    a = _sales_tenant(client, "ingest-a")
    b = _sales_tenant(client, "ingest-b")
    body = {"department": "Satış", "documents": [{"id": "gizli", "text": "Yalnızca A şirketine ait müşteri analizi."}]}
    r = client.post(INGEST, params={"wait": "true"}, json=body, headers=h(a))
    doc_id = r.json()["items"][0]["document_id"]
    assert client.get(f"/api/v1/documents/{doc_id}", headers=h(b)).status_code == 404
    assert client.get("/api/v1/documents", headers=h(b)).json()["total"] == 0


def test_similar_ids_do_not_overwrite_each_other(client):
    t = _sales_tenant(client, "benzer-kimlik-co")
    ids = ["t1:lead", "t1_lead", "x" * 199 + "a", "x" * 199 + "b"]
    body = {
        "department": "Satış",
        "source": "s" * 64,  # en uzun kaynak + en uzun kimlik ad sınırını aşar
        "documents": [{"id": i, "text": f"Birbirinden bağımsız müşteri analizi {n}."} for n, i in enumerate(ids)],
    }
    r = client.post(INGEST, params={"wait": "true"}, json=body, headers=h(t)).json()
    assert [i["outcome"] for i in r["items"]] == ["indexed"] * 4, r
    docs = client.get("/api/v1/documents", headers=h(t)).json()["items"]
    assert len({d["filename"] for d in docs}) == 4
    assert all(d["filename"].endswith(".md") and len(d["filename"]) <= 255 for d in docs)
    # Özetli adlar da kararlıdır: tekrar gönderim yeni belge açmaz
    again = client.post(INGEST, params={"wait": "true"}, json=body, headers=h(t)).json()
    assert again["duplicates"] == 4
