"""İzmir sentetik sanayi şirketi (Ege Hassas Makine ve Otomasyon A.Ş.) canlı API demo tohumlayıcı.

İdempotenttir: aynı şirket/kullanıcı/belge varsa hata vermeden mevcut durumu doğrular.
Hiçbir gerçek müşteri verisi veya ücretli API çağrısı kullanmaz.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate_izmir_demo_docs import IZMIR_DOC_SPECS, OUT_DIR, generate_all  # noqa: E402

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8025").rstrip("/")
SLUG = "ege-hassas-makine"
COMPANY_NAME = "Ege Hassas Makine ve Otomasyon A.Ş. (Sentetik Demo)"
DEMO_PASS = "EgeDemo2026!"
DEPARTMENTS = ["Genel", "İnsan Kaynakları", "Satın Alma", "Ürün Kataloğu", "Teknik Şartname", "Finans", "Satış"]


def _login_or_register(client: httpx.Client) -> tuple[str, str | None]:
    login = client.post(
        f"{API_URL}/api/v1/auth/login",
        json={"company_slug": SLUG, "email": "yonetici@egehassas.test", "password": DEMO_PASS},
    )
    if login.status_code == 200:
        return login.json()["token"], None

    reg = client.post(
        f"{API_URL}/api/v1/auth/register",
        json={
            "company": {"name": COMPANY_NAME, "slug": SLUG, "departments": DEPARTMENTS},
            "full_name": "Kemal Demir (Genel Müdür · Sentetik)",
            "email": "yonetici@egehassas.test",
            "password": DEMO_PASS,
        },
    )
    if reg.status_code != 201:
        raise RuntimeError(f"Register failed: {reg.status_code} {reg.text}")
    body = reg.json()
    return body["token"], body.get("api_key")


def _ensure_user(client: httpx.Client, owner_hdr: dict[str, str], email: str, full_name: str, role: str, depts: list[str]) -> str:
    check = client.post(
        f"{API_URL}/api/v1/auth/login",
        json={"company_slug": SLUG, "email": email, "password": DEMO_PASS},
    )
    if check.status_code == 200:
        return "exists"

    inv = client.post(
        f"{API_URL}/api/v1/company/invitations",
        headers=owner_hdr,
        json={"email": email, "role": role, "departments": depts},
    )
    if inv.status_code != 201:
        return f"invite_status={inv.status_code}"
    acc = client.post(
        f"{API_URL}/api/v1/auth/accept-invitation",
        json={"token": inv.json()["token"], "email": email, "full_name": full_name, "password": DEMO_PASS},
    )
    if acc.status_code != 201:
        raise RuntimeError(f"Accept invite failed for {email}: {acc.status_code} {acc.text}")
    return "created"


def main() -> None:
    if any(not (OUT_DIR / name).is_file() for name, _ in IZMIR_DOC_SPECS):
        generate_all()
    with httpx.Client(timeout=60.0) as client:
        health = client.get(f"{API_URL}/api/v1/health")
        health.raise_for_status()
        components = health.json()["components"]
        if components["llm"]["detail"] != "none" or components["embedding"]["detail"] != "hashing":
            raise RuntimeError("Demo için yalnızca çevrimdışı API kullanılabilir.")

        token, api_key = _login_or_register(client)
        hdr = {"Authorization": f"Bearer {token}"}

        # Ek demo hesapları (departman izolasyonu canlı gösterimi için)
        u_pm = _ensure_user(
            client, hdr, "satinalma@egehassas.test", "Ayşe Kaya (Satın Alma Müdürü · Sentetik)",
            "manager", ["Satın Alma", "Ürün Kataloğu", "Teknik Şartname"],
        )
        u_hr = _ensure_user(
            client, hdr, "ik@egehassas.test", "Merve Aydın (İK Uzmanı · Sentetik)",
            "user", ["İnsan Kaynakları"],
        )

        # 6 sentetik İzmir sanayi belgesini yükle
        uploaded: list[dict] = []
        for filename, dept in IZMIR_DOC_SPECS:
            path = OUT_DIR / filename
            res = client.post(
                f"{API_URL}/api/v1/documents/upload",
                headers=hdr,
                params={"wait": "true"},
                files={"file": (filename, path.read_bytes(), "application/octet-stream")},
                data={"department": dept},
            )
            if res.status_code not in (200, 201):
                raise RuntimeError(f"Upload failed {filename}: {res.status_code} {res.text}")
            uploaded.append({"filename": filename, "department": dept, "outcome": res.json()["outcome"]})

        # B2B Sales Intelligence sözleşme aktarımı örneği (ECOSYSTEM.md §4.1)
        sales_ingest = client.post(
            f"{API_URL}/api/v1/documents/ingest",
            headers=hdr,
            params={"wait": "true"},
            json={
                "department": "Satış",
                "source": "b2b-sales-intelligence",
                "documents": [
                    {
                        "id": "ege-hassas:lead:izmir-cnc-001",
                        "title": "Kemalpaşa Otomasyon ve CNC Parça San. (Sentetik Fırsat)",
                        "text": (
                            "Kemalpaşa OSB'de faaliyet gösteren firma 12 adet CNC işleme merkezi işletiyor. "
                            "Yıllık tahmini rulman ve servo sürücü ihtiyacı 850.000 TRY. IP65 sızdırmazlık "
                            "sertifikalı 6205-2RS rulman ve 1.5 kW servo sürücü öncelikli ihtiyaç."
                        ),
                        "metadata": {"city": "İzmir", "opportunity_score": 88, "synthetic": True},
                    }
                ],
            },
        )
        sales_ingest.raise_for_status()

        # İlk kullanım kaydını oluşturmak için 1 örnek sorgu
        sample_q = client.post(
            f"{API_URL}/api/v1/chat/query",
            headers=hdr,
            json={"question": "150.001 TL üzeri alımlarda kaç teklif gerekir?", "departments": ["Satın Alma"], "suggest": False},
        )
        sample_q.raise_for_status()

        summary = {
            "api_url": API_URL,
            "company_slug": SLUG,
            "api_key_created": bool(api_key),
            "users": {"yonetici": "ready", "satinalma": u_pm, "ik": u_hr},
            "documents": uploaded,
            "sales_ingest": sales_ingest.json(),
            "sample_query_status": sample_q.status_code,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
