"""Ticari Pilot Streamlit arayüzü (ui/pilot_app.py) AppTest doğrulamaları."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "ui" / "pilot_app.py")


@pytest.fixture
def mock_pilot_api(monkeypatch):  # noqa: ANN001, ANN201
    def fake_get(url: str, **kw: Any) -> httpx.Response:
        return httpx.Response(
            200,
            json={"status": "ok", "database": "ok", "redis": "ok", "llm_provider": "none"},
            request=httpx.Request("GET", url),
        )

    def fake_post(url: str, **kw: Any) -> httpx.Response:
        if url.endswith("/auth/login"):
            return httpx.Response(
                200,
                json={
                    "token": "rs_demo.token",
                    "full_name": "Ege Yönetici",
                    "me": {
                        "role": "admin",
                        "is_owner": True,
                        "departments": ["İnsan Kaynakları", "Satın Alma", "Finans"],
                        "company": {"name": "Ege Hassas Makine A.Ş.", "slug": "ege-hassas-makine"},
                    },
                },
                request=httpx.Request("POST", url),
            )
        return httpx.Response(404, json={"detail": "yok"}, request=httpx.Request("POST", url))

    def fake_request(method: str, url: str, **kw: Any) -> httpx.Response:
        path = httpx.URL(url).path
        req = httpx.Request(method, url)
        if path.endswith("/documents"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "00000000-0000-0000-0000-000000000001",
                            "department": "Satın Alma",
                            "filename": "Satin_Alma_Proseduru_2026.md",
                            "file_type": "md",
                            "size_bytes": 2400,
                            "status": "ready",
                            "page_count": 1,
                            "chunk_count": 3,
                            "created_at": "2026-12-20T10:00:00Z",
                            "updated_at": "2026-12-20T10:00:00Z",
                        }
                    ],
                    "total": 1,
                    "limit": 200,
                    "offset": 0,
                },
                request=req,
            )
        if path.endswith("/preview"):
            return httpx.Response(
                200,
                json={
                    "document": {
                        "id": "00000000-0000-0000-0000-000000000001",
                        "department": "Satın Alma",
                        "filename": "Satin_Alma_Proseduru_2026.md",
                        "file_type": "md",
                        "size_bytes": 2400,
                        "status": "ready",
                        "page_count": 1,
                        "chunk_count": 1,
                    },
                    "pages": [{"page": 1, "chunk_index": 0, "text": "150.001 TL üzeri en az 3 teklif."}],
                },
                request=req,
            )
        if path.endswith("/company/usage"):
            return httpx.Response(
                200,
                json={
                    "days": 30,
                    "queries": 5,
                    "errors": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": "0.000000",
                    "avg_latency_ms": 22.0,
                    "monthly_query_limit": 5000,
                    "monthly_token_limit": 2000000,
                    "query_quota_pct": 0.1,
                    "token_quota_pct": 0.0,
                    "llm_provider": "none",
                    "recent": [],
                },
                request=req,
            )
        if path.endswith("/company/audit"):
            return httpx.Response(200, json={"items": [], "total": 0}, request=req)
        if path.endswith("/company/departments"):
            return httpx.Response(
                200,
                json={
                    "company": "Ege Hassas Makine A.Ş.",
                    "slug": "ege-hassas-makine",
                    "defined": ["İnsan Kaynakları", "Satın Alma", "Finans"],
                    "allowed": ["İnsan Kaynakları", "Satın Alma", "Finans"],
                },
                request=req,
            )
        if path.endswith("/company/members"):
            return httpx.Response(200, json=[], request=req)
        if path.endswith("/company/invitations"):
            return httpx.Response(200, json=[], request=req)
        return httpx.Response(200, json={}, request=req)

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "request", fake_request)


def test_pilot_ui_login_and_all_seven_screens_render_cleanly(mock_pilot_api) -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("Kurumsal Bilgi Asistanı" in t.value for t in at.title)

    # Giriş formunu gönder
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["pilot_auth"] is not None

    # 7 ekranın her birine geçişte sıfır istisna
    for screen_key in ("chat", "documents", "preview", "departments", "users", "usage", "settings"):
        at.session_state["pilot_screen"] = screen_key
        at.run()
        assert not at.exception, f"Screen {screen_key} raised: {at.exception}"


def test_pilot_upload_area_is_turkish():
    # Pilot ekran görüntüsünde yükleme alanı "Upload / 25MB per file" diye İngilizce görünüyordu
    src = (Path(__file__).resolve().parents[1] / "ui" / "pilot_app.py").read_text(encoding="utf-8")
    assert "uploader_css(25, FILE_TYPES)" in src
    dockerfile = (Path(__file__).resolve().parents[1] / "docker" / "Dockerfile.ui").read_text(encoding="utf-8")
    assert "ui/showcase_theme.py" in dockerfile
