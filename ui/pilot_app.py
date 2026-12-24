"""Kurumsal RAG Asistanı — Ticari Pilot Arayüzü (7 sade Türkçe ekran).

Çalıştırma:
  streamlit run ui/pilot_app.py --server.port 8505 --theme.base light --theme.primaryColor "#1D4ED8"

Mevcut `ui/streamlit_app.py` (eski B2B arayüz) ve `app.py` (vitrin) korunur.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEMO = os.getenv("RAG_DEMO") == "1"
DEFAULT_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8025")
FILE_TYPES = ["pdf", "docx", "xlsx", "txt", "md"]
SCREENS = [
    ("chat", ":material/chat: Kurumsal Sohbet"),
    ("documents", ":material/folder_open: Belgeler"),
    ("preview", ":material/article: Kaynak Önizleme"),
    ("departments", ":material/domain: Departmanlar"),
    ("users", ":material/group: Kullanıcı ve Yetkiler"),
    ("usage", ":material/monitoring: Kullanım ve Maliyet"),
    ("settings", ":material/settings: Ayarlar"),
]
SCREEN_LABELS = dict(SCREENS)
ROLE_TR = {"admin": "Yönetici", "manager": "Departman Müdürü", "user": "Çalışan"}


class PilotApiError(Exception):
    pass


class PilotApiClient:
    """FastAPI backend'ine Bearer oturumu veya X-API-Key ile bağlanan sade istemci."""

    def __init__(self, base_url: str, *, token: str | None = None, api_key: str | None = None, timeout: float = 120.0):
        self.base = base_url.rstrip("/") + "/api/v1"
        self.headers = {"Authorization": f"Bearer {token}"} if token else {"X-API-Key": api_key or ""}
        self.timeout = timeout

    @staticmethod
    def health(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
        try:
            r = httpx.get(base_url.rstrip("/") + "/api/v1/health", timeout=timeout)
            return r.json() if r.content else {"status": f"HTTP {r.status_code}"}
        except httpx.HTTPError as exc:
            raise PilotApiError(f"Sunucuya ulaşılamadı: {exc}") from exc

    @staticmethod
    def login(base_url: str, company_slug: str, email: str, password: str) -> dict[str, Any]:
        try:
            r = httpx.post(
                base_url.rstrip("/") + "/api/v1/auth/login",
                json={"company_slug": company_slug.strip(), "email": email.strip(), "password": password},
                timeout=20.0,
            )
        except httpx.HTTPError as exc:
            raise PilotApiError(f"Bağlantı hatası: {exc}") from exc
        if r.status_code != 200:
            detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
            raise PilotApiError(str(detail))
        return r.json()

    def _req(self, method: str, path: str, **kw: Any) -> Any:
        try:
            r = httpx.request(method, self.base + path, headers=self.headers, timeout=self.timeout, **kw)
        except httpx.HTTPError as exc:
            raise PilotApiError(f"Sunucu bağlantı hatası: {exc}") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if r.status_code == 429:
                raise PilotApiError(f"Yoğunluk nedeniyle kısa bir bekleme gerekiyor: {detail}")
            raise PilotApiError(f"{detail} (HTTP {r.status_code})")
        return r.json() if r.content else None

    def logout(self) -> None:
        self._req("POST", "/auth/logout")

    def me(self) -> dict[str, Any]:
        return self._req("GET", "/auth/me")

    def query(self, question: str, departments: list[str], history: list[dict[str, str]], *, suggest: bool = True) -> dict[str, Any]:
        return self._req(
            "POST",
            "/chat/query",
            json={"question": question, "departments": departments or None, "history": history[-8:], "suggest": suggest},
        )

    def list_documents(self, department: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": 200}
        if department:
            params["department"] = department
        return self._req("GET", "/documents", params=params)

    def upload_document(self, filename: str, data: bytes, department: str) -> dict[str, Any]:
        return self._req(
            "POST",
            "/documents/upload",
            params={"wait": "true"},
            files={"file": (filename, data, "application/octet-stream")},
            data={"department": department},
        )

    def preview_document(self, doc_id: str) -> dict[str, Any]:
        return self._req("GET", f"/documents/{doc_id}/preview")

    def delete_document(self, doc_id: str) -> None:
        self._req("DELETE", f"/documents/{doc_id}")

    def get_departments(self) -> dict[str, Any]:
        return self._req("GET", "/company/departments")

    def update_departments(self, departments: list[str]) -> dict[str, Any]:
        return self._req("PATCH", "/company/departments", json={"departments": departments})

    def list_members(self) -> list[dict[str, Any]]:
        return self._req("GET", "/company/members")

    def update_member(self, membership_id: str, **fields: Any) -> None:
        self._req("PATCH", f"/company/members/{membership_id}", json=fields)

    def revoke_member_sessions(self, membership_id: str) -> dict[str, Any]:
        return self._req("POST", f"/company/members/{membership_id}/revoke-sessions")

    def list_invitations(self) -> list[dict[str, Any]]:
        return self._req("GET", "/company/invitations")

    def create_invitation(self, email: str, role: str, departments: list[str]) -> dict[str, Any]:
        return self._req(
            "POST",
            "/company/invitations",
            json={"email": email.strip(), "role": role, "departments": departments},
        )

    def get_usage(self, days: int = 30) -> dict[str, Any]:
        return self._req("GET", "/company/usage", params={"days": days})

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        return self._req("GET", "/company/audit", params={"limit": limit})

    def rotate_api_key(self) -> dict[str, Any]:
        return self._req("POST", "/company/api-key/rotate")


def _init_state() -> None:
    st.session_state.setdefault("pilot_api_url", DEFAULT_API_URL)
    st.session_state.setdefault("pilot_auth", None)
    st.session_state.setdefault("pilot_screen", "chat")
    st.session_state.setdefault("pilot_messages", [])
    st.session_state.setdefault("pilot_preview_target", None)  # {"filename", "doc_id", "page", "excerpt"}
    st.session_state.setdefault("pilot_pending_q", None)


def _jump_to_preview(filename: str, page: int | None, excerpt: str, doc_id: str | None = None, department: str | None = None) -> None:
    st.session_state["pilot_preview_target"] = {
        "filename": filename,
        "doc_id": doc_id,
        "department": department,
        "page": page,
        "excerpt": excerpt,
    }
    st.session_state["pilot_screen"] = "preview"


def _queue_suggestion(question: str) -> None:
    st.session_state["pilot_pending_q"] = question


# --------------------------------------------------------------------------- Giriş ekranı
def render_login() -> None:
    st.title("Kurumsal Bilgi Asistanı")
    st.caption("Şirket dokümanlarınızda kaynak referanslı, güvenli ve departman yetkili arama")

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Kurumsal Hesap ile Giriş")
            api_url = DEFAULT_API_URL
            st.session_state["pilot_api_url"] = api_url
            with st.form("pilot_login_form"):
                slug = st.text_input("Şirket kodu", value="ege-hassas-makine" if DEMO else "")
                email = st.text_input("Kurumsal e-posta", value="yonetici@egehassas.test" if DEMO else "")
                password = st.text_input("Parola", type="password", value="EgeDemo2026!" if DEMO else "")
                submitted = st.form_submit_button("Giriş yap", type="primary", width="stretch")
            if submitted:
                try:
                    data = PilotApiClient.login(api_url, slug, email, password)
                    st.session_state["pilot_auth"] = {
                        "mode": "session",
                        "token": data["token"],
                        "api_key": None,
                        "full_name": data["full_name"],
                        "me": data["me"],
                    }
                    st.session_state["pilot_messages"] = []
                    st.rerun()
                except PilotApiError as exc:
                    st.error(str(exc), title="Giriş başarısız")

        with st.expander("API Anahtarı ile Yönetici Girişi"):
            with st.form("pilot_apikey_form"):
                key_in = st.text_input("Şirket API anahtarı (X-API-Key)", type="password")
                if st.form_submit_button("Anahtarla bağlan", width="stretch") and key_in.strip():
                    try:
                        cli = PilotApiClient(st.session_state["pilot_api_url"], api_key=key_in.strip())
                        dept_info = cli.get_departments()
                        st.session_state["pilot_auth"] = {
                            "mode": "api_key",
                            "token": None,
                            "api_key": key_in.strip(),
                            "full_name": "Şirket API Yöneticisi",
                            "me": {
                                "role": "admin",
                                "is_owner": False,
                                "departments": dept_info["defined"],
                                "company": {"name": dept_info["company"], "slug": dept_info["slug"]},
                            },
                        }
                        st.session_state["pilot_messages"] = []
                        st.rerun()
                    except PilotApiError as exc:
                        st.error(str(exc), title="Bağlantı başarısız")

    if not DEMO:
        with right:
            st.info("Şirket kodunuzu ve erişim yetkinizi kurum yöneticinizden alabilirsiniz.")
        return
    with right:
        with st.container(border=True):
            st.subheader("İzmir Sanayi Demo Hesapları (Sentetik)")
            st.caption("Şirket: **Ege Hassas Makine ve Otomasyon A.Ş.** (`ege-hassas-makine`)")
            st.markdown(
                "- **Yönetici (Tüm departmanlar):** `yonetici@egehassas.test` / `EgeDemo2026!`\n"
                "- **Satın Alma Müdürü (Satın Alma + Teknik + Ürün):** `satinalma@egehassas.test` / `EgeDemo2026!`\n"
                "- **İK Uzmanı (Yalnız İnsan Kaynakları):** `ik@egehassas.test` / `EgeDemo2026!`"
            )
            st.info(
                "Tüm demo verileri ve şirket kuralları açıkça sentetiktir. Yetkiniz dışındaki departman belgeleri veritabanı seviyesinde gizlenir.",
                title="Güvenlik ve İzolasyon",
            )


# --------------------------------------------------------------------------- 1. Kurumsal Sohbet
def render_chat(api: PilotApiClient, allowed_depts: list[str]) -> None:
    st.header("Kurumsal Sohbet")
    st.caption("Yalnızca yetkiniz dahilindeki güncel şirket belgelerinden, sayfa referansıyla yanıt verir.")

    with st.container(border=True):
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        selected = c1.multiselect(
            "Aranacak departmanlar",
            options=allowed_depts,
            default=[],
            placeholder="Yetkili olduğunuz tüm departmanlar",
            key="chat_dept_filter",
        )
        if c2.button("Sohbeti temizle", width="stretch"):
            st.session_state["pilot_messages"] = []
            st.rerun()

    messages: list[dict[str, Any]] = st.session_state["pilot_messages"]
    if not messages:
        st.caption("Hızlı örnek sorular:")
        samples = [
            "150.001 TL üzeri satın almalarda kaç teklif gerekir?",
            "CNC Mil Rulmanı 6205-2RS fiyatı ve koruma sınıfı nedir?",
            "1 ile 5 yıl arası kıdemde yıllık izin kaç iş günüdür?",
            "Yurt içi günlük seyahat harcırahı kaç TL?",
        ]
        cols = st.columns(2)
        for idx, q_sample in enumerate(samples):
            if cols[idx % 2].button(q_sample, key=f"sample_q_{idx}", width="stretch"):
                _queue_suggestion(q_sample)
                st.rerun()

    for idx, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
                continue
            sugg = msg.get("suggestion")
            if sugg and sugg.get("has_suggestion"):
                alts = sugg.get("alternatives") or ([sugg["suggested_query"]] if sugg.get("suggested_query") else [])
                if alts:
                    st.info("Bunu mu sormak istediniz?", title="Soru Önerisi")
                    if idx == len(messages) - 1:
                        scols = st.columns(len(alts[:3]))
                        for j, opt in enumerate(alts[:3]):
                            scols[j].button(opt, key=f"sugg_{idx}_{j}", on_click=_queue_suggestion, args=(opt,), width="stretch")

            st.markdown(msg["answer"])
            meta_cols = st.columns(3)
            meta_cols[0].caption(f"Güven: **%{msg.get('confidence', 0)}**")
            meta_cols[1].caption(f"Süre: **{float(msg.get('total_ms') or 0):.0f} ms**")
            meta_cols[2].caption(f"Kaynak sayısı: **{len(msg.get('citations') or [])}**")

            # Tek tıkla kaynak önizleme: hem atıflar hem de çevrimdışı modda kanıt parçaları
            refs = msg.get("citations") or [
                {
                    "label": e["label"],
                    "source": e["source"],
                    "page": e.get("page"),
                    "department": e.get("department"),
                    "relevance": e.get("relevance", 0),
                    "evidence": e.get("text", ""),
                }
                for e in (msg.get("evidence") or [])[:3]
            ]
            if refs:
                st.caption("Dayanak kaynaklar (tek tıkla önizle):")
                for r_i, ref in enumerate(refs[:4]):
                    with st.container(border=True):
                        rc1, rc2 = st.columns([4, 1], vertical_alignment="center")
                        page_txt = f"Sayfa {ref['page']}" if ref.get("page") else "Tam metin"
                        rc1.markdown(
                            f"**{ref['source']}** · {page_txt} · {ref.get('department') or '-'} "
                            f"*(ilgi %{float(ref.get('relevance') or 0):.0f})*"
                        )
                        snippet = re.sub(r"[#*`>|\s]+", " ", ref.get("evidence") or "").strip()
                        rc1.caption(snippet[:220] + ("…" if len(snippet) > 220 else ""))
                        rc2.button(
                            "Kaynağı Önizle",
                            icon=":material/visibility:",
                            key=f"prev_btn_{idx}_{r_i}",
                            on_click=_jump_to_preview,
                            args=(ref["source"], ref.get("page"), ref.get("evidence") or "", None, ref.get("department")),
                            width="stretch",
                        )

            for w in msg.get("warnings") or []:
                st.warning(w)

    pending = st.session_state.pop("pilot_pending_q", None)
    typed = st.chat_input("Şirket belgelerinize soru sorun…", max_chars=2000)
    question, from_sugg = (pending, True) if pending else (typed, False)
    if question:
        hist = [{"role": m["role"], "content": m["content"]} for m in messages if m.get("content")]
        messages.append({"role": "user", "content": question})
        with st.spinner("Yetkili dokümanlar taranıyor…"):
            try:
                res = api.query(question, selected, hist, suggest=not from_sugg)
            except PilotApiError as exc:
                st.error(str(exc), title="Sorgu tamamlanamadı")
                messages.pop()
                return
        messages.append({"role": "assistant", "content": res["answer"], **res})
        st.rerun()


# --------------------------------------------------------------------------- 2. Belgeler
def render_documents(api: PilotApiClient, allowed_depts: list[str], role: str) -> None:
    st.header("Belgeler")
    st.caption("PDF, Word (.docx), Excel (.xlsx), TXT ve Markdown dokümanlarını departman bazlı yönetin.")

    if role in ("admin", "manager"):
        with st.container(border=True):
            st.subheader("Yeni Belge Yükle veya Güncelle")
            st.caption("Aynı dosya adıyla yeni içerik yüklendiğinde eski sürüm atomik olarak güncellenir.")
            with st.form("pilot_upload_form", clear_on_submit=True):
                files = st.file_uploader("Belge seçin (en fazla 25 MB)", type=FILE_TYPES, accept_multiple_files=True)
                dept = st.selectbox("Hedef departman", options=allowed_depts)
                if st.form_submit_button("Yükle ve İndeksle", type="primary") and files:
                    for f in files:
                        try:
                            out = api.upload_document(f.name, f.getvalue(), dept)
                            if out["outcome"] in ("indexed", "accepted"):
                                st.success(f"{f.name}: {out['message']}")
                            else:
                                st.info(f"{f.name}: {out['message']}")
                        except PilotApiError as exc:
                            st.error(f"{f.name}: {exc}")
    else:
        st.info("Belge yükleme ve silme işlemleri departman müdürü veya yönetici yetkisi gerektirir.")

    filt = st.selectbox("Departman filtresi", ["Tüm departmanlar", *allowed_depts], key="docs_dept_filt")
    try:
        listing = api.list_documents(None if filt == "Tüm departmanlar" else filt)
    except PilotApiError as exc:
        st.error(str(exc))
        return

    items = listing.get("items") or []
    st.caption(f"Toplam **{listing.get('total', 0)}** belge görüntüleniyor")
    if not items:
        st.info("Seçilen filtrede henüz belge yok.")
        return

    table_rows = [
        {
            "Dosya Adı": d["filename"],
            "Departman": d["department"],
            "Tür": d["file_type"].upper(),
            "Durum": "Hazır" if d["status"] == "ready" else ("İşleniyor" if d["status"] == "processing" else "Hatalı"),
            "Sayfa": d["page_count"],
            "Okunamayan": d.get("skipped_page_count", 0),
            "Parça": d["chunk_count"],
            "Boyut (KB)": round(d["size_bytes"] / 1024, 1),
        }
        for d in items
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="bottom")
        chosen = c1.selectbox("İşlem yapılacak belge", items, format_func=_doc_label, key="doc_action_pick")
        chosen_name = chosen["filename"]
        if c2.button("Önizle", icon=":material/visibility:", width="stretch"):
            _jump_to_preview(chosen["filename"], 1, "", chosen["id"])
            st.rerun()
        if role in ("admin", "manager"):
            confirmed = st.checkbox(f"{_doc_label(chosen)} belgesini silmeyi onaylıyorum", key=f"delete_{chosen['id']}")
            if c3.button("Sil", icon=":material/delete:", width="stretch", disabled=not confirmed) and confirmed:
                try:
                    api.delete_document(chosen["id"])
                    st.success(f"'{chosen_name}' silindi.")
                    st.rerun()
                except PilotApiError as exc:
                    st.error(str(exc))


# --------------------------------------------------------------------------- 3. Kaynak Önizleme
def _doc_label(doc: dict) -> str:
    return f"{doc['filename']} · {doc['department']}"


def render_preview(api: PilotApiClient) -> None:
    st.header("Kaynak Önizleme")
    st.caption("Cevapların dayandığı belge sayfasını ve birebir metin parçasını doğrulayın.")

    try:
        items = api.list_documents().get("items") or []
    except PilotApiError as exc:
        st.error(str(exc))
        return

    if not items:
        st.info("Önizlenecek belge bulunamadı.")
        return

    target = st.session_state.get("pilot_preview_target") or {}
    match = next((d for d in items if d["id"] == target.get("doc_id") or (
        not target.get("doc_id") and d["filename"] == target.get("filename")
        and d["department"] == target.get("department")
    )), None)
    if target and not match:
        st.warning("Kaynak artık erişilebilir değil. Güncel belgeyi seçin.")
    chosen = st.selectbox("Belge seçin", items, index=items.index(match) if match else 0,
                          format_func=_doc_label, key="preview_doc_select")

    try:
        prev = api.preview_document(chosen["id"])
    except PilotApiError as exc:
        st.error(str(exc), title="Önizleme yüklenemedi")
        return

    doc = prev["document"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Departman", doc["department"])
    m2.metric("Dosya Türü", doc["file_type"].upper())
    m3.metric("Sayfa", doc["page_count"])
    m4.metric("Parça", doc["chunk_count"])
    if doc.get("skipped_page_count"):
        st.warning(f"{doc['skipped_page_count']} taranmış sayfa okunamadı ve aramaya girmedi. "
                   "Daha net bir taramayla yeniden yükleyin.")
    if doc.get("ocr_page_count"):
        st.info(f"{doc['ocr_page_count']} sayfa taranmış görüntüden okundu. "
                "Önemli sayı ve adları belgenin aslıyla karşılaştırın.")

    if chosen == match and target.get("excerpt"):
        with st.container(border=True):
            st.info(
                target["excerpt"],
                title=f"Sohbette Atıf Yapılan Kanıt (Sayfa {target.get('page') or '-'})",
            )

    pages = prev.get("pages") or []
    if not pages:
        st.info("Bu belge için henüz önizleme yok.")
        return
    available_pages = sorted({p["page"] or 1 for p in pages})
    default_page = target.get("page") if chosen == match and target.get("page") in available_pages else available_pages[0]
    selected_page = st.selectbox("Sayfa / Sekme", available_pages, index=available_pages.index(default_page), key="preview_page_select")

    for chunk in [p for p in pages if (p["page"] or 1) == selected_page]:
        with st.container(border=True):
            st.caption(f"Sayfa {chunk['page'] or 1} · Parça #{chunk['chunk_index'] + 1}")
            st.text(chunk["text"])


# --------------------------------------------------------------------------- 4. Departmanlar
def render_departments(api: PilotApiClient, role: str) -> None:
    st.header("Departmanlar")
    st.caption("Belgeler ve kullanıcı erişimleri departman sınırlarıyla izole edilir.")

    try:
        info = api.get_departments()
        docs = api.list_documents().get("items") or []
    except PilotApiError as exc:
        st.error(str(exc))
        return

    defined = info["defined"]
    counts = {d: sum(1 for item in docs if item["department"] == d) for d in defined}
    rows = [
        {"Departman": d, "Erişim": "Yetkili" if d in info["allowed"] else "Kısıtlı", "Belge Sayısı": counts[d]}
        for d in defined
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if role == "admin":
        with st.container(border=True):
            st.subheader("Yeni Departman Ekle")
            with st.form("add_dept_form", clear_on_submit=True):
                new_dept = st.text_input("Departman adı", placeholder="Örn. Kalite Kontrol")
                if st.form_submit_button("Departmanı Ekle", type="primary") and new_dept.strip():
                    updated = list(dict.fromkeys([*defined, new_dept.strip()]))
                    try:
                        api.update_departments(updated)
                        st.success(f"'{new_dept.strip()}' departmanı eklendi.")
                        st.rerun()
                    except PilotApiError as exc:
                        st.error(str(exc))
    else:
        st.info("Departman listesini yalnızca şirket yöneticileri değiştirebilir.")


# --------------------------------------------------------------------------- 5. Kullanıcı ve Yetkiler
def render_users(api: PilotApiClient, defined_depts: list[str], role: str) -> None:
    st.header("Kullanıcı ve Yetkiler")
    st.caption("Rol ve departman bazlı erişim denetimi veritabanı RLS politikalarıyla zorunlu tutulur.")

    if role != "admin":
        st.info("Kullanıcı ve davet yönetimi yalnızca şirket yöneticilerine açıktır.")
        return

    try:
        members = api.list_members()
        invitations = api.list_invitations()
    except PilotApiError as exc:
        st.error(str(exc))
        return

    if members:
        df = pd.DataFrame(
            [
                {
                    "Ad Soyad": m["full_name"],
                    "E-posta": m["email"],
                    "Rol": ROLE_TR.get(m["role"], m["role"]) + (" (Sahip)" if m["is_owner"] else ""),
                    "Departmanlar": "Tümü" if m["role"] == "admin" else (", ".join(m["departments"]) or "Atanmamış"),
                    "Durum": "Aktif" if m["status"] == "active" else "Askıda",
                }
                for m in members
            ]
        )
        st.dataframe(df, width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("Yeni Çalışan Davet Et")
        with st.form("invite_member_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            inv_email = c1.text_input("E-posta adresi", placeholder="calisan@sirketiniz.com")
            inv_role = c2.selectbox("Rol", ["user", "manager"], format_func=lambda r: ROLE_TR[r])
            inv_depts = st.multiselect("Erişebileceği departmanlar", defined_depts)
            if st.form_submit_button("Davet Oluştur", type="primary") and inv_email.strip():
                try:
                    created = api.create_invitation(inv_email, inv_role, inv_depts)
                    st.success(f"{created['email']} için 72 saat geçerli davet oluşturuldu.")
                    st.code(created["token"], language="text")
                except PilotApiError as exc:
                    st.error(str(exc))

    if invitations:
        with st.expander(f"Açık ve Geçmiş Davetler ({len(invitations)})"):
            inv_df = pd.DataFrame(
                [
                    {
                        "E-posta": i["email"],
                        "Rol": ROLE_TR.get(i["role"], i["role"]),
                        "Departmanlar": ", ".join(i["departments"]),
                        "Durum": "Kabul edildi" if i["accepted_at"] else ("İptal" if i["revoked_at"] else "Bekliyor"),
                    }
                    for i in invitations
                ]
            )
            st.dataframe(inv_df, width="stretch", hide_index=True)


# --------------------------------------------------------------------------- 6. Kullanım ve Maliyet
def render_usage(api: PilotApiClient, role: str) -> None:
    st.header("Kullanım ve Maliyet")
    st.caption("Şirketinizin sorgu sayısı, token tüketimi, tahmini model maliyeti ve denetim kayıtları.")

    if role == "user":
        st.info("Kullanım ve maliyet ekranı departman müdürü ve yöneticilere açıktır.")
        return

    days = st.segmented_control("Dönem", options=[7, 30, 90], default=30, format_func=lambda d: f"Son {d} gün") or 30
    try:
        usage = api.get_usage(days=days)
    except PilotApiError as exc:
        st.error(str(exc))
        return

    if usage.get("llm_provider") == "none":
        st.info(
            "Sistem şu anda **Çevrimdışı / Modelsiz (LLM_PROVIDER=none)** modda çalışmaktadır. "
            "Gerçek ücretli LLM çağrısı yapılmaz; maliyet $0.000000 olarak kaydedilir.",
            title="Sağlayıcı Durumu",
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Toplam Sorgu", usage["queries"])
    c2.metric("Toplam Token", f"{usage['total_tokens']:,}")
    c3.metric("Tahmini Maliyet (USD)", f"${usage['estimated_cost_usd']}")
    c4.metric("Ortalama Gecikme", f"{usage['avg_latency_ms']:.0f} ms")

    with st.container(border=True):
        st.subheader("Aylık Kota Kullanımı")
        st.caption(f"Sorgu kotası: {usage['queries']} / {usage['monthly_query_limit']} (%{usage['query_quota_pct']})")
        st.progress(min(1.0, usage["query_quota_pct"] / 100.0))
        st.caption(f"Token kotası: {usage['total_tokens']:,} / {usage['monthly_token_limit']:,} (%{usage['token_quota_pct']})")
        st.progress(min(1.0, usage["token_quota_pct"] / 100.0))

    recent = usage.get("recent") or []
    if recent:
        st.subheader("Son Sorgular")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Zaman": r["created_at"][:19].replace("T", " "),
                        "Uç Nokta": r["endpoint"],
                        "Sağlayıcı / Model": f"{r['provider']} / {r['model']}",
                        "Token": r["total_tokens"],
                        "Süre (ms)": r["latency_ms"],
                        "Durum": r["status"],
                    }
                    for r in recent
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    if role == "admin":
        try:
            audit = api.get_audit(limit=30)
            if audit.get("items"):
                st.subheader("Güvenlik ve İşlem Denetim Kayıtları")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Zaman": a["created_at"][:19].replace("T", " "),
                                "İşlem": a["action"],
                                "Kaynak": a["resource"],
                                "Durum": a["status"],
                                "Ayrıntı (Maskeli)": a["details"],
                            }
                            for a in audit["items"]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
        except PilotApiError:
            pass


# --------------------------------------------------------------------------- 7. Ayarlar
def render_settings(api: PilotApiClient, auth: dict[str, Any]) -> None:
    st.header("Ayarlar")
    st.caption("Şirket bağlantısı, sistem sağlık durumu ve API anahtarı yönetimi.")

    me = auth["me"]
    with st.container(border=True):
        st.subheader("Şirket Bilgileri")
        st.write(f"**Şirket:** {me['company']['name']} (`{me['company']['slug']}`)")
        st.write(f"**Kullanıcı:** {auth['full_name']} · Rol: **{ROLE_TR.get(me['role'], me['role'])}**")

    with st.container(border=True):
        st.subheader("Sistem Sağlık Durumu")
        try:
            h = PilotApiClient.health(st.session_state["pilot_api_url"])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Genel Durum", "Sağlıklı" if h.get("status") == "ok" else str(h.get("status")))
            c2.metric("Veritabanı", "Bağlı" if h.get("database") == "ok" else str(h.get("database")))
            c3.metric("Redis", str(h.get("redis", "-")))
            c4.metric("Model Sağlayıcı", str(h.get("llm_provider", "-")))
        except PilotApiError as exc:
            st.error(str(exc))

    if auth["mode"] == "session" and me.get("is_owner"):
        with st.container(border=True):
            st.subheader("Şirket API Anahtarını Yenile")
            st.caption("AjanFlow ve B2B Sales Intelligence entegrasyonları yeni anahtarla güncellenmelidir.")
            if st.button("Yeni API Anahtarı Üret", type="secondary"):
                try:
                    rotated = api.rotate_api_key()
                    st.success("Yeni API anahtarı oluşturuldu. Yalnızca bir kez gösterilir:")
                    st.code(rotated["api_key"], language="text")
                except PilotApiError as exc:
                    st.error(str(exc))


# --------------------------------------------------------------------------- Ana akış
def main() -> None:
    st.set_page_config(page_title="Kurumsal RAG Asistanı", page_icon="📚", layout="wide")
    _init_state()

    auth = st.session_state.get("pilot_auth")
    if not auth:
        render_login()
        return

    me = auth["me"]
    role = me["role"]
    allowed_depts = list(me.get("departments") or [])
    api = PilotApiClient(
        st.session_state["pilot_api_url"],
        token=auth.get("token"),
        api_key=auth.get("api_key"),
    )

    with st.sidebar:
        st.title("Kurumsal RAG")
        st.caption(f"**{me['company']['name']}**\n{auth['full_name']} · {ROLE_TR.get(role, role)}")
        st.divider()
        current = st.session_state["pilot_screen"]
        for key, label in SCREENS:
            btn_type = "primary" if current == key else "tertiary"
            if st.button(label, key=f"nav_{key}", type=btn_type, width="stretch"):
                st.session_state["pilot_screen"] = key
                st.rerun()
        st.divider()
        if st.button("Çıkış yap", icon=":material/logout:", width="stretch"):
            if auth["mode"] == "session":
                try:
                    api.logout()
                except PilotApiError:
                    pass
            st.session_state.clear()
            st.session_state["pilot_screen"] = "chat"
            st.rerun()

    screen = st.session_state["pilot_screen"]
    if screen == "chat":
        render_chat(api, allowed_depts)
    elif screen == "documents":
        render_documents(api, allowed_depts, role)
    elif screen == "preview":
        render_preview(api)
    elif screen == "departments":
        render_departments(api, role)
    elif screen == "users":
        render_users(api, allowed_depts, role)
    elif screen == "usage":
        render_usage(api, role)
    else:
        render_settings(api, auth)


if __name__ == "__main__":
    main()
