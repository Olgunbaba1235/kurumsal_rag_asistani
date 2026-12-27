# Kurumsal RAG Asistanı — Proje Durumu (`PROJECT_STATUS.md`)

- **Tarih:** 2026-12-20
- **Geliştirme Dalı:** `feat/commercial-pilot-ready` (`C:\Users\dagde\kurumsal_rag_pilot`, `main` değiştirilmedi)
- **Canlı İzole Demo Adresleri (çakışmasız portlar):**
  - Ticari Pilot Arayüzü: `http://localhost:8505`
  - Tanıtım Sayfası: `http://localhost:8086`
  - Backend API (PostgreSQL 16 + pgvector + Redis 7): `http://localhost:8025/docs`

## Özellik Matrisi

| Alan / Özellik | Durum | Kanıt |
| --- | --- | --- |
| PostgreSQL 16 + pgvector + Redis 7 Docker Compose (`kurumsal-rag-pilot`) | **PASS** | `db` (`1.5 ms`), `redis` (`0.2 ms`), `api` (`8025`) healthy; `01-app-role.sh` ve `alembic upgrade head` (`0001..0004`) doğrulandı |
| Çok formatlı belge işleme (PDF, DOCX, XLSX, TXT, MD + Türkçe karakter & tablo) | **PASS** | 6 İzmir sanayi belgesi canlı PG16'ya indekslendi; 105 soruluk sette Recall@5 `1.0000` |
| Hibrit arama (pgvector HNSW + BM25Plus + RRF + Reranking) | **PASS** | Canlı PG16 `/chat/query` `p50=19.21 ms`, 105 soruluk sette MRR `1.0000` |
| Halüsinasyon engeli, atıf doğrulama, çelişki ve sürüm yönetimi | **PASS** | 10/10 cevapsız soru doğru reddedildi (`1.0000`); atomik sürüm değiştirme ve çelişki uyarısı testli |
| Şirket & departman izolasyonu (FORCE RLS + RESTRICTIVE `department_scope`) | **PASS** | 7 tabloda `FORCE RLS=t`, `rag_app`/`rag_readonly` `NOSUPERUSER NOBYPASSRLS`, canlı HR kullanıcı `Finans` önizlemede `404` |
| Prompt-injection savunması & hassas veri maskeleme (`src/security_guard.py`) | **PASS** | 5/5 adversarial test (`1.0000`), IBAN/TCKN/API key/Bearer maskeleme birim testli |
| Denetim kayıtları (`audit_logs`) & Kullanım/Maliyet takibi (`usage_logs`, migration `0004`) | **PASS** | Append-only (`SELECT, INSERT` `rag_app`), FORCE RLS, RBAC (`user` → `403`, `admin` → `200`) |
| Yedekleme & izole geri yükleme tatbikatı (`scripts/backup_restore.py`) | **PASS** | `0.21 s` dump + SHA-256 doğrulama + `0.68 s` izole geri yükleme, 7 tablo birebir doğrulandı |
| AjanFlow (`RagSource`) & B2B Sales Intelligence (`/documents/ingest`) sözleşmeleri | **PASS** | `ECOSYSTEM.md` + `rag_ingest_request.json` birebir eşit; idempotent ingest & AjanFlow şeması doğrulandı |
| 7 ekranlı ticari Türkçe arayüz (`ui/pilot_app.py`) + tek tıkla kaynak önizleme | **PASS** | `AppTest` + Playwright E2E 9/9 ekran + masaüstü (`1440px`) & mobil (`390px`) 0 taşma |
| İzmir sentetik sanayi demosu (`Ege Hassas Makine ve Otomasyon A.Ş.`) | **PASS** | 6 departman belgesi + 3 rol hesabı + satış motoru ingest verisi canlı yüklendi |
| Üretim dağıtım paketi (`docker-compose.prod.yml`, `Caddyfile`, kılavuz) | **PASS** | `docker compose config --quiet` geçer; üretim şifre/anahtar doğrulaması aktif |
| Canlı Gemini API yanıt üretimi ve gerçek LLM kalite değerlendirmesi | **PASS (kısmi)** | 2026-12-04 Docker uçtan uca testi (gerçek `gemini-embedding-001` + `gemini-3.5-flash`, 3 belge, 4 soru + analitik) ve 2026-12-05 RAGAS (12 soru: sadakat `0.95`, doğruluk `0.84`, bağlam `1.00`, red `2/2`) — `eval/results/ragas_2026-12-05.json`. Pilot dalındaki son güvenlik değişiklikleri ve 105 soruluk İzmir seti 2026-12-27'de canlı koşuldu (GitHub Actions, `flash-lite`, departman filtresiz): **105/105** — 90/90 bilgi yanıtta + doğru belgeye atıf, 10/10 red, 5/5 injection reddi (`eval/results/izmir_live_2026-12-27.json`) |
| Canlı WhatsApp Cloud API & Paraşüt harici bağlantıları | **BLOCKED** | Harici hesap/erişim bilgisi yok (iskelet ve birim testleri mevcut) |
| Üretim domain üzerinde gerçek TLS/HTTPS yayını | **NOT RUN** | Sunucu/domain satın alma ve üretim deployment kapsam dışı |
