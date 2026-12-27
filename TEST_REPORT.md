# Kurumsal RAG Asistanı — Test Raporu (`TEST_REPORT.md`)

- **Tarih:** 2026-12-20
- **Test Ortamı:** Windows 11, 15.7 GB RAM (~3 GB boş), Python 3.13.7, Docker Desktop 29.9.3, PostgreSQL 16.16 + pgvector, Redis 7-alpine, Playwright Chromium.
- **Not:** Aşağıdaki sonuçlar **yerel** doğrulama çıktılarıdır; GitHub Actions sonucu yerine geçmez.

## 1. Otomatik Test Paketleri

| Test Paketi | Durum | Detay |
| --- | --- | --- |
| Mevcut + yeni tam test paketi (`pytest`, PGlite Postgres + pgvector dahil) | **PASS** | 666 PASS, 2 SKIP (`reportlab` yok), 0 FAIL |
| Yeni güvenlik katmanı (`tests/test_security_guard.py`) | **PASS** | 4/4 PASS (PII/secret maskeleme, prompt-injection, XML kaçış engeli, çelişki tespiti) |
| Yeni pilot API & Ekosistem sözleşmeleri (`tests/api/test_pilot_features_and_contracts.py` + `test_ingest_api.py`) | **PASS** | 10/10 PASS (migration `0004`, önizleme RLS, kullanım/maliyet/denetim RBAC, AjanFlow `RagSource`, B2B Sales `ingest`) |
| Ticari Pilot UI + Eski B2B UI (`tests/test_pilot_ui.py` + `tests/test_ui_app.py`) | **PASS** | 17/17 PASS (7 ekran + eski 3 sekme geriye uyumluluğu) |
| Gemini SDK sözleşme testleri (`tests/test_gemini_contract.py`) | **PASS** | Gerçek `google-genai` SDK + sahte `httpx` ile doğrulandı |
| Canlı Gemini uçtan uca (Docker, 2026-12-04) + RAGAS (2026-12-05) | **PASS** | Gerçek embedding + yanıt modeli; 12 soruda sadakat `0.95`, doğruluk `0.84`, bağlam `1.00`, red `2/2` (`eval/results/ragas_2026-12-05.json`) |
| Canlı 105 soru (GitHub Actions + Docker, 2026-12-27) | **PASS** | 105/105: 90/90 bilgi yanıtta + doğru atıf, 10/10 red, 5/5 injection reddi; p50 12,6 sn (`eval/results/izmir_live_2026-12-27.json`) |
| GitHub Actions tam paket (`faz2/canli-eval`, 2026-12-27) | **PASS** | 684 geçti, 0 atlandı |
| GitHub Actions tam paket (`faz2/pilot-entegrasyon`, 2026-12-23) | **PASS** | 678 geçti, 0 atlandı (PGlite zorunlu, `reportlab` kurulu) |

## 2. Gerçek Docker PostgreSQL 16 + pgvector + Redis 7 Doğrulamaları

| Kontrol | Durum | Ölçüm / Kanıt |
| --- | --- | --- |
| `01-app-role.sh` + `alembic upgrade head` (`0001..0004`) | **PASS** | `alembic_version = 0004`; `rag_app`/`rag_readonly` `rolsuper=f`, `rolbypassrls=f`; 7 tabloda `FORCE RLS=t` |
| Canlı departman RLS & RBAC (`ik@egehassas.test` vs `yonetici@egehassas.test`) | **PASS** | Yönetici 7 belge görür; İK uzmanı yalnız 1 İK belgesi görür, `Finans` önizleme `404`, `/usage` & `/audit` `403` |
| Redis hız sınırı (`60 istek/dk`) | **PASS** | 61. eşzamanlı istekte gerçek `429 Too Many Requests` dönüldü |
| Yedekleme & izole geri yükleme tatbikatı (`scripts/backup_restore.py`) | **PASS** | Dump `0.21 s` (`119.9 KB`, SHA-256 eşleşti), izole geri yükleme `0.68 s`, 7 tablo satırları birebir eşleşti |

## 3. İzole Canlı Yük Testi (`http://127.0.0.1:8025`)

| Uç Nokta | Örneklem (`n`) | Ortalama | p50 | p95 | p99 | Hata |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GET /api/v1/health` | 40 | 3.50 ms | 3.41 ms | 4.95 ms | 5.51 ms | 0 |
| `GET /api/v1/documents` (PG16 FORCE RLS) | 15 | 11.01 ms | 10.87 ms | 12.18 ms | 12.18 ms | 0 |
| `POST /api/v1/chat/query` (PG16 pgvector + BM25 + RRF) | 15 | 19.14 ms | 19.21 ms | 22.40 ms | 22.40 ms | 0 |
| Eşzamanlı `5 işçi × 3` `/documents/{id}/preview` | 15 (toplam `133.42 ms`) | 43.45 ms | 44.02 ms | 51.81 ms | 51.81 ms | 0 |

## 4. Playwright E2E ve Masaüstü / Mobil Görsel İnceleme

| Kontrol | Durum | Sonuç |
| --- | --- | --- |
| Tanıtım sayfası (`http://localhost:8086`) — Masaüstü (`1440px`) & Mobil (`390px`) | **PASS** | 0 JS hatası, 0 yatay taşma |
| Pilot UI (`http://localhost:8505`) — 7 ekranın tamamı + Giriş + Tek tıkla Kaynak Önizleme | **PASS** | 9/9 senaryo geçti, 0 JS hatası, 11/11 ekranda 0 yatay taşma |
| Görsel inceleme bulgusu ve düzeltmesi | **PASS** | Sohbet kaynak kartlarındaki ham `#` Markdown başlıkları temiz düz metin özetine çevrildi |
