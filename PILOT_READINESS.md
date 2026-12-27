# Kurumsal RAG Asistanı — Hazırlık Değerlendirmesi (`PILOT_READINESS.md`)

- **Tarih:** 2026-12-20

## 1. Demo Hazırlığı — **HAZIR (PASS)**
- İzole Docker PostgreSQL 16 + pgvector + Redis 7 + FastAPI (`8025`), 7 ekranlı ticari Türkçe Streamlit arayüzü (`8505`) ve tanıtım sayfası (`8086`) canlı çalışıyor.
- İzmir sentetik sanayi şirketi (*Ege Hassas Makine ve Otomasyon A.Ş.*), 6 departman belgesi (DOCX/XLSX/TXT/MD), 3 rol/departman hesabı, tek tıkla kaynak önizleme, kullanım/maliyet/denetim ekranı ve `KURUMSAL_RAG_BASLAT.bat` masaüstü başlatıcısı doğrulandı.

## 2. Kontrollü Müşteri Pilotu Hazırlığı — **KOŞULLU HAZIR (1 Zorunlu Harici Kapı Kaldı)**
- **Tamamlanan pilot kapıları:** Multi-tenant FORCE RLS + departman kısıtı, RBAC, prompt-injection & PII maskeleme, yedekleme + izole geri yükleme tatbikatı (`0.68 s`), kullanım/maliyet/denetim kayıtları, AjanFlow & B2B Sales Intelligence sözleşmeleri, üretim Docker Compose + Caddy HTTPS şablonu, 105 soruluk çevrimdışı RAG değerlendirmesi, Playwright masaüstü/mobil doğrulaması.
- **Pilot öncesi kalan zorunlu adımlar (sahip/harici erişim gerektirir):**
  1. **Ücretli** `GOOGLE_API_KEY` ile ana modelin (`gemini-3.5-flash`) ölçülmesi ve yanıt süresinin ücretli katmanda doğrulanması (105 soruluk set `flash-lite` ile canlı 105/105 geçti, 2026-12-27) (canlı Gemini ile Docker uçtan uca testi ve 12 soruluk RAGAS değerlendirmesi tamamlandı: sadakat `0.95`, doğruluk `0.84`).
  2. Pilot sunucusunda gerçek alan adı ile HTTPS (`docker-compose.prod.yml` + Caddy) kurulumunun doğrulanması.
  3. Pilot müşterinin kendi 10–30 belgesiyle 1 haftalık gözetimli doğrulama.

## 3. Ticari Production Hazırlığı — **HENÜZ HAZIR DEĞİL**
Production aşaması için pilot kapılarına ek olarak şunlar tamamlanmalıdır:
- Kuyruk tabanlı asenkron belge işleme (Arq/Celery) ve çoklu worker BM25 senkronizasyonu (PostgreSQL FTS/ParadeDB).
- SSO/OIDC (Keycloak — `ECOSYSTEM.md` hedefi) ve yöneticiler için MFA zorunluluğu.
- Harici KMS/secret manager, profesyonel bağımsız güvenlik denetimi, çok kullanıcılı uzun süreli stres testi ve hukuki KVKK / veri işleme sözleşmesi onayı.
