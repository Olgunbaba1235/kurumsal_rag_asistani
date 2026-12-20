# Kurumsal RAG Asistanı — Üretim ve Pilot Kurulum Kılavuzu

## 1. Sunucu Gereksinimleri (İlk Müşteri Pilotu: 10–50 Kullanıcı)
- **CPU / RAM / Disk:** 2–4 vCPU, 4–8 GB RAM, 50 GB SSD (PostgreSQL + pgvector HNSW indeksleri dahil).
- **Yazılım:** Docker Engine 24+, Docker Compose v2, DNS kaydı (`rag.sirketiniz.com` → sunucu IP).
- **Açık Portlar:** Yalnızca `80/tcp` (ACME HTTPS yönlendirmesi) ve `443/tcp` (Caddy TLS). PostgreSQL (`5432`) ve Redis (`6379`) dış ağa **kapalıdır**.

## 2. Ortam Değişkenleri (`.env.prod`)
Gizli anahtarları asla Git'e eklemeyin. Minimum zorunlu değişkenler:
```bash
RAG_DOMAIN=rag.sirketiniz.com
POSTGRES_PASSWORD=<en-az-24-karakter-rastgele>
APP_DB_PASSWORD=<en-az-24-karakter-rastgele>
ADMIN_API_KEY=<en-az-32-karakter-rastgele>

# Gerçek Gemini modeli için (ücretli/kota):
GOOGLE_API_KEY=<gemini-api-anahtariniz>
EMBEDDING_PROVIDER=gemini
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash
FAST_LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
```
> **Not:** `ENVIRONMENT=production` iken geliştirme parolaları (`rag_app_password`, `rag_admin_password`) veya 32 karakterden kısa `ADMIN_API_KEY` sunucu açılışında otomatik reddedilir (`app/core/config.py`).

## 3. Başlatma ve Migration Prosedürü
1. Yedek almadan üretim migration uygulamayın:
   ```bash
   python scripts/backup_restore.py backup --container kurumsal-rag-prod-db-1 --out-dir /var/backups/rag
   ```
2. Servisleri başlatın (`api` açılışta `alembic upgrade head` çalıştırır):
   ```bash
   docker compose -f docker-compose.prod.yml --env-file .env.prod up -d --build
   ```
3. Sağlık doğrulaması:
   ```bash
   curl -fsS https://rag.sirketiniz.com/api/v1/health
   ```

## 4. Yedekleme ve Felaket Kurtarma (RPO / RTO)
- **Günlük otomatik yedekleme (cron):**
  ```bash
  0 3 * * * cd /opt/kurumsal_rag_asistani && python scripts/backup_restore.py backup --container kurumsal-rag-prod-db-1 --out-dir /var/backups/rag
  ```
- **Haftalık izole geri yükleme tatbikatı:**
  ```bash
  python scripts/backup_restore.py drill --container kurumsal-rag-prod-db-1 --backup /var/backups/rag/rag_backup_YYYYMMDD.sql
  ```
- **Pilot Hedefleri:** RPO ≤ 24 saat (günlük dump), RTO ≤ 15 dakika (yerel tatbikatta izole geri yükleme < 3 sn).

## 5. AjanFlow ve B2B Sales Intelligence Bağlantısı
- Her üç sistemde aynı şirket kısa adı (`slug`) kullanılır (`ECOSYSTEM.md`).
- **B2B Sales Intelligence → RAG:** `POST https://rag.sirketiniz.com/api/v1/documents/ingest` (`X-API-Key: rag_...`, departman: `"Satış"`).
- **AjanFlow → RAG:** `POST https://rag.sirketiniz.com/api/v1/chat/query` (`X-API-Key: rag_...`, `suggest: false`, açık `departments` listesi).
