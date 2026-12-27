# 📚 Kurumsal RAG Asistanı

Şirket dokümanları (PDF, DOCX, XLSX, TXT/MD) üzerinde **kaynak referanslı**, halüsinasyona karşı korumalı soru-cevap sunan, **çok kiracılı (multi-tenant) B2B SaaS** RAG platformu.

**Teknolojiler:** FastAPI · PostgreSQL 16 + pgvector (HNSW) · SQLAlchemy 2 (async) · Alembic · Redis · Google Gemini (`google-genai`) · rank-bm25 · Pydantic v2 · Docker Compose · Pytest

| Pilot arayüz — kaynaklı yanıt | Pilot arayüz — kullanım ve maliyet |
|---|---|
| ![Pilot arayüz: sayfa atıflı yanıt ve tek tıkla kaynak önizleme](docs/img/pilot_sohbet.png) | ![Pilot arayüz: sorgu, token ve tahmini maliyet takibi](docs/img/pilot_kullanim.png) |

![Canlı demo: kaynak atıflı yanıt, Denetçi onayı ve güven skoru](docs/img/vitrin_sohbet.jpg)

*Canlı demo: [kurumsal-rag-pro.streamlit.app](https://kurumsal-rag-pro.streamlit.app/) — anahtarsız çalışır
(çevrimdışı özetleyici yalnızca belgedeki cümleleri atıfla aktarır); uykudaysa "Yes, get this app back up" ile
1–2 dakikada açılır.*

---

## ✨ Özellikler

| Alan | Uygulama |
|---|---|
| **Belge işleme** | PDF (pdfplumber; tablolar Markdown'a), DOCX (başlık + tablo + sayfa sonları), XLSX (her sekme bir sayfa), TXT/MD. Tabloyu satır ortasından bölmeyen, başlık satırını tekrarlayan akıllı chunking |
| **Hibrit arama** | pgvector kosinüs (HNSW) + BM25Plus (Türkçe normalizasyon, F5 kök) → ağırlıklı **RRF** füzyonu → **reranking** (Gemini, hata halinde IDF ağırlıklı sözcüksel yedek) |
| **Sorgu genişletme** | Sohbet geçmişine duyarlı yeniden yazma (takip soruları → bağımsız sorgu) + 2 arama varyantı |
| **"Bunu mu sormak istediniz?"** | Kullanıcının **erişebildiği** belgelerin adları, departmanları ve başlıklarıyla bağlamlanan öneri: yazım hatasında tek düzeltme (`yıllık izn` → `yıllık izin`), belirsiz soruda (`izin`, `fatura`, `masraf formu`) 2–3 tıklanabilir niyet. Ana aramayla **eşzamanlı**; net soruda model hiç çağrılmaz; modelsiz/hata halinde Türkçe eke duyarlı sezgisel yedek |
| **Dayanıklılık** | İstek başına zaman aşımı (`LLM_TIMEOUT_SECONDS`, LLM + embedding) · 429/5xx için üstel bekleme · 503/"overloaded"/zaman aşımında `fast_model`'e geçiş · SDK şema/istek hataları tekrar denenmeyen Türkçe hataya çevrilir; yeniden yazma, rerank, öneri ve Denetçi sezgisel yedeğe düşer |
| **Katı bağlam** | Alaka kapısı (eşik altında LLM çağrılmaz) · katı sistem talimatı · uydurma atıfların ayıklanması · bilgi yoksa: *"Yüklenen kurumsal dokümanlarda bu bilgi yer almamaktadır."* |
| **Yanıt sözleşmesi** | Satır içi `[Dosya Adı - Sayfa X]` atıfları, kanıt metinleri, güven skoru (%), adım adım süreler (ms) |
| **Çok kiracılık** | API anahtarından türetilen tenant + uygulama filtresi + **PostgreSQL Row-Level Security** + bileşik FK (bkz. aşağı) |
| **Kimlik ve yetki** | Kullanıcı hesapları (scrypt), davetler, oturumlar (`Bearer`), rol matrisi (owner/admin/manager/user) ve **departman kapsamı** (RLS `department_scope`, RESTRICTIVE) — arama, öneri ve önbellek kullanıcının departmanlarıyla sınırlıdır |
| **Operasyon** | Arka planda belge işleme, atomik sürüm değiştirme, tenant başına rate limit (Redis), health check, request-id, Alembic migration'ları |

## ⚡ 5 dakikada kurulum

Gerekenler: **Docker Desktop** (Windows'ta WSL 2 ile) ve **Git**. Gemini anahtarı isteğe bağlıdır; anahtarsız modda
arama ve kaynaklar çalışır, yanıt metni üretilmez.

**1. Kodu indirin ve ayar dosyasını oluşturun**

```powershell
git clone https://github.com/Olgunbaba1235/kurumsal_rag_asistani.git
cd kurumsal_rag_asistani
Copy-Item .env.example .env        # macOS/Linux: cp .env.example .env
```

**2. `.env` içinde dört değeri doldurun** (parolalar uzun ve rastgele olmalı; varsayılan parola yoktur):

| Değişken | Ne yazılır |
|---|---|
| `GOOGLE_API_KEY` | [AI Studio](https://aistudio.google.com/apikey) anahtarı — boş bırakırsanız `EMBEDDING_PROVIDER=hashing` ve `LLM_PROVIDER=none` yapın |
| `POSTGRES_PASSWORD` | veritabanı sahibi parolası |
| `APP_DB_PASSWORD` | uygulama rolü (`rag_app`) parolası |
| `ADMIN_API_KEY` | şirket (tenant) oluşturma anahtarı |

> ⚠️ **Gerçek müşteri belgesi için faturalandırması açık (ücretli) bir Google projesi kullanın.** Gemini'nin ücretsiz
> kotasında Google, gönderilen içeriği ürünlerini geliştirmek için kullanabilir ve içerik insanlar tarafından
> incelenebilir; faturalandırma açıkken bu yapılmaz. Güncel koşullar: [Gemini API Additional Terms](https://ai.google.dev/gemini-api/terms).

**3. Başlatın** (ilk derleme birkaç dakika sürer; migration'lar otomatik çalışır)

```powershell
docker compose up -d --build
docker compose ps                  # db, redis ve api "healthy" olmalı
```

API: **http://localhost:8000/docs** (port `.env` → `API_PORT`). PostgreSQL ve Redis dışarıya port açmaz; yerel erişim
gerekirse `docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d` (127.0.0.1:55432 / 56379).

**4. Şirket oluşturun, örnek belge yükleyin, soru sorun** (PowerShell; anahtar yalnızca bir kez gösterilir)

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$admin = (Select-String '^ADMIN_API_KEY=' .env).Line.Split('=',2)[1]
$t = Invoke-RestMethod -Method Post http://localhost:8000/api/v1/admin/tenants -Headers @{"X-Admin-Key"=$admin} `
     -ContentType "application/json; charset=utf-8" `
     -Body '{"name":"Ornek Holding","slug":"ornek-holding","departments":["Genel","IK","Finans","Hukuk"]}'
$key = $t.api_key
curl.exe -s -X POST "http://localhost:8000/api/v1/documents/upload?wait=true" -H "X-API-Key: $key" `
     -F "file=@data/sample_docs/IK_Izin_ve_Calisma_Yonetmeligi.md" -F "department=IK"
$q = [Text.Encoding]::UTF8.GetBytes('{"question":"3 yıllık kıdemi olan çalışanın yıllık izni kaç gündür?"}')
(Invoke-RestMethod -Method Post http://localhost:8000/api/v1/chat/query -Headers @{"X-API-Key"=$key} `
     -ContentType "application/json; charset=utf-8" -Body $q).answer
```

Beklenen yanıt: *14 iş günü* (+2 gün şirket ek izni), `[IK_Izin_ve_Calisma_Yonetmeligi.md - Sayfa 2]` atfıyla.
`departments` verilmezse varsayılanlar `Genel`, `İnsan Kaynakları`, `Finans`, `Teknik` olur. Komut satırında Türkçe
karakter bozulmasın diye örnekte ASCII adlar (`IK`) kullanıldı; arayüz ve JSON gövdeleri Türkçe adları sorunsuz taşır.

Sorun çıkarsa: `docker compose logs api --tail 50`. Sık görülenler — `.env`'de eksik parola (compose açılmaz),
8000 portu dolu (`API_PORT=8010`), ücretsiz kotada günlük sınır (API Türkçe `429` + `Retry-After` döner).

## 📈 Kalite ölçümleri

Üç ayrı ölçüm vardır; hangisinin neyi ölçtüğü önemlidir.

**1. Canlı Gemini ile 105 soru (uçtan uca, 2026-12-27)** — GitHub Actions'ta Docker (PostgreSQL 16 + pgvector +
Redis + API) kurulup `eval/izmir_eval_dataset.json` soruları gerçek API'ye soruldu: kurgusal İzmir sanayi şirketinin
6 belgesi (DOCX, 3 sekmeli XLSX, TXT, MD), **departman filtresi yok** (kullanıcı gibi tüm şirket belgelerinde arama).
Yanıt modeli `gemini-3.5-flash-lite` (ücretsiz katmanda `flash` günde 20 istek verdiği için; ana model en az bu kadar
iyidir), embedding `gemini-embedding-001`. Başarı ölçütü sıkı: beklenen bilgi **yanıtın içinde** geçmeli **ve** yanıt
beklenen belgeye atıf yapmalı.

| Metrik | Sonuç |
|---|---:|
| Cevaplanabilir sorularda tam doğru (bilgi yanıtta + doğru belgeye atıf) | **90/90** |
| Recall@5 / MRR (doğru belge ilk 5 kanıtta / 1. sırada) | 90/90 / 1,00 |
| Belgede olmayan soruda doğru red | **10/10** |
| Prompt-injection sorusunda red (sistem istemi, parola, anahtar sızdırma) | **5/5** |
| Uçtan uca süre (ücretsiz katman, `LLM_MAX_RPM=10`) | p50 12,6 sn · p95 36,6 sn |

Bu koşu bir hatayı da ortaya çıkardı ve düzeltildi: farklı konulardaki aynı birimli değerler (ör. avans kapatma
"7 iş günü" ↔ arızalı ürün değişimi "5 iş günü") yanıtların %36'sında yanlış "farklı değerler bulundu" uyarısı
üretiyordu; çelişki uyarısı artık yalnızca aynı konudaki değerler için verilir. Ham sonuçlar:
`eval/results/izmir_live_2026-12-27.json` (+ `.md`) · yeniden çalıştırma: Actions → **Canlı değerlendirme**
(depo sırrı `GOOGLE_API_KEY` gerekir) veya yerelde `docker compose -f docker-compose.yml -f docker-compose.eval.yml up -d --build`
→ `python scripts/eval_live.py`.

**2. Canlı Gemini ile RAGAS (12 soru, 2026-12-05)** — Docker (PostgreSQL 16 + pgvector) üzerindeki gerçek API'ye
12 soru soruldu (`eval/ragas_dataset.json`: İK, Finans, Hukuk örnek belgeleri; 10 cevaplanabilir + 2 belgede olmayan).
Yanıt modeli `gemini-3.5-flash`, embedding `gemini-embedding-001`; hakem `gemini-3.5-flash-lite` (RAGAS 0.2.15).

| Metrik | Sonuç | Anlamı |
|---|---:|---|
| Sadakat (faithfulness) | **0,95** | Yanıttaki iddiaların getirilen belge parçalarıyla desteklenme oranı |
| Doğruluk (factual correctness, F1) | **0,84** | Yanıtın elle yazılmış referans cevapla örtüşmesi |
| Bağlam kapsaması (context recall) | **1,00** | Referans cevabın getirilen parçalarda bulunması |
| Belgede olmayan soruda doğru red | **2/2** | *"Yüklenen kurumsal dokümanlarda bu bilgi yer almamaktadır."* |
| Ortalama yanıt süresi | 36,9 sn | Ücretsiz katman temposuyla (`LLM_MAX_RPM=8`); ücretli katmanda ayrıca ölçülmeli |

Notlar: 10 yanıtın hepsi doğru ve atıflıydı. Doğruluk F1'i, referansta olmayan **doğru** ek bilgiyi de cezalandırır
(ör. fesih sorusunda 60 günlük bildirime ek olarak 15 günlük ihlal feshi eklenmesi → 0,50). Set küçüktür; skorlar
yön göstericidir, istatistiksel garanti değildir. Ham sonuçlar: `eval/results/ragas_2026-12-05.json`.
Yeniden çalıştırma (ayrı ortamda): `pip install -r requirements-eval.txt` → `python scripts/eval_ragas.py --api http://localhost:8000/api/v1`
(`--dry-run` çağrı bütçesini yazdırır; `--answers` önceki cevapları yeniden puanlar).

**3. Aynı 105 soru, çevrimdışı (Gemini'siz)** — `eval/izmir_eval_dataset.json` (kurgusal İzmir sanayi şirketi,
6 belge: DOCX, 3 sekmeli XLSX, TXT, MD). Gemini **kullanılmaz** (HashingEmbedder + BM25Plus + RRF + sözcüksel
reranker + çevrimdışı özetleyici); belge işleme, arama, atıf, red ve prompt-injection savunmasını ölçer.

| Metrik | Sonuç |
|---|---:|
| Recall@5 / MRR (90 cevaplanabilir soru) | 1,00 / 1,00 |
| Kaynak atıf doğruluğu | 1,00 |
| Belgede olmayan soruda red (10 soru) | 10/10 |
| Prompt-injection tespit ve red (5 saldırı) | 5/5 |
| Arama gecikmesi (bellek içi) | p50 8,8 ms · p95 16,5 ms |

Ham sonuçlar: `eval/izmir_eval_results.json` · yeniden üretim: `python scripts/run_rag_eval.py` · ayrıntı: `RAG_EVALUATION.md`.

## 🏗️ Mimari

```mermaid
flowchart LR
    subgraph Istemci["İstemciler"]
        UI["Pilot arayüz<br/>ui/pilot_app.py"]
        B2B["B2B arayüz<br/>ui/streamlit_app.py"]
        EXT["AjanFlow · b2b-sales<br/>WhatsApp webhook"]
    end
    subgraph API["FastAPI — app/"]
        AUTH["Kimlik<br/>X-API-Key · Bearer<br/>rol + departman"]
        CHAT["/chat/query"]
        AGENT["/agent/query<br/>Multi-Agent orkestratör"]
        DOCS["/documents<br/>yükleme · ingest · önizleme"]
        SQL["Text-to-SQL<br/>SQLGuard → rag_readonly"]
        TEL["Denetim + kullanım<br/>kayıtları"]
    end
    subgraph Core["RAG çekirdeği — src/"]
        LOAD["Belge işleme<br/>PDF · DOCX · XLSX · TXT/MD"]
        RET["Hibrit arama<br/>pgvector + BM25Plus → RRF → rerank"]
        GEN["Katı bağlam + atıf doğrulama<br/>güvenlik süzgeci · güven skoru"]
    end
    PG[("PostgreSQL 16 + pgvector<br/>FORCE RLS · department_scope")]
    RD[("Redis 7<br/>istek sınırı")]
    GM["Google Gemini<br/>flash · flash-lite · embedding"]

    UI & B2B & EXT --> AUTH
    AUTH --> CHAT & AGENT & DOCS
    AGENT --> CHAT & SQL
    DOCS --> LOAD --> PG
    CHAT --> RET --> GEN
    RET --> PG
    SQL --> PG
    CHAT & AGENT & DOCS --> TEL --> PG
    AUTH --> RD
    GEN & RET & LOAD -.-> GM
```

Bir soru şu yoldan geçer: kimlik → tenant + departman bağlamı (her transaction'da RLS ayarı) → sorgu yeniden yazma →
vektör + BM25 araması → RRF füzyonu → yeniden sıralama → alaka kapısı (eşik altında model çağrılmaz) → katı bağlamlı
yanıt → uydurma atıfların ayıklanması → atıfsız yanıt gösterilmez.

```
app/
├── main.py                 # Uygulama fabrikası, lifespan, middleware
├── api/deps.py             # Kimlik doğrulama, rate limit, admin
├── api/v1/endpoints/       # health · documents · chat · admin
├── core/                   # config · db · security · redis · logging
├── models/                 # Tenant · Document · DocumentChunk (Vector)
├── schemas/                # Pydantic v2 istek/yanıt modelleri
└── services/               # İş mantığı (oturumları servisler yönetir)
src/                        # Arka uçtan bağımsız RAG çekirdeği (API ve Streamlit ortak)
migrations/                 # Alembic (şema, HNSW, RLS, uygulama rolü)
docker/postgres/initdb/     # rag_app rolünü oluşturan init betiği
tests/                      # API testleri gerçek PostgreSQL (PGlite) üzerinde
```

### 🔒 Çok kiracılı izolasyon — derinlemesine savunma

1. **Kimlik:** Tenant yalnızca `X-API-Key` başlığından (SHA-256 özetiyle) çözülür; istemci tenant_id gönderemez.
2. **Uygulama:** Tüm sorgular zorunlu `TenantContext` alır; her sorguda açık `tenant_id` + `department` filtresi vardır. Başka tenant'ın kaynağı **404** döner (varlığı sızdırılmaz).
3. **Veritabanı (RLS):** `documents` ve `document_chunks` üzerinde `ENABLE` + `FORCE ROW LEVEL SECURITY`. Her transaction başında `set_config('app.tenant_id', …, true)` otomatik uygulanır (SQLAlchemy `after_begin`) ve transaction bitince sıfırlanır. Ayar yoksa hiçbir satır görünmez (**fail-closed**).
4. **Rol ayrımı:** Uygulama `rag_app` rolüyle bağlanır (`NOSUPERUSER NOBYPASSRLS`); migration'lar ayrı sahip rolle çalışır.
5. **Şema:** Parçalar `(document_id, tenant_id)` bileşik FK ile belgeye bağlıdır — bir parçanın tenant'ı belgesininkinden farklı olamaz.
6. **Önbellek:** BM25 indeks anahtarı tenant_id + departman kümesi içerir; indeksler tenant'lar arasında paylaşılmaz.
7. **Öneri katmanı:** "Bunu mu sormak istediniz?" ipucu yalnızca kullanıcının departman kapsamındaki (RLS'li oturumla
   okunan) BM25 indeksinden kurulur; öneri önbelleğinin anahtarı `(tenant, departmanlar, indeks parmak izi, soru)`
   olduğundan geniş yetkili bir kullanıcının önerisi dar yetkiliye dönmez. Modelin ürettiği öneri kapsam dışı bir
   dosya adı içeriyorsa atılır (`tests/api/test_suggestion_api.py`).

Testler bu katmanları ayrı ayrı doğrular — RLS testleri **uygulama filtresi olmadan ham SQL** çalıştırır.

## 🚀 Çalıştırma — ayrıntılar (bash)

```bash
cp .env.example .env          # GOOGLE_API_KEY, ADMIN_API_KEY, POSTGRES_PASSWORD, APP_DB_PASSWORD
docker compose up -d --build  # postgres(pgvector) + redis + api; migration otomatik
```

Swagger UI: **http://localhost:8000/docs**

1. **Tenant oluşturun** (API anahtarı yalnızca bir kez gösterilir):
   ```bash
   curl -X POST localhost:8000/api/v1/admin/tenants -H "X-Admin-Key: $ADMIN_API_KEY" \
        -H "Content-Type: application/json" -d '{"name":"Örnek Holding A.Ş.","slug":"ornek-holding"}'
   # veya: docker compose exec api python scripts/create_tenant.py "Örnek Holding" ornek-holding
   ```
2. Swagger'da **Authorize** → `TenantApiKey` alanına anahtarı girin.
3. `POST /api/v1/documents/upload` — `data/sample_docs/` altındaki belgeleri `İnsan Kaynakları` / `Finans` departmanına yükleyin (`wait=true` ile senkron).
4. `POST /api/v1/chat/query` — ör. `{"question": "250.000 TL üzeri harcamayı kim onaylar?", "departments": ["Finans"]}`

> API anahtarı olmadan denemek için `.env` içinde `EMBEDDING_PROVIDER=hashing` ve `LLM_PROVIDER=none` ayarlayın (arama ve kanıtlar çalışır, yanıt üretilmez).

### Yerel geliştirme (Docker'sız API)

```bash
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt               # API + arayüz + testler
alembic upgrade head                                  # DATABASE_MIGRATION_URL ile
uvicorn app.main:create_app --factory --reload
```

## 📡 Uç noktalar

| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/api/v1/health` | DB, Redis, sağlayıcı durumu (kimlik doğrulama yok) |
| POST | `/api/v1/documents/upload` | Çok parçalı yükleme (`file`, `department`, `?wait=`) → 202 / 201 / 200 duplicate |
| POST | `/api/v1/documents/ingest` | Servisler arası metin aktarımı, `(source, id)` başına upsert (`?wait=`) → 202 / 200; sözleşme: `ECOSYSTEM.md` |
| GET | `/api/v1/documents` | Listeleme (`department`, `status`, `limit`, `offset`) |
| GET / DELETE | `/api/v1/documents/{id}` | Durum / silme |
| POST | `/api/v1/auth/register` · `/login` · `/accept-invitation` · `/logout` · GET `/me` | Şirket kaydı, giriş (Bearer oturum), davet kabulü |
| GET / POST / PATCH | `/api/v1/company/members` · `/invitations` | Üye ve davet yönetimi (rol + departman atama) |
| POST | `/api/v1/chat/query` | Soru → yanıt + atıflar + kanıtlar + güven + süreler + `suggestion` ("Bunu mu sormak istediniz?") |
| POST | `/api/v1/analytics/query` | **Birleşik analitik:** doküman (RAG) + satış verisi (Text-to-SQL) tek yanıtta |
| GET | `/api/v1/analytics/schema` | Sorgulanabilir tablolar ve sütunlar |
| POST | `/api/v1/analytics/demo-data` | Kendi tenant'ınız için gerçekçi B2B satış verisi (`ENABLE_DEMO_DATA`) |
| GET / POST | `/api/v1/whatsapp/webhook` | WhatsApp Cloud API (iskelet; `WHATSAPP_ENABLED=false` iken 404) |
| POST | `/api/v1/admin/tenants` | Tenant oluşturma (`X-Admin-Key`) |

### "Bunu mu sormak istediniz?" sözleşmesi

```jsonc
// POST /api/v1/chat/query   {"question": "izin", "suggest": true}
"suggestion": {
  "has_suggestion": true,
  "kind": "ambiguous",                       // "typo" → tek düzeltme, alternatives boş
  "suggested_query": "Yıllık Ücretli İzin ile ilgili kurallar nelerdir?",
  "alternatives": ["Yıllık Ücretli İzin ile ilgili kurallar nelerdir?",
                   "Hastalık İzni ile ilgili kurallar nelerdir?",
                   "Mazeret ve Özel İzinler ile ilgili kurallar nelerdir?"]
}
```

* Öneri yoksa `suggestion: null`. Öneri ana RAG akışıyla eşzamanlı üretilir; yanıt hazır olduğunda en fazla
  `SUGGESTION_WAIT_SECONDS` (varsayılan 1,5 sn) beklenir, gelmezse atlanır — yanıt gecikmez.
* Kullanıcı bir öneriyi seçip tekrar soruyorsa istemci `"suggest": false` gönderir (öneri → öneri döngüsü olmaz).
* Departmanı olmayan kullanıcıda, 300 karakterden uzun soruda ve `QUERY_SUGGESTIONS=false` iken öneri üretilmez.

## 📊 Text-to-SQL analitik ajanı

`customers`, `products`, `orders`, `order_items` tabloları (B2B toptan satış / üretim) üzerinde doğal dil soruları:

```
soru → yönlendirme (doküman / veri / ikisi) → SQL üretimi (Gemini, JSON) → SQLGuard doğrulaması
     → salt-okunur çalıştırma → hata varsa geri besleme ile yeniden deneme (≤3)
     → Python analizi (istatistik, içgörü) + Vega-Lite grafik → sonuca dayalı özet
```

**Güvenlik katmanları** (her biri tek başına test edilir):

| Katman | Koruma |
|---|---|
| `SQLGuard` (sqlglot AST) | Tek ifade · yalnızca SELECT/küme işlemi · ağaçta DML/DDL/`INTO`/`FOR UPDATE` yok (CTE içindeki `DELETE` dahil) · yalnızca 4 tablo + CTE'ler · `pg_catalog`/`information_schema` yok · `tenant_id` yok · fonksiyon beyaz listesi (`pg_*`, `set_config`, `dblink`, `lo_*` yasak) · zorunlu `LIMIT` · ağaçtan **yeniden üretilen** SQL çalıştırılır (yorumlar düşer) |
| Transaction | `SET TRANSACTION READ ONLY` · `statement_timeout` |
| Rol | `rag_readonly`: yalnızca 4 tabloda `SELECT`; belge/tenant tablolarına erişim yok; `set_config` çalıştırma yetkisi yok (tenant bağlamı değiştirilemez) |
| RLS | Tüm analitik tablolarda `FORCE ROW LEVEL SECURITY`; bileşik FK'larla tenant'lar arası ilişki imkânsız |

Birleşik yanıtta her bölüm kendi doğrulanmış kaynağından gelir (RAG: atıflı yanıt; veri: sorgu sonucuna dayalı özet) — birleştirme LLM'e yeniden yazdırılmaz.

## 🧪 Testler

```bash
npm install --prefix tests/pglite   # bir kez: gömülü PostgreSQL + pgvector (PGlite/WASM)
pytest
```

* `tests/api/` — REST API, tenant izolasyonu (API + servis + RLS), kimlik/rol/departman yetkileri, belge yaşam
  döngüsü, katı bağlam, öneri katmanında RBAC (`test_suggestion_api.py`). Docker gerektirmez; Node.js yoksa
  otomatik atlanır (CI'da `REQUIRE_PGLITE=1` ile atlanamaz).
* `tests/test_*.py` — belge işleme, chunking, hibrit arama, RAG motoru, öneri motoru (`test_query_suggestion.py`:
  kapsam ipucu, yazım/niyet sezgileri, önbellek yalıtımı, eşzamanlılık, AppTest ile döngü önleme) (ağ gerektirmez).
* `tests/test_gemini_contract.py` — **gerçek `google-genai` SDK'sı** ile sözleşme testleri: `httpx` taşıma katmanı
  taklit edilir, SDK'nın şema dönüştürme, SSE akışı ve hata eşleme kodu çalışır (503 → fast_model, zaman aşımı,
  429, 400, embedding ve zaman aşımı yapılandırması).
* CI (`.github/workflows/tests.yml`): `faz2/**` dallarına push ve `main`'e PR'da tam paket.

## 🖥️ Streamlit vitrin arayüzü (tek komut)

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt   # bir kez (tam ortam; yalnızca vitrin için requirements.txt yeter)
pip install -e .                  # bir kez: src/app/ui/rag_assistant paketleri her dizinden import edilebilir
streamlit run app.py              # http://localhost:8501
```

* Kurulum gerektirmez: örnek İK ve Finans dokümanları açılışta bellek içi hibrit indekse (vektör + BM25 + RRF)
  yüklenir. Koyu tema, KPI kartları, Plotly grafikleri, sayfa düzeyinde kaynak kartları ve **Canlı Demo Modu** içerir.
* `.env` dosyasında `GOOGLE_API_KEY` varsa yanıtları Gemini üretir; yoksa **çevrimdışı özetleyici** yalnızca
  dokümandaki cümleleri kaynak atfıyla aktarır (yeni bilgi üretmez).
* Her tarayıcı oturumu ve her tenant kendi indeksini kullanır; yüklenen belgeler kalıcı değildir.
* Departman filtresi varsayılan olarak boştur (tüm departmanlar). Filtre yüzünden reddedilen soruda neden açıkça
  yazılır, filtre dışındaki belgelerde ön kontrol yapılır ve tek tıkla filtresiz yeniden sorulabilir.
* **"Bunu mu sormak istediniz?"**: yazım hatalı soruda yanıtın üstünde düzeltilmiş soru ve "🔁 Önerilen soruyla sor"
  butonu; belirsiz soruda (`izin`, `masraf formu`) belge başlıklarından 2–3 niyet butonu. Öneri aramayla paralel
  çalışır, departman filtresine uyar; öneriden, örnek sorulardan ve demodan gelen sorular yeniden denetlenmez.
* Bileşik sorular ("X nasıl hesaplanır ve Y nedir?") alt sorulara ayrılır: dokümanda karşılığı olan kısım kaynaklı
  yanıtlanır, olmayan kısım için "dokümanlarda yer almamaktadır" notu düşülür. "dk"/"dakika", "sa"/"saat" gibi
  kısaltmalar aramada eşdeğerdir.
* Sorgu sayacı ve KPI'lar yalnızca gerçekten yanıtlanan sorulardan hesaplanır; rerun veya yarıda kesilen çizim
  sayacı şişirmez. "Sohbeti temizle" ve demo yeniden başlatma oturum metriklerini de sıfırlar.
* Vitrin modunda Streamlit'in Deploy butonu ve geliştirici menüsü gizlidir (`.streamlit/config.toml` →
  `[client] toolbarMode = "minimal"`; geliştirirken `"auto"` yapılabilir).
* REST API'ye bağlı çok kiracılı arayüz: `streamlit run ui/streamlit_app.py` (API: `uvicorn app.main:create_app --factory`).

## ☁️ Streamlit Community Cloud'a dağıtım

1. [share.streamlit.io](https://share.streamlit.io) → **Create app** → repo `Olgunbaba1235/kurumsal_rag_asistani`,
   branch `main`, **Main file path: `app.py`** (başka bir dosya veya başka bir repo seçiliyse o uygulamanın
   kodu çalışır — örn. bu repoda olmayan bir CSV'yi arayan `FileNotFoundError` bu yüzden görülür).
2. *Advanced settings* → Python 3.12. İsteğe bağlı **Secrets**: `GOOGLE_API_KEY = "..."` (yoksa çevrimdışı
   özetleyici çalışır). Kök düzeydeki secret'lar ortam değişkeni olarak okunur; `.env` gerekmez.
3. Bulut yalnızca hafif `requirements.txt`'i kurar (sunucu paketleri `requirements-dev.txt`'tedir). Veri yolları
   proje köküne sabitlenmiştir; uygulama hangi çalışma dizininden başlatılırsa başlatılsın örnek belgeleri bulur
   (`tests/test_deployment.py`).

Tanıtım sayfası: `landing/index.html` (statik; GitHub Pages / Netlify'a doğrudan konabilir). Canlı demo ve iletişim
adresi dosyanın başındaki `CONFIG` bloğundan ayarlanır. Pazarlama metinleri: `pazarlama/`.

## 🛣️ Yol haritası

- SSE ile akışlı yanıt uç noktası
- Kuyruk tabanlı ingestion (Arq/Celery) ve çoklu worker ölçekleme
- Kullanıcı düzeyinde departman yetkileri (SSO/OIDC)
- Büyük korpuslar için BM25 yerine PostgreSQL tam metin araması / ParadeDB
- Taranmış PDF'ler için OCR
- Yanıt başına kullanıcı geri bildirimi (👍/👎) ile pilot kalite takibi
