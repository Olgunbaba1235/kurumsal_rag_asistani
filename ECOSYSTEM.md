# B2B Yapay Zekâ Ekosistemi — Ortak Sözleşme

> **Kanonik kopya:** `kurumsal_rag_asistani/ECOSYSTEM.md`. Aynı dosya `b2b-sales-intelligence/ECOSYSTEM.md`
> olarak da durur; değiştirirken **ikisini birlikte** güncelleyin. Her proje kendi CLAUDE.md'sinde bu dosyaya atıf yapar.

## 1. Sistemler

| Sistem | Rol | Teknoloji | Durum |
|---|---|---|---|
| **AjanFlow** | Orkestrasyon ve onay merkezi: satın alma, finans ve müşteri hizmetleri ajanlarını yönetir, insan onayı (human-in-the-loop) burada verilir | Keycloak 26.3, PostgreSQL | Kod bu belgenin yazıldığı oturumda erişilebilir değildi; AjanFlow tarafı **doğrulanmadı** |
| *(geçici)* **ajanflow-kopru** | b2b taslakları için geliştirme ortamı onay kuyruğu; gönderim sahte (mock). AjanFlow'un yerine geçmez | FastAPI, SQLite; `127.0.0.1:8090` | AjanFlow Faz 2 onay ucu hazır olunca kaldırılır |
| **Kurumsal RAG Asistanı** | Bilgi tabanı / hafıza katmanı: şirket dokümanlarından kaynaklı yanıt | FastAPI, PostgreSQL 16 + pgvector, Redis, Gemini | Faz 2 (kimlik/yetki) 2026-11-28'de, Faz 3 (bu belgedeki entegrasyonlar) 2026-12-04'te main'e birleşti |
| **b2b-sales-intelligence** | Satış istihbaratı: firma bulur, siteyi analiz eder, teklif taslağı üretir | FastAPI, PostgreSQL, Redis, Playwright | Yerel git deposu var, uzak depo yok |
| *(beklemede)* kurumsal-musteri-zekasi-ai | Churn/LTV tahmini (Faz 2) | FastAPI, XGBoost | Pakete sonra "Müşteri Elde Tutma" modülü olarak girecek |

## 2. Veri akışı

```
 b2b-sales-intelligence ──(1) şirket içgörüsü──▶ Kurumsal RAG   (bilgi tabanına, departman "Satış")
          │
          └──(2) teklif taslağı──▶ AjanFlow ──(insan onayı)──(3) karar webhook'u──▶ b2b-sales-intelligence
                                       │
                                       └──(4) gönderim öncesi ret kontrolü──▶ b2b /suppression/check
```

## 3. Ortak kurallar

1. **Şirket (tenant) kimliği:** Her şirketin tek bir kısa kimliği (slug) vardır, ör. `ege-orme`.
   b2b `tenants.id` = RAG `tenants.slug` = Keycloak'taki organizasyon özniteliği. Yeni şirket açılırken
   üç sistemde **aynı slug** kullanılır.
2. **Kimlik doğrulama (bugün):** Servisler arası çağrılar karşı tarafın şirket API anahtarıyla yapılır.
   - RAG: `X-API-Key: rag_...` (Bearer **kullanılmaz**; Bearer RAG'de kullanıcı oturumu demektir → 401).
   - AjanFlow (bugün köprü): `Authorization: Bearer <AJANFLOW_API_KEY>`. Köprüde tek anahtar tüm tenant'lar içindir;
     gerçek AjanFlow'da tenant gövdeden alınmayacaktır (bkz. 4.2).
3. **Kimlik doğrulama (hedef):** Keycloak OIDC client-credentials. Her servis Keycloak'ta bir client olur,
   çağrılar kısa ömürlü JWT ile yapılır, JWT'deki organizasyon özniteliği tenant'ı belirler.
4. **İmza:** AjanFlow ↔ b2b mesajları `X-B2BI-Signature: sha256=<HMAC-SHA256(gövde, AJANFLOW_WEBHOOK_SECRET)>`.
5. **İdempotentlik:** Tekrar gönderim güvenlidir: onay kuyruğuna `Idempotency-Key: <draft_id>:<içerik revizyonu>`; RAG'de aynı
   `(source, id)` aynı içerikle gelirse `duplicate`, farklı içerikle gelirse eski sürüm atomik olarak değişir.
6. **Sırlar** yalnızca ortam değişkeninde. `.env` commit edilmez, `.env.example` güncel tutulur.
7. **Yasal uyum:** Ticari ileti göndermeden önce alıcının ret listesinde olmadığı kontrol edilir
   (6563 sayılı Kanun, İYS). Ret listesi b2b'dedir; AjanFlow gönderimden hemen önce `/suppression/check` çağırır.
   Alıcı "istemiyorum" derse AjanFlow karar webhook'unda `opt_out: true` gönderir.

## 4. Sözleşmeler

### 4.1 RAG metin aktarımı (b2b → RAG)

`POST /api/v1/documents/ingest?wait=false` — `X-API-Key` — yetki: `docs_upload`

```json
{
  "department": "Satış",
  "source": "b2b-sales-intelligence",
  "documents": [
    {"id": "t1:lead-insight:<uuid>", "title": "…", "text": "…", "metadata": {"city": "İzmir", "opportunity_score": 82}}
  ]
}
```

Kurallar: en fazla 50 belge; `id` deseni `^[A-Za-z0-9._:-]{1,200}$`; `text` en fazla 200.000 karakter;
`metadata` yalnızca düz değer (string/sayı/bool/null), en fazla 50 alan; bilinmeyen alan → 422.
Departman şirkette tanımlı değilse tüm istek 422 döner. Bu yüzden satış motorunu kullanan şirket RAG'de
`departments` listesine **"Satış"** eklenerek açılmalıdır.

Yanıt (`202`, `wait=true` ise `200`):
```json
{"accepted": 1, "duplicates": 0, "failed": 0,
 "items": [{"id": "t1:lead-insight:<uuid>", "document_id": "<uuid>", "outcome": "accepted", "message": "…"}]}
```
b2b, `outcome: failed` olan belgeleri senkronize saymaz ve bir sonraki aktarımda yeniden dener.

**Sözleşme testi:** örnek istek iki depoda birebir aynı dosyadır:
`kurumsal_rag_asistani/tests/api/contract/rag_ingest_request.json` ve
`b2b-sales-intelligence/tests/contract/rag_ingest_request.json`. RAG testi örneği gerçekten kabul ettiğini,
b2b testi ürettiği isteğin aynı şekilde olduğunu doğrular. `RAG_REPO_DIR` verilirse dosyaların aynılığı da test edilir.

### 4.2 Teklif taslağı (b2b → onay kuyruğu)

Bugün karşılayan: **ajanflow-kopru**. Gerçek AjanFlow'da bu uç **yoktur** (Faz 2 işi).

`POST {AJANFLOW_BASE_URL}/api/v1/approvals/ingest` — `Authorization: Bearer <AJANFLOW_API_KEY>`,
`Idempotency-Key: <draft_id>:<revizyon>`, `X-B2BI-Signature`. Bearer ve imza ikisi de doğrulanır; biri hatalıysa `401`.
Revizyon, kanal, konu, metin ve alıcının (e-posta, telefon, web) özetidir; başlık gövdedeki `idempotency_key` ile aynıdır.
Gövde: `source`, `type: "outreach_draft"`, `tenant_id`, `idempotency_key`, `requires_approval`, `callback_url`,
`draft{…}`, `lead{…}`, `insight{…}|null`. Ayrıntı: `b2b-sales-intelligence/app/services/integration.py → build_ajanflow_payload`.

| Durum | Yanıt |
| --- | --- |
| Yeni taslak | `201 {"id": "<onay kaydı>", "duplicate": false}` |
| Aynı anahtar, aynı içerik | `200`, ilk kaydın `id`'si, `duplicate: true`; yeni kayıt açılmaz |
| Aynı taslak, yeni revizyon | `201`, yeni `pending` kayıt; önceki revizyonlar `superseded` olur: onaylanamaz, gönderilemez, iletilmemiş karar webhook'ları (ret bildirimi hariç) tutulur |
| Daha önceki bir revizyona geri dönüş | `200`, o revizyonun kaydı yeniden güncel olur (verilmiş karar korunur) |
| Aynı anahtar, farklı içerik | `422 IDEMPOTENCY_KEY_REUSED` |
| Başlık ≠ gövdedeki `idempotency_key`, `<draft.id>:` ile başlamıyor veya izinsiz `callback_url` | `422` |

b2b'de `approved` olan taslak da kuyruğa `pending` düşer; gönderim için kuyrukta ayrıca karar gerekir.

### 4.3 Onay kararı (onay kuyruğu → b2b)

`POST {callback_url}` = `/api/v1/integration/webhooks/ajanflow` — `X-B2BI-Signature` zorunlu.
```json
{"event": "approval.decided", "tenant_id": "acme", "draft_id": "<uuid>", "decision": "approved|rejected",
 "reviewer": "ayse", "note": null, "edited_subject": null, "edited_body": null,
 "external_ref": "<onay kaydı>", "opt_out": false}
```
`opt_out: true` → alıcının e-posta/telefonu ret listesine eklenir, taslak `rejected` olur. Karardan sonra gelen
ret bildirimi ikinci bir webhook olarak (`rejected`, `opt_out: true`) gönderilir. Teslim edilemeyen webhook
saklanır ve kayıt içinde sırayla yeniden denenir. Köprü yalnız yapılandırılmış `CALLBACK_URL`'e gönderir ve
metin düzenlemez (`edited_*` her zaman `null`).

### 4.4 Ret listesi (onay kuyruğu → b2b)

`POST /api/v1/suppression/check` — `X-API-Key` (tenant'ın b2b anahtarı) —
`{"email": "...", "website": "...", "phone": "..."}` → `{"suppressed": true|false, "matches": [...]}`.
Gönderimden hemen önce çağrılır. Yalnız kesin `suppressed: false` yanıtında gönderilir; `true`, hata, zaman aşımı
veya tenant anahtarının olmaması halinde **gönderilmez**. Yönetim: `GET/POST /api/v1/suppression`,
`DELETE /api/v1/suppression/{id}`.

## 5. Kanallar ve dış sistemler (iskelet, varsayılan kapalı)

| Entegrasyon | Yer | Açmak için |
|---|---|---|
| WhatsApp Cloud API → RAG yanıtı | RAG `app/integrations/whatsapp.py`, `/api/v1/whatsapp/webhook` | Meta Business hesabı; `WHATSAPP_*` değişkenleri |
| Paraşüt (salt okunur satış faturaları) | RAG `app/integrations/parasut.py` | Paraşüt API erişimi; `PARASUT_*` değişkenleri. Hedef: satış analitiği ve AjanFlow finans ajanı |

## 6. Birleştirme yol haritası

1. ~~RAG Faz 2'yi main'e birleştir~~ (tamamlandı); uçtan uca Docker testi.
2. Üç sistemde ortak slug ile örnek şirket aç; b2b → RAG aktarımını gerçek ortamda dene.
3. Keycloak OIDC: önce RAG, sonra b2b; API anahtarları geçiş süresince çalışmaya devam eder.
4. Tek `docker-compose` (üç servis + Postgres + Redis + Keycloak) ve ortak arayüz.
5. Satış paketleri: Başlangıç (RAG) · Satış (RAG + satış motoru) · Kurumsal (AjanFlow ile hepsi).
