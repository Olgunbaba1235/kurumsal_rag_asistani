# Proje Sahibi Müdahalesi Gerektiren İşlemler (`OWNER_ACTIONS.md`)

1. **Gemini API Anahtarı (`GOOGLE_API_KEY`):** Canlı yanıt üretimi ve gerçek embedding kalitesini ölçmek için `.env.prod` (veya yerel testte `.env.pilot`) içine geçerli Gemini API anahtarı ekleyin, `EMBEDDING_PROVIDER=gemini` ve `LLM_PROVIDER=gemini` yapın.
2. **Pilot Sunucu ve Alan Adı:** `docs/PRODUCTION_DEPLOYMENT.md` uyarınca 2–4 vCPU / 4–8 GB RAM sunucu ve DNS kaydı (`rag.sirketiniz.com`) tanımlayıp `docker-compose.prod.yml` ile HTTPS yayını başlatın.
3. **Canlı LLM Değerlendirme Koşusu:** `GOOGLE_API_KEY` eklendikten sonra `eval/izmir_eval_dataset.json` (105 soru) canlı Gemini üzerinde çalıştırılıp `MIN_RELEVANCE` eşiği doğrulanmalıdır.
4. **Harici Kanal İzinleri (İsteğe Bağlı):** WhatsApp Cloud API kullanılacaksa Meta Business hesabı (`WHATSAPP_*`), Paraşüt bağlanacaksa Paraşüt API kimlik bilgileri (`PARASUT_*`) temin edilmelidir.
5. **Dal Birleştirme Kararı:** `feat/commercial-pilot-ready` dalındaki değişiklikleri inceledikten sonra `main` dalına merge/push kararını kendiniz verin (otomatik `main` push yapılmamıştır).
6. **KVKK ve Sözleşme Hukuki İncelemesi:** İlk gerçek müşteri belgeleri yüklenmeden önce Google Gemini veri işleme koşulları ve KVKK aydınlatma/aktarım metinleri hukuk danışmanına onaylatılmalıdır.
