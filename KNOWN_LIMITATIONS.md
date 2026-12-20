# Bilinen Sınırlamalar (`KNOWN_LIMITATIONS.md`)

1. **Canlı LLM Doğrulanmadı (`BLOCKED`):** Bu çalışma ortamında `GOOGLE_API_KEY` bulunmadığı için canlı Docker API `EMBEDDING_PROVIDER=hashing` ve `LLM_PROVIDER=none` modunda çalıştırıldı. Belge arama, kanıt getirme, kaynak önizleme ve 105 soruluk retrieval kalitesi doğrulandı; ancak canlı Gemini metin üretimi ve semantik embedding başarısı gerçek anahtarla ayrıca ölçülmelidir.
2. **Süreç İçi Arka Plan İşleme ve BM25 Önbelleği:** Belge indeksleme FastAPI `BackgroundTasks` ile süreç içinde çalışır; BM25 önbelleği worker sürecine yereldir. Çoklu worker/yüksek eşzamanlılıkta Arq/Celery + PostgreSQL tam metin araması önerilir.
3. **OCR Gerektiren Taranmış PDF'ler:** `pdfplumber` metin katmanı olan PDF'leri okur; tamamen görüntüden oluşan (taranmış) PDF'ler için OCR katmanı henüz eklenmemiştir.
4. **Raporlama ve Faturalama:** `usage_logs` tablosundaki USD maliyetleri birim fiyat tablosuna dayalı **tahmini** kayıtlardır; gerçek Google Cloud faturasının yerine geçmez.
5. **Harici Entegrasyonlar:** WhatsApp webhook ve Paraşüt istemcisi iskelet/birim test düzeyindedir; gerçek Meta/Paraşüt hesaplarıyla uçtan uca denenmemiştir. AjanFlow (`RagSource`) ve B2B Sales Intelligence (`/documents/ingest`) sözleşme ve canlı RAG ucu düzeyinde doğrulandı; üç servisin aynı anda Keycloak OIDC ile birleştirilmesi sonraki aşamadır (`ECOSYSTEM.md` §6).
6. **Test Ortamında `reportlab` Atlaması:** Yerel `.venv` içinde `reportlab` paketi kurulu olmadığından 2 PDF oluşturma birim testi `SKIP` durumundadır.
