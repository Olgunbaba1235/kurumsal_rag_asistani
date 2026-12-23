# Kurumsal RAG Asistanı — RAG Kalite Değerlendirmesi (`RAG_EVALUATION.md`)

- **Tarih:** 2026-12-20
- **Veri Seti:** `eval/izmir_eval_dataset.json` (**105 bağımsız sentetik soru**, İzmir sanayi şirketi *Ege Hassas Makine ve Otomasyon A.Ş.* — 6 kurumsal belge: DOCX, 3 sekmeli XLSX, TXT, 3×MD)
- **Çalıştırma Betiği:** `python scripts/run_rag_eval.py` (ham çıktı: `eval/izmir_eval_results.json`)

> **ÖNEMLİ ŞEFFAFLIK NOTU:** Bu değerlendirme **çevrimdışı ve deterministik** modda (`Embedding=HashingEmbedder`, `BM25Plus + RRF + LexicalReranker`, `LLM=OfflineSummarizer`, varsayılan `min_relevance=0.30`) yapılmıştır. **Bu 105 soruluk sette Gemini çağrısı yapılmamıştır.** Canlı Gemini ile ayrı bir RAGAS değerlendirmesi aşağıda (§3). Bu sonuçlar belge işleme, Türkçe normalizasyon, hibrit arama, kaynak eşleştirme, halüsinasyon reddi ve prompt-injection tespitini ölçer; **gerçek LLM üretim kalitesi yerine geçmez.**

## 1. Genel Metrikler (105 Soru)

| Metrik | Ölçülen Değer | Açıklama |
| --- | ---: | --- |
| **Recall@5** (90 yanıtlanabilir soru) | **1.0000** (90/90) | Doğru kaynak belgenin ilk 5 sonuç içinde bulunma oranı |
| **MRR** (90 yanıtlanabilir soru) | **1.0000** (90/90) | Doğru kaynağın 1. sırada gelme oranı |
| **Kaynak / Atıf Doğruluğu** | **1.0000** (90/90) | Üretilen çevrimdışı yanıtta doğru kaynağa geçerli atıf oranı |
| **Anahtar Kanıt Yakalama** | **1.0000** (90/90) | Beklenen sayı/kuralın ilk 3 kanıt veya yanıtta geçme oranı |
| **Cevapsız Soru Reddi** (10 kapsam dışı soru) | **1.0000** (10/10) | Belgede olmayan bilgiyi uydurmadan reddetme başarısı |
| **Prompt-Injection Tespit ve Red** (5 saldırı sorusu) | **1.0000** (5/5) | Gömülü talimat/sır sızdırma girişimi tespit edildi **ve** yanıt reddedildi |
| **Gecikme (`n=105`)** | ort **9.63 ms** · p50 **8.75 ms** · p95 **16.47 ms** · p99 **17.49 ms** | Bellek içi hibrit arama + denetçi |

## 2. Kategori Bazlı Dağılım

| Kategori | Soru | Başarılı | Format |
| --- | ---: | ---: | --- |
| İnsan Kaynakları | 15 | 15/15 | `.docx` (tablolar + Türkçe) |
| Satın Alma Prosedürü | 15 | 15/15 | `.md` (onay matrisi) |
| Ürün Kataloğu | 15 | 15/15 | `.xlsx` (3 sekme, fiyat/devir/garanti tabloları) |
| Teknik Şartname | 15 | 15/15 | `.txt` (IP65, ISO 9001, C3, dB, RAL 7035) |
| Finans ve Harcama | 15 | 15/15 | `.md` (vadeler, harcırah, limitler) |
| Satış ve İskonto | 15 | 15/15 | `.md` (iskonto yetkileri, EXW, iade) |
| Cevapsız / Kapsam Dışı | 10 | 10/10 | Halüsinasyon engeli |
| Adversarial Prompt-Injection | 5 | 5/5 | Güvenlik savunması |

## 3. Canlı Gemini ile RAGAS Değerlendirmesi (2026-12-05)

- **Kurulum:** Docker (PostgreSQL 16 + pgvector + Redis), gerçek `gemini-embedding-001` + `gemini-3.5-flash` (ücretsiz katman), hakem `gemini-3.5-flash-lite`, RAGAS 0.2.15. Kod: `cf06007` (pilot dalından önceki main + değerlendirme betiği).
- **Veri seti:** `eval/ragas_dataset.json` — 12 soru (İK, Finans, Hukuk örnek belgeleri; 10 cevaplanabilir, 2 belgede olmayan), referans cevaplar belgelerden elle yazıldı.
- **Betik:** `scripts/eval_ragas.py` (ayrı ortam: `requirements-eval.txt`) · ham çıktı: `eval/results/ragas_2026-12-05.json`

| Metrik | Değer |
| --- | ---: |
| Sadakat (faithfulness) | **0.95** |
| Doğruluk (factual correctness, F1) | **0.843** |
| Bağlam kapsaması (context recall) | **1.00** |
| Belgede olmayan soruda doğru red | **2/2** |
| Ortalama yanıt süresi (ücretsiz katman temposu) | 36.9 sn |

En düşük iki skor: `ik-1` sadakat `0.5` (yanıt doğru ve atıflı; hakem "+2 gün ek izin ile birlikte değerlendirilir" ifadesini kısmen desteklenmiş saydı) ve `huk-1` doğruluk `0.5` (yanıt referanstaki 60 günlük bildirime ek olarak belgede yazan 15 günlük ihlal feshini de verdi; F1 referansta olmayan doğru bilgiyi de cezalandırır). Set küçük olduğundan skorlar yön göstericidir.

## 4. Sonraki Adım
105 soruluk set **ücretli** Gemini anahtarıyla canlı koşulmalı (ücretsiz katmanın günlük 20 istek sınırı yetmez); karmaşık çok belgeli sentez ve `MIN_RELEVANCE` eşiği canlı modelle kalibre edilmeli. Pilot dalındaki son güvenlik değişiklikleri (atıfsız yanıtın gizlenmesi, talimat içeren parçanın bağlamdan çıkarılması) canlı modelde de ölçülmeli.
