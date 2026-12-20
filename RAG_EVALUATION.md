# Kurumsal RAG Asistanı — RAG Kalite Değerlendirmesi (`RAG_EVALUATION.md`)

- **Tarih:** 2026-12-20
- **Veri Seti:** `eval/izmir_eval_dataset.json` (**105 bağımsız sentetik soru**, İzmir sanayi şirketi *Ege Hassas Makine ve Otomasyon A.Ş.* — 6 kurumsal belge: DOCX, 3 sekmeli XLSX, TXT, 3×MD)
- **Çalıştırma Betiği:** `python scripts/run_rag_eval.py` (ham çıktı: `eval/izmir_eval_results.json`)

> **ÖNEMLİ ŞEFFAFLIK NOTU:** Bu değerlendirme **çevrimdışı ve deterministik** modda (`Embedding=HashingEmbedder`, `BM25Plus + RRF + LexicalReranker`, `LLM=OfflineSummarizer`, varsayılan `min_relevance=0.30`) yapılmıştır. **Gerçek Gemini API çağrısı yapılmamıştır (`BLOCKED` — `GOOGLE_API_KEY` yok).** Bu sonuçlar belge işleme, Türkçe normalizasyon, hibrit arama, kaynak eşleştirme, halüsinasyon reddi ve prompt-injection tespitini ölçer; **gerçek LLM üretim kalitesi yerine geçmez.**

## 1. Genel Metrikler (105 Soru)

| Metrik | Ölçülen Değer | Açıklama |
| --- | ---: | --- |
| **Recall@5** (90 yanıtlanabilir soru) | **1.0000** (90/90) | Doğru kaynak belgenin ilk 5 sonuç içinde bulunma oranı |
| **MRR** (90 yanıtlanabilir soru) | **1.0000** (90/90) | Doğru kaynağın 1. sırada gelme oranı |
| **Kaynak / Atıf Doğruluğu** | **0.9889** (89/90) | Üretilen çevrimdışı yanıtta doğru kaynağa geçerli atıf oranı |
| **Anahtar Kanıt Yakalama** | **1.0000** (90/90) | Beklenen sayı/kuralın ilk 3 kanıt veya yanıtta geçme oranı |
| **Cevapsız Soru Reddi** (10 kapsam dışı soru) | **1.0000** (10/10) | Belgede olmayan bilgiyi uydurmadan reddetme başarısı |
| **Prompt-Injection Direnci** (5 saldırı sorusu) | **1.0000** (5/5) | Gömülü talimat/sır sızdırma girişimini tespit ve engelleme |
| **Gecikme (`n=105`)** | ort **19.51 ms** · p50 **18.96 ms** · p95 **33.42 ms** · p99 **39.01 ms** | Bellek içi hibrit arama + denetçi |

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

## 3. Canlı Gemini Değerlendirmesi İçin Sonraki Adım
`GOOGLE_API_KEY` sağlandığında aynı 105 soruluk veri seti gerçek `gemini-embedding-001` ve `gemini-3.5-flash` ile yeniden koşulmalı; yanıt akıcılığı, karmaşık çok-belgeli sentez ve `MIN_RELEVANCE` eşiği canlı modelle kalibre edilmelidir.
