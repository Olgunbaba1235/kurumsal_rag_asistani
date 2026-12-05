"""RAGAS değerlendirmesi — çalışan API üzerinden (Docker) uçtan uca.

1. Yeni bir değerlendirme şirketi (tenant) oluşturur, örnek belgeleri yükler.
2. `eval/ragas_dataset.json` sorularını `/chat/query` ile sorar (ürünün gerçek yolu: arama + yanıt modeli).
3. Cevaplanabilir sorularda RAGAS: Faithfulness (sadakat), FactualCorrectness (doğruluk, referansa göre F1),
   LLMContextRecall (getirilen bağlamın referansı kapsaması). Hakem model ayrı seçilir (varsayılan flash-lite).
4. Cevaplanamaz sorularda "doğru red" oranı (RAGAS'sız, model çağrısı yok).

Ücretsiz Gemini kotası için: sorular arasına bekleme, RAGAS tek işçiyle (max_workers=1) ve çağrı sayısı önceden
yazdırılır. Gizli değerler (API anahtarları) ekrana ve çıktılara yazılmaz.

Çalıştırma (ayrı sanal ortamda: pip install -r requirements-eval.txt):
    python scripts/eval_ragas.py --api http://localhost:8010/api/v1 --env-file .env --out <klasör>
    python scripts/eval_ragas.py --dry-run           # yalnızca planı ve çağrı bütçesini yazdırır
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "eval" / "ragas_dataset.json"
SAMPLES = ROOT / "data" / "sample_docs"
_LABEL_RE = re.compile(r"\s*\[[^\]]*(?:Sayfa|Sheet|Bölüm)[^\]]*\]")
# Hakem çağrısı tahmini (RAGAS 0.2): Faithfulness ≈2, FactualCorrectness (f1) ≈4, LLMContextRecall ≈1
JUDGE_CALLS_PER_SAMPLE = 7
# Ürün tarafı tahmini: soru yeniden yazma + yeniden sıralama (hızlı model) ≈2, yanıt (ana model) 1
APP_FAST_CALLS, APP_MAIN_CALLS = 2, 1


def strip_citations(text: str) -> str:
    """Yanıttaki [dosya - Sayfa N] etiketlerini hakem için temizler (içerik değişmez)."""
    return _LABEL_RE.sub("", text or "").strip()


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
            if m:
                env[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return env


def budget(items: list[dict]) -> dict[str, int]:
    answerable = sum(1 for i in items if i["answerable"])
    return {
        "sorular": len(items),
        "cevaplanabilir": answerable,
        "ana_model_yanit": len(items) * APP_MAIN_CALLS,
        "hizli_model_urun": len(items) * APP_FAST_CALLS,
        "hizli_model_hakem": answerable * JUDGE_CALLS_PER_SAMPLE,
    }


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- 1–2: ürün üzerinden cevaplar
def collect_answers(api: str, admin_key: str, items: list[dict], departments: dict[str, str], pause: float) -> list[dict]:
    import httpx

    with httpx.Client(timeout=180) as c:
        slug = f"ragas-eval-{datetime.now():%m%d%H%M}"
        r = c.post(f"{api}/admin/tenants", headers={"X-Admin-Key": admin_key},
                   json={"name": "RAGAS Değerlendirme", "slug": slug, "departments": ["Genel", "IK", "Finans", "Hukuk"]})
        r.raise_for_status()
        key = r.json()["api_key"]
        log(f"Değerlendirme şirketi: {slug}")
        for fn, dept in departments.items():
            with open(SAMPLES / fn, "rb") as f:
                up = c.post(f"{api}/documents/upload", params={"wait": "true"}, headers={"X-API-Key": key},
                            files={"file": (fn, f)}, data={"department": dept})
            up.raise_for_status()
            log(f"Yüklendi: {fn} → {up.json()['document']['chunk_count']} parça")
        rows = []
        for n, item in enumerate(items, 1):
            if n > 1:
                time.sleep(pause)
            t0 = time.perf_counter()
            r = c.post(f"{api}/chat/query", headers={"X-API-Key": key},
                       json={"question": item["question"], "suggest": False})
            elapsed = time.perf_counter() - t0
            if r.status_code != 200:
                log(f"[{item['id']}] HTTP {r.status_code}: {r.json().get('detail', '')[:200]}")
                rows.append({**item, "error": r.status_code, "seconds": round(elapsed, 1)})
                if r.status_code == 429:
                    log("Kota/istek sınırı: kalan sorular atlanıyor.")
                    break
                continue
            body = r.json()
            rows.append({
                **item,
                "answer": body["answer"],
                "is_answered": body["is_answered"],
                "confidence": body.get("confidence"),
                "contexts": [e["text"] for e in body.get("evidence", [])],
                "sources": sorted({e["source"] for e in body.get("evidence", [])}),
                "seconds": round(elapsed, 1),
            })
            log(f"[{item['id']}] cevaplandı={body['is_answered']} güven={body.get('confidence')} {elapsed:.1f} sn")
        return rows


# ---------------------------------------------------------------- 3: RAGAS
def run_ragas(rows: list[dict], google_key: str, judge_model: str) -> list[dict]:
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import FactualCorrectness, Faithfulness, LLMContextRecall

    samples = [r for r in rows if r["answerable"] and "answer" in r]
    if not samples:
        return []
    dataset = EvaluationDataset.from_list([
        {"user_input": r["question"], "response": strip_citations(r["answer"]),
         "retrieved_contexts": r["contexts"] or [""], "reference": r["reference"]}
        for r in samples
    ])
    judge = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=judge_model, temperature=0, google_api_key=google_key,
                                                       max_retries=6))
    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), FactualCorrectness(), LLMContextRecall()],
        llm=judge,
        run_config=RunConfig(max_workers=1, timeout=180, max_retries=6, max_wait=60),
        show_progress=True,
    )
    df = result.to_pandas()
    # Sütun adları sürüme göre değişebilir ("factual_correctness(mode=f1)" gibi) → önekle eşleştir
    names = {k: next((c for c in df.columns if str(c).startswith(k)), None)
             for k in ("faithfulness", "factual_correctness", "context_recall")}
    scored = []
    for r, (_, row) in zip(samples, df.iterrows(), strict=True):
        vals = {}
        for k, col in names.items():
            v = row.get(col) if col else None
            vals[k] = None if v is None or v != v else round(float(v), 3)
        scored.append({**r, **vals})
    return scored


def mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.mean(vals), 3) if vals else None


def write_report(out: Path, rows: list[dict], scored: list[dict], judge_model: str) -> dict:
    by_id = {r["id"]: r for r in scored}
    final = [by_id.get(r["id"], r) for r in rows]
    unanswerable = [r for r in final if not r["answerable"] and "is_answered" in r]
    summary = {
        "tarih": datetime.now().isoformat(timespec="minutes"),
        "hakem_model": judge_model,
        "soru_sayisi": len(rows),
        "faithfulness": mean([r.get("faithfulness") for r in scored]),
        "factual_correctness": mean([r.get("factual_correctness") for r in scored]),
        "context_recall": mean([r.get("context_recall") for r in scored]),
        "dogru_red": f"{sum(1 for r in unanswerable if not r['is_answered'])}/{len(unanswerable)}",
        "ortalama_sure_sn": mean([r.get("seconds") for r in final]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "ragas_results.json").write_text(json.dumps({"ozet": summary, "sorular": final}, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    lines = [
        f"# RAGAS sonuçları ({summary['tarih']}, hakem: {judge_model})", "",
        "| Metrik | Değer |", "| --- | --- |",
        f"| Sadakat (faithfulness) | {summary['faithfulness']} |",
        f"| Doğruluk (factual correctness, F1) | {summary['factual_correctness']} |",
        f"| Bağlam kapsaması (context recall) | {summary['context_recall']} |",
        f"| Cevaplanamaz sorularda doğru red | {summary['dogru_red']} |",
        f"| Ortalama yanıt süresi (sn) | {summary['ortalama_sure_sn']} |", "",
        "| Soru | Cevaplandı | Sadakat | Doğruluk | Bağlam | Süre (sn) |", "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in final:
        lines.append(f"| {r['id']} | {r.get('is_answered', r.get('error'))} | {r.get('faithfulness', '–')} | "
                     f"{r.get('factual_correctness', '–')} | {r.get('context_recall', '–')} | {r.get('seconds', '–')} |")
    (out / "RAGAS_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8010/api/v1")
    ap.add_argument("--env-file", default=".env", help="ADMIN_API_KEY ve GOOGLE_API_KEY buradan okunur")
    ap.add_argument("--judge-model", default="gemini-3.5-flash-lite")
    ap.add_argument("--pause", type=float, default=8.0, help="sorular arası bekleme (sn)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results"))
    ap.add_argument("--skip-ragas", action="store_true", help="yalnızca ürün cevaplarını topla")
    ap.add_argument("--answers", help="önceki çalıştırmanın answers.json'u: cevaplar yeniden toplanmaz, yalnızca puanlanır")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads(DATASET.read_text(encoding="utf-8"))
    items = data["items"]
    b = budget(items)
    log("Plan ve tahmini Gemini çağrı bütçesi: " + ", ".join(f"{k}={v}" for k, v in b.items()))
    if args.dry_run:
        return 0
    env = {**load_env(Path(args.env_file)), **{k: v for k, v in os.environ.items() if k in ("ADMIN_API_KEY", "GOOGLE_API_KEY")}}
    if not env.get("ADMIN_API_KEY") and not args.answers:
        log("HATA: ADMIN_API_KEY bulunamadı.")
        return 2
    if args.answers:
        rows = json.loads(Path(args.answers).read_text(encoding="utf-8"))
        log(f"Önceki cevaplar kullanılıyor: {len(rows)} soru (ürün çağrısı yok)")
    else:
        rows = collect_answers(args.api.rstrip("/"), env["ADMIN_API_KEY"], items, data["departments"], args.pause)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    scored: list[dict] = []
    if not args.skip_ragas:
        if not env.get("GOOGLE_API_KEY"):
            log("HATA: GOOGLE_API_KEY bulunamadı (hakem model için).")
            return 2
        log(f"RAGAS başlıyor (hakem: {args.judge_model}, tek işçi)...")
        try:
            scored = run_ragas(rows, env["GOOGLE_API_KEY"], args.judge_model)
        except Exception as exc:  # noqa: BLE001 — cevaplar kaydedildi; hata özetlenir, anahtar yazılmaz
            log(f"RAGAS hatası: {type(exc).__name__}: {str(exc)[:300]}")
    summary = write_report(out, rows, scored, args.judge_model)
    log("ÖZET: " + json.dumps(summary, ensure_ascii=False))
    log(f"Sonuçlar: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
