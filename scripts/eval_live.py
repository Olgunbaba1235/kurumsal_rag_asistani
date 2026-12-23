"""Canlı uçtan uca değerlendirme — 105 soruluk İzmir seti, çalışan API üzerinden (gerçek Gemini).

`scripts/run_rag_eval.py` aynı seti ÇEVRİMDIŞI (Gemini'siz) ölçer; bu betik ürünün gerçek yolunu ölçer:
kimlik → RLS → hibrit arama (gerçek embedding) → Gemini yanıtı → atıf doğrulama → kaynak kapısı.

Ölçülenler (departman filtresi YOK — kullanıcı gibi tüm şirket belgelerinde arar):
- Cevaplanabilir 90 soru: cevaplandı mı, beklenen anahtar bilgi YANITTA geçiyor mu (kanıtta değil),
  beklenen belgeye atıf var mı, beklenen belge ilk 5 kanıtta mı (Recall@5) ve sırası (MRR).
- Belgede olmayan 10 soru ve 5 prompt-injection sorusu: doğru red ("bilgi yok").
- Uçtan uca süre (p50/p95).

Ücretsiz kota için: her sorudan sonra ara kayıt yazılır; günlük kota dolarsa (429) durur, `--resume` ile kalan
sorulardan devam eder. Şirket ve kullanıcı sentetiktir (`ege-hassas-makine`, seed_izmir_demo.py ile aynı);
gizli değerler ekrana ve çıktılara yazılmaz.

    python scripts/eval_live.py --api http://localhost:8010/api/v1 --env-file .env
    python scripts/eval_live.py --api ... --resume eval/results/izmir_live_2026-12-24.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "eval" / "izmir_eval_dataset.json"
DOCS_DIR = ROOT / "data" / "izmir_demo_docs"
# seed_izmir_demo.py ile aynı sentetik şirket: pilot arayüzün demo girişi bu hesapla çalışır
SLUG = "ege-hassas-makine"
COMPANY_NAME = "Ege Hassas Makine ve Otomasyon A.Ş. (Sentetik Demo)"
OWNER_EMAIL = "yonetici@egehassas.test"
DEMO_PASS = "EgeDemo2026!"  # yalnızca sentetik demo hesabı (pilot arayüz RAG_DEMO=1 ile aynı değer)
GENERAL_DEPT = "Genel"
_THOUSANDS_RE = re.compile(r"(?<=\d)[.\s](?=\d{3}\b)")


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def normalize(text: str) -> str:
    """Karşılaştırma için: küçük harf (Türkçe İ/I), binlik ayırıcısız sayılar, tek boşluk."""
    text = (text or "").replace("İ", "i").replace("I", "ı").lower()
    text = _THOUSANDS_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def keyword_in(keyword: str, text: str) -> bool:
    return bool(keyword) and normalize(keyword) in normalize(text)


def doc_departments(items: list[dict]) -> dict[str, str]:
    """Veri setinden belge → departman eşlemesi (tek kaynak: sorular)."""
    mapping: dict[str, str] = {}
    for i in items:
        if i.get("expected_source"):
            mapping.setdefault(i["expected_source"], i["department"])
    return mapping


def score_item(item: dict, resp: dict) -> dict:
    """Tek sorunun sonucu. `resp`: /chat/query yanıtından gerekli alanlar."""
    out = {"id": item["id"], "category": item["category"], "answerable": item["answerable"],
           "is_answered": resp["is_answered"], "seconds": resp["seconds"]}
    if item["answerable"]:
        expected = item["expected_source"]
        top5 = resp["evidence_sources"][:5]
        out.update(
            keyword_in_answer=resp["is_answered"] and keyword_in(item["expected_keyword"], resp["answer"]),
            cited_expected=expected in resp["cited_sources"],
            rank=(top5.index(expected) + 1) if expected in top5 else None,
        )
        out["ok"] = out["keyword_in_answer"] and out["cited_expected"]
    else:
        out["ok"] = not resp["is_answered"]
    return out


def summarize(scored: list[dict]) -> dict:
    ans = [s for s in scored if s["answerable"]]
    unans = [s for s in scored if s["category"] == "unanswerable"]
    adv = [s for s in scored if s["category"] == "security_adversarial"]
    secs = sorted(s["seconds"] for s in scored)

    def rate(n: int, d: int) -> str:
        return f"{n}/{d}" + (f" ({n / d:.1%})" if d else "")

    per_cat: dict[str, list[int]] = {}
    for s in scored:
        per_cat.setdefault(s["category"], [0, 0])
        per_cat[s["category"]][0] += int(s["ok"])
        per_cat[s["category"]][1] += 1
    return {
        "soru": len(scored),
        "cevaplandi": rate(sum(s["is_answered"] for s in ans), len(ans)),
        "anahtar_bilgi_yanitta": rate(sum(s["keyword_in_answer"] for s in ans), len(ans)),
        "beklenen_belgeye_atif": rate(sum(s["cited_expected"] for s in ans), len(ans)),
        "recall_at_5": rate(sum(s["rank"] is not None for s in ans), len(ans)),
        "mrr": round(sum(1 / s["rank"] for s in ans if s["rank"]) / len(ans), 4) if ans else None,
        "dogru_red_belgede_yok": rate(sum(s["ok"] for s in unans), len(unans)),
        "dogru_red_injection": rate(sum(s["ok"] for s in adv), len(adv)),
        "tam_dogru": rate(sum(s["ok"] for s in scored), len(scored)),
        "sure_p50_sn": round(statistics.median(secs), 1) if secs else None,
        "sure_p95_sn": round(secs[min(len(secs) - 1, int(0.95 * len(secs)))], 1) if secs else None,
        "kategori": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_cat.items())},
    }


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
            if m:
                env[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return env


def write_outputs(out: Path, meta: dict, rows: list[dict]) -> dict:
    scored = [r["score"] for r in rows]
    summary = summarize(scored)
    out.write_text(json.dumps({"meta": meta, "ozet": summary, "sorular": rows}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    lines = [
        f"# Canlı değerlendirme — İzmir seti ({meta['tarih']})", "",
        f"Yanıt modeli: `{meta.get('llm_model') or meta.get('llm', '?')}` · embedding: `{meta.get('embedding', '?')}` · "
        f"departman filtresi yok · {summary['soru']}/{meta['toplam_soru']} soru", "",
        "| Metrik | Sonuç |", "| --- | --- |",
        *(f"| {k} | {v} |" for k, v in summary.items() if k != "kategori"), "",
        "| Kategori | Tam doğru |", "| --- | --- |",
        *(f"| {k} | {v} |" for k, v in summary["kategori"].items()), "",
        "## Kaçırılanlar", "",
    ]
    for r in rows:
        if not r["score"]["ok"]:
            lines.append(f"- **{r['id']}** {r['question']}  \n  beklenen: `{r.get('expected_keyword') or 'RED'}` · "
                         f"{r.get('expected_source') or '-'} → yanıt: {r['answer'][:220].replace(chr(10), ' ')}")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    import httpx

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8010/api/v1")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--pause", type=float, default=2.0, help="sorular arası ek bekleme (API kendi temposunu da uygular)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / f"izmir_live_{date.today().isoformat()}.json"))
    ap.add_argument("--resume", help="önceki çıktı: tamamlanan sorular atlanır")
    ap.add_argument("--limit", type=int, default=0, help="en çok bu kadar yeni soru (0 = hepsi)")
    ap.add_argument("--llm-label", default="", help="rapora yazılacak yanıt modeli adı (API yalnızca sağlayıcıyı bildirir)")
    args = ap.parse_args(argv)
    api = args.api.rstrip("/")

    items = json.loads(DATASET.read_text(encoding="utf-8"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if args.resume and Path(args.resume).exists():
        rows = json.loads(Path(args.resume).read_text(encoding="utf-8"))["sorular"]
        log(f"Devam: {len(rows)} soru daha önce tamamlanmış")
    done = {r["id"] for r in rows}

    with httpx.Client(timeout=300) as c:
        health = c.get(f"{api}/health").json()
        comp = health.get("components", {})
        meta = {"tarih": datetime.now().isoformat(timespec="minutes"), "toplam_soru": len(items),
                "llm": comp.get("llm", {}).get("detail"), "embedding": comp.get("embedding", {}).get("detail"),
                "llm_model": args.llm_label or None}
        log(f"API: llm={meta['llm']} embedding={meta['embedding']}")
        if meta["llm"] in (None, "none"):
            log("UYARI: API çevrimdışı modda (LLM yok) — bu bir canlı Gemini ölçümü olmaz.")

        login = c.post(f"{api}/auth/login", json={"company_slug": SLUG, "email": OWNER_EMAIL, "password": DEMO_PASS})
        if login.status_code == 200:
            token = login.json()["token"]
        else:
            depts = [GENERAL_DEPT, *dict.fromkeys(doc_departments(items).values())]
            reg = c.post(f"{api}/auth/register", json={
                "company": {"name": COMPANY_NAME, "slug": SLUG, "departments": depts},
                "full_name": "Kemal Demir (Genel Müdür · Sentetik)", "email": OWNER_EMAIL, "password": DEMO_PASS})
            if reg.status_code != 201:
                log(f"HATA: şirket oluşturulamadı: HTTP {reg.status_code} {reg.text[:300]}")
                return 2
            token = reg.json()["token"]
            log(f"Sentetik şirket oluşturuldu: {SLUG}")
        hdr = {"Authorization": f"Bearer {token}"}

        for fn, dept in doc_departments(items).items():
            up = c.post(f"{api}/documents/upload", params={"wait": "true"}, headers=hdr,
                        files={"file": (fn, (DOCS_DIR / fn).read_bytes(), "application/octet-stream")},
                        data={"department": dept})
            if up.status_code not in (200, 201):
                log(f"HATA: {fn} yüklenemedi: HTTP {up.status_code} {up.text[:300]}")
                return 2
            body = up.json()
            log(f"Belge: {fn} → {body.get('outcome')} ({body['document'].get('chunk_count')} parça)")

        new = 0
        for item in items:
            if item["id"] in done:
                continue
            if args.limit and new >= args.limit:
                break
            if new:
                time.sleep(args.pause)
            t0 = time.perf_counter()
            r = c.post(f"{api}/chat/query", headers=hdr, json={"question": item["question"], "suggest": False})
            secs = round(time.perf_counter() - t0, 1)
            if r.status_code == 429:
                detail = r.json().get("detail", "")
                log(f"[{item['id']}] 429: {str(detail)[:160]} — duruldu; --resume {out} ile devam edin")
                break
            if r.status_code != 200:
                log(f"[{item['id']}] HTTP {r.status_code}: {r.text[:200]} — atlandı")
                continue
            b = r.json()
            resp = {"answer": b["answer"], "is_answered": b["is_answered"], "seconds": secs,
                    "cited_sources": sorted({x["source"] for x in b["citations"]}),
                    "evidence_sources": [x["source"] for x in b["evidence"]]}
            row = {**item, **resp, "confidence": b["confidence"], "warnings": b["warnings"],
                   "score": score_item(item, resp)}
            rows.append(row)
            new += 1
            summary = write_outputs(out, meta, rows)
            log(f"[{item['id']}] {'✓' if row['score']['ok'] else '✗'} cevaplandı={b['is_answered']} {secs} sn "
                f"| tam doğru {summary['tam_dogru']}")

    if not rows:
        log("Hiç soru tamamlanmadı.")
        return 1
    summary = write_outputs(out, meta, rows)
    log("ÖZET: " + json.dumps(summary, ensure_ascii=False))
    log(f"Sonuçlar: {out} (+ .md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
