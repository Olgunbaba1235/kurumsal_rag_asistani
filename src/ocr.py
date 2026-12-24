"""Taranmış PDF sayfalarını metne çevirir (Tesseract, sunucuda; belge dışarı gönderilmez).

Yalnızca metin katmanı olmayan ya da sayfayı kaplayan bir görüntü içeren sayfalar için çağrılır.
Tesseract kurulu değilse veya okuma güveni düşükse sayfa `None` döner: bozuk metin indekslenmez,
sayfa "okunamadı" olarak raporlanır.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)

_MAX_PIXELS = 25_000_000  # dev boyutlu sayfa belleği doldurmasın
_MIN_CONFIDENCE = 45.0  # 0..100; altındaki sayfa metni güvenilmez sayılır
_WORD_MIN_CONFIDENCE = 20.0  # leke/çizgiden üretilen "sözcükler" atılır
_BLANK_CONTRAST = 40
_pdfium_lock = threading.Lock()  # PDFium iş parçacığı güvenli değildir


@dataclass(slots=True, frozen=True)
class OcrOptions:
    languages: str = "tur+eng"
    dpi: int = 300
    timeout_seconds: float = 60.0


@lru_cache(maxsize=1)
def _installed_languages() -> frozenset[str]:
    if not shutil.which("tesseract"):
        return frozenset()
    try:
        out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Tesseract çalıştırılamadı, OCR kapalı: %s", exc)
        return frozenset()
    return frozenset(line.strip() for line in out.stdout.splitlines()[1:] if line.strip())


def is_available(options: OcrOptions) -> bool:
    """İstenen dillerin TAMAMI kuruluysa True (Türkçe verisi yokken okumak harfleri bozar)."""
    wanted = set(options.languages.split("+"))
    return bool(wanted) and wanted <= _installed_languages()


def _render_page(data: bytes, index: int, dpi: int) -> bytes | None:
    """Sayfayı gri tonlu PNG yapar; boş sayfada None."""
    import pypdfium2 as pdfium

    with _pdfium_lock:
        pdf = pdfium.PdfDocument(data)
        try:
            page = pdf[index]
            width, height = page.get_size()
            scale = min(dpi / 72, math.sqrt(_MAX_PIXELS / max(width * height, 1.0)))
            image = page.render(scale=scale, grayscale=True).to_pil()
            image.load()
            image = image.convert("L").copy()
        finally:
            pdf.close()
    low, high = image.getextrema()
    if high - low < _BLANK_CONTRAST:
        return None
    buf = io.BytesIO()
    image.save(buf, format="PNG", dpi=(dpi, dpi))
    return buf.getvalue()


def is_blank(data: bytes, page_number: int) -> bool:
    """Sayfa gerçekten boş mu? (Tesseract gerektirmez; boş sayfa "okunamadı" diye raporlanmasın.)"""
    try:
        return _render_page(data, page_number - 1, dpi=50) is None
    except Exception:  # noqa: BLE001 — çizilemeyen sayfa boş sayılmaz, eksik olarak raporlanır
        return False


def _parse_tsv(tsv: str) -> tuple[str, float]:
    """Tesseract TSV çıktısından satır/paragraf yapısını koruyan metin ve ortalama güven (0..100)."""
    lines: dict[tuple[int, int, int], list[str]] = {}
    weighted = total = 0.0
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        word = (row.get("text") or "").strip()
        try:
            conf = float(row["conf"])
            key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
        except (KeyError, TypeError, ValueError):
            continue
        if not word or conf < 0:
            continue
        weighted += conf * len(word)
        total += len(word)
        if conf >= _WORD_MIN_CONFIDENCE:
            lines.setdefault(key, []).append(word)
    out: list[str] = []
    previous: tuple[int, int] | None = None
    for (block, par, _), words in sorted(lines.items()):
        if previous is not None and previous != (block, par):
            out.append("")
        out.append(" ".join(words))
        previous = (block, par)
    return "\n".join(out), (weighted / total if total else 0.0)


def read_page(data: bytes, page_number: int, options: OcrOptions) -> str | None:
    """1'den başlayan sayfa numarasındaki görüntüyü okur. Boş sayfada "", okunamayan sayfada None."""
    try:
        png = _render_page(data, page_number - 1, options.dpi)
    except Exception as exc:  # noqa: BLE001 — bozuk sayfa belgenin kalanını düşürmesin
        logger.warning("Sayfa %d görüntüye çevrilemedi: %s", page_number, exc)
        return None
    if png is None:
        return ""
    # --psm 1: yönü de algılar (yan/ters taranmış sayfalar)
    psm = "1" if "osd" in _installed_languages() else "3"
    try:
        proc = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", options.languages, "--psm", psm, "tsv"],
            input=png,
            capture_output=True,
            timeout=options.timeout_seconds,
            check=True,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except subprocess.TimeoutExpired:
        logger.warning("Sayfa %d OCR süresi doldu (%.0f sn)", page_number, options.timeout_seconds)
        return None
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning("Sayfa %d OCR hatası: %s", page_number, exc)
        return None
    text, confidence = _parse_tsv(proc.stdout.decode("utf-8", "replace"))
    if not text or confidence < _MIN_CONFIDENCE:
        logger.info("Sayfa %d OCR güveni düşük (%.0f), atlandı", page_number, confidence)
        return None
    return text
