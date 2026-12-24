"""Taranmış PDF: OCR, okunamayan sayfaların raporlanması ve eksik belgenin yeniden işlenmesi."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest

from src import ocr
from src.config import Settings
from src.document_loader import DocumentProcessingError, process_document

Image = pytest.importorskip("PIL.Image")
canvas = pytest.importorskip("reportlab.pdfgen.canvas")

FONT = next((p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf")
             if Path(p).exists()), None)
LINES = [
    "ARAÇ KULLANIM SÖZLEŞMESİ",
    "",
    "Madde 1 - Şehir dışı görevlerde kilometre başına 8 TL",
    "yakıt gideri ödenir ve fiş ibrazı zorunludur.",
    "",
    "Madde 2 - Sözleşme süresi 24 aydır. Fesih bildirimi",
    "en az 30 gün önce yazılı olarak yapılır.",
]


@pytest.fixture()
def needs_ocr() -> None:
    if FONT is None or not ocr.is_available(ocr.OcrOptions()):
        if os.environ.get("CI"):
            pytest.fail("CI ortamında Tesseract + Türkçe dil verisi kurulu olmalı.")
        pytest.skip("Tesseract + Türkçe dil verisi gerekli")


def settings(**over) -> Settings:  # noqa: ANN003
    return Settings(_env_file=None, **over)


def scan(lines: list[str], rotate: int = 0):  # noqa: ANN201
    """A4, 200 dpi, hafif gri zeminli "tarayıcı çıktısı"."""
    from PIL import ImageDraw, ImageFont

    img = Image.new("L", (1654, 2339), 244)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 42) if FONT else ImageFont.load_default(42)
    for i, line in enumerate(lines):
        draw.text((150, 200 + i * 72), line, fill=30, font=font)
    return img.rotate(rotate, expand=True)


def pdf(*pages) -> bytes:  # noqa: ANN002
    """Sayfalar: görüntü (tarama), metin (normal sayfa), None (boş) veya (görüntü, damga metni)."""
    from reportlab.lib.utils import ImageReader

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(595, 842))
    for page in pages:
        stamp = None
        if isinstance(page, tuple):
            page, stamp = page
        if isinstance(page, str):
            c.drawString(60, 780, page)
        elif page is not None:
            c.drawImage(ImageReader(page), 0, 0, 595, 842)
        if stamp:
            c.drawString(60, 20, stamp)
        c.showPage()
    c.save()
    return buf.getvalue()


TEXT_PAGE = "Bu sayfa normal metin icerir ve OCR gerektirmez, dogrudan okunur."


def text_of(doc) -> str:  # noqa: ANN001
    return " ".join(c.text for c in doc.chunks).replace("\n", " ")


def test_scanned_page_is_read_with_turkish_letters(needs_ocr: None) -> None:
    doc = process_document("sozlesme.pdf", pdf(scan(LINES)), "Genel", settings())
    assert (doc.ocr_pages, doc.skipped_pages) == ([1], [])
    text = text_of(doc)
    assert "kilometre başına 8 TL yakıt gideri ödenir" in text
    assert "24 aydır" in text and "30 gün" in text


@pytest.mark.parametrize("angle", [90, 180])
def test_sideways_and_upside_down_scans(needs_ocr: None, angle: int) -> None:
    doc = process_document("yan.pdf", pdf(scan(LINES, angle)), "Genel", settings())
    assert "kilometre başına 8 TL" in text_of(doc)


def test_mixed_pdf_keeps_page_numbers_and_ignores_blank_page(needs_ocr: None) -> None:
    doc = process_document("karma.pdf", pdf(TEXT_PAGE, None, scan(LINES)), "Genel", settings())
    assert (doc.ocr_pages, doc.skipped_pages) == ([3], [])
    assert {c.metadata["page"] for c in doc.chunks} == {1, 3}


def test_watermark_does_not_hide_the_scan(needs_ocr: None) -> None:
    doc = process_document("damga.pdf", pdf((scan(LINES), "Scanned with a phone app")), "Genel", settings())
    assert doc.ocr_pages == [1] and "yakıt gideri" in text_of(doc)


def test_page_limit_reports_the_rest(needs_ocr: None) -> None:
    doc = process_document("uzun.pdf", pdf(scan(LINES), scan(LINES), None), "Genel", settings(OCR_MAX_PAGES=1))
    assert (doc.ocr_pages, doc.skipped_pages) == ([1], [2])


def test_noise_is_not_indexed(needs_ocr: None) -> None:
    noise = Image.effect_noise((1654, 2339), 120)
    with pytest.raises(DocumentProcessingError, match="taranmış"):
        process_document("leke.pdf", pdf(noise), "Genel", settings())


def test_without_ocr_missing_pages_are_reported_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr, "_installed_languages", lambda: frozenset({"eng"}))  # Türkçe verisi yok
    doc = process_document("karma.pdf", pdf(TEXT_PAGE, None, scan(LINES)), "Genel", settings())
    assert (doc.ocr_pages, doc.skipped_pages) == ([], [3])
    with pytest.raises(DocumentProcessingError, match="taranmış"):
        process_document("tarama.pdf", pdf(scan(LINES)), "Genel", settings())


def test_normal_pdf_never_starts_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("OCR çalışmamalı")

    monkeypatch.setattr(ocr, "read_page", boom)
    doc = process_document("metin.pdf", pdf(TEXT_PAGE), "Genel", settings())
    assert (doc.ocr_pages, doc.skipped_pages) == ([], [])


@pytest.mark.parametrize("value", ["tur; rm -rf /", "--psm", "TUR", ""])
def test_language_setting_is_validated(value: str) -> None:
    with pytest.raises(ValueError):
        settings(OCR_LANGUAGES=value)
