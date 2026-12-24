"""Pilot arayüzün (ui/pilot_app.py) ekran görüntüleri — README ve tanıtım için.

Arayüz RAG_DEMO=1 ile çalışmalı (giriş formu sentetik demo hesabıyla dolu gelir) ve API'de
`ege-hassas-makine` şirketi belgeleriyle hazır olmalı (scripts/eval_live.py bunu kurar).

    pip install playwright && playwright install chromium
    python scripts/screenshots_pilot.py --url http://localhost:8505 --out docs/img
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

QUESTION = "150.001 TL üzeri satın almalarda kaç teklif gerekir?"


def _settle(page: Page, ms: int = 1500) -> None:
    """Streamlit yeniden çizimi bitene kadar bekle (çalışma göstergesi kaybolsun)."""
    page.wait_for_timeout(500)
    page.locator("[data-testid='stStatusWidget']").wait_for(state="hidden", timeout=180_000)
    page.wait_for_timeout(ms)


def _nav(page: Page, label: str) -> None:
    page.locator("[data-testid='stSidebar']").get_by_role("button", name=label).click()
    _settle(page)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8505")
    ap.add_argument("--out", default="docs/img")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1, locale="tr-TR")
        page.goto(args.url, wait_until="domcontentloaded", timeout=90_000)
        page.get_by_role("button", name="Giriş yap").wait_for(timeout=90_000)
        _settle(page)
        page.screenshot(path=out / "pilot_giris.png")

        page.get_by_role("button", name="Giriş yap").click()
        page.get_by_text("Kurumsal RAG", exact=True).first.wait_for(timeout=60_000)
        _settle(page)

        page.get_by_role("button", name=QUESTION).click()
        page.locator("[data-testid='stChatMessage']").nth(1).wait_for(timeout=240_000)
        _settle(page, 3000)
        page.screenshot(path=out / "pilot_sohbet.png", full_page=True)

        for label, name in (("Belgeler", "pilot_belgeler.png"), ("Kullanım ve Maliyet", "pilot_kullanim.png")):
            _nav(page, label)
            page.screenshot(path=out / name, full_page=True)
        browser.close()
    print("Ekran görüntüleri:", ", ".join(sorted(f.name for f in out.glob("pilot_*.png"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
