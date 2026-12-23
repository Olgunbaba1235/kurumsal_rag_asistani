"""Streamlit Community Cloud demosunu uyanık tutar (GitHub Actions'tan zamanlanmış çalışır).

Community Cloud, bir süre ziyaret almayan uygulamayı uyku moduna alır; müşteri linke tıkladığında
"This app has gone to sleep" ekranı ve uzun bir açılış bekler. Bu betik gerçek bir tarayıcıyla
uygulamayı açar (yalın HTTP isteği oturum sayılmaz), uyku ekranı varsa "uyandır" butonuna basar ve
uygulama arayüzü yüklenene kadar bekler.

Yerelde: pip install playwright && playwright install chromium && python scripts/keep_alive.py
"""

from __future__ import annotations

import os
import re
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

APP_URL = os.environ.get("APP_URL", "https://kurumsal-rag-pro.streamlit.app/")
APP_MARKER = "Kurumsal bilgiye saniyeler içinde"  # app.py başlığı: uygulamanın gerçekten çizildiğinin kanıtı
WAKE_RE = re.compile(r"get this app back up", re.IGNORECASE)
WAKE_WAIT_MS = 45_000  # uyku ekranı sayfa açıldıktan birkaç saniye sonra çizilir
LOAD_WAIT_MS = 300_000  # uyandırılan uygulamanın açılışı ("Your app is in the oven") birkaç dakika sürebilir


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=90_000)
        marker = page.frame_locator("iframe[title='streamlitApp']").get_by_text(APP_MARKER)
        wake = page.get_by_role("button", name=WAKE_RE)
        try:
            # Ya uygulama ya da uyku ekranı görünene kadar bekle (eskiden buton sayfa çizilmeden aranıyordu)
            marker.or_(wake).first.wait_for(timeout=WAKE_WAIT_MS)
        except PlaywrightTimeout:
            pass
        if wake.count():
            print("Uygulama uykudaydı; uyandırılıyor…")
            wake.first.click()
        try:
            marker.wait_for(timeout=LOAD_WAIT_MS)
            print("Uygulama ayakta:", APP_URL)
            return 0
        except PlaywrightTimeout:
            print("Uygulama zamanında yüklenmedi:", APP_URL, file=sys.stderr)
            return 1
        finally:
            browser.close()


if __name__ == "__main__":
    sys.exit(main())
