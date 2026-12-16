#!/usr/bin/env python3
"""Export presentasi/index.html to exact 1920x1080 16:9 PDF via Playwright Chromium."""

from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DECK_DIR = ROOT / "presentasi"
HTML_PATH = DECK_DIR / "index.html"
PDF_PATH = DECK_DIR / "Presentasi-Normalisasi-Bahasa-Gaul-Qwen25-QLoRA.pdf"


def main() -> int:
    if not HTML_PATH.exists():
        raise FileNotFoundError(f"HTML deck tidak ditemukan: {HTML_PATH}")

    url = HTML_PATH.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(url, wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(400)
        page.emulate_media(media="print")
        page.pdf(
            path=str(PDF_PATH),
            width="1920px",
            height="1080px",
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()

    size_kb = PDF_PATH.stat().st_size / 1024
    print(f"PDF exported: {PDF_PATH.relative_to(ROOT)} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
