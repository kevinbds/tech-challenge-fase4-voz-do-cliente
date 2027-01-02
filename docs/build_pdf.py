"""Converte docs/apresentacao.html e docs/relatorio.html em PDF com o Chromium do Playwright."""

from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent

with sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    for name in ("apresentacao", "relatorio"):
        source = HERE / f"{name}.html"
        if source.exists():
            page = browser.new_page()
            page.goto(source.as_uri())
            page.pdf(
                path=source.with_suffix(".pdf"), prefer_css_page_size=True, print_background=True
            )
            print(source.with_suffix(".pdf").name)
    browser.close()
