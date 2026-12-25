"""Capture README screenshots from a running app: python scripts/capture_screenshots.py http://localhost:8501"""

import sys

import _path  # noqa: F401
from playwright.sync_api import sync_playwright

from src.settings import ROOT

PAGES = [
    "overview",
    "your-data",
    "forecasting",
    "risk",
    "reorder",
    "anomalies",
    "suppliers",
    "product",
    "performance",
    "methodology",
]


def main(base: str) -> None:
    folder = ROOT / "docs" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        for name in PAGES:
            page.goto(f"{base}/{'' if name == 'overview' else name}")
            page.wait_for_selector("h1")
            page.wait_for_selector("[data-testid=stApp][data-test-script-state=notRunning]")
            page.wait_for_timeout(2500)
            if name == "your-data":
                page.get_by_role("radio", name="Try sample data").click(force=True)
                page.wait_for_timeout(4000)
            if page.locator("[data-testid=stException]").count():
                raise RuntimeError(f"{name} shows an error")
            page.screenshot(path=folder / f"{name}.png")
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501")
