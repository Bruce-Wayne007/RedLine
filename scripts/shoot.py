"""Capture docs screenshots of every RedLine page (desktop + mobile).

Usage:  python scripts/shoot.py          (server must be running on :8000)
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://localhost:8000"
OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

PAGES = {
    "home": "/",
    "result": "/result.html?route=300&stop=XFtDDMjz&time=18:30",
    "explorer": "/explorer.html?route=300",
    "insights": "/insights.html",
    "report": "/report.html?route=300&stop=XFtDDMjz",
    "about": "/about.html",
}

# pages with async charts/maps need a moment longer
SETTLE_MS = {"home": 4500, "result": 3000, "explorer": 5000, "insights": 7000,
             "report": 2500, "about": 2000}


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        for label, size in (("desktop", (1440, 900)), ("mobile", (390, 844))):
            ctx = browser.new_context(viewport={"width": size[0], "height": size[1]},
                                      device_scale_factor=1)
            page = ctx.new_page()
            for name, path in PAGES.items():
                page.goto(BASE + path, wait_until="networkidle")
                page.wait_for_timeout(SETTLE_MS[name])
                page.screenshot(path=str(OUT / f"{name}-{label}.png"), full_page=True)
                print(f"shot {name}-{label}")
            ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
