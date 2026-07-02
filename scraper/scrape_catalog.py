"""
Scrapes the SHL product catalog (Individual Test Solutions only) using a
real headless browser, because the catalog table is rendered client-side
(a plain `requests.get` returns an empty shell — confirmed while building
this).

IMPORTANT — run this from your own laptop/dev machine, not from a shared
cloud sandbox or CI runner. SHL's CDN (CloudFront) blocks requests from a
lot of datacenter IP ranges. From a residential/office IP it renders fine.

Usage:
    pip install playwright beautifulsoup4
    playwright install chromium
    python scrape_catalog.py --out ../data/catalog.json

Pagination:
    https://www.shl.com/solutions/products/product-catalog/?start=0&type=2
    ...&start=12&type=2 ...
    type=1 -> Pre-packaged Job Solutions (OUT OF SCOPE)
    type=2 -> Individual Test Solutions (what we want)

If SHL changes their markup, the two functions to fix are
`parse_listing_table()` and `parse_detail_page()` — everything else
(pagination loop, caching, JSON writer) stays the same. Run with
--debug-dump to save the raw rendered HTML of page 1 to disk so you can
inspect selectors in a browser's dev tools if this breaks.
"""
import argparse
import json
import re
import time
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

BASE = "https://www.shl.com"
LISTING_URL = BASE + "/solutions/products/product-catalog/"
CACHE_DIR = Path(__file__).parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

TEST_TYPE_LEGEND = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def render(url: str, page, wait_selector: str | None = None, timeout: int = 30000) -> str:
    cache_key = re.sub(r"[^a-zA-Z0-9]+", "_", url)[:200]
    cache_file = CACHE_DIR / f"{cache_key}.html"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    page.goto(url, timeout=timeout, wait_until="networkidle")
    if wait_selector:
        try:
            page.wait_for_selector(wait_selector, timeout=timeout)
        except Exception:
            pass  # fall through and cache whatever we got; caller checks for table
    page.wait_for_timeout(1000)
    html = page.content()
    cache_file.write_text(html, encoding="utf-8")
    time.sleep(0.5)
    return html


def parse_listing_table(html: str) -> list[dict]:
    """Parse one page of the catalog table into row dicts. Adjust selectors
    here first if scraping breaks — inspect the live page's table markup
    in your browser's dev tools and update accordingly."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        return []

    rows = []
    for tr in table.find_all("tr")[1:]:
        link = tr.find("a", href=True)
        if not link:
            continue
        name = link.get_text(strip=True)
        url = link["href"]
        if url.startswith("/"):
            url = BASE + url

        cells = tr.find_all("td")
        remote = _cell_is_yes(cells[1]) if len(cells) > 1 else False
        adaptive = _cell_is_yes(cells[2]) if len(cells) > 2 else False
        test_type_letters = _extract_test_type(cells[-1]) if cells else []

        rows.append(
            {
                "name": name,
                "url": url,
                "remote_testing": remote,
                "adaptive_irt": adaptive,
                "test_type": test_type_letters,
            }
        )
    return rows


def _cell_is_yes(cell) -> bool:
    classes = " ".join(cell.get("class", []))
    span = cell.find("span")
    if span is not None:
        classes += " " + " ".join(span.get("class", []))
    return "yes" in classes.lower() or "-y" in classes.lower()


def _extract_test_type(cell) -> list[str]:
    spans = cell.find_all("span")
    letters = [s.get_text(strip=True) for s in spans if s.get_text(strip=True)]
    if letters:
        return [l for l in letters if l in TEST_TYPE_LEGEND]
    text = cell.get_text(strip=True)
    return [c for c in text if c in TEST_TYPE_LEGEND]


def parse_detail_page(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")

    description = ""
    desc_node = soup.find(class_=re.compile("description|product-catalogue__desc", re.I))
    if desc_node:
        description = desc_node.get_text(" ", strip=True)
    if not description:
        meta = soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            description = meta["content"].strip()

    full_text = soup.get_text(" ", strip=True)

    job_levels = []
    m = re.search(r"Job [Ll]evel[s]?\s*:?\s*([^.]+?)(?:Languages|Test Type|Approximate)", full_text)
    if m:
        job_levels = [t.strip() for t in m.group(1).split(",") if t.strip()]

    languages = []
    m = re.search(r"Languages\s*:?\s*([^.]+?)(?:Approximate|Test Type|Job level)", full_text)
    if m:
        languages = [t.strip() for t in m.group(1).split(",") if t.strip()]

    duration = ""
    m = re.search(r"Approximate Completion Time in minutes\s*=?\s*(\d+)", full_text)
    if m:
        duration = f"{m.group(1)} minutes"

    return {
        "description": description,
        "job_levels": job_levels,
        "languages": languages,
        "duration": duration,
    }


def build_catalog(out_path: str, sleep_between: float = 0.3, limit: int | None = None, debug_dump: bool = False):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            ignore_https_errors=True,
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        print("Scraping listing pages (Individual Test Solutions, type=2)...")
        all_rows, start, page_size = [], 0, 12
        for i in range(60):  # hard cap so a parsing bug can't loop forever
            url = f"{LISTING_URL}?start={start}&type=2"
            html = render(url, page, wait_selector="table")
            if debug_dump and i == 0:
                Path("debug_page1.html").write_text(html, encoding="utf-8")
                print("Wrote debug_page1.html — inspect this if the table isn't found.")

            rows = parse_listing_table(html)
            if not rows:
                print(f"  page at start={start} had no rows — stopping pagination.")
                break
            all_rows.extend(rows)
            print(f"  start={start}: {len(rows)} rows (running total {len(all_rows)})")
            if len(rows) < page_size:
                break
            start += page_size

        dedup = list({r["url"]: r for r in all_rows}.values())
        if limit:
            dedup = dedup[:limit]

        catalog = []
        for i, row in enumerate(dedup, 1):
            print(f"[{i}/{len(dedup)}] {row['name']}")
            try:
                html = render(row["url"], page)
                detail = parse_detail_page(html)
            except Exception as e:  # noqa: BLE001
                print(f"  ! failed: {e}")
                detail = {"description": "", "job_levels": [], "languages": [], "duration": ""}

            catalog.append(
                {
                    "id": f"shl-{i:04d}",
                    "name": row["name"],
                    "url": row["url"],
                    "remote_testing": row["remote_testing"],
                    "adaptive_irt": row["adaptive_irt"],
                    "test_type": row["test_type"],
                    "test_type_labels": [TEST_TYPE_LEGEND.get(c, c) for c in row["test_type"]],
                    **detail,
                }
            )
            time.sleep(sleep_between)

        browser.close()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {len(catalog)} assessments to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="../data/catalog.json")
    parser.add_argument("--limit", type=int, default=None, help="cap items for a quick test run")
    parser.add_argument("--debug-dump", action="store_true", help="save page 1 HTML for manual inspection")
    args = parser.parse_args()
    build_catalog(args.out, limit=args.limit, debug_dump=args.debug_dump)
