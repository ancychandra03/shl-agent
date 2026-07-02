"""
Fetches SHL's own catalog JSON and converts it to the schema app/retrieval.py
expects. This replaced the Playwright scraper as the primary path once we
found this endpoint (given directly in the assignment's Datasets section) —
it's already scoped to Individual Test Solutions, structured, and not behind
SHL's usual CDN bot-blocking, so there's no scraping needed at all for the
catalog itself.

Usage:
    python build_catalog.py --out ../data/catalog.json

Keep scrape_catalog.py as a documented fallback in case this endpoint moves
or goes away before you submit — but use this one first.
"""
import argparse
import json

import requests

CATALOG_URL = "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"

# reverse of the label text SHL uses -> the single-letter test type code
# used in the /chat response schema's `test_type` field
LABEL_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Biodata & Situational Judgement": "B",  # SHL's own data is inconsistent about the spelling
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}


def fetch_raw() -> list[dict]:
    resp = requests.get(CATALOG_URL, timeout=30)
    resp.raise_for_status()
    # SHL's JSON has occasional raw control characters in free-text description
    # fields (unescaped \r from copy-pasted source content) that trip strict
    # JSON parsing — same fix a `JSON.parse` in JS would need via a reviver.
    return json.loads(resp.text, strict=False)


def convert(raw: list[dict]) -> list[dict]:
    catalog = []
    for item in raw:
        labels = item.get("keys", [])
        codes = [LABEL_TO_CODE.get(label, "") for label in labels]
        codes = [c for c in codes if c]

        catalog.append(
            {
                "id": f"shl-{item.get('entity_id', '')}",
                "name": item["name"],
                "url": item["link"],
                "remote_testing": item.get("remote") == "yes",
                "adaptive_irt": item.get("adaptive") == "yes",
                "test_type": codes,
                "test_type_labels": labels,
                "description": item.get("description", "") or "",
                "job_levels": item.get("job_levels", []) or [],
                "languages": item.get("languages", []) or [],
                "duration": item.get("duration", "") or "",
            }
        )
    return catalog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="../data/catalog.json")
    args = parser.parse_args()

    print(f"Fetching {CATALOG_URL} ...")
    raw = fetch_raw()
    print(f"Got {len(raw)} raw entries.")

    catalog = convert(raw)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(catalog)} assessments to {args.out}")


if __name__ == "__main__":
    main()
