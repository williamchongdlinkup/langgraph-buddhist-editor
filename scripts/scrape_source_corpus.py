"""Scrape all source articles into a local cache.

Reads every URL from source_article_list.txt, fetches the page with Playwright,
and extracts the three pieces the pipeline needs:
  - bold_quotations : <b>-tagged block quotations
  - footnotes       : 【附注】 section, split by *N markers, cross-refs resolved
  - text_blocks     : substantial Chinese lines for verification matching

Output: source_article_cache.json (root of the project), keyed by URL.

The cache is written after every successful article so a mid-run crash loses at
most one article. Re-running the script skips already-cached URLs automatically.

Usage:
    python scripts/scrape_source_corpus.py              # incremental (skips cached)
    python scripts/scrape_source_corpus.py --refresh    # re-scrape everything
    python scripts/scrape_source_corpus.py --url URL    # re-scrape one URL
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from nodes.source_scraping import (
    _extract_bold_quotations,
    _extract_footnotes,
    _extract_text_blocks,
)

_ARTICLE_LIST = Path(__file__).parent.parent / "source_article_list.txt"
_CACHE_PATH   = Path(__file__).parent.parent / "source_article_cache.json"
_PREFIX_RE    = re.compile(r"^\d+[　 ]+")
_PAUSE        = 1.0   # seconds between requests — be polite to the server


def _parse_article_list() -> list[tuple[str, str]]:
    results = []
    try:
        with open(_ARTICLE_LIST, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                title_raw, url = line.split("\t", 1)
                bare = _PREFIX_RE.sub("", title_raw).strip()
                if bare:
                    results.append((bare, url.strip()))
    except FileNotFoundError:
        print("ERROR: source_article_list.txt not found.")
        sys.exit(1)
    return results


def _load_cache() -> dict:
    if _CACHE_PATH.exists():
        with open(_CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict) -> None:
    with open(_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _scrape_one(page, url: str, title: str) -> dict:
    page.goto(url, wait_until="networkidle", timeout=30000)
    html = page.content()
    soup = BeautifulSoup(html, "html.parser")
    quotations = _extract_bold_quotations(soup)
    footnotes  = _extract_footnotes(soup)
    text_blocks = _extract_text_blocks(soup)
    return {
        "title":           title,
        "bold_quotations": quotations,
        "footnotes":       {str(k): v for k, v in footnotes.items()},
        "text_blocks":     text_blocks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape all source articles into a local cache.")
    parser.add_argument("--refresh", action="store_true", help="Re-scrape all URLs, ignoring existing cache.")
    parser.add_argument("--url",     metavar="URL",       help="Re-scrape a single URL only.")
    args = parser.parse_args()

    articles = _parse_article_list()
    cache    = {} if args.refresh else _load_cache()

    if args.url:
        to_scrape = [(t, u) for t, u in articles if u == args.url]
        if not to_scrape:
            print(f"URL not found in article list: {args.url}")
            sys.exit(1)
    else:
        to_scrape = [(t, u) for t, u in articles if u not in cache]

    already_done = len(articles) - len(to_scrape)
    print(f"{len(articles)} articles in list.")
    print(f"  {already_done} already cached — skipping.")
    print(f"  {len(to_scrape)} to scrape.\n")

    if not to_scrape:
        print("Nothing to do. Cache is up to date.")
        return

    errors: list[tuple[str, str]] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page    = browser.new_page()

        for i, (title, url) in enumerate(to_scrape, 1):
            print(f"[{i}/{len(to_scrape)}] {title}")
            print(f"  {url}")
            try:
                entry = _scrape_one(page, url, title)
                cache[url] = entry
                _save_cache(cache)
                nq = len(entry["bold_quotations"])
                nf = len(entry["footnotes"])
                nb = len(entry["text_blocks"])
                print(f"  ✓  {nq} quotation(s) | {nf} footnote(s) | {nb} text block(s)")
            except Exception as e:
                print(f"  ✗  Error: {e}")
                errors.append((title, url))

            if i < len(to_scrape):
                time.sleep(_PAUSE)

        page.close()
        browser.close()

    total_cached = len(cache)
    print(f"\n{'─' * 60}")
    print(f"Done. {total_cached} article(s) in cache ({_CACHE_PATH.name}).")
    if errors:
        print(f"{len(errors)} error(s) — these URLs were not cached:")
        for title, url in errors:
            print(f"  ✗ {title}")
            print(f"    {url}")
    else:
        print("No errors.")


if __name__ == "__main__":
    main()
