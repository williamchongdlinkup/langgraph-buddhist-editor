"""Crawl the full hbreader.org corpus and save article text locally.

Two-pass crawl:
  Pass 1 — fetch the homepage to discover all volume index URLs
  Pass 2 — fetch each volume index to discover all article URLs
  Pass 3 — fetch each article and extract title + paragraphs

Output: hbreader_corpus.json (root of the project)
  Top-level keys are absolute article URLs.
  Each entry:
    {
      "volume_url": "https://hbreader.org/wenji/bainian12.html",
      "title": "The Truth about Kaohsiung Buddhist Hall History 高雄佛教堂歷史真相",
      "paragraphs": ["...", ...]
    }

The file is written after every successful article so a mid-run crash loses at most
one article.  Re-running the script skips already-cached articles automatically.

Usage:
    python scripts/scrape_hbreader_corpus.py              # incremental (skips cached)
    python scripts/scrape_hbreader_corpus.py --refresh    # re-scrape everything
    python scripts/scrape_hbreader_corpus.py --url URL    # scrape one article URL
    python scripts/scrape_hbreader_corpus.py --index-only # discover URLs, print, no scrape
    python scripts/scrape_hbreader_corpus.py --delay 1.5  # seconds between requests (default 1.0)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

_BASE_URL   = "https://hbreader.org"
_HOME_URL   = "https://hbreader.org/"
_CACHE_PATH = Path(__file__).parent.parent / "hbreader_corpus.json"

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"})


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _get(url: str, delay: float) -> BeautifulSoup | None:
    """Fetch a URL and return a BeautifulSoup object, or None on failure."""
    try:
        resp = _SESSION.get(url, timeout=20)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        time.sleep(delay)
        return BeautifulSoup(resp.text, "html.parser")
    except Exception as exc:
        print(f"  WARN: failed to fetch {url}: {exc}", file=sys.stderr)
        return None


def _is_wenji_url(href: str) -> bool:
    return href and href.strip().startswith("wenji/") or "/wenji/" in href


def _absolute(href: str) -> str:
    return urljoin(_BASE_URL + "/", href.lstrip("/"))


# ---------------------------------------------------------------------------
# Pass 1: discover volume index URLs from homepage
# ---------------------------------------------------------------------------

def discover_volume_urls(delay: float) -> list[str]:
    """Return all /wenji/ index page URLs listed on the homepage."""
    print(f"Fetching homepage: {_HOME_URL}")
    soup = _get(_HOME_URL, delay)
    if soup is None:
        sys.exit("Could not fetch homepage — aborting.")
    volume_urls = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "wenji/" in href and href.endswith(".html"):
            abs_url = _absolute(href)
            if abs_url not in seen:
                seen.add(abs_url)
                volume_urls.append(abs_url)
    print(f"Found {len(volume_urls)} volume index URLs.")
    return volume_urls


# ---------------------------------------------------------------------------
# Pass 2: discover article URLs from each volume index page
# ---------------------------------------------------------------------------

def discover_article_urls(volume_urls: list[str], delay: float) -> list[tuple[str, str]]:
    """Return [(volume_url, article_url), ...] for every article across all volumes."""
    volume_set = set(volume_urls)
    results: list[tuple[str, str]] = []
    seen_articles: set[str] = set()

    for vol_url in volume_urls:
        print(f"  Index: {vol_url}")
        soup = _get(vol_url, delay)
        if soup is None:
            continue
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href.endswith(".html"):
                continue
            abs_url = _absolute(href) if "wenji/" in href else urljoin(vol_url, href)
            # Must be a /wenji/ URL, not the volume index itself, and not already seen
            if (
                "/wenji/" in abs_url
                and abs_url not in volume_set
                and abs_url not in seen_articles
                and urlparse(abs_url).netloc == "hbreader.org"
            ):
                seen_articles.add(abs_url)
                results.append((vol_url, abs_url))

    print(f"Found {len(results)} article URLs across {len(volume_urls)} volumes.")
    return results


# ---------------------------------------------------------------------------
# Pass 3: scrape an individual article
# ---------------------------------------------------------------------------

def scrape_article(url: str, delay: float) -> dict | None:
    """Fetch one article page and return its structured data, or None on failure."""
    soup = _get(url, delay)
    if soup is None:
        return None

    # Title: first <h3> on the page (contains both English and Chinese)
    h3 = soup.find("h3")
    title = h3.get_text(strip=True) if h3 else ""

    return {"title": title}


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _load_cache() -> dict:
    if _CACHE_PATH.exists():
        with open(_CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict) -> None:
    with open(_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape hbreader.org corpus")
    parser.add_argument("--refresh",    action="store_true", help="Re-scrape all articles (ignore cache)")
    parser.add_argument("--url",        metavar="URL",       help="Scrape a single article URL")
    parser.add_argument("--index-only", action="store_true", help="Discover and print all article URLs without scraping")
    parser.add_argument("--delay",      type=float, default=1.0, metavar="SECS", help="Seconds between requests (default 1.0)")
    args = parser.parse_args()

    delay = args.delay

    # Single-URL mode
    if args.url:
        print(f"Scraping single URL: {args.url}")
        cache = _load_cache()
        data = scrape_article(args.url, delay)
        if data:
            cache[args.url] = data
            _save_cache(cache)
            print(f"Saved: {data['title']} ({len(data['paragraphs'])} paragraphs)")
        return

    # Discover all article URLs
    volume_urls  = discover_volume_urls(delay)
    article_pairs = discover_article_urls(volume_urls, delay)

    if args.index_only:
        for vol_url, art_url in article_pairs:
            print(f"{vol_url}\t{art_url}")
        return

    # Full scrape
    cache = {} if args.refresh else _load_cache()
    skipped = 0
    scraped = 0
    failed  = 0

    for vol_url, art_url in article_pairs:
        if art_url in cache and not args.refresh:
            skipped += 1
            continue
        print(f"  Scraping: {art_url}")
        data = scrape_article(art_url, delay)
        if data:
            data["volume_url"] = vol_url
            cache[art_url] = data
            _save_cache(cache)
            scraped += 1
            print(f"    -> {data['title']} ({len(data['paragraphs'])} paragraphs)")
        else:
            failed += 1

    print(f"\nDone. Scraped: {scraped}  Skipped (cached): {skipped}  Failed: {failed}")
    print(f"Cache: {_CACHE_PATH}")


if __name__ == "__main__":
    main()
