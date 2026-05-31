"""Find and scrape FGS glossary entries that are missing from the existing CSV.

The existing CSV (01 fgsihb_all_forAutomation.csv) has 6,902 entries. The website
likely has more. Individual entry pages are served as static HTML — requests is
sufficient; no Playwright needed for entry pages.

Strategy:
  The default mode uses numeric ID enumeration to probe for entries not yet in the
  existing CSV. URLs follow the pattern:
    /dictionary/search-result/{ID}/?__locale=zh_TW
  where IDs come in two families observed in the existing data:
    5-char  (e.g. 04583)  — integers 1..99999 with zero-padded 5-char format
    7-char  (e.g. 0001215) — integers 1..9999999 with zero-padded 7-char format
  The script probes IDs beyond / between those already in the CSV and adds any
  valid entries found.

  --discover: additionally paginate the JS-rendered listing page via Playwright.
  --url URL:  scrape a single URL and add it (useful for known-missing entries).

Output: 01 fgsihb_all_forAutomation_v2.csv (same schema as the original),
        containing the existing CSV entries PLUS any newly discovered ones.

Usage:
    python scripts/scrape_fgs_glossary.py                    # enumerate missing IDs
    python scripts/scrape_fgs_glossary.py --refresh          # re-enumerate everything
    python scripts/scrape_fgs_glossary.py --url URL          # scrape a single URL
    python scripts/scrape_fgs_glossary.py --discover         # also paginate listing
    python scripts/scrape_fgs_glossary.py --probe URL        # show parsed fields & exit
    python scripts/scrape_fgs_glossary.py --max-5  10000     # upper bound for 5-char IDs
    python scripts/scrape_fgs_glossary.py --max-7  5000      # upper bound for 7-char IDs
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

_ROOT         = Path(__file__).parent.parent
_EXISTING_CSV = _ROOT / "01 fgsihb_all_forAutomation.csv"
_OUTPUT_CSV   = _ROOT / "01 fgsihb_all_forAutomation_v2.csv"
_CACHE_PATH   = _ROOT / "fgs_glossary_scrape_cache.json"
_LISTING_URL  = "https://www.fgsihb.org/dictionary/search-result/?__locale=zh_TW"
_PAUSE        = 0.5   # seconds between requests
_MAX_RETRIES  = 3
_TIMEOUT      = 20
_HEADERS      = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}

_FIELDNAMES = ["url", "chineseTerm", "englishTitle", "category",
               "description_zh", "description_en", "references", "other_sources"]

_ENTRY_URL_RE = re.compile(r"https?://www\.fgsihb\.org/dictionary/search-result/[^/?]+/?")
_PINYIN_SPAN  = re.compile(r"/\s*[a-zāīūṃṇśṣḍṭḥĀĪŪṂṆŚṢḌṬḤ ]+\s*/", re.IGNORECASE)


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _load_cache() -> dict:
    if _CACHE_PATH.exists():
        with open(_CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict) -> None:
    with open(_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# ── HTTP fetch with retry ─────────────────────────────────────────────────────

def _fetch(session: requests.Session, url: str) -> str | None:
    for attempt in range(_MAX_RETRIES):
        try:
            r = session.get(url, timeout=_TIMEOUT, headers=_HEADERS)
            if r.status_code == 200:
                return r.text
            if r.status_code in (429, 503):
                wait = 2 ** attempt * 2
                print(f"    [{r.status_code}] backing off {wait}s...")
                time.sleep(wait)
            else:
                print(f"    HTTP {r.status_code}")
                return None
        except Exception as e:
            if attempt < _MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"    Error: {e}")
    return None


# ── Entry page parser ─────────────────────────────────────────────────────────

def _parse_entry(html: str, url: str) -> dict:
    """Extract all fields from a dictionary entry page."""
    soup = BeautifulSoup(html, "html.parser")

    detail = (
        soup.find("div", class_="dictionary_detail-content")
        or soup.find("div", class_="dictionary_detail")
        or soup.find("div", class_=lambda c: c and "detail" in c)
    )
    if not detail:
        return {}

    # Chinese term — first div.heading, strip the pinyin <span>
    zh_heading = detail.find("div", class_=lambda c: c and "heading" in c and "mb-4" not in c)
    chinese_term = ""
    if zh_heading:
        # Remove the pinyin span and take remaining text
        for span in zh_heading.find_all("span"):
            span.decompose()
        chinese_term = zh_heading.get_text(strip=True)

    # English title — div.heading.mb-4
    en_heading = detail.find("div", class_=lambda c: c and "heading" in c and "mb-4" in c)
    english_title = en_heading.get_text(strip=True) if en_heading else ""

    # Walk through title/text pairs for category, description, references
    category = ""
    description_zh = ""
    description_en = ""
    references = ""

    title_divs = detail.find_all("div", class_="title")
    for title_div in title_divs:
        label = title_div.get_text(strip=True).rstrip(":")
        # Find the next sibling div.text
        text_div = title_div.find_next_sibling("div", class_="text")
        if not text_div:
            continue
        if label == "Category":
            category = text_div.get_text(strip=True)
        elif label == "Description":
            # Chinese and English are in separate col-md-6 divs
            cols = text_div.find_all("div", class_="col-md-6")
            if len(cols) >= 2:
                description_zh = cols[0].get_text(separator="\n", strip=True)
                description_en = cols[1].get_text(separator="\n", strip=True)
            elif len(cols) == 1:
                description_zh = cols[0].get_text(separator="\n", strip=True)
            else:
                # No split — full text may be mixed; store as zh only
                description_zh = text_div.get_text(separator="\n", strip=True)
        elif label == "References":
            references = text_div.get_text(separator=" ", strip=True)

    return {
        "url": url,
        "chineseTerm": chinese_term,
        "englishTitle": english_title,
        "category": category,
        "description_zh": description_zh,
        "description_en": description_en,
        "references": references,
        "other_sources": "",
    }


# ── Phase 1: URL collection ───────────────────────────────────────────────────

def _load_existing_csv() -> tuple[list[str], set[str]]:
    """Return (all_rows_as_list, set_of_known_ids) from existing CSV.

    known_ids uses the bare numeric string without leading zeros, so both
    '00001' and '0000001' map to their integer string for dedup.
    """
    if not _EXISTING_CSV.exists():
        print(f"WARNING: {_EXISTING_CSV} not found.")
        return [], set()
    rows = []
    known_ids: set[str] = set()
    _id_re = re.compile(r'/search-result/([^/]+)/')
    with open(_EXISTING_CSV, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            url = row.get("url", "").strip()
            m = _id_re.search(url)
            if m:
                known_ids.add(m.group(1))  # keep original format for URL building
    print(f"  {len(rows)} rows in existing CSV ({len(known_ids)} with known IDs).")
    return rows, known_ids


def _generate_candidate_urls(known_ids: set[str], max_5: int, max_7: int) -> list[str]:
    """Generate candidate URLs for IDs not already in known_ids.

    Probes IDs in both the 5-char (e.g. 04583) and 7-char (e.g. 0001215) families,
    skipping IDs already known.  max_5 and max_7 are inclusive upper bounds.
    """
    base = "https://www.fgsihb.org/dictionary/search-result/{id}/?__locale=zh_TW"
    candidates = []
    # 5-char family: zero-padded to 5 digits
    for n in range(1, max_5 + 1):
        id_str = f"{n:05d}"
        if id_str not in known_ids:
            candidates.append(base.format(id=id_str))
    # 7-char family: zero-padded to 7 digits
    for n in range(1, max_7 + 1):
        id_str = f"{n:07d}"
        if id_str not in known_ids:
            candidates.append(base.format(id=id_str))
    return candidates


def _discover_urls_via_playwright() -> list[str]:
    """Paginate the JS-rendered listing page to discover entry URLs."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  playwright not installed — skipping discovery.")
        return []

    found: set[str] = set()
    print("  Launching Playwright for listing discovery...")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page_num = 1
        while True:
            listing_url = f"{_LISTING_URL}&page={page_num}" if page_num > 1 else _LISTING_URL
            print(f"    Listing page {page_num}: {listing_url}")
            page.goto(listing_url, wait_until="networkidle", timeout=30000)
            html = page.content()
            soup = BeautifulSoup(html, "html.parser")
            new_urls = set(
                a["href"] if a["href"].startswith("http") else f"https://www.fgsihb.org{a['href']}"
                for a in soup.find_all("a", href=_ENTRY_URL_RE)
                if a.get("href")
            )
            before = len(found)
            found.update(new_urls)
            if len(found) == before:
                print(f"    No new URLs on page {page_num} — done.")
                break
            print(f"    +{len(found) - before} URLs (total {len(found)})")
            page_num += 1
            time.sleep(1.0)
        browser.close()
    return list(found)


# ── Phase 2: Entry scraping ───────────────────────────────────────────────────

def _scrape_entries(
    urls: list[str],
    cache: dict,
    refresh: bool,
) -> dict:
    """Fetch and parse each URL; skip cached ones unless --refresh.

    For enumeration candidates (IDs not in existing CSV), a 404 or empty parse
    is cached as None so we don't re-probe the same dead ID on the next run.
    """
    to_scrape = [u for u in urls if refresh or u not in cache]
    already = len(urls) - len(to_scrape)
    print(f"\n{len(urls)} candidate URLs.")
    print(f"  {already} already probed (cached) — skipping.")
    print(f"  {len(to_scrape)} to probe.\n")

    if not to_scrape:
        return cache

    session = requests.Session()
    errors: list[str] = []

    for i, url in enumerate(to_scrape, 1):
        print(f"[{i}/{len(to_scrape)}] {url}")
        html = _fetch(session, url)
        if html is None:
            print("  ✗  Failed to fetch")
            errors.append(url)
            continue
        entry = _parse_entry(html, url)
        if not entry:
            print("  ✗  Could not parse entry structure")
            errors.append(url)
            continue
        if not entry:
            # Dead ID — cache as None so we skip it next run
            cache[url] = None
        else:
            cache[url] = entry
        term = entry.get("chineseTerm", "?") if entry else "—"
        en   = (entry.get("englishTitle", "?")[:50] if entry else "(no entry)")
        dzen = "✓" if entry and entry.get("description_en") else ("·" if entry else "✗")
        print(f"  {dzen}  {term}  /  {en}")
        _save_cache(cache)

        if i < len(to_scrape):
            time.sleep(_PAUSE)

    if errors:
        print(f"\n  {len(errors)} error(s):")
        for u in errors:
            print(f"    {u}")

    return cache


# ── Output CSV ────────────────────────────────────────────────────────────────

def _write_csv(existing_rows: list[dict], new_entries: list[dict]) -> None:
    """Merge existing CSV rows with newly discovered entries and write output."""
    _OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    # Build a URL-keyed index of existing rows for dedup
    existing_by_url: dict[str, dict] = {}
    for r in existing_rows:
        url = r.get("url", "").strip()
        if url:
            existing_by_url[url] = r

    added = 0
    for entry in new_entries:
        url = entry.get("url", "").strip()
        if url and url not in existing_by_url:
            existing_by_url[url] = entry
            added += 1

    all_entries = list(existing_by_url.values())
    with open(_OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for entry in all_entries:
            writer.writerow({k: entry.get(k, "") for k in _FIELDNAMES})
    print(f"\n✓  {len(existing_rows)} existing + {added} new = {len(all_entries)} total → {_OUTPUT_CSV}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find and scrape FGS glossary entries missing from the existing CSV."
    )
    parser.add_argument("--refresh",  action="store_true", help="Ignore probe cache; re-check all candidate IDs.")
    parser.add_argument("--url",      metavar="URL",       help="Scrape a single specific URL.")
    parser.add_argument("--discover", action="store_true", help="Also paginate JS listing via Playwright.")
    parser.add_argument("--probe",    metavar="URL",       help="Parse one URL and print fields, then exit.")
    parser.add_argument("--max-5",    type=int, default=9999,  metavar="N", dest="max5",
                        help="Upper bound for 5-char IDs to probe (default 9999).")
    parser.add_argument("--max-7",    type=int, default=5000,  metavar="N", dest="max7",
                        help="Upper bound for 7-char IDs to probe (default 5000).")
    args = parser.parse_args()

    # ── Probe mode ────────────────────────────────────────────────────────────
    if args.probe:
        session = requests.Session()
        html = _fetch(session, args.probe)
        if not html:
            print("Failed to fetch.")
            sys.exit(1)
        entry = _parse_entry(html, args.probe)
        for k, v in entry.items():
            print(f"{k}: {v[:200] if v else '(empty)'}")
        return

    # ── Load existing data ────────────────────────────────────────────────────
    print("Loading existing CSV...")
    existing_rows, known_ids = _load_existing_csv()

    # ── Build candidate URL list ──────────────────────────────────────────────
    if args.url:
        candidates = [args.url]
        print(f"\nSingle-URL mode: {args.url}")
    else:
        print(f"\nGenerating candidate IDs (5-char up to {args.max5}, 7-char up to {args.max7})...")
        candidates = _generate_candidate_urls(known_ids, args.max5, args.max7)
        print(f"  {len(candidates)} candidate IDs not in existing CSV.")

        if args.discover:
            discovered = _discover_urls_via_playwright()
            extra = [u for u in discovered if _ENTRY_URL_RE.search(u) and
                     _ENTRY_URL_RE.search(u).group(0).split("/")[-2] not in known_ids]
            print(f"  Playwright discovery: {len(extra)} additional candidate(s).")
            candidates = list(dict.fromkeys(candidates + extra))  # dedup, preserve order

    # ── Scrape ────────────────────────────────────────────────────────────────
    print(f"\nProbing {len(candidates)} candidate URL(s)...")
    cache = {} if args.refresh else _load_cache()
    cache = _scrape_entries(candidates, cache, refresh=args.refresh)

    # ── Collect valid new entries ─────────────────────────────────────────────
    new_entries = [v for v in cache.values() if v is not None and v.get("chineseTerm")]
    print(f"\n  {len(new_entries)} valid entries found among candidates.")

    # ── Write merged output ───────────────────────────────────────────────────
    _write_csv(existing_rows, new_entries)

    # Summary
    new_with_en = sum(1 for e in new_entries if e.get("description_en", "").strip())
    print(f"  New entries with description_en: {new_with_en}")


if __name__ == "__main__":
    main()
