"""Crawl fgs.org.tw to find bilingual letters from international branches.

Three-pass crawl:
  Pass 1 — probe BrID ranges E20101–E69999 to discover valid international branches
  Pass 2 — for each valid branch, crawl its LstID=5 activity archive for bilingual candidates
  Pass 3 — fetch each candidate, verify bilingual content, store it

BrID structure: E[region][country][branch_seq]
  Region 1x = Taiwan (skipped — domestic, Chinese-only)
  Region 2x = Americas   (San Diego E20101, Toronto E20201, Paraguay E20501…)
  Region 3x = East Asia  (Japan E30101, Korea E30201, Macau E30303…)
  Region 4x = Oceania    (Nan Tien E40101…)
  Region 5x = Europe     (London E50101…)
  Region 6x = Africa     (Nan Hua E60101…)
  Region 7x+= probed opportunistically

Bilingual candidate detection (either condition):
  - Title contains "(中英文版)" or "英文" or "(English)" or "bilingual"
  - news_no matches YYYY0101XXXXXX (New Year annual letters)

Output: fgs_bilingual_corpus.json (project root)
  [{"branch_id", "branch_name", "url", "news_no", "year", "title",
    "chinese_text", "english_text"}, ...]

Usage:
    python scripts/scrape_fgs_bilingual_corpus.py                  # full run
    python scripts/scrape_fgs_bilingual_corpus.py --branches-only  # discover branches, no scrape
    python scripts/scrape_fgs_bilingual_corpus.py --delay 2.0      # seconds between requests
    python scripts/scrape_fgs_bilingual_corpus.py --regions 2 3 4  # limit to specific regions
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

_BASE = "https://www.fgs.org.tw"
_CORPUS_PATH = Path(__file__).parent.parent / "fgs_bilingual_corpus.json"
_BRANCHES_CACHE = Path(__file__).parent.parent / "fgs_branches_cache.json"

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"})
_SESSION.verify = False

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Bilingual indicators in news item titles
_BILINGUAL_TITLE_RE = re.compile(
    r"中英文|英文版|English|bilingual|雙語", re.IGNORECASE
)
# Annual letter news_no: YYYY0101XXXXXX
_NEW_YEAR_NEWS_NO_RE = re.compile(r"^\d{4}0101\d+$")

# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _get(url: str, delay: float, timeout: int = 25) -> BeautifulSoup | None:
    try:
        resp = _SESSION.get(url, timeout=timeout)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        time.sleep(delay)
        return BeautifulSoup(resp.text, "html.parser")
    except Exception as exc:
        print(f"  WARN: {url} → {exc}", file=sys.stderr)
        time.sleep(delay)
        return None


# ---------------------------------------------------------------------------
# Pass 1: branch discovery
# ---------------------------------------------------------------------------

def _is_valid_branch(soup: BeautifulSoup) -> tuple[bool, str]:
    """Return (is_valid, branch_name). Valid = has a non-empty address."""
    text = soup.get_text(" ", strip=True)
    if "查無資料" in text:
        return False, ""
    # Check for populated address field
    addr_m = re.search(r"Addr[.．：:]\s*(.{5,})", text)
    if addr_m:
        return True, ""
    # Fallback: check for phone number (international format)
    if re.search(r"Phone[：:]\s*[\d(+]", text):
        return True, ""
    return False, ""


def _branch_name(soup: BeautifulSoup) -> str:
    """Extract branch name from page — first <h1> or <h2> or title."""
    for tag in ["h1", "h2", "h3"]:
        el = soup.find(tag)
        if el:
            name = el.get_text(strip=True)
            if name and len(name) > 2:
                return name
    title = soup.find("title")
    return title.get_text(strip=True) if title else ""


def discover_branches(regions: list[int], delay: float) -> dict[str, str]:
    """Probe BrID ranges and return {brid: branch_name} for all valid branches."""
    if _BRANCHES_CACHE.exists():
        print(f"Loading branch cache from {_BRANCHES_CACHE}")
        with open(_BRANCHES_CACHE, encoding="utf-8") as f:
            cached = json.load(f)
        # Filter to requested regions
        return {
            k: v for k, v in cached.items()
            if int(k[1]) in regions
        }

    found: dict[str, str] = {}

    for region in regions:
        print(f"\n── Region {region}x ──")
        for country in range(1, 10):
            branch_seq = 1
            consecutive_misses = 0
            while branch_seq <= 20 and consecutive_misses < 3:
                brid = f"E{region}0{country}{branch_seq:02d}"
                url = f"{_BASE}/branch/?BrID={brid}"
                soup = _get(url, delay)
                if soup is None:
                    consecutive_misses += 1
                    branch_seq += 1
                    continue
                valid, _ = _is_valid_branch(soup)
                if valid:
                    name = _branch_name(soup)
                    found[brid] = name
                    print(f"  ✓ {brid}: {name}")
                    consecutive_misses = 0
                else:
                    consecutive_misses += 1
                branch_seq += 1

    print(f"\nDiscovered {len(found)} valid branches.")
    with open(_BRANCHES_CACHE, "w", encoding="utf-8") as f:
        json.dump(found, f, ensure_ascii=False, indent=2)
    return found


# ---------------------------------------------------------------------------
# Pass 2: activity archive crawl per branch
# ---------------------------------------------------------------------------

def _fetch_activity_list(brid: str, delay: float) -> list[dict]:
    """Return list of {title, news_no, date} from LstID=5 activity archive."""
    url = f"{_BASE}/branch/activity?BrID={brid}&LstID=5&ItmID=0"
    soup = _get(url, delay)
    if soup is None:
        return []

    items = []
    # Activity list items are typically in <a> tags containing a date and title
    for a in soup.find_all("a", href=True):
        href = a["href"]
        m = re.search(r"news_no=(\d+)", href)
        if not m:
            continue
        news_no = m.group(1)
        title = a.get_text(strip=True)
        # Extract date from news_no prefix
        year = news_no[:4] if len(news_no) >= 4 else ""
        items.append({"title": title, "news_no": news_no, "year": year, "url": f"{_BASE}{href}" if href.startswith("/") else href})

    # Deduplicate by news_no
    seen = set()
    unique = []
    for item in items:
        if item["news_no"] not in seen:
            seen.add(item["news_no"])
            unique.append(item)
    return unique


def _is_bilingual_candidate(item: dict) -> bool:
    """Return True if title or news_no suggests bilingual content."""
    if _BILINGUAL_TITLE_RE.search(item.get("title", "")):
        return True
    if _NEW_YEAR_NEWS_NO_RE.match(item.get("news_no", "")):
        return True
    return False


# ---------------------------------------------------------------------------
# Pass 3: bilingual verification and extraction
# ---------------------------------------------------------------------------

def _split_bilingual_blocks(soup: BeautifulSoup) -> tuple[str, str] | None:
    """Split page into (chinese_block, english_block). Returns None if not bilingual."""
    chunks: list[str] = []
    for tag in soup.find_all(["p", "div", "section", "article"]):
        if tag.find(["p", "div", "section", "article"]):
            continue
        text = tag.get_text(" ", strip=True)
        if len(text) >= 30:
            chunks.append(text)

    if not chunks:
        return None

    def _cjk_ratio(text: str) -> float:
        cjk = sum(1 for c in text if "一" <= c <= "鿿")
        return cjk / len(text) if text else 0.0

    is_cjk = [_cjk_ratio(c) > 0.25 for c in chunks]
    last_cjk = max((i for i, v in enumerate(is_cjk) if v), default=-1)
    if last_cjk == -1:
        return None
    first_latin = next((i for i in range(last_cjk + 1, len(chunks)) if not is_cjk[i]), -1)
    if first_latin == -1:
        return None

    chinese_text = " ".join(chunks[i] for i in range(last_cjk + 1) if is_cjk[i])
    english_text = " ".join(chunks[first_latin:])

    if len(chinese_text) < 100 or len(english_text) < 100:
        return None

    return chinese_text, english_text


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _load_corpus() -> list[dict]:
    if _CORPUS_PATH.exists():
        with open(_CORPUS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_corpus(corpus: list[dict]) -> None:
    with open(_CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl fgs.org.tw bilingual letters")
    parser.add_argument("--branches-only", action="store_true", help="Discover branches only, no content scrape")
    parser.add_argument("--delay", type=float, default=1.5, metavar="SECS")
    parser.add_argument("--regions", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7],
                        help="Region digits to probe (default: 2 3 4 5 6 7)")
    parser.add_argument("--refresh-branches", action="store_true", help="Re-probe branches (ignore cache)")
    args = parser.parse_args()

    if args.refresh_branches and _BRANCHES_CACHE.exists():
        _BRANCHES_CACHE.unlink()

    # Pass 1: discover branches
    branches = discover_branches(args.regions, args.delay)
    print(f"\nBranches to process: {len(branches)}")
    for brid, name in branches.items():
        print(f"  {brid}: {name}")

    if args.branches_only:
        return

    # Pass 2 + 3: crawl archives and scrape bilingual content
    corpus = _load_corpus()
    scraped_urls = {entry["url"] for entry in corpus}

    total_candidates = 0
    total_bilingual = 0

    for brid, branch_name in branches.items():
        print(f"\n── {brid} {branch_name} ──")
        items = _fetch_activity_list(brid, args.delay)
        print(f"  Archive: {len(items)} item(s)")

        candidates = [it for it in items if _is_bilingual_candidate(it)]
        print(f"  Candidates: {len(candidates)}")
        total_candidates += len(candidates)

        for item in candidates:
            url = item["url"]
            if url in scraped_urls:
                print(f"  [cached] {item['news_no']}: {item['title'][:60]}")
                continue

            print(f"  Fetching: {item['news_no']}: {item['title'][:60]}")
            soup = _get(url, args.delay)
            if soup is None:
                continue

            blocks = _split_bilingual_blocks(soup)
            if blocks is None:
                print(f"    → not bilingual (single language)")
                continue

            chinese_text, english_text = blocks
            entry = {
                "branch_id": brid,
                "branch_name": branch_name,
                "url": url,
                "news_no": item["news_no"],
                "year": item["year"],
                "title": item["title"],
                "chinese_text": chinese_text,
                "english_text": english_text,
            }
            corpus.append(entry)
            scraped_urls.add(url)
            _save_corpus(corpus)
            total_bilingual += 1
            print(f"    → bilingual ✓ (zh={len(chinese_text)} en={len(english_text)} chars)")

    print(f"\nDone. Candidates checked: {total_candidates} | Bilingual found: {total_bilingual}")
    print(f"Corpus: {_CORPUS_PATH} ({len(corpus)} entries)")


if __name__ == "__main__":
    main()
