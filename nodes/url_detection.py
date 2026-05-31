import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

from state import PipelineState

_CACHE_PATH = Path(__file__).parent.parent / "source_article_cache.json"


def _load_source_cache() -> dict:
    if _CACHE_PATH.exists():
        with open(_CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}

_ARTICLE_LIST = Path(__file__).parent.parent / "source_article_list.txt"
_PREFIX_RE = re.compile(r"^\d+[　 ]+")
_SKIP_TITLES = frozenset({"引言", "前言", "結論", "附錄"})
# Titles allowed in the outward walk (chapter-level bookends only).
# 引言 is a section intro — stop when encountered outside the confirmed range.
_OUTER_WALK_TITLES = frozenset({"前言", "結論", "後記", "附錄"})
_MIN_VERIFY_LEN = 30  # min chars for a paragraph to serve as confirmation evidence


def _parse_article_list() -> list[tuple[str, str]]:
    """Return ALL [(bare_title, url), ...] from source_article_list.txt, including generic titles."""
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
        pass
    return results


def _title_match_candidates(pairs, article_list: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Return [(pair_text, bare_title, url)] for every unique non-generic title match, in order."""
    seen: set[str] = set()
    matches: list[tuple[str, str, str]] = []
    for pair in pairs:
        text = pair.chinese_text
        for bare, url in article_list:
            if url in seen:
                continue
            if bare in _SKIP_TITLES or len(bare) <= 5:
                continue  # skip generics and very short titles for direct matching
            if bare in text or text in bare:
                seen.add(url)
                matches.append((text, bare, url))
    return matches


def _expand_adjacent_generics(
    confirmed_urls: list[str], article_list: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Return [(bare, url)] for generic-titled entries adjacent to confirmed articles.

    Walks outward from the range of confirmed articles in the article list,
    collecting consecutive generic-titled entries (引言, 前言, 結論, 附錄, short titles)
    before and after the matched range, and any such entries within the range.
    Stops as soon as it encounters a non-generic title.
    """
    if not confirmed_urls:
        return []

    url_to_idx = {url: i for i, (_, url) in enumerate(article_list)}
    matched_indices = sorted(
        idx for url in confirmed_urls if (idx := url_to_idx.get(url)) is not None
    )

    if not matched_indices:
        return []

    lo, hi = matched_indices[0], matched_indices[-1]
    adjacent: list[tuple[str, str]] = []
    seen_urls = set(confirmed_urls)

    def _is_any_generic(bare: str) -> bool:
        return bare in _SKIP_TITLES or len(bare) <= 5

    # Walk backwards from lo — include first chapter-level bookend found,
    # silently skip section-level generics (引言 etc.), stop at real article titles.
    for i in range(lo - 1, -1, -1):
        bare, url = article_list[i]
        if bare in _OUTER_WALK_TITLES:
            if url not in seen_urls:
                adjacent.append((bare, url))
                seen_urls.add(url)
            break  # stop after the first chapter-level bookend
        elif _is_any_generic(bare):
            continue  # skip section-level generics transparently
        else:
            break  # stop at a real (non-generic) article title

    # Walk forward from hi — same logic
    for i in range(hi + 1, len(article_list)):
        bare, url = article_list[i]
        if bare in _OUTER_WALK_TITLES:
            if url not in seen_urls:
                adjacent.append((bare, url))
                seen_urls.add(url)
            break  # stop after the first chapter-level bookend
        elif _is_any_generic(bare):
            continue  # skip section-level generics transparently
        else:
            break  # stop at a real (non-generic) article title

    # All generics within the confirmed range (引言 section intros, etc.)
    matched_set = set(matched_indices)
    for i in range(lo + 1, hi):
        if i not in matched_set:
            bare, url = article_list[i]
            if _is_any_generic(bare) and url not in seen_urls:
                adjacent.append((bare, url))
                seen_urls.add(url)

    return adjacent


def _confirm_candidates(candidates: list[tuple[str, str, str]], pairs) -> list[tuple[str, str, str]]:
    """Confirm each candidate URL by checking doc text appears on the page.

    Uses the local source_article_cache.json for cached URLs (no network call).
    Falls back to a live Playwright fetch for any URL not yet in the cache.
    """
    if not candidates:
        return []

    confirmed: list[tuple[str, str, str]] = []
    substantial = [p.chinese_text for p in pairs if len(p.chinese_text) >= _MIN_VERIFY_LEN]
    cache = _load_source_cache()

    cache_hits   = [(pt, bare, url) for pt, bare, url in candidates if url in cache]
    cache_misses = [(pt, bare, url) for pt, bare, url in candidates if url not in cache]

    print(f"\nURL detection: confirming {len(candidates)} candidate(s)…")

    # ── Cache hits — no network call ─────────────────────────────────────────
    for pair_text, bare, url in cache_hits:
        text_blocks = cache[url].get("text_blocks", [])
        # Strip *N markers — same normalisation as ingest.py applies to doc text
        clean_text = re.sub(r"\*\d{1,3}", "", "\n".join(text_blocks))
        hit = any(para in clean_text for para in substantial)
        if hit:
            confirmed.append((pair_text, bare, url))
            print(f"  ✓ Confirmed (cache): {url}")
            print(f"    Matched via: 「{bare}」")
        else:
            print(f"  ✗ Not confirmed (doc text not found in cache): {url}")

    # ── Cache misses — live Playwright fetch ──────────────────────────────────
    if cache_misses:
        print(f"  {len(cache_misses)} URL(s) not in cache — fetching live…")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for pair_text, bare, url in cache_misses:
                try:
                    page = browser.new_page()
                    page.goto(url, wait_until="networkidle", timeout=30000)
                    html = page.content()
                    page.close()
                except Exception as e:
                    print(f"  ✗ Could not fetch {url}: {e}")
                    continue
                page_text_clean = re.sub(r"\*\d{1,3}", "", BeautifulSoup(html, "html.parser").get_text())
                hit = any(para in page_text_clean for para in substantial)
                if hit:
                    confirmed.append((pair_text, bare, url))
                    print(f"  ✓ Confirmed (live): {url}")
                    print(f"    Matched via: 「{bare}」")
                else:
                    print(f"  ✗ Not confirmed (doc text not found): {url}")
            browser.close()

    return confirmed


def url_detection(state: PipelineState) -> dict:
    # Pass-through if sources were explicitly provided via --sources
    if state.get("source_urls"):
        return {}

    pairs = state.get("paragraph_pairs", [])
    if not pairs:
        return {"source_urls": []}

    article_list = _parse_article_list()
    if not article_list:
        print("\nURL detection: source_article_list.txt not found — skipping auto-detection.")
        return {"source_urls": []}

    # Step 1: title matching (skips generic titles to avoid false positives)
    candidates = _title_match_candidates(pairs, article_list)
    if not candidates:
        print("\nURL detection: no article title matched doc content — no sources detected.")
        return {"source_urls": []}

    # Step 2: Playwright confirmation of title-matched candidates
    confirmed = _confirm_candidates(candidates, pairs)
    if not confirmed:
        print("\nURL detection: no candidates confirmed after page fetch — proceeding without sources.")
        return {"source_urls": []}

    # Step 3: adjacency expansion — add generic-titled entries flanking confirmed articles
    confirmed_urls_so_far = [url for _, _, url in confirmed]
    adjacent = _expand_adjacent_generics(confirmed_urls_so_far, article_list)
    adjacent_entries = [("(adjacent to matched articles)", bare, url) for bare, url in adjacent]
    if adjacent:
        print(f"  + {len(adjacent)} adjacent preface/conclusion article(s) included:")
        for bare, url in adjacent:
            print(f"    「{bare}」 → {url}")

    all_confirmed = confirmed + adjacent_entries

    # Step 4: HITL approval
    print(f"\nAuto-detected source URL(s):\n")
    for pair_text, bare, url in all_confirmed:
        if pair_text.startswith("(adjacent"):
            print(f"  [adjacent: 「{bare}」]")
        else:
            preview = pair_text[:60] + "…" if len(pair_text) > 60 else pair_text
            print(f"  [{preview}]")
        print(f"    ✓ {url}")
    print()

    all_urls = [url for _, _, url in all_confirmed]
    print(f"  → Using {len(all_urls)} source(s).\n")
    return {"source_urls": all_urls}
