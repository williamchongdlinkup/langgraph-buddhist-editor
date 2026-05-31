import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

from state import Footnote, PipelineState

_CACHE_PATH = Path(__file__).parent.parent / "source_article_cache.json"


def _load_source_cache() -> dict:
    if _CACHE_PATH.exists():
        with open(_CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}

# Section/subsection headings like （一）、（二）… or annotation markers like 【附注】
_SKIP_RE = re.compile(r"^（[一二三四五六七八九十百千]+）|^【.*】$")

# Splits the 【附注】 block into individual footnote entries on *N markers
_FOOTNOTE_SPLIT_RE = re.compile(r"\*(\d{1,3})\s+")


def _fetch_html(url: str) -> str:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=30000)
        html = page.content()
        browser.close()
    return html


def _extract_text_blocks(soup: BeautifulSoup) -> list[str]:
    """Extract substantial Chinese text blocks from the source page for verification matching."""
    full_text = soup.get_text(separator="\n")
    blocks = []
    for line in full_text.split("\n"):
        line = line.strip()
        if len(line) > 15:
            cjk = sum(1 for c in line if "一" <= c <= "鿿")
            if cjk / len(line) > 0.4:
                blocks.append(line)
    return list(dict.fromkeys(blocks))  # deduplicate preserving order


def _extract_bold_quotations(soup: BeautifulSoup) -> list[str]:
    quotations: list[str] = []
    for tag in soup.find_all("b"):
        for br in tag.find_all("br"):
            br.decompose()
        text = tag.get_text(strip=True)
        if text and not _SKIP_RE.match(text):
            quotations.append(text)
    return quotations


_CROSS_REF_RE = re.compile(
    r"^(?:參閱)?同註(\d+)(?:[，,]\s*頁([\d\-–]+))?。?$"
)
# Matches "同註N。", "同註N，頁P。", "參閱同註N。" etc.


def _resolve_cross_refs(footnotes: dict[int, str]) -> dict[int, str]:
    """Replace 同註N cross-references with the content of the target footnote.

    「同註158。」        → copy footnote 158's content verbatim
    「同註165，頁138。」 → copy footnote 165's content but replace its page number with 138
    Only one level of resolution (cross-refs pointing to other cross-refs are left as-is).
    """
    resolved: dict[int, str] = {}
    for num, content in footnotes.items():
        m = _CROSS_REF_RE.match(content.strip())
        if m:
            target = int(m.group(1))
            page_override = m.group(2)
            base = footnotes.get(target, content)
            if page_override and base != content:
                base = re.sub(r"頁[\d\-–]+", f"頁{page_override}", base)
            resolved[num] = base
            print(f"  Cross-ref *{num} → *{target}" + (f" (page override: {page_override})" if page_override else ""))
        else:
            resolved[num] = content
    return resolved


def _extract_footnotes(soup: BeautifulSoup) -> dict[int, str]:
    full_text = soup.get_text()
    idx = full_text.find("附注】")
    if idx < 0:
        return {}

    footnote_block = full_text[idx + len("附注】"):]
    # Cut off at page navigation text (not blank lines — footnotes can be separated by them)
    cutoff = re.search(r"上一則|下一則|回上層", footnote_block)
    if cutoff:
        footnote_block = footnote_block[: cutoff.start()]

    # Split on *N markers and build dict
    parts = _FOOTNOTE_SPLIT_RE.split(footnote_block.strip())
    result: dict[int, str] = {}
    # parts[0] is pre-first-marker text (usually empty), then pairs of (number, content)
    i = 1
    while i + 1 < len(parts):
        ref_num = int(parts[i])
        content = parts[i + 1].strip()
        if content:
            result[ref_num] = content
        i += 2
    return _resolve_cross_refs(result)


def source_scraping(state: PipelineState) -> dict:
    urls = state.get("source_urls", [])
    if not urls:
        return {"source_quotations": []}

    cache = _load_source_cache()
    cache_misses = [url for url in urls if url not in cache]
    if cache_misses:
        print(f"  {len(cache_misses)} URL(s) not in cache — fetching live…")
    else:
        print(f"  All {len(urls)} URL(s) served from cache.")

    all_quotations: list[str] = []
    all_source_footnotes: dict[int, str] = {}
    all_text_blocks: list[str] = []

    for url in urls:
        if url in cache:
            entry = cache[url]
            all_quotations.extend(entry["bold_quotations"])
            # JSON stores footnote keys as strings — convert back to int
            all_source_footnotes.update({int(k): v for k, v in entry["footnotes"].items()})
            all_text_blocks.extend(entry["text_blocks"])
        else:
            try:
                html = _fetch_html(url)
                soup = BeautifulSoup(html, "html.parser")
                all_quotations.extend(_extract_bold_quotations(soup))
                all_source_footnotes.update(_extract_footnotes(soup))
                all_text_blocks.extend(_extract_text_blocks(soup))
            except Exception as e:
                print(f"  Warning: could not scrape {url}: {e}")

    print(f"\nSource scraping: {len(all_quotations)} block quotation(s) extracted from {len(urls)} URL(s).")
    for q in all_quotations:
        preview = q[:60] + "…" if len(q) > 60 else q
        print(f"  · {preview}")

    # Enrich footnotes already in state with bibliographic info from source
    current_footnotes = state.get("footnotes", [])
    enriched: list[Footnote] = []
    matched = 0
    for fn in current_footnotes:
        info = all_source_footnotes.get(fn.reference_number, fn.bibliographic_info)
        enriched.append(Footnote(
            reference_number=fn.reference_number,
            bibliographic_info=info,
            source_type=fn.source_type,
        ))
        if info:
            matched += 1

    if current_footnotes:
        print(f"\nFootnote enrichment: {matched}/{len(current_footnotes)} footnote(s) resolved from source URL(s).")

    return {
        "source_quotations": all_quotations,
        "source_text_blocks": list(dict.fromkeys(all_text_blocks)),
        "footnotes": enriched,
    }
