"""Scrape the FGSITC Buddhist glossary into a structured local index.

Source: https://www.fgsitc.org/glossary
Content: Single alphabetical page, entries in the format:
  **term**. Chinese: 中文字 *pinyin*. Skt. *Sanskrit*. Definition paragraph(s).

Output: fgsitc_glossary.json (project root)
  List of entries, each:
  {
    "english_term": "abhidharma",
    "chinese": "阿毘曇",
    "pinyin": "obitan",
    "sanskrit": "...",    (if present)
    "definition": "...",
    "url": "https://www.fgsitc.org/glossary#abhidharma"
  }

Usage:
    python scripts/scrape_fgsitc_glossary.py
    python scripts/scrape_fgsitc_glossary.py --refresh
"""

import argparse
import json
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup

sys.stdout.reconfigure(encoding="utf-8")

_URL = "https://www.fgsitc.org/glossary"
_OUTPUT = Path(__file__).parent.parent / "fgsitc_glossary.json"

_CJK_RE = re.compile(r"[一-鿿㐀-䶿]")
_PINYIN_RE = re.compile(r"Chinese:\s*([^\*]+?)\s*\*([^*]+)\*", re.UNICODE)
_SANSKRIT_RE = re.compile(r"Skt\.\s*\*?([^\.;]+)\*?[\.;]", re.IGNORECASE)

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"}


def _fetch() -> BeautifulSoup:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    resp = requests.get(_URL, headers=_HEADERS, timeout=30, verify=False)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    return BeautifulSoup(resp.text, "html.parser")


def _extract_chinese(text: str) -> tuple[str, str]:
    """Return (chinese_chars, pinyin) from a 'Chinese: 字 *pinyin*' substring."""
    m = re.search(r"Chinese:\s*([\S\s]{1,20}?)\s+\*([^*]+)\*", text)
    if m:
        chinese = m.group(1).strip()
        pinyin = m.group(2).strip()
        return chinese, pinyin
    # Fallback: just find any CJK characters in the neighbourhood
    cjk_m = re.search(r"Chinese:\s*([一-鿿㐀-䶿\s]{1,20})", text)
    if cjk_m:
        return cjk_m.group(1).strip(), ""
    return "", ""


def parse_glossary(soup: BeautifulSoup) -> list[dict]:
    """Parse glossary entries from the page."""
    entries = []

    # The page renders entries as <p> or <li> blocks; walk all text blocks
    # and reconstruct entries by detecting the bold term pattern.
    all_text_blocks: list[str] = []
    for tag in soup.find_all(["p", "li", "div"]):
        if tag.find(["p", "li", "div"]):
            continue
        text = tag.get_text(" ", strip=True)
        if text:
            all_text_blocks.append(text)

    # Join nearby blocks that belong to the same entry
    raw_text = "\n".join(all_text_blocks)

    # Each entry starts with a bold/strong term or a term followed by a period
    # Pattern: term at start of line followed by '. Chinese:' or just definition
    # We split on lines that start with a likely term (capitalised word(s), no CJK)
    entry_re = re.compile(
        r"^([a-zA-ZāīūṃṇśṣḍṭḥĀĪŪṂṆŚṢḌṬḤ\-\s]{2,60}?)\.\s+(?=Chinese:|In |The |A |An |One |This )",
        re.MULTILINE
    )

    # Try to find bold tags first — most reliable
    bold_entries: list[tuple[str, str]] = []  # (term, rest_of_entry_text)
    for strong in soup.find_all(["strong", "b"]):
        term = strong.get_text(strip=True).rstrip(".")
        if not term or len(term) > 80 or _CJK_RE.search(term):
            continue
        # Get surrounding text (parent element)
        parent = strong.parent
        if parent:
            full = parent.get_text(" ", strip=True)
            rest = full[len(term):].lstrip(". ").strip()
            if rest and len(rest) > 10:
                bold_entries.append((term, rest))

    if bold_entries:
        for term, rest in bold_entries:
            chinese, pinyin = _extract_chinese(rest)
            # Extract Sanskrit
            skt_m = _SANSKRIT_RE.search(rest)
            sanskrit = skt_m.group(1).strip() if skt_m else ""
            # Definition: text after 'pinyin.' or after Chinese info
            defn_start = re.search(r"\*[^*]+\*\.\s*", rest)
            definition = rest[defn_start.end():].strip() if defn_start else rest
            if not definition:
                definition = rest
            entries.append({
                "english_term": term.lower().strip(),
                "english_display": term.strip(),
                "chinese": chinese,
                "pinyin": pinyin,
                "sanskrit": sanskrit,
                "definition": definition[:600],
                "url": f"{_URL}#{term.lower().replace(' ', '-')}",
            })
    else:
        # Fallback: regex-based splitting on raw text
        for m in entry_re.finditer(raw_text):
            term = m.group(1).strip()
            end = raw_text.find("\n", m.end())
            rest = raw_text[m.end(): end if end > 0 else m.end() + 400].strip()
            chinese, pinyin = _extract_chinese(rest)
            skt_m = _SANSKRIT_RE.search(rest)
            sanskrit = skt_m.group(1).strip() if skt_m else ""
            entries.append({
                "english_term": term.lower(),
                "english_display": term,
                "chinese": chinese,
                "pinyin": pinyin,
                "sanskrit": sanskrit,
                "definition": rest[:600],
                "url": f"{_URL}#{term.lower().replace(' ', '-')}",
            })

    # Deduplicate by english_term
    seen: set[str] = set()
    unique = []
    for e in entries:
        k = e["english_term"]
        if k not in seen and e["chinese"]:  # only keep entries that have Chinese
            seen.add(k)
            unique.append(e)

    return unique


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    if _OUTPUT.exists() and not args.refresh:
        print(f"Already exists: {_OUTPUT} — use --refresh to re-scrape.")
        existing = json.load(open(_OUTPUT, encoding="utf-8"))
        print(f"Entries: {len(existing)}")
        return

    print(f"Fetching {_URL} …")
    soup = _fetch()
    entries = parse_glossary(soup)
    print(f"Parsed {len(entries)} entries with Chinese characters.")

    # Sample
    for e in entries[:5]:
        print(f"  {e['english_display']!r} → {e['chinese']} ({e['pinyin']}) | {e['definition'][:60]}…")

    with open(_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {_OUTPUT}")


if __name__ == "__main__":
    main()
