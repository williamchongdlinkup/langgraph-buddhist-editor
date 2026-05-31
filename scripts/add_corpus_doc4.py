"""Build style-corpus pairs for Doc 4 (Chapter One of 星雲大師人間佛教傳燈錄(上)).

Google Doc (English): 1rH0AHpVwctonHtivo1CU6FyPsK3MWFgzAuGyfAq-VBk
Source articles (Chinese):
  artcle24079 = 前言 (Introduction)
  artcle24085 = 一、人間佛教的佛陀觀
  artcle24086 = 二、人間佛教的教義觀
  artcle24087 = 三、平等尊重的佛性思想

Strategy: section-anchored alignment.
The English doc has clear HEADING_2 markers that correspond to the three
content articles (24085/24086/24087). NORMAL_TEXT paragraphs are extracted per
section and paired with the corresponding article's Chinese paragraphs.

Run from project root:
    python scripts/add_corpus_doc4.py
"""

import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build
from playwright.sync_api import sync_playwright

load_dotenv()

DOC_ID = "1rH0AHpVwctonHtivo1CU6FyPsK3MWFgzAuGyfAq-VBk"
CORPUS_PATH = "translation_style_pairs.json"

# Each tuple: (source_name, article_url, english_section_keyword)
# english_section_keyword is matched against HEADING text to identify the section boundary
SECTIONS = [
    (
        "artcle24079",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24079",
        "Introduction",           # HEADING_1 "Introduction"
        "Section One",            # stop at this heading
    ),
    (
        "artcle24085",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24085",
        "View of the Buddha",     # HEADING_2 "1. The Humanistic Buddhist View of the Buddha"
        "Doctrinal Perspective",  # stop at this heading
    ),
    (
        "artcle24086",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24086",
        "Doctrinal Perspective",  # HEADING_2 "2. The Doctrinal Perspective of Humanistic Buddhism"
        "Equality and Respect",   # stop at this heading
    ),
    (
        "artcle24087",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24087",
        "Equality and Respect",   # HEADING_2 "3. Equality and Respect in the Idea of Buddha-Nature"
        None,                     # goes to end of doc
    ),
]

SCOPES = ["https://www.googleapis.com/auth/documents.readonly"]
_SKIP_RE = re.compile(r"^（[一二三四五六七八九十百千]+）|^【.*】$")


def _get_docs_service():
    creds_path = os.getenv("GOOGLE_CREDENTIALS_PATH")
    creds = service_account.Credentials.from_service_account_file(
        creds_path, scopes=SCOPES
    )
    return build("docs", "v1", credentials=creds)


def _fetch_doc_segments(doc_id: str) -> dict[str, list[str]]:
    """Return {section_keyword: [english_paragraph, ...]} for all sections."""
    service = _get_docs_service()
    document = service.documents().get(documentId=doc_id).execute()

    # Collect all (style, text) pairs
    paras = []
    for element in document.get("body", {}).get("content", []):
        if "paragraph" not in element:
            continue
        runs = []
        for pe in element["paragraph"].get("elements", []):
            if "textRun" in pe:
                runs.append(pe["textRun"]["content"])
        text = "".join(runs).replace("\x0b", " ").strip()
        if not text:
            continue
        style = element["paragraph"].get("paragraphStyle", {}).get("namedStyleType", "NORMAL_TEXT")
        paras.append((style, text))

    # Segment by keyword-matched headings
    # Build list of (start_idx, stop_keyword) for each section
    section_starts: dict[str, int] = {}
    for i, (style, text) in enumerate(paras):
        if "HEADING" in style or style == "TITLE":
            for (src, url, start_kw, stop_kw) in SECTIONS:
                if start_kw.lower() in text.lower():
                    section_starts[start_kw] = i

    segments: dict[str, list[str]] = {}
    all_heading_indices = [
        i for i, (style, _) in enumerate(paras) if "HEADING" in style or style == "TITLE"
    ]

    for (src, url, start_kw, stop_kw) in SECTIONS:
        if start_kw not in section_starts:
            print(f"  WARNING: section '{start_kw}' not found in doc")
            segments[src] = []
            continue

        start_idx = section_starts[start_kw]

        # Find where this section ends
        if stop_kw:
            end_idx = None
            for i, (style, text) in enumerate(paras[start_idx + 1:], start=start_idx + 1):
                if ("HEADING" in style or style == "TITLE") and stop_kw.lower() in text.lower():
                    end_idx = i
                    break
            if end_idx is None:
                end_idx = len(paras)
        else:
            end_idx = len(paras)

        # Extract NORMAL_TEXT in this range (skip the heading itself and all sub-headings)
        content = []
        for style, text in paras[start_idx + 1: end_idx]:
            if style != "NORMAL_TEXT":
                continue
            cjk_count = sum(1 for c in text if "一" <= c <= "鿿")
            if cjk_count / max(len(text), 1) > 0.15:
                continue  # skip Chinese-heavy paragraphs
            if len(text) < 20:
                continue
            content.append(text)

        segments[src] = content
        print(f"  EN '{start_kw}' section: {len(content)} NORMAL_TEXT paragraphs")

    return segments


def _fetch_html(url: str) -> str:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=60000)
        html = page.content()
        browser.close()
    return html


def _extract_zh_paragraphs(url: str) -> list[str]:
    """Extract article body paragraphs from the txtContent div."""
    html = _fetch_html(url)
    soup = BeautifulSoup(html, "html.parser")
    body_div = soup.find("div", class_="txtContent")
    if not body_div:
        return []
    text = body_div.get_text(separator="\n")
    result = []
    for line in text.split("\n"):
        line = re.sub(r"\*\d{1,3}", "", line).strip()
        if len(line) < 15:
            continue
        if _SKIP_RE.match(line):
            continue
        cjk = sum(1 for c in line if "一" <= c <= "鿿")
        if cjk / len(line) < 0.4:
            continue
        result.append(line)
    return list(dict.fromkeys(result))


def main():
    print(f"Segmenting English doc {DOC_ID}...")
    segments = _fetch_doc_segments(DOC_ID)
    print()

    new_pairs: list[dict] = []

    for (src, url, start_kw, stop_kw) in SECTIONS:
        print(f"Processing {src} ({url.split('/')[-1]})...")
        zh_paras = _extract_zh_paragraphs(url)
        en_paras = segments.get(src, [])

        print(f"  ZH: {len(zh_paras)} paragraphs")
        print(f"  EN: {len(en_paras)} paragraphs")

        n = min(len(zh_paras), len(en_paras))
        if abs(len(zh_paras) - len(en_paras)) > 5:
            print(f"  NOTE: count mismatch ({len(zh_paras)} ZH vs {len(en_paras)} EN) — pairing first {n}")
        else:
            print(f"  Pairing {n} paragraph(s)")

        # Show first 3 pairs for inspection
        for i in range(min(3, n)):
            print(f"  Pair {i}: ZH={zh_paras[i][:60]!r}…")
            print(f"         EN={en_paras[i][:60]!r}…")

        for i in range(n):
            new_pairs.append({"zh": zh_paras[i], "en": en_paras[i], "source": src})

        print(f"  → {n} pairs added")
        print()

    # Load existing corpus, remove prior entries for these sources, append new
    existing = json.load(open(CORPUS_PATH, encoding="utf-8"))
    sources = {s for s, _, _, _ in SECTIONS}
    existing = [p for p in existing if p.get("source") not in sources]
    existing.extend(new_pairs)

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    print(f"Total new pairs: {len(new_pairs)}")
    print(f"Corpus total: {len(existing)} pairs")
    print(f"Written to {CORPUS_PATH}")


if __name__ == "__main__":
    main()
