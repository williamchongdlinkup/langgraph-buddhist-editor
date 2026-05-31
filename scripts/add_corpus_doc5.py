"""Build style-corpus pairs for Doc 5 (Chapter One, Section Two).

Google Doc (English): 1VU2wyttnahFoRWsFOL4tGbN-VD9MmsXaGdXLGOSfwIk
Source articles (Chinese):
  artcle24305 = 引言 (Section intro, page 182)
  artcle24088 = 一、修行的方式──從傳統修持到「自我承擔」的生活實踐
  artcle24089 = 二、弘法的方式──從傳統的弘法方式到現代化的佛化事業
  artcle24090 = 三、傳播的方式──從地區化到全球化的佛教傳播
  artcle24091 = 四、講說的方式──契理契機的佛法新解

Run from project root:
    python scripts/add_corpus_doc5.py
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

DOC_ID = "1VU2wyttnahFoRWsFOL4tGbN-VD9MmsXaGdXLGOSfwIk"
CORPUS_PATH = "translation_style_pairs.json"

# (source_name, article_url, start_heading_keyword, stop_heading_keyword)
# For the intro section: start_kw matches the top-level HEADING_1; stop_kw = first HEADING_2
SECTIONS = [
    (
        "artcle24305",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24305",
        "Section Two",            # HEADING_1 — intro paragraphs before first HEADING_2
        "Buddhist Forms of Practice",  # stop at first HEADING_2
    ),
    (
        "artcle24088",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24088",
        "Buddhist Forms of Practice",
        "Traditional Methods of Propagating",
    ),
    (
        "artcle24089",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24089",
        "Traditional Methods of Propagating",
        "Transmission of Buddhism",
    ),
    (
        "artcle24090",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24090",
        "Transmission of Buddhism",
        "Method of Teaching",
    ),
    (
        "artcle24091",
        "https://books.masterhsingyun.org/ArticleDetail/artcle24091",
        "Method of Teaching",
        None,
    ),
]

SCOPES = ["https://www.googleapis.com/auth/documents.readonly"]
_SKIP_RE = re.compile(r"^（[一二三四五六七八九十百千]+）|^【.*】$")


def _get_docs_service():
    creds_path = os.getenv("GOOGLE_CREDENTIALS_PATH")
    creds = service_account.Credentials.from_service_account_file(creds_path, scopes=SCOPES)
    return build("docs", "v1", credentials=creds)


def _fetch_doc_segments(doc_id: str) -> dict[str, list[str]]:
    service = _get_docs_service()
    document = service.documents().get(documentId=doc_id).execute()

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

    # Find heading index for each section keyword
    section_starts: dict[str, int] = {}
    for i, (style, text) in enumerate(paras):
        if "HEADING" in style or style == "TITLE":
            for (src, url, start_kw, stop_kw) in SECTIONS:
                if start_kw.lower() in text.lower() and start_kw not in section_starts:
                    section_starts[start_kw] = i

    segments: dict[str, list[str]] = {}
    for (src, url, start_kw, stop_kw) in SECTIONS:
        if start_kw not in section_starts:
            print(f"  WARNING: section '{start_kw}' not found")
            segments[src] = []
            continue

        start_idx = section_starts[start_kw]

        if stop_kw:
            end_idx = None
            for i, (style, text) in enumerate(paras[start_idx + 1:], start=start_idx + 1):
                if ("HEADING" in style or style == "TITLE") and stop_kw.lower() in text.lower():
                    end_idx = i
                    break
            end_idx = end_idx if end_idx is not None else len(paras)
        else:
            end_idx = len(paras)

        content = []
        for style, text in paras[start_idx + 1: end_idx]:
            if style != "NORMAL_TEXT":
                continue
            cjk_count = sum(1 for c in text if "一" <= c <= "鿿")
            if cjk_count / max(len(text), 1) > 0.15:
                continue
            if len(text) < 20:
                continue
            content.append(text)

        segments[src] = content
        print(f"  EN '{start_kw[:40]}' section: {len(content)} NORMAL_TEXT paragraphs")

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
        print(f"Processing {src}...")
        zh_paras = _extract_zh_paragraphs(url)
        en_paras = segments.get(src, [])

        print(f"  ZH: {len(zh_paras)} paragraphs")
        print(f"  EN: {len(en_paras)} paragraphs")

        n = min(len(zh_paras), len(en_paras))
        if abs(len(zh_paras) - len(en_paras)) > 5:
            print(f"  NOTE: count mismatch — pairing first {n}")
        else:
            print(f"  Pairing {n}")

        for i in range(min(3, n)):
            print(f"  [{i}] ZH: {zh_paras[i][:65]!r}…")
            print(f"       EN: {en_paras[i][:65]!r}…")

        for i in range(n):
            new_pairs.append({"zh": zh_paras[i], "en": en_paras[i], "source": src})

        print(f"  → {n} pairs added")
        print()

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
