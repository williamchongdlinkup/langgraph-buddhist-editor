"""Build style-corpus pairs for Doc 6 (Chapter One, Section Three).

Google Doc (English): 1KYWyxhRgUQVtU-zX4BpTachaf5k--ccOM2oKZaQF4hk
Source articles (Chinese):
  artcle24306 = 引言 (Section intro, page 220)
  artcle24092 = 一、善巧方便的智慧──般若智慧與善巧方便不一不二
  artcle24093 = 二、圓融的智慧──星雲大師通達無礙的智慧特色
  artcle24094 = 三、人間淨土的智慧──現實即是淨土

Run from project root:
    python scripts/add_corpus_doc6.py
"""

import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build
from playwright.sync_api import sync_playwright

load_dotenv()

DOC_ID = "1KYWyxhRgUQVtU-zX4BpTachaf5k--ccOM2oKZaQF4hk"
CORPUS_PATH = "translation_style_pairs.json"

SECTIONS = [
    ("artcle24306", "https://books.masterhsingyun.org/ArticleDetail/artcle24306",
     "Section Three", "Non-Duality of Prajñā"),
    ("artcle24092", "https://books.masterhsingyun.org/ArticleDetail/artcle24092",
     "Non-Duality of Prajñā", "Wisdom of Perfect Harmony"),
    ("artcle24093", "https://books.masterhsingyun.org/ArticleDetail/artcle24093",
     "Wisdom of Perfect Harmony", "Wisdom of the Humanistic Pure Land"),
    ("artcle24094", "https://books.masterhsingyun.org/ArticleDetail/artcle24094",
     "Wisdom of the Humanistic Pure Land", None),
]

SCOPES = ["https://www.googleapis.com/auth/documents.readonly"]
_SKIP_RE = re.compile(r"^（[一二三四五六七八九十百千]+）|^【.*】$")


def _get_service():
    creds = service_account.Credentials.from_service_account_file(
        os.getenv("GOOGLE_CREDENTIALS_PATH"), scopes=SCOPES)
    return build("docs", "v1", credentials=creds)


def _fetch_doc_segments(doc_id):
    doc = _get_service().documents().get(documentId=doc_id).execute()
    paras = []
    for el in doc.get("body", {}).get("content", []):
        if "paragraph" not in el: continue
        text = "".join(
            pe["textRun"]["content"] for pe in el["paragraph"].get("elements", [])
            if "textRun" in pe
        ).replace("\x0b", " ").strip()
        if not text: continue
        style = el["paragraph"].get("paragraphStyle", {}).get("namedStyleType", "NORMAL_TEXT")
        paras.append((style, text))

    starts = {}
    for i, (style, text) in enumerate(paras):
        if "HEADING" in style or style == "TITLE":
            for src, url, start_kw, stop_kw in SECTIONS:
                if start_kw.lower() in text.lower() and start_kw not in starts:
                    starts[start_kw] = i

    segments = {}
    for src, url, start_kw, stop_kw in SECTIONS:
        if start_kw not in starts:
            print(f"  WARNING: '{start_kw}' not found"); segments[src] = []; continue
        s = starts[start_kw]
        e = len(paras)
        if stop_kw:
            for i, (style, text) in enumerate(paras[s+1:], start=s+1):
                if ("HEADING" in style or style == "TITLE") and stop_kw.lower() in text.lower():
                    e = i; break
        content = [text for style, text in paras[s+1:e]
                   if style == "NORMAL_TEXT"
                   and sum(1 for c in text if "一"<=c<="鿿")/max(len(text),1) <= 0.15
                   and len(text) >= 20]
        segments[src] = content
        print(f"  EN '{start_kw[:45]}': {len(content)} paragraphs")
    return segments


def _extract_zh(url):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=60000)
        html = page.content(); browser.close()
    soup = BeautifulSoup(html, "html.parser")
    div = soup.find("div", class_="txtContent")
    if not div: return []
    result = []
    for line in div.get_text(separator="\n").split("\n"):
        line = re.sub(r"\*\d{1,3}", "", line).strip()
        if len(line) < 15 or _SKIP_RE.match(line): continue
        cjk = sum(1 for c in line if "一"<=c<="鿿")
        if cjk / len(line) >= 0.4: result.append(line)
    return list(dict.fromkeys(result))


def main():
    print(f"Segmenting {DOC_ID}...")
    segs = _fetch_doc_segments(DOC_ID)
    print()

    new_pairs = []
    for src, url, start_kw, _ in SECTIONS:
        print(f"{src}...")
        zh = _extract_zh(url); en = segs.get(src, [])
        n = min(len(zh), len(en))
        print(f"  ZH {len(zh)} / EN {len(en)} → pairing {n}")
        if n > 0:
            for i in range(min(2, n)):
                print(f"  [{i}] ZH: {zh[i][:65]!r}")
                print(f"       EN: {en[i][:65]!r}")
        new_pairs += [{"zh": zh[i], "en": en[i], "source": src} for i in range(n)]
        print(f"  → {n} added\n")

    existing = json.load(open(CORPUS_PATH, encoding="utf-8"))
    srcs = {s for s,_,_,_ in SECTIONS}
    existing = [p for p in existing if p.get("source") not in srcs]
    existing += new_pairs
    json.dump(existing, open(CORPUS_PATH,"w",encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"New pairs: {len(new_pairs)} | Corpus total: {len(existing)}")


if __name__ == "__main__":
    main()
