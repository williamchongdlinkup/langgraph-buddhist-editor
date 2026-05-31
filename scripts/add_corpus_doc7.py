"""Build style-corpus pairs for Doc 7 (Chapter One, Section Four + Conclusion).

Google Doc: 1RfdDRaKl-_98eCpeayMVeCQKslo9-zULkyHRvjMHJYs
Sources:
  artcle24307 = 引言 (page 253)
  artcle24095 = 一、人間佛教就是「佛說的」
  artcle24096 = 二、「人要的」定義──合乎人性人心需要
  artcle24097 = 三、「淨化的」定義──自覺與行佛
  artcle24098 = 四、「善美的」定義──建設現世人間淨土
  artcle24084 = 結論 (page 310)

Run from project root:
    python scripts/add_corpus_doc7.py
"""

import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build
from playwright.sync_api import sync_playwright

load_dotenv()

DOC_ID = "1RfdDRaKl-_98eCpeayMVeCQKslo9-zULkyHRvjMHJYs"
CORPUS_PATH = "translation_style_pairs.json"

SECTIONS = [
    ("artcle24307", "https://books.masterhsingyun.org/ArticleDetail/artcle24307",
     "Section Four", "Humanistic Buddhism is What the Buddha Taught"),
    ("artcle24095", "https://books.masterhsingyun.org/ArticleDetail/artcle24095",
     "Humanistic Buddhism is What the Buddha Taught", "What is Essential to Humans"),
    ("artcle24096", "https://books.masterhsingyun.org/ArticleDetail/artcle24096",
     "What is Essential to Humans", "What Purifies"),
    ("artcle24097", "https://books.masterhsingyun.org/ArticleDetail/artcle24097",
     "What Purifies", "What is Virtuous and Beautiful"),
    ("artcle24098", "https://books.masterhsingyun.org/ArticleDetail/artcle24098",
     "What is Virtuous and Beautiful", "Conclusion"),
    ("artcle24084", "https://books.masterhsingyun.org/ArticleDetail/artcle24084",
     "Conclusion", None),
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
                   and sum(1 for c in text if "一"<=c<="鿿") / max(len(text), 1) <= 0.15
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
    srcs = {s for s, _, _, _ in SECTIONS}
    existing = [p for p in existing if p.get("source") not in srcs]
    existing += new_pairs
    json.dump(existing, open(CORPUS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"New pairs: {len(new_pairs)} | Corpus total: {len(existing)}")


if __name__ == "__main__":
    main()
