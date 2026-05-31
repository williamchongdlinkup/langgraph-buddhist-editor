"""Build style-corpus pairs for Doc 8 (Chapter Two — all four sections + preface + conclusion).

Google Doc: 1dIVUIinhM8T2dR6QuiXqCF04RtJe1Ha7pPdmIudsCwE
Sources (14 articles):
  artcle24099 = 前言
  Culture section: artcle24105/24106/24107
  Education section: artcle24109/24110/24111
  Charity section: artcle24112/24113/24114
  Collective Cultivation section: artcle24115/24116/24117
  artcle24104 = 結論

Run from project root:
    python scripts/add_corpus_doc8.py
"""

import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build
from playwright.sync_api import sync_playwright

load_dotenv()

DOC_ID = "1dIVUIinhM8T2dR6QuiXqCF04RtJe1Ha7pPdmIudsCwE"
CORPUS_PATH = "translation_style_pairs.json"
BASE = "https://books.masterhsingyun.org/ArticleDetail/"

SECTIONS = [
    ("artcle24099", BASE + "artcle24099",
     "Preface",                                                        "Propagating the Dharma Through Culture"),
    # Culture
    ("artcle24105", BASE + "artcle24105",
     "Ideas on Culture",                                               "Philosophical Essence of Venerable"),
    ("artcle24106", BASE + "artcle24106",
     "Philosophical Essence of Venerable",                             "Practical Implementation of Venerable Master Hsing Yun's Humanistic Buddhist Cultural"),
    ("artcle24107", BASE + "artcle24107",
     "Practical Implementation of Venerable Master Hsing Yun's Humanistic Buddhist Cultural", "Fostering Talent Through Education"),
    # Education
    ("artcle24109", BASE + "artcle24109",
     "Philosophy of Education",                                        "Core Principles of Venerable"),
    ("artcle24110", BASE + "artcle24110",
     "Core Principles of Venerable",                                   "Implementation of Venerable Master Hsing Yun's Educational Philosophy"),
    ("artcle24111", BASE + "artcle24111",
     "Implementation of Venerable Master Hsing Yun's Educational Philosophy", "Benefiting Society Through Compassion"),
    # Charity
    ("artcle24112", BASE + "artcle24112",
     "Charitable Philosophy",                                          "Conceptual Underpinnings"),
    ("artcle24113", BASE + "artcle24113",
     "Conceptual Underpinnings",                                       "Implementation of Venerable Master Hsing Yun's Philosophy of Humanistic Buddhist and Charity"),
    ("artcle24114", BASE + "artcle24114",
     "Implementation of Venerable Master Hsing Yun's Philosophy of Humanistic Buddhist and Charity", "Purifying Human Minds"),
    # Collective Cultivation
    ("artcle24115", BASE + "artcle24115",
     "Concept of Collective Cultivation",                              "Ideas Behind Venerable"),
    ("artcle24116", BASE + "artcle24116",
     "Ideas Behind Venerable",                                         "Implementation of Venerable Master Hsing Yun's Concept of Collective Practice"),
    ("artcle24117", BASE + "artcle24117",
     "Implementation of Venerable Master Hsing Yun's Concept of Collective Practice", "Conclusion"),
    # Conclusion
    ("artcle24104", BASE + "artcle24104",
     "Conclusion",                                                     None),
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

    def _norm(s: str) -> str:
        # Normalise curly apostrophes/quotes to plain ASCII before comparison
        return s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').lower()

    # Find first occurrence of each start keyword in a heading
    starts = {}
    for i, (style, text) in enumerate(paras):
        if "HEADING" in style or style == "TITLE":
            for src, url, start_kw, stop_kw in SECTIONS:
                if start_kw not in starts and _norm(start_kw) in _norm(text):
                    starts[start_kw] = i

    segments = {}
    for src, url, start_kw, stop_kw in SECTIONS:
        if start_kw not in starts:
            print(f"  WARNING: '{start_kw[:50]}' not found")
            segments[src] = []
            continue
        s = starts[start_kw]
        e = len(paras)
        if stop_kw:
            for i, (style, text) in enumerate(paras[s + 1:], start=s + 1):
                if ("HEADING" in style or style == "TITLE") and _norm(stop_kw) in _norm(text):
                    e = i
                    break
        content = [
            text for style, text in paras[s + 1: e]
            if style == "NORMAL_TEXT"
            and sum(1 for c in text if "一" <= c <= "鿿") / max(len(text), 1) <= 0.15
            and len(text) >= 20
        ]
        segments[src] = content
        print(f"  EN '{start_kw[:50]}': {len(content)} paragraphs")
    return segments


def _extract_zh(url):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=60000)
        html = page.content()
        browser.close()
    soup = BeautifulSoup(html, "html.parser")
    div = soup.find("div", class_="txtContent")
    if not div:
        return []
    result = []
    for line in div.get_text(separator="\n").split("\n"):
        line = re.sub(r"\*\d{1,3}", "", line).strip()
        if len(line) < 15 or _SKIP_RE.match(line):
            continue
        cjk = sum(1 for c in line if "一" <= c <= "鿿")
        if cjk / len(line) >= 0.4:
            result.append(line)
    return list(dict.fromkeys(result))


def main():
    print(f"Segmenting {DOC_ID}...")
    segs = _fetch_doc_segments(DOC_ID)
    print()

    new_pairs = []
    for src, url, start_kw, _ in SECTIONS:
        print(f"{src}...")
        zh = _extract_zh(url)
        en = segs.get(src, [])
        n = min(len(zh), len(en))
        mismatch = abs(len(zh) - len(en))
        flag = f" (mismatch={mismatch})" if mismatch > 5 else ""
        print(f"  ZH {len(zh)} / EN {len(en)} → pairing {n}{flag}")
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
