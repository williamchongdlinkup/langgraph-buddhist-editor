"""Build style-corpus pairs for Doc 9 (Chapter Three — monastic community).

Google Doc: 1x_3_bZRMRtnLDpfsYnpz24YmyXoxkkT4KSw0lDhzyUU
Sources (13 articles):
  artcle24118 = 前言
  Section One (過程): artcle24123/24124/24125
  Section Two (思想內涵): artcle24126/24127/24128
  Section Three (重大成就): artcle24129/24130/24131/24132/24133/24134
  artcle24122 = 結論

Run from project root:
    python scripts/add_corpus_doc9.py
"""

import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build
from playwright.sync_api import sync_playwright

load_dotenv()

DOC_ID = "1x_3_bZRMRtnLDpfsYnpz24YmyXoxkkT4KSw0lDhzyUU"
CORPUS_PATH = "translation_style_pairs.json"
BASE = "https://books.masterhsingyun.org/ArticleDetail/"

SECTIONS = [
    ("artcle24118", BASE + "artcle24118",
     "Preface",                                "Section One"),
    # Section One — Process
    ("artcle24123", BASE + "artcle24123",
     "Period of Time at Leiyin Temple",        "Period at Shoushan Temple"),
    ("artcle24124", BASE + "artcle24124",
     "Period at Shoushan Temple",              "Fo Guang Shan Period"),
    ("artcle24125", BASE + "artcle24125",
     "Fo Guang Shan Period",                   "Section Two"),
    # Section Two — Ideas
    ("artcle24126", BASE + "artcle24126",
     "Fo Guang Monastic Community",            "Cultivating the Sangha"),
    ("artcle24127", BASE + "artcle24127",
     "Cultivating the Sangha",                 "Monastic Management"),
    ("artcle24128", BASE + "artcle24128",
     "Monastic Management",                    "Section Three"),
    # Section Three — Achievements
    ("artcle24129", BASE + "artcle24129",
     "Establishing a Modern Monastic Model",   "Establishing a System"),
    ("artcle24130", BASE + "artcle24130",
     "Establishing a System",                  "Constructing a Shared Blueprint"),
    ("artcle24131", BASE + "artcle24131",
     "Constructing a Shared Blueprint",        "Emphasizing Culture and Education"),
    ("artcle24132", BASE + "artcle24132",
     "Emphasizing Culture and Education",      "Collective Cultivation Model"),
    ("artcle24133", BASE + "artcle24133",
     "Collective Cultivation Model",           "From Local to Global"),
    ("artcle24134", BASE + "artcle24134",
     "From Local to Global",                   "Conclusion"),
    # Conclusion
    ("artcle24122", BASE + "artcle24122",
     "Conclusion",                             None),
]

SCOPES = ["https://www.googleapis.com/auth/documents.readonly"]
_SKIP_RE = re.compile(r"^（[一二三四五六七八九十百千]+）|^【.*】$")


def _norm(s: str) -> str:
    import unicodedata
    # chr(39)=straight apostrophe, chr(34)=straight double-quote
    _TRANSLATE = {
        0x2018: chr(39), 0x2019: chr(39),
        0x201C: chr(34), 0x201D: chr(34),
    }
    s = s.translate(_TRANSLATE)
    # Strip combining diacritical marks (Saṅgha -> Sangha, Prajña -> Prajna)
    s = "".join(c for c in unicodedata.normalize("NFKD", s)
                if unicodedata.category(c) != "Mn")
    return s.lower()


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
                    e = i; break
        content = [
            text for style, text in paras[s + 1: e]
            if style == "NORMAL_TEXT"
            and sum(1 for c in text if "一" <= c <= "鿿") / max(len(text), 1) <= 0.15
            and len(text) >= 20
        ]
        segments[src] = content
        print(f"  EN '{start_kw[:45]}': {len(content)} paragraphs")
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
    if not div: return []
    result = []
    for line in div.get_text(separator="\n").split("\n"):
        line = re.sub(r"\*\d{1,3}", "", line).strip()
        if len(line) < 15 or _SKIP_RE.match(line): continue
        cjk = sum(1 for c in line if "一" <= c <= "鿿")
        if cjk / len(line) >= 0.4: result.append(line)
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
