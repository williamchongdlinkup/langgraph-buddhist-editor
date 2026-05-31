"""Build the foguangpedia bilingual corpus CSV.

Scrapes Chinese article text from books.masterhsingyun.org (static HTML, concurrent)
and downloads English translation PDFs from Google Drive (pdfplumber extraction).

Sources processed:
  - foguangpedia_dharma_words.csv          (1,281 rows; ~1,083 Chinese + ~272 English)
  - foguangpedia_hb_original_intents_cleanlinks.csv  (27 rows; 26 Chinese + 26 English)
  - foguangpedia_hundred_sayings.csv       (128 rows; 128 Chinese + ~50 English)
  - DharmaWordsBilingual(notProcessed).txt (69 bilingual Drive PDFs)

Skipped: foguangpedia_hsing_yun_chan_stories.csv (links to cbetaonline.dila.edu.tw,
  no English translations; different site requiring separate handling).

Output: foguangpedia/foguangpedia_corpus.csv  (same schema as 01 fgsihb_all_forAutomation.csv)

Usage:
    python scripts/build_foguangpedia_corpus.py
"""

import io
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import docx
import olefile
import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

_DIR = "foguangpedia"
_OUTPUT = os.path.join(_DIR, "foguangpedia_corpus.csv")

_HTTP_WORKERS = 10     # concurrent requests to books.masterhsingyun.org
_DRIVE_WORKERS = 5     # concurrent Drive PDF downloads
_HTTP_DELAY = 0.3      # seconds between requests per worker

_NULL_URL = "http://null"

# (csv filename, zh_link_col, en_link_col, series_name, zh_pub_col, en_pub_col)
_CSV_SOURCES = [
    (
        "foguangpedia_dharma_words.csv",
        "Chinese Title Link", "Chinese Title",
        "English Title Link", "English Title",
        "CH Publication", "EN Publication",
        "Dharma Words 星雲法語",
    ),
    (
        "foguangpedia_hb_original_intents_cleanlinks.csv",
        "Chinese Title Link", "Chinese Title",
        "English Title Link", "English Title",
        "CH Publication", "EN Publication",
        "Humanistic Buddhism: Original Intents 人間佛教佛陀本懷",
    ),
    (
        "foguangpedia_hundred_sayings.csv",
        "Chinese Title Link", "Chinese Title",
        "English Title Link", "English Title",
        "CH Publication", "EN Publication",
        "Hundred Sayings 往事百語",
    ),
]

# ── Chinese scraping (books.masterhsingyun.org) ───────────────────────────────

_PREFIX_RE = re.compile(r"^p\d+[\s　]+")
_BRACKET_RE = re.compile(r"^【.*?】\s*")


def _clean_title(raw: str) -> str:
    raw = _PREFIX_RE.sub("", raw).strip()
    raw = _BRACKET_RE.sub("", raw).strip()
    return raw


def _scrape_one(args: tuple) -> tuple[str, str, str]:
    """Fetch one article. Returns (url, title, body)."""
    url, session = args
    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        title_el = soup.find("h1") or soup.find("h2")
        title = _clean_title(title_el.get_text(strip=True)) if title_el else ""
        paras = [p.get_text(strip=True) for p in soup.find_all("p") if p.get_text(strip=True)]
        body = "\n".join(paras)
        time.sleep(_HTTP_DELAY)
        return url, title, body
    except Exception as e:
        print(f"  [scrape] ERROR {url}: {e}", file=sys.stderr)
        return url, "", ""


def scrape_articles(urls: list[str]) -> dict[str, tuple[str, str]]:
    """Scrape all URLs concurrently. Returns {url: (title, body)}."""
    valid = [u for u in urls if u and u != _NULL_URL and u.startswith("http")]
    if not valid:
        return {}

    print(f"  Scraping {len(valid)} articles from books.masterhsingyun.org…")
    results: dict[str, tuple[str, str]] = {}
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"

    with ThreadPoolExecutor(max_workers=_HTTP_WORKERS) as pool:
        futures = {pool.submit(_scrape_one, (u, session)): u for u in valid}
        done = 0
        for fut in as_completed(futures):
            url, title, body = fut.result()
            results[url] = (title, body)
            done += 1
            if done % 50 == 0 or done == len(valid):
                print(f"    {done}/{len(valid)} scraped", end="\r")
    print()
    return results


# ── Google Drive PDF extraction ───────────────────────────────────────────────

def _parse_drive_url(url: str) -> tuple[str, str] | None:
    """Return (file_id, resource_key) from a Drive URL, or None if not a Drive URL."""
    m = re.search(r"/d/([a-zA-Z0-9_-]+)", url)
    if not m:
        return None
    fid = m.group(1)
    rk_m = re.search(r"resourcekey=([^&]+)", url)
    rk = rk_m.group(1) if rk_m else ""
    return fid, rk


def _extract_doc_text(data: bytes) -> str:
    """Extract plain text from a Word .doc (OLE2) binary."""
    try:
        ole = olefile.OleFileIO(io.BytesIO(data))
        raw = ole.openstream("WordDocument").read()
        text = raw.decode("latin-1", errors="replace")
        # Collect runs of printable ASCII (English .doc files store text as Latin-1)
        runs = re.findall(r"[ -~\n\r\t]{20,}", text)
        # Word uses \r as paragraph separator; convert to \n
        parts = []
        for r in runs:
            r = r.replace("\r", "\n").strip()
            if r:
                parts.append(r)
        cleaned = "\n".join(parts)
        # Remove excess blank lines
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()
    except Exception as e:
        return ""


def _download_pdf_one(args: tuple) -> tuple[str, str]:
    """Download a single Drive file via direct HTTP. Handles PDF and .doc formats.
    Returns (original_url, text)."""
    orig_url, session = args
    parsed = _parse_drive_url(orig_url)
    if not parsed:
        return orig_url, ""
    fid, rk = parsed
    try:
        dl_url = f"https://drive.google.com/uc?export=download&id={fid}"
        if rk:
            dl_url += f"&resourcekey={rk}"
        resp = session.get(dl_url, timeout=30)
        resp.raise_for_status()
        content = resp.content
        # Detect format by magic bytes
        magic = content[:8]
        if magic[:4] == b"%PDF":
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            return orig_url, "\n".join(pages).strip()
        elif magic == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            # OLE2 compound document (.doc)
            return orig_url, _extract_doc_text(content)
        elif magic[:4] == b"PK\x03\x04":
            # ZIP-based Office format (.docx)
            doc_obj = docx.Document(io.BytesIO(content))
            paras = [p.text for p in doc_obj.paragraphs if p.text.strip()]
            return orig_url, "\n".join(paras)
        else:
            print(f"  [file] UNKNOWN format {fid}: magic={magic[:4].hex()}", file=sys.stderr)
            return orig_url, ""
    except Exception as e:
        print(f"  [file] ERROR {fid}: {e}", file=sys.stderr)
        return orig_url, ""


def download_pdfs(urls: list[str]) -> dict[str, str]:
    """Download and extract text from Drive PDF URLs. Returns {orig_url: text}."""
    valid = [u for u in urls if _parse_drive_url(u)]
    if not valid:
        return {}

    print(f"  Downloading {len(valid)} PDFs from Google Drive…")
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"
    results: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=_DRIVE_WORKERS) as pool:
        futures = {pool.submit(_download_pdf_one, (u, session)): u for u in valid}
        done = 0
        for fut in as_completed(futures):
            orig_url, text = fut.result()
            results[orig_url] = text
            done += 1
            if done % 10 == 0 or done == len(valid):
                print(f"    {done}/{len(valid)} downloaded", end="\r")
    print()
    return results


# ── Bilingual PDF splitting ───────────────────────────────────────────────────

def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    return cjk / len(text)


def split_bilingual(text: str) -> tuple[str, str]:
    """Split a bilingual text block into (chinese_text, english_text)."""
    zh_lines, en_lines = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _cjk_ratio(stripped) > 0.3:
            zh_lines.append(stripped)
        else:
            en_lines.append(stripped)
    return "\n".join(zh_lines), "\n".join(en_lines)


# ── Column helpers ────────────────────────────────────────────────────────────

def _col(row, name: str) -> str:
    """Safe column access, returns "" if column doesn't exist."""
    return str(row.get(name, "") or "").strip()


def _is_valid_url(u: str) -> bool:
    return bool(u) and u != _NULL_URL and u.startswith("http")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=== build_foguangpedia_corpus.py ===\n")

    all_rows: list[dict] = []

    # ── Process each CSV source ───────────────────────────────────────────────
    for entry in _CSV_SOURCES:
        (fname, zh_link_col, zh_title_col,
         en_link_col, en_title_col,
         zh_pub_col, en_pub_col, series) = entry

        path = os.path.join(_DIR, fname)
        if not os.path.exists(path):
            print(f"SKIP (not found): {fname}")
            continue

        df = pd.read_csv(path, dtype=str).fillna("")
        print(f"\n── {fname} ({len(df)} rows) ──")

        # Only collect rows where BOTH Chinese and English URLs are valid
        paired = df[
            df[zh_link_col].apply(_is_valid_url) &
            df[en_link_col].apply(_is_valid_url)
        ] if zh_link_col in df.columns and en_link_col in df.columns else df.iloc[0:0]
        print(f"  {len(paired)}/{len(df)} rows have both Chinese and English URLs")

        # Collect unique Chinese URLs to scrape (paired rows only)
        zh_urls = [_col(row, zh_link_col) for _, row in paired.iterrows()]
        zh_data = scrape_articles(zh_urls)

        # Collect unique English PDF URLs to download (paired rows only)
        en_urls = [_col(row, en_link_col) for _, row in paired.iterrows()]
        valid_en = [u for u in en_urls if _is_valid_url(u)]
        en_data: dict[str, str] = download_pdfs(valid_en) if valid_en else {}

        for _, row in paired.iterrows():
            zh_url = _col(row, zh_link_col)
            en_url = _col(row, en_link_col)

            # Only process rows that have BOTH a valid Chinese URL and a valid English PDF
            if not _is_valid_url(zh_url) or not _is_valid_url(en_url):
                continue

            zh_scraped_title, zh_body = zh_data.get(zh_url, ("", ""))
            en_body = en_data.get(en_url, "")

            zh_csv_title = _col(row, zh_title_col)
            en_csv_title = _col(row, en_title_col)

            # Prefer scraped title; fall back to CSV title
            ch_term = zh_scraped_title or zh_csv_title
            en_title = en_csv_title

            if not ch_term and not zh_body:
                continue  # nothing to add

            all_rows.append({
                "url": zh_url if _is_valid_url(zh_url) else "",
                "chineseTerm": ch_term,
                "englishTitle": en_title,
                "category": series,
                "description_zh": zh_body,
                "description_en": en_body,
                "references": _col(row, zh_pub_col),
                "other_sources": _col(row, en_pub_col),
            })

    # ── Process DharmaWordsBilingual.txt ──────────────────────────────────────
    bilingual_txt = os.path.join(_DIR, "DharmaWordsBilingual(notProcessed).txt")
    if os.path.exists(bilingual_txt):
        print("\n── DharmaWordsBilingual(notProcessed).txt ──")
        with open(bilingual_txt, encoding="utf-8") as f:
            bilingual_urls = [l.strip() for l in f if l.strip().startswith("http")]

        raw = download_pdfs(bilingual_urls)
        for url in bilingual_urls:
            text = raw.get(url, "")
            if not text:
                continue
            zh, en = split_bilingual(text)
            if not zh and not en:
                continue
            all_rows.append({
                "url": url,
                "chineseTerm": "",   # no title available without scraping
                "englishTitle": "",
                "category": "Dharma Words Bilingual 星雲法語（雙語）",
                "description_zh": zh,
                "description_en": en,
                "references": "",
                "other_sources": "",
            })

    # ── Write output ──────────────────────────────────────────────────────────
    if not all_rows:
        print("\nNo rows collected — nothing written.")
        return

    out_df = pd.DataFrame(all_rows, columns=[
        "url", "chineseTerm", "englishTitle", "category",
        "description_zh", "description_en", "references", "other_sources",
    ])
    out_df.to_csv(_OUTPUT, index=False, encoding="utf-8-sig")

    total = len(out_df)
    has_zh = (out_df["description_zh"].str.len() > 0).sum()
    has_en = (out_df["description_en"].str.len() > 0).sum()
    has_both = ((out_df["description_zh"].str.len() > 0) &
                (out_df["description_en"].str.len() > 0)).sum()

    print(f"\n=== Done ===")
    print(f"Rows written:      {total}")
    print(f"With Chinese text: {has_zh}")
    print(f"With English text: {has_en}")
    print(f"With both:         {has_both}")
    print(f"Output:            {_OUTPUT}")


if __name__ == "__main__":
    main()
