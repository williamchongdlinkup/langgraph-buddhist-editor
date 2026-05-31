#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FGS IHB Dictionary ID-scraper (variant-aware, series discovery, parallel, resumable)
- One requests.Session per thread (thread-local) to avoid stalls
- Variant sweep: plain, 5-pad, 7-pad, and "-00001" + sibling discovery
"""

import argparse
import csv
import os
import random
import re
import sys
import time
import threading
from dataclasses import dataclass, asdict
from html import unescape
from typing import List, Optional, Tuple, Set, Iterable
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib3.util.retry import Retry

BASE = "https://www.fgsihb.org"
ROOT = BASE + "/dictionary/search-result/"
DETAIL_CANDIDATES = [
    "{n}/",          # plain
    "{n:05d}/",      # 5-digit pad
    "{n:07d}/",      # 7-digit pad (seen)
    "{n}-00001/",    # series head
]

_SERIES_LINK_RE = re.compile(r"/dictionary/search-result/(\d+)-(\d{5})/?(?:\?[^\"']*)?$")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# ---------- Cleaning helpers ----------
def normalize_newlines(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\r", "")
    s = re.sub(r"\n{3,}", "\n\n", s)
    lines = [ln.strip() for ln in s.split("\n")]
    return "\n".join([ln for ln in lines if ln != ""]).strip()

def html_to_text_preserve_breaks(html: str) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(["p","div","li","h1","h2","h3","h4","h5","h6","tr"]):
        tag.append("\n")
    for junk in soup(["script","style"]):
        junk.decompose()
    text = soup.get_text()
    text = unescape(text)
    return normalize_newlines(text)

def split_single_block_by_language(text: str):
    if not text:
        return "", ""
    zh_lines, en_lines = [], []
    for line in text.split("\n"):
        (zh_lines if _CJK_RE.search(line) else en_lines).append(line)
    zh = normalize_newlines("\n".join(zh_lines))
    en = normalize_newlines("\n".join(en_lines))
    if zh and not en: return zh, ""
    if en and not zh: return "", en
    return zh, en

# ---------- Data model ----------
@dataclass
class Record:
    id_base: int
    resolved_id: str
    url: str
    xmlUuid: str = ""
    urlPath: str = ""
    chineseTerm: str = ""
    pinyin: str = ""
    englishTitle: str = ""
    views: str = ""
    category: str = ""
    description_zh: str = ""
    description_en: str = ""
    references: str = ""
    related_terms: str = ""
    other_sources: str = ""
    description_html: str = ""  # raw block

CSV_FIELDS = [
    "id_base","resolved_id","url",
    "xmlUuid","urlPath","chineseTerm","pinyin","englishTitle","views",
    "category","description_zh","description_en","references","related_terms","other_sources",
    "description_html",
]

# ---------- Thread-local session ----------
_tls = threading.local()

def make_session(timeout: float = 20.0) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; FGS-IHB-Scraper/1.2; +https://example.org)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
    })
    # Generous pool per thread (keeps connections warm); no auto-retries (we implement our own)
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8, max_retries=Retry(total=0, connect=0, read=0, redirect=0))
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    # Store default timeout on the session
    s.request = _wrap_timeout(s.request, timeout)
    return s

def _wrap_timeout(request_func, timeout_default):
    def wrapped(method, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = timeout_default  # applies to connect+read
        return request_func(method, url, **kwargs)
    return wrapped

def get_session() -> requests.Session:
    if not hasattr(_tls, "session"):
        _tls.session = make_session(timeout=20.0)
    return _tls.session

def get_with_retries(url: str, retries: int = 2, backoff: float = 0.8, jitter: float = 0.2):
    attempt = 0
    while True:
        try:
            return get_session().get(url, allow_redirects=True)
        except requests.RequestException:
            attempt += 1
            if attempt > retries:
                raise
            time.sleep(backoff * attempt + random.uniform(0, jitter))

# ---------- Parsers ----------
def _extract_base_int_from_segment(seg: str) -> int:
    if "-" in seg:
        seg = seg.split("-")[0]
    seg = seg.lstrip("0")
    return int(seg) if seg else 0

def parse_detail_html(url: str, html: str) -> Optional[Record]:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".dictionary_detail-content")
    if not root:
        return None

    path = urlparse(url).path.rstrip("/")
    resolved_id = path.split("/")[-1]
    id_base = _extract_base_int_from_segment(resolved_id)

    rec = Record(id_base=id_base, resolved_id=resolved_id, url=url)

    xmlUuid = root.select_one(".info .xmlUuid")
    urlPath = root.select_one(".info .urlPath")
    rec.xmlUuid = xmlUuid.get_text(strip=True) if xmlUuid else ""
    rec.urlPath = urlPath.get_text(strip=True) if urlPath else ""

    heading = root.select_one(".info .heading")
    if heading:
        em = heading.select_one("span em")
        rec.pinyin = em.get_text(strip=True) if em else ""
        span = heading.select_one("span")
        heading_text = heading.get_text(strip=True)
        span_text = span.get_text(strip=True) if span else ""
        rec.chineseTerm = heading_text.replace(span_text, "").strip(" /\u00a0")

    h_en = root.select_one(".heading.mb-4")
    rec.englishTitle = h_en.get_text(strip=True) if h_en else ""

    watch = root.select_one(".info .bookmarks .number .watch")
    rec.views = watch.get_text(strip=True) if watch else ""

    titles = root.select(".title")
    for t in titles:
        label = t.get_text(strip=True).rstrip(":：").lower()
        sib = t.find_next_sibling()
        text_el = None
        while sib:
            if "text" in (sib.get("class") or []):
                text_el = sib
                break
            sib = sib.find_next_sibling()
        if not text_el:
            continue

        if label == "category":
            rec.category = text_el.get_text(strip=True)
        elif label == "description":
            rec.description_html = (text_el.decode_contents() or "").strip()
            cols = text_el.select(".row .col-md-6")
            if cols:
                zh_html = cols[0].decode_contents() if len(cols) >= 1 else ""
                en_html = cols[1].decode_contents() if len(cols) >= 2 else ""
                rec.description_zh = html_to_text_preserve_breaks(zh_html)
                rec.description_en = html_to_text_preserve_breaks(en_html)
            else:
                block_clean = html_to_text_preserve_breaks(rec.description_html)
                zh_guess, en_guess = split_single_block_by_language(block_clean)
                rec.description_zh = zh_guess
                rec.description_en = en_guess
        elif label in ("references", "reference"):
            rec.references = text_el.get_text(strip=True)
        elif label in ("related terms", "related term"):
            rec.related_terms = text_el.get_text(strip=True)
        elif label in ("other sources", "other source"):
            rec.other_sources = text_el.get_text(strip=True)

    return rec

def discover_series_links(html: str) -> Iterable[str]:
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href:
            continue
        m = _SERIES_LINK_RE.search(href)
        if m:
            url = urljoin(BASE, m.group(0))
            if not url.endswith("/"):
                url += "/"
            yield url

# ---------- CSV I/O ----------
def ensure_csv(file_path: str):
    if not os.path.exists(file_path):
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

def read_seen_urls(file_path: str) -> Set[str]:
    seen = set()
    if not os.path.exists(file_path):
        return seen
    with open(file_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            u = (row.get("url") or "").strip()
            if u:
                seen.add(u)
    return seen

def append_batch(file_path: str, records: List[Record]):
    if not records:
        return
    with open(file_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        for rec in records:
            w.writerow(asdict(rec))

# ---------- Workers ----------
def fetch_variants_for_base(n: int, jitter: float = 0.0) -> Tuple[List[str], List[Record]]:
    """
    Probe *all* variants for base n and return:
      - new_series: list of discovered series URLs to enqueue
      - records: parsed records for every successful variant (200)
    We do not dedupe here; the main thread dedupes by canonical URL (seen_urls).
    """
    if jitter:
        time.sleep(random.uniform(0, jitter))

    new_series: List[str] = []
    records: List[Record] = []

    for tmpl in DETAIL_CANDIDATES:
        url = ROOT + tmpl.format(n=n)
        try:
            resp = get_with_retries(url, retries=2, backoff=0.6, jitter=jitter)
        except Exception:
            continue

        if resp.status_code != 200:
            # ignore 404/other statuses; keep trying other variants
            continue

        # Parse this variant
        rec = parse_detail_html(resp.url, resp.text)
        if rec:
            records.append(rec)

        # Collect series siblings (if any)
        for s_url in discover_series_links(resp.text):
            new_series.append(s_url)

    # cheap local de-dupe of discovered series (main will also de-dupe)
    if new_series:
        new_series = list(dict.fromkeys(new_series))

    return new_series, records


def fetch_series_url(url: str, jitter: float = 0.0) -> Optional[Record]:
    if jitter:
        time.sleep(random.uniform(0, jitter))
    try:
        resp = get_with_retries(url, retries=2, backoff=0.6, jitter=jitter)
    except Exception:
        return None
    if resp.status_code != 200:
        return None
    return parse_detail_html(resp.url, resp.text)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=10000, help="Start base numeric ID (inclusive)")
    ap.add_argument("--end", type=int, default=19999, help="End base numeric ID (inclusive)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel threads")
    ap.add_argument("--batch", type=int, default=200, help="Batch size for CSV append")
    ap.add_argument("--output", type=str, default="fgsihb_all.csv", help="Output CSV path")
    ap.add_argument("--resume", action="store_true", help="Skip URLs already in output CSV")
    ap.add_argument("--jitter", type=float, default=0.05, help="Random per-request sleep up to this many seconds")
    args = ap.parse_args()

    ensure_csv(args.output)
    seen_urls = read_seen_urls(args.output) if args.resume else set()

    total_bases = max(0, args.end - args.start + 1)
    print(f"=== FGS IHB ID-scrape (variant & series aware) ===", flush=True)
    print(f"Bases: {args.start:05d}..{args.end:05d} ({total_bases:,})", flush=True)
    print(f"Workers: {args.workers}, Batch: {args.batch}, Jitter: {args.jitter}", flush=True)
    if seen_urls:
        print(f"Resuming with {len(seen_urls):,} URLs already in CSV", flush=True)

    bases = list(range(args.start, args.end + 1))
    series_queue: List[str] = []

    batch: List[Record] = []
    processed_bases = 0
    processed_series = 0
    found = 0
    last_heartbeat = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        base_futs = {ex.submit(fetch_variants_for_base, n, args.jitter): n for n in bases}

        for fut in as_completed(base_futs):
            processed_bases += 1
            try:
                new_series, recs = fut.result()
            except Exception as e:
                new_series, recs = [], []

            for rec in recs:
                if rec and rec.url not in seen_urls:
                    batch.append(rec)
                    seen_urls.add(rec.url)
                    found += 1

            for url in new_series:
                if url not in seen_urls:
                    series_queue.append(url)

            # Heartbeat every 25 bases or 10s, whichever comes first
            now = time.time()
            if (processed_bases % 25 == 0) or (now - last_heartbeat > 10):
                sys.stdout.write(f"\rBases {processed_bases:,}/{total_bases:,} | Series queued {len(series_queue):,} | Saved {found:,}…")
                sys.stdout.flush()
                last_heartbeat = now

            if len(batch) >= args.batch:
                append_batch(args.output, batch)
                batch.clear()

        # Drain series queue
        series_queue = list(dict.fromkeys(series_queue))
        series_futs = {ex.submit(fetch_series_url, url, args.jitter): url for url in series_queue}
        for fut in as_completed(series_futs):
            processed_series += 1
            try:
                rec = fut.result()
            except Exception:
                rec = None

            if rec and rec.url not in seen_urls:
                batch.append(rec)
                seen_urls.add(rec.url)
                found += 1

            if (processed_series % 50 == 0) or (time.time() - last_heartbeat > 10):
                sys.stdout.write(f"\rBases {processed_bases:,}/{total_bases:,} | Series done {processed_series:,}/{len(series_queue):,} | Saved {found:,}…")
                sys.stdout.flush()
                last_heartbeat = time.time()

            if len(batch) >= args.batch:
                append_batch(args.output, batch)
                batch.clear()

    append_batch(args.output, batch)
    print(f"\n✅ Done. Bases {processed_bases:,}, series {processed_series:,}. Saved {found:,}. Output: {args.output}", flush=True)

if __name__ == "__main__":
    main()
