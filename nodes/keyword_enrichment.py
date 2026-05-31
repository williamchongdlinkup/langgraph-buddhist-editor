import json
import os
import re
import time
import urllib.parse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google import genai
from rapidfuzz import fuzz, process

from state import ItalicSpan, KeywordEnrichment, PipelineState

load_dotenv()

_CSV_PATHS = [
    "01 fgsihb_all_forAutomation.csv",
    "foguangpedia/foguangpedia_corpus.csv",
    "derived_terms.csv",
]
_MODEL = "gemini-3.1-flash-lite"
_SECONDS_PER_CALL = 5
_MATCH_CUTOFF = 70
_MIN_PHRASE_LEN = 4
_MIN_DENSITY = 0.05

_PUNCT = re.compile(r"[，。！？；：]")
_QUOTE_MARKS = re.compile(r"[「」『』]")

# Matches parenthetical Sanskrit romanizations, e.g. (Avalokiteśvara-vikurvaṇa-nirdeśa).
_SANSKRIT_RE = re.compile(r'\(([^)]*[āīūṃṇśṣḍṭḥĀĪŪṂṆŚṢḌṬḤṛṝḷ][^)]*)\)')

_SKIP_CANDIDATE = re.compile(
    r"^\d{4}年\d*$"
    r"|^.{2,10}(?:表示|說道?|指出|提及|提到|談到|謂|云)$"
)

# Extracts the leading CJK phrase from description_zh for description-text matching.
_DESC_LEADING_RE = re.compile(r'^[「『""（(]?([一-鿿㐀-䶿]{4,})')

# Lower number = higher priority when candidates share the same term length.
_SOURCE_SORT_PRIORITY = {"csv_desc": 0, "csv_exact": 1, "csv_contain": 2, "nti": 3, "hbreader": 4}

_VALIDATE_PROMPT = """\
You are a specialist in Chinese Buddhist literature.

The following is a description from the FGS glossary:
{description_zh}

A term was found in a document paragraph:
{candidate}

Does this term directly correspond to a phrase or concept in the glossary description?
If yes, return exactly the matching phrase from the description.
If no correspondence exists, return exactly: NO_MATCH"""

_LLM_IDENTIFY_PROMPT = """\
You are a specialist in Chinese Buddhist literature.

Identify terms in the paragraph below that require a standardised English equivalent \
from Buddhist scholarship or Fo Guang Shan (FGS) publications. \
One term per line. Return only the terms — no explanations, no numbering.

INCLUDE:
- Technical Buddhist concepts, doctrines, and practices
- Names of Buddhist monks, nuns, and historical figures where the standard \
English rendering is not obvious transliteration
- Buddhist organisations, temples, societies, and institutions that have \
specific institutional English names
- Titles of canonical texts, sutras, and FGS publications
- FGS-specific programmes, events, and organisational terms

DO NOT INCLUDE:
- Geographic place names and administrative units (cities, districts 區, \
counties 縣, streets 路, provinces 省, neighbourhoods, etc.) — these \
translate directly without a glossary equivalent
- Generic organisational or administrative vocabulary (e.g. 組織, 網絡, \
制度, 發展, 管理) unless it is a recognised FGS institutional term
- Terms already annotated in the paragraph with ([...]) markers
- Personal names of modern secular individuals

Paragraph:
{paragraph}"""

_SANSKRIT_LOOKUP_PROMPT = """\
What is the standard Sanskrit title of the Chinese Buddhist canonical text:
  Chinese: "{chinese_term}"
  English: "{english_title}"

Search Buddhist dictionaries, Wikipedia, or academic sources for the Sanskrit title \
with full diacritics (e.g. Vajracchedikā Prajñāpāramitā Sūtra).

Return EXACTLY one line: the Sanskrit title only.
If this text has no established Sanskrit title, or is a modern periodical rather than \
a canonical scripture, return exactly: NOT_FOUND"""

_STYLE_GUIDE_PATH = "translation_style_guide.txt"

_TRANSLATE_PROMPT = """\
You are a specialist translator of Chinese Buddhist texts for Studies on Humanistic Buddhism, \
a peer-reviewed journal.

{style_guide}

---

Below is an annotated Chinese paragraph. Technical terms are followed by their \
FGS-standard English equivalents in the format ([term], [annotation], [url]).

Three annotation types:
- ([term], [english equivalent], [url]) — a conceptual term with an FGS-standard or \
corpus-verified English equivalent. Use it when it fits the register and context of the \r
sentence. Institutional role titles, organisation names, and named FGS positions (e.g. \r
board titles, committee names, named offices such as 宗長) are always binding \r
— do not substitute a more general or colloquial rendering (e.g. do not replace \r
"Chairperson of the Board of Directors" with "Head Abbot"). \r
The only exception is a theological or doctrinal gloss clearly misapplied to a \r
non-doctrinal context — in that case, exercise contextual judgment to preserve the \r
core meaning, but note the discrepancy in your ANALYSIS.
- ([term], [publication title: Title], [url]) — the Chinese is citing a published work \
by that title; treat the English as the official publication title and decide whether \
to render it as a title citation or a conceptual reference based on context.
- ([term], [english equivalent — ref. only], [url]) — a Buddhist reference term from \
NTI Reader. The English is a general dictionary gloss, not a term standardised by FGS. \
Use it as background context only: prefer the FGS/corpus rendering if one is available \
elsewhere in the paragraph, and exercise independent judgment about the most appropriate \
English rendering for this context.

When an annotation lists multiple alternatives separated by " | ", e.g. \
([term], [primary rendering], [url1] | [alternative — ref. only], [url2]): \
the first option is the primary (preferred) source; subsequent alternatives are \
lower-priority. Choose the rendering that best fits the institutional or doctrinal \
context of the sentence — prefer the primary unless an alternative is clearly more \
appropriate for the specific usage.
{quoted_phrases}
Annotated paragraph:
{annotated}

Original Chinese (for reference):
{original}

Existing English draft (for Sanskrit parentheticals only):
{english_draft}

If the English draft contains a Sanskrit equivalent in parentheses immediately after \
a publication title — e.g., "Title (Sanskrit-term)" — reproduce that parenthetical \
in the same position in your translation. Do not otherwise copy or follow the English draft.

Chinese 「」 brackets serve two distinct roles: (1) direct speech or cited text — \
retain English quotation marks; (2) named entities such as organizations, programs, \
or events — drop the quotation marks entirely and treat the name as a proper noun \
with no surrounding punctuation.

Before translating, briefly map the sentence structure of each sentence in the paragraph:
ANALYSIS: [For each complex sentence: (a) role of each clause — contextual frame / \
core thesis / climax; (b) connective logic — e.g. 不僅...同時... = not-only/but-also \
with emphasis on second half, 從...到... = scope-setting frame (subordinate, not main clause), \
雖然...但是... = concessive, 既...也... = both/and, 因此/從而 = result; \
(c) recommended English sentence count and which clause should be the main clause; \
(d) if a contextual frame is subordinated mid-sentence, use commas — NEVER em-dashes; \
(e) flag any adverbial modifiers that add meaningful semantic nuance — degree, duration, \
permanence, frequency — and confirm they are preserved in the translation (e.g. 長駐: \
長 signals permanence beyond mere residence); \
(f) if a named set or list appears mid-sentence, plan to introduce it with a colon and \
attach any concluding clause with a comma — NEVER bracket the list with em-dashes]

Then produce the translation:
Check: confirm your translation contains zero em-dashes (—). If you find one, replace it with a comma, colon, or restructured sentence before outputting.
{fn_instruction}\
TRANSLATION: [fluent English following the style guide above]

Return only these two labelled blocks — no other text.\
"""

_NO_MATCH = "NO_MATCH"
_quota_exhausted: bool = False


def _is_quota_error(err_str: str) -> bool:
    return "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower()

_WEB_KNOWN_PROMPT = """\
You are a specialist in Chinese Buddhist literature and Fo Guang Shan (FGS) publications.

Term: {term}
Paragraph context: {context}

What is the English equivalent for this Chinese term as it appears in Fo Guang Shan \
official publications or peer-reviewed academic Buddhist studies journals?

Only respond with KNOWN if you have specifically encountered this term in FGS publications \
or academic Buddhist scholarship — not merely a plausible translation.

If you have seen this term in FGS publications or academic Buddhist scholarship, respond with:
KNOWN: [english equivalent as used in those sources]

If you have not specifically encountered this term in those sources, respond with:
UNKNOWN: [one or two English words that the correct translation would most likely contain]

Respond with exactly one line in that format — no explanation."""


def _load_style_guide() -> str:
    try:
        with open(_STYLE_GUIDE_PATH, encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return "(style guide not found)"


def _init_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise ValueError("GEMINI_API_KEY is not set in .env")
    return genai.Client(api_key=api_key)


def _strip_pinyin(text: str) -> str:
    lines = text.split("\n")
    chinese_lines = [l for l in lines if re.search(r"[一-鿿]", l)]
    stripped = [re.sub(r"^\d+\.\s*", "", l).strip() for l in chinese_lines]
    return " ".join(stripped)


def _candidate_phrases(text: str) -> list[str]:
    """Generate candidate phrases from paragraph text for fuzzy matching."""
    seen: set[str] = set()
    result: list[str] = []

    def add(phrase: str) -> None:
        p = _QUOTE_MARKS.sub("", phrase).strip()
        p = re.sub(r"^\d+[、．.]\s*", "", p).strip()
        if p and len(p) >= _MIN_PHRASE_LEN and p not in seen and not _SKIP_CANDIDATE.search(p):
            seen.add(p)
            result.append(p)

    add(text)
    for p in re.findall(r"『([^』]+)』", text):
        add(p)
    inner_stripped = re.sub(r"^「|」$", "", text)
    for p in re.findall(r"「([^「」]+)」", inner_stripped):
        add(p)
    for p in _PUNCT.split(_QUOTE_MARKS.sub("", text)):
        add(p)

    return result


def _load_csv() -> tuple[list[str], list[str], list[dict]]:
    df = pd.concat(
        [pd.read_csv(p, dtype=str, encoding="utf-8", encoding_errors="replace", on_bad_lines="skip").fillna("") for p in _CSV_PATHS if os.path.exists(p)],
        ignore_index=True,
    )
    descriptions = df["description_zh"].tolist()
    chinese_terms = df["chineseTerm"].tolist()
    descriptions_clean = []
    for desc, term in zip(descriptions, chinese_terms):
        clean = _strip_pinyin(desc)
        if clean and len(clean) >= _MIN_PHRASE_LEN:
            pass
        elif clean:
            combined = clean + " " + term
            clean = combined if len(combined) >= _MIN_PHRASE_LEN else ""
        else:
            clean = term if len(term) >= _MIN_PHRASE_LEN else ""
        descriptions_clean.append(clean)
    rows = df.to_dict(orient="records")
    return descriptions, descriptions_clean, rows


_NTI_PATH = "nti_buddhist_terms.txt"
_NTI_URL_BASE = "https://hbreader.org/words/{id}.html"
_HBREADER_CORPUS_PATH = "hbreader_corpus.json"
_FGSITC_PATH = "fgsitc_glossary.json"
_CJK_START_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿]")


def _load_nti_dict() -> dict[str, tuple[str, str]]:
    """Load NTI Reader buddhist_terminology.txt.

    Returns dict: traditional_chinese → (word_id, english).
    Falls back to simplified Chinese as key when traditional is \\N.
    """
    if not os.path.exists(_NTI_PATH):
        return {}
    result: dict[str, tuple[str, str]] = {}
    with open(_NTI_PATH, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            word_id = parts[0].strip()
            simplified = parts[1].strip()
            traditional = parts[2].strip()
            english = parts[4].strip()
            key = traditional if traditional and traditional != r"\N" else simplified
            if key and english and word_id:
                result[key] = (word_id, english)
    return result


def _nti_lookup(term: str, nti_dict: dict[str, tuple[str, str]]) -> tuple[str, str, str] | None:
    """Look up a Buddhist term in the NTI Reader dictionary (exact match only).

    Returns (english_for_annotation, url, source_label) or None.
    Component fallbacks are intentionally excluded: partial definitions mislead
    Gemini more than letting it use its own training knowledge or DILA's DDB gloss.
    """
    if term in nti_dict:
        word_id, english = nti_dict[term]
        return english, _NTI_URL_BASE.format(id=word_id), "NTI Reader"
    return None


_hbreader_entries: list[tuple[str, str, str]] | None = None


def _load_hbreader_entries() -> list[tuple[str, str, str]]:
    """Load hbreader corpus once and split each bilingual title into (chinese, english, url)."""
    global _hbreader_entries
    if _hbreader_entries is not None:
        return _hbreader_entries
    if not os.path.exists(_HBREADER_CORPUS_PATH):
        _hbreader_entries = []
        return _hbreader_entries
    with open(_HBREADER_CORPUS_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    entries: list[tuple[str, str, str]] = []
    for url, entry in raw.items():
        title = entry.get("title", "")
        m = _CJK_START_RE.search(title)
        if not m:
            continue
        english_part = title[: m.start()].strip()
        chinese_part = title[m.start() :].strip()
        if english_part and chinese_part:
            entries.append((chinese_part, english_part, url))
    _hbreader_entries = entries
    return entries


def _hbreader_lookup(term: str) -> tuple[str, str, str] | None:
    """Search hbreader corpus bilingual titles for a Chinese term.

    Exact match (chinese portion == term) is preferred over substring match.
    Returns (english_title, url, "HBReader") or None.
    The returned english_title is the full English side of the article title,
    used as context for Gemini to infer the specific English equivalent.
    """
    entries = _load_hbreader_entries()
    exact: tuple[str, str, str] | None = None
    substring: tuple[str, str, str] | None = None
    for chinese, english, url in entries:
        if chinese == term:
            exact = (chinese, english, url)
            break
        if substring is None and term in chinese:
            substring = (chinese, english, url)
    best = exact or substring
    if best is None:
        return None
    chinese, english, url = best
    return f"{chinese} — {english}", url, "HBReader"

_fgsitc_dict: dict[str, tuple[str, str]] | None = None


def _load_fgsitc_dict() -> dict[str, tuple[str, str]]:
    """Load FGSITC glossary once. Returns dict: chinese -> (english_display, url)."""
    global _fgsitc_dict
    if _fgsitc_dict is not None:
        return _fgsitc_dict
    if not os.path.exists(_FGSITC_PATH):
        _fgsitc_dict = {}
        return _fgsitc_dict
    with open(_FGSITC_PATH, encoding="utf-8") as f:
        entries = json.load(f)
    result: dict[str, tuple[str, str]] = {}
    for e in entries:
        zh = e.get("chinese", "").strip()
        en = e.get("english_display", "").strip()
        url = e.get("url", "").strip()
        if zh and en and zh not in result:
            result[zh] = (en, url)
    _fgsitc_dict = result
    return result


def _fgsitc_lookup(term: str) -> tuple[str, str, str] | None:
    """Exact Chinese match against FGSITC glossary. Returns (english, url, label) or None."""
    d = _load_fgsitc_dict()
    hit = d.get(term)
    if hit:
        english, url = hit
        return english, url, "FGSITC"
    return None

_FGS_BILINGUAL_DOMAINS = frozenset({"fgs.org.tw"})

_FGS_BILINGUAL_PROMPT = """\
You are a specialist in Chinese Buddhist literature and Fo Guang Shan (FGS) publications.

A bilingual FGS page was retrieved. The Chinese text appears first, followed by its English translation.

Target term: {term}

Chinese section (excerpt):
{chinese_text}

English section (excerpt):
{english_text}

What is the English equivalent for "{term}" as used in this FGS publication?
Return only the English term or phrase — no explanations, no extra text.
If you cannot determine the English equivalent from this page, return: NOT_FOUND"""


def _split_bilingual_blocks(soup: BeautifulSoup) -> tuple[str, str] | None:
    """Split a bilingual page into (chinese_block, english_block).

    Collects leaf-level text chunks, classifies each by CJK character ratio,
    then separates the last CJK-dominant run from the first Latin-dominant run
    that follows it.  Returns None if either section is too short to be useful.
    """
    chunks: list[str] = []
    for tag in soup.find_all(["p", "div", "section", "article"]):
        if tag.find(["p", "div", "section", "article"]):
            continue
        text = tag.get_text(" ", strip=True)
        if len(text) >= 30:
            chunks.append(text)

    if not chunks:
        return None

    def _cjk_ratio(text: str) -> float:
        cjk = sum(1 for c in text if "一" <= c <= "鿿")
        return cjk / len(text) if text else 0.0

    is_cjk = [_cjk_ratio(c) > 0.25 for c in chunks]

    last_cjk = max((i for i, v in enumerate(is_cjk) if v), default=-1)
    if last_cjk == -1:
        return None
    first_latin = next((i for i in range(last_cjk + 1, len(chunks)) if not is_cjk[i]), -1)
    if first_latin == -1:
        return None

    chinese_text = " ".join(chunks[i] for i in range(last_cjk + 1) if is_cjk[i])
    english_text = " ".join(chunks[first_latin:])

    if len(chinese_text) < 50 or len(english_text) < 50:
        return None

    return chinese_text[:3000], english_text[:3000]


def _fgs_bilingual_lookup(
    term: str,
    client: genai.Client,
    first_call: list[bool],
) -> tuple[str, str, str] | None:
    """Search fgs.org.tw for a bilingual page, then use Gemini to extract the English equivalent.

    Queries DuckDuckGo with site:fgs.org.tw, fetches the top matching page, detects
    whether it has both a Chinese and English section, and passes both to Gemini.
    Returns (english_equivalent, url, "FGS bilingual") or None.
    """
    results = _ddg_text(f'site:fgs.org.tw "{term}"', n=3)
    for result in results:
        url = result.get("href", "")
        if not any(d in url for d in _FGS_BILINGUAL_DOMAINS):
            continue
        soup = _fetch_page(url)
        if soup is None:
            continue
        blocks = _split_bilingual_blocks(soup)
        if blocks is None:
            continue
        chinese_text, english_text = blocks
        prompt = _FGS_BILINGUAL_PROMPT.format(
            term=term,
            chinese_text=chinese_text,
            english_text=english_text,
        )
        answer = _gemini(prompt, client, first_call)
        if not answer or "NOT_FOUND" in answer:
            continue
        answer = answer.strip().splitlines()[0].strip()
        if _is_valid_english_name(answer):
            return answer, url, "FGS bilingual"

    return None


_DILA_API_URL = "http://glossaries.dila.edu.tw/search.json"
_DILA_SEARCH_URL = "https://glossaries.dila.edu.tw/search?term={term}"
_BASIC_MEANING_RE = re.compile(r"Basic Meaning[:\s]+(.+?)(?:\s*$)", re.IGNORECASE)
# Matches a run of ≥2 English words (≥3 chars each) — used to detect English content in desc
_EN_WORDS_RE = re.compile(r"[A-Za-z]{3,}(?:\s+[A-Za-z]{3,})+")


def _dila_lookup(term: str) -> tuple[str, str, str] | None:
    """Look up a Buddhist term via the DILA Glossaries JSON API (dicts=all).

    Returns (text_for_annotation, url, source_label) or None.

    Resolution order for each candidate (full term then longest-prefix components):
    1. DDB entry with a parseable "Basic Meaning: ..." — returns English directly.
    2. Any entry whose desc contains a multi-word English phrase.
    3. Chinese desc from any entry — passed as context so Gemini can infer English.
    Component URLs carry a fragment so seen_urls dedup works per compound.
    """
    display_url_base = _DILA_SEARCH_URL.format(term=urllib.parse.quote(term))

    def _query(t: str) -> list[dict]:
        try:
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            r = requests.get(
                _DILA_API_URL,
                params={"term": t, "type": "match", "dicts": "all"},
                timeout=10,
                headers=_HTTP_HEADERS,
                verify=False,
            )
            return r.json() if r.status_code == 200 else []
        except Exception:
            return []

    def _resolve(entries: list[dict], candidate: str, is_component: bool) -> tuple[str, str, str] | None:
        frag = f"#{urllib.parse.quote(term)}" if is_component else ""
        url = display_url_base + frag

        # 1. DDB Basic Meaning
        for e in entries:
            if e.get("dict_name_en") == "Digital Dictionary of Buddhism":
                soup = BeautifulSoup(e.get("desc", ""), "html.parser")
                for b in soup.find_all("b"):
                    m = _BASIC_MEANING_RE.match(b.get_text(strip=True))
                    if m:
                        english = m.group(1).strip().rstrip(".")
                        label = "DILA – Digital Dictionary of Buddhism"
                        if is_component:
                            english = f"{candidate}: {english}"
                            label = f"DILA – DDB (component: {candidate})"
                        return english, url, label

        # 2. Any entry with multi-word English
        for e in entries:
            soup = BeautifulSoup(e.get("desc", ""), "html.parser")
            text = soup.get_text(" ", strip=True)
            m = _EN_WORDS_RE.search(text)
            if m and len(m.group()) > 10:
                dict_label = e.get("dict_name_en_short") or e.get("dict_name_en", "DILA")
                english = m.group()
                if is_component:
                    english = f"{candidate}: {english}"
                return english, url, f"DILA – {dict_label}"

        # 3. Chinese desc as Gemini context
        for e in entries:
            soup = BeautifulSoup(e.get("desc", ""), "html.parser")
            text = re.sub(r"參照[：:][^\s]+", "", soup.get_text(" ", strip=True)).strip()
            if text and len(text) >= 4:
                dict_label = e.get("dict_name_en_short") or e.get("dict_name_en", "DILA")
                prefix = f"{candidate}: " if is_component else ""
                return prefix + text, url, f"DILA – {dict_label}"

        return None

    _HAS_ENGLISH_RE = re.compile(r"[A-Za-z]{4,}")

    # Full-term exact query
    full_term_result = None
    entries = _query(term)
    if entries:
        full_term_result = _resolve(entries, term, is_component=False)
        # If we got a strong English result (Priority 1 or 2), return immediately.
        # If only a Chinese-only desc (Priority 3), hold it — component prefix may be better.
        if full_term_result and _HAS_ENGLISH_RE.search(full_term_result[0]):
            return full_term_result

    # Component prefix fallback (longest first, min 2 chars).
    # Also runs when full-term gave only a Chinese description.
    for length in range(len(term) - 1, 1, -1):
        prefix = term[:length]
        entries = _query(prefix)
        if entries:
            result = _resolve(entries, prefix, is_component=True)
            if result:
                return result

    # Fall back to full-term Chinese desc if no better hit found
    return full_term_result


def _gemini(prompt: str, client: genai.Client, first_call: list[bool]) -> str | None:
    global _quota_exhausted
    if _quota_exhausted:
        return None
    if not first_call[0]:
        time.sleep(_SECONDS_PER_CALL)
    first_call[0] = False
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model=_MODEL, contents=prompt)
            return resp.text.strip()
        except Exception as e:
            err_str = str(e)
            if _is_quota_error(err_str):
                _quota_exhausted = True
                print(f"\n  Gemini quota exhausted — no further Gemini calls will be made ({e}).")
                return None
            retry_match = re.search(r"retry[^0-9]*(\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
            wait = float(retry_match.group(1)) + 2 if retry_match else 30
            if attempt < 2:
                print(f"  Rate limit hit — waiting {wait:.0f}s then retrying (attempt {attempt + 1}/3)…")
                time.sleep(wait)
            else:
                print(f"  Warning: Gemini error after 3 attempts ({e}); skipping.")
                return None
    return None


_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LightTransmissionBot/1.0)"}
_HTTP_TIMEOUT = 10
_CJK_RE = re.compile(r"[一-鿿]")


def _ddg_text(query: str, n: int) -> list[dict]:
    """Execute a DuckDuckGo text search with exponential backoff on rate limits.

    Retries up to 3 times: 30s, 60s, 120s. Returns raw result dicts or [].
    """
    try:
        from duckduckgo_search.exceptions import RatelimitException
    except ImportError:
        RatelimitException = None

    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS

    for attempt in range(3):
        try:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=n))
        except Exception as e:
            is_rl = RatelimitException and isinstance(e, RatelimitException)
            if is_rl and attempt < 2:
                wait = 30 * (2 ** attempt)
                print(f"    DDG rate limit — waiting {wait}s (attempt {attempt + 1}/3)…")
                time.sleep(wait)
            elif is_rl:
                print(f"    DDG rate limit: giving up after 3 attempts.")
                return []
            else:
                print(f"    Search error: {e}")
                return []
    return []


def _search_urls(query: str, n: int = 5) -> list[tuple[str, str]]:
    """Return top N (url, title) pairs from DuckDuckGo for the query."""
    return [(r["href"], r.get("title", "")) for r in _ddg_text(query, n)]


def _search_snippets(query: str, n: int = 5) -> list[tuple[str, str, str]]:
    """Return top N (url, title, snippet) triples from DuckDuckGo for the query."""
    return [(r["href"], r.get("title", ""), r.get("body", "")) for r in _ddg_text(query, n)]


def _fetch_page(url: str) -> BeautifulSoup | None:
    """Fetch a URL and return a BeautifulSoup object, or None on failure."""
    try:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        resp = requests.get(url, timeout=_HTTP_TIMEOUT, headers=_HTTP_HEADERS, verify=False)
        if not resp.ok:
            return None
        return BeautifulSoup(resp.text, "html.parser")
    except Exception:
        return None


# ── Domain authority tiers ────────────────────────────────────────────────────

_TIER1_DOMAINS = frozenset({
    # FGS official
    "fgs.org.tw", "fgsihb.com", "foguangshan.org", "hsilai.org",
    "ibps.us", "blia.org", "fgsbmc.org.au", "fgsitc.org",
    # Academic publishers and repositories
    "jstor.org", "academia.edu", "springer.com", "brill.com",
    "degruyter.com", "oxfordscholarship.com", "hup.harvard.edu",
    "ucpress.edu", "muse.jhu.edu",
    # Buddhist studies resources
    "buddhiststudies.net", "cbeta.org", "ddbc.edu.tw",
    # Museums and archives
    "loc.gov", "nam.gov.tw",
})

_TIER2_DOMAINS = frozenset({
    "buddhistdoor.net", "dharmadrum.org", "tricycle.org",
    "lionsroar.com", "shambhalasun.com",
    "britannica.com", "encyclopedia.com", "worldhistory.org",
    "reuters.com", "bbc.com", "theguardian.com", "apnews.com",
})

_DISQUALIFIED_DOMAINS = frozenset({
    "tripadvisor.com", "trip.com", "booking.com", "expedia.com",
    "airbnb.com", "yelp.com", "lonelyplanet.com", "viator.com",
    "klook.com", "agoda.com", "wanderlog.com", "traveloka.com",
    "facebook.com", "instagram.com", "twitter.com", "x.com",
    "tiktok.com", "linkedin.com", "youtube.com", "threads.net",
    "google.com", "bing.com", "baidu.com", "yahoo.com",
    "scribd.com", "reddit.com",
})

# Title Case phrase: 2–8 capitalised words, each 2–20 chars
_TITLE_CASE_RE = re.compile(r'\b([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){1,7})\b')

# Buddhist honorific prefixes — KNOWN answers matching this pattern are accepted
# without co-occurrence verification. Gemini reliably knows monk/nun names, and
# verification structurally fails because scholarly texts use the English name
# alone after introduction rather than alongside the Chinese characters.
_HONORIFIC_RE = re.compile(
    r'^(?:Venerable(?:\s+Master)?|Most\s+Venerable|Dharma\s+(?:Master|Teacher)|'
    r'Bhikkhu(?:ni)?|Samanera|Ajahn|Roshi|Sensei|Reverend)\s+\S',
    re.IGNORECASE,
)

# Generic words stripped when extracting a discriminating seed from a failed KNOWN answer.
# "buddhist" is intentionally kept out so "Kaohsiung Buddhist" seeds correctly.
_SEED_GENERIC = frozenset({
    "the", "a", "an", "of", "and", "or", "for", "in", "at", "to",
    "buddhism", "temple", "hall", "center", "centre",
    "monastery", "pagoda", "buddha", "dharma", "venerable", "master",
    "lecture", "study", "studies", "institute", "foundation",
    "fo", "guang", "shan",
})

# Candidates ending with these geographic suffixes are noise (place names, not org/term names)
_GEO_SUFFIX_RE = re.compile(
    r'\b(Village|Town|Township|County|Province|District|Prefecture|'
    r'Peninsula|Island|Valley|Mountain|River|Lake|Bay|Sea|Ocean|'
    r'Street|Road|Avenue|Boulevard|Highway)\s*$',
    re.IGNORECASE,
)

_JUNK_NAMES = frozenset({
    "pdf", "linkedin", "facebook", "twitter", "instagram", "youtube",
    "powered by mediawiki", "wikimedia foundation", "wikimedia commons",
    "wikipedia", "english", "home", "index", "untitled", "reurl.cc",
})


def _is_valid_english_name(name: str) -> bool:
    """Return True if name looks like a legitimate English org/term name."""
    name = name.strip()
    if not name or len(name) > 120:
        return False
    if name.lower() in _JUNK_NAMES:
        return False
    if _CJK_RE.search(name):
        return False
    latin_count = sum(1 for c in name if "A" <= c.upper() <= "Z")
    if latin_count < 4:
        return False
    words = name.split()
    if len(words) < 2:
        return False
    return True


def _get_domain(url: str) -> str:
    """Extract registrable domain from a URL, stripping www."""
    try:
        netloc = urllib.parse.urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def _domain_tier(domain: str) -> int:
    """Return authority tier: 1 (FGS/academic), 2 (encyclopedic/established), 3 (general)."""
    if domain in _TIER1_DOMAINS:
        return 1
    if domain in _TIER2_DOMAINS:
        return 2
    return 3


def _verify_cooccurrence(chinese_term: str, english_name: str) -> tuple[bool, str]:
    """Search for Chinese term + English name together. Returns (confirmed, best_url).

    Requires at least one Tier 1 or Tier 2 result to confirm a KNOWN answer.
    Tier 3-only results are treated as unverified so Phase 1-4 scoring runs instead.
    """
    query = f'"{chinese_term}" "{english_name}"'
    results = _search_snippets(query, n=5)
    best_url = ""
    best_tier = 99
    for url, _title, _snippet in results:
        domain = _get_domain(url)
        if domain in _DISQUALIFIED_DOMAINS:
            continue
        tier = _domain_tier(domain)
        if tier < best_tier:
            best_tier = tier
            best_url = url
    if best_tier <= 2:
        return True, best_url
    return False, ""


def _discover_candidates(chinese_term: str, seed_words: str) -> list[str]:
    """Phase 1: Search Chinese term + seed words, extract candidate English names.

    Returns up to 5 candidate names ordered by snippet frequency.
    """
    query = f'"{chinese_term}" "{seed_words}"'
    results = _search_snippets(query, n=10)
    candidates: dict[str, int] = {}
    for url, title, snippet in results:
        domain = _get_domain(url)
        if domain in _DISQUALIFIED_DOMAINS:
            continue
        for text in (title, snippet):
            for m in _TITLE_CASE_RE.finditer(text):
                name = m.group(1).strip()
                if (
                    _is_valid_english_name(name)
                    and 4 <= len(name) <= 80
                    and not _GEO_SUFFIX_RE.search(name)
                ):
                    candidates[name] = candidates.get(name, 0) + 1
    return [name for name, _ in sorted(candidates.items(), key=lambda x: -x[1])][:5]


def _score_candidate(chinese_term: str, candidate: str) -> tuple[int, int, int, int, str]:
    """Phase 2-3: Score a candidate English name by domain authority tier.

    Returns (tier1_count, tier2_count, tier3_count, tier3_distinct_domains, best_source_url).
    Tier 3 is split into raw count and distinct-domain count so the caller can
    distinguish widespread genuine usage from incidental co-occurrence on a few
    aggregator pages.
    """
    query = f'"{chinese_term}" "{candidate}"'
    results = _search_snippets(query, n=8)
    t1, t2, t3 = 0, 0, 0
    t3_domains: set[str] = set()
    best_url = ""
    best_tier = 99
    for url, _title, _snippet in results:
        domain = _get_domain(url)
        if domain in _DISQUALIFIED_DOMAINS:
            continue
        tier = _domain_tier(domain)
        if tier == 1:
            t1 += 1
        elif tier == 2:
            t2 += 1
        else:
            t3 += 1
            t3_domains.add(domain)
        if tier < best_tier:
            best_tier = tier
            best_url = url
    return t1, t2, t3, len(t3_domains), best_url


def _web_lookup(
    term: str,
    context: str,
    client: genai.Client,
    first_call: list[bool],
) -> tuple[str, str] | None:
    """Find the authoritative English equivalent for a Chinese term via web search.

    Stage 0: Ask Gemini if it already knows the answer (KNOWN/UNKNOWN).
    If KNOWN: verify via co-occurrence search before accepting.
    If UNKNOWN or verification fails: run Phase 1-4 candidate discovery and scoring.
    Returns (english_name, source_url) or None.
    """
    prompt = _WEB_KNOWN_PROMPT.format(term=term, context=context[:300])
    raw = _gemini(prompt, client, first_call)
    if not raw:
        return None

    line = raw.strip().splitlines()[0]
    known_answer: str | None = None
    seed_words: str | None = None

    if line.upper().startswith("KNOWN:"):
        known_answer = line[6:].strip()
    elif line.upper().startswith("UNKNOWN:"):
        seed_words = line[8:].strip()
    else:
        seed_words = line.strip()

    # Stage 1: verify KNOWN answer via co-occurrence
    if known_answer:
        # Buddhist honorific names (Venerable X, Dharma Master X, etc.) are
        # accepted directly — co-occurrence checks structurally fail because
        # texts use the English name alone after first introduction.
        if _HONORIFIC_RE.match(known_answer):
            print(f"      [web] Gemini KNOWN (honorific — verification skipped): {known_answer!r}")
            return known_answer, ""

        print(f"      [web] Gemini KNOWN: {known_answer!r}")
        confirmed, source_url = _verify_cooccurrence(term, known_answer)
        if confirmed:
            print(f"      [web] verified → {source_url}")
            return known_answer, source_url
        # Extract the first two distinctive words from the KNOWN answer as seed.
        # Using the full phrase risks finding pages that use the exact (possibly wrong)
        # name; using too little (one word) is too broad. Two non-generic words
        # ("Kaohsiung Buddhist" from "Kaohsiung Buddhist Lecture Hall") is specific
        # enough to find the right entity without presupposing the correct name.
        distinctive = [
            w for w in known_answer.split()
            if len(w) >= 3 and w.lower() not in _SEED_GENERIC
        ]
        seed_words = " ".join(distinctive[:2]) if distinctive else known_answer.split()[0]
        print(f"      [web] KNOWN unverified — falling back with seed: {seed_words!r}")

    if not seed_words:
        return None

    # Phase 1: discover candidate names from seed search
    print(f"      [web] seed search: \"{term}\" \"{seed_words}\"")
    candidates = _discover_candidates(term, seed_words)
    if not candidates:
        print(f"      [web] no candidates for {term!r}")
        return None
    print(f"      [web] candidates: {candidates}")

    # Phase 2-3: score each candidate by domain authority
    best_name: str | None = None
    best_url = ""
    best_score = (-1, -1, -1, -1)
    for candidate in candidates:
        t1, t2, t3, t3d, url = _score_candidate(term, candidate)
        score = (t1, t2, t3d, t3)
        print(f"      [web] score {candidate!r}: T1={t1} T2={t2} T3={t3} (T3 domains={t3d})")
        if score > best_score:
            best_score = score
            best_name = candidate
            best_url = url

    # Phase 4: select or drop
    # T1 or T2 hit: accept. T3-only: require at least 3 distinct domains to
    # exclude incidental co-occurrence on a handful of aggregator pages.
    t1_best, t2_best, t3d_best, t3_best = best_score
    if t1_best >= 1 or t2_best >= 1 or t3d_best >= 3:
        print(f"      [web] selected: {best_name!r} (T1={t1_best} T2={t2_best} T3 domains={t3d_best})")
        return best_name, best_url
    print(f"      [web] no candidate met threshold for {term!r}")
    return None


def _validate_fuzzy_hit(
    candidate: str,
    matched_desc: str,
    pair_index: int,
    client: genai.Client,
    first_call: list[bool],
) -> bool:
    prompt = _VALIDATE_PROMPT.format(description_zh=matched_desc, candidate=candidate)
    result = _gemini(prompt, client, first_call)
    return result is not None and _NO_MATCH not in result


def _csv_exact_scan(
    pair_index: int,
    text: str,
    rows: list[dict],
    seen_urls: set[tuple[int, str]],
    nti_dict: dict[str, tuple[str, str]] | None = None,
) -> list[KeywordEnrichment]:
    """Find all exact-substring matches in the paragraph text.

    Scans FGS glossary rows and NTI Reader headwords together, longest-first,
    with shared span dedup so longer terms always win overlap conflicts.
    """
    # Build unified candidate list: (term, english, effective_url, dedup_key, source, source_label, category)
    candidates: list[tuple[str, str, str, str, str, str, str]] = []

    for row in rows:
        ct = row.get("chineseTerm", "").strip()
        if not ct or len(ct) < 2:
            continue
        if _SKIP_CANDIDATE.search(ct):
            continue
        raw_url = row.get("url", "").strip()
        is_nil = raw_url.upper() == "NIL"
        effective_url = "" if is_nil else raw_url
        dedup_key = f"nil:{ct}" if is_nil else raw_url
        if not is_nil and not raw_url:
            continue
        english = row.get("englishTitle", "").strip() or row.get("description_en", "").strip()
        if not english or len(english) > 200:
            continue
        candidates.append((ct, english, effective_url, dedup_key, "csv_exact", "FGS Glossary", row.get("category", "")))

    if nti_dict:
        for term, (word_id, english) in nti_dict.items():
            if not term or len(term) < 2:
                continue
            url = _NTI_URL_BASE.format(id=word_id)
            candidates.append((term, english, url, url, "nti", "NTI Reader", ""))

    # FGS containment candidates: text uses an abbreviated prefix/suffix of a longer FGS term.
    exact_ct_set = {c[0] for c in candidates if c[4] == "csv_exact"}
    for row in rows:
        ct = row.get("chineseTerm", "").strip()
        if not ct or len(ct) < 5 or _SKIP_CANDIDATE.search(ct):
            continue
        if ct in text:
            continue  # already added as exact
        raw_url = row.get("url", "").strip()
        is_nil = raw_url.upper() == "NIL"
        effective_url = "" if is_nil else raw_url
        dedup_key = f"nil:{ct}" if is_nil else raw_url
        if not is_nil and not raw_url:
            continue
        english = row.get("englishTitle", "").strip() or row.get("description_en", "").strip()
        if not english or len(english) > 200:
            continue
        best_fragment = None
        for k in range(len(ct) - 1, 3, -1):
            prefix = ct[:k]
            if prefix in text and prefix not in exact_ct_set:
                best_fragment = prefix
                break
            suffix = ct[-k:]
            if suffix != prefix and suffix in text and suffix not in exact_ct_set:
                best_fragment = suffix
                break
        if best_fragment:
            candidates.append((best_fragment, english, effective_url, dedup_key, "csv_contain", "FGS Glossary", row.get("category", "")))

    # Description-text candidates: description_zh starts with a CJK phrase that appears in text.
    for row in rows:
        desc_zh = row.get("description_zh", "").strip()
        if not desc_zh:
            continue
        m = _DESC_LEADING_RE.match(desc_zh)
        if not m:
            continue
        phrase = m.group(1)
        ct = row.get("chineseTerm", "").strip()
        if phrase == ct or phrase not in text or len(phrase) < 4:
            continue
        desc_en = row.get("description_en", "").strip()
        if not desc_en or len(desc_en) > 300:
            continue
        raw_url = row.get("url", "").strip()
        is_nil = raw_url.upper() == "NIL"
        effective_url = "" if is_nil else raw_url
        dedup_key = f"nil:{phrase}" if is_nil else f"desc:{raw_url}"
        if not is_nil and not raw_url:
            continue
        if (pair_index, dedup_key) in seen_urls:
            continue
        candidates.append((phrase, desc_en, effective_url, dedup_key, "csv_desc", "FGS Glossary", row.get("category", "")))

    # Sort longest-first; at equal length, csv_desc > csv_exact > csv_contain > nti
    candidates.sort(key=lambda c: (-len(c[0]), _SOURCE_SORT_PRIORITY.get(c[4], 9)))

    hits: list[KeywordEnrichment] = []
    matched_spans: list[tuple[int, int]] = []

    for ct, english, effective_url, dedup_key, source, source_label, category in candidates:
        if (pair_index, dedup_key) in seen_urls:
            continue
        pos = text.find(ct)
        if pos == -1:
            continue
        end = pos + len(ct)
        overlap_idx = next(
            (i for i, (s, e) in enumerate(matched_spans) if s <= pos < e or s < end <= e),
            None,
        )
        if overlap_idx is not None:
            # Span already claimed — add this gloss as an alternative on the winner
            existing_alt_keys = {(a[0], a[3]) for a in hits[overlap_idx].alternatives}
            if (english, effective_url) not in existing_alt_keys:
                hits[overlap_idx].alternatives.append((english, source, source_label, effective_url))
            seen_urls.add((pair_index, dedup_key))
            continue
        matched_spans.append((pos, end))

        hits.append(KeywordEnrichment(
            pair_index=pair_index,
            original_term=ct,
            english_equivalent=english,
            url=effective_url,
            source=source,
            source_label=source_label,
            category=category,
        ))
        seen_urls.add((pair_index, dedup_key))

    return hits


def _csv_fuzzy_scan(
    pair_index: int,
    text: str,
    descriptions: list[str],
    descriptions_clean: list[str],
    rows: list[dict],
    seen_urls: set[tuple[int, str]],
    client: genai.Client,
    first_call: list[bool],
) -> list[KeywordEnrichment]:
    """Fuzzy-match candidate phrases from the paragraph against description_zh."""
    hits: list[KeywordEnrichment] = []
    candidates = _candidate_phrases(text)
    print(f"      [csv_fuzzy] {len(candidates)} candidate phrase(s) generated")

    gemini_calls = 0
    filtered_url = 0
    filtered_density = 0
    filtered_dead = 0
    no_match_score = 0

    for candidate in candidates:
        result = process.extractOne(
            candidate, descriptions_clean, scorer=fuzz.partial_ratio,
            score_cutoff=_MATCH_CUTOFF,
        )
        if result is None:
            no_match_score += 1
            continue
        _, score, idx = result
        raw_url = rows[idx].get("url", "").strip()
        is_nil = raw_url.upper() == "NIL"
        effective_url = "" if is_nil else raw_url
        ct_for_key = rows[idx].get("chineseTerm", "").strip()
        dedup_key = f"nil:{ct_for_key}" if is_nil else raw_url
        if not is_nil and not raw_url:
            filtered_url += 1
            continue
        if (pair_index, dedup_key) in seen_urls:
            filtered_url += 1
            continue
        corpus_entry = descriptions_clean[idx]
        if corpus_entry and len(candidate) / len(corpus_entry) < _MIN_DENSITY:
            filtered_density += 1
            continue

        ct = rows[idx].get("chineseTerm", candidate).strip()
        if ct not in text:
            seen_urls.add((pair_index, dedup_key))
            filtered_dead += 1
            continue
        matched_desc = descriptions[idx] or ct
        t_call = time.time()
        gemini_calls += 1
        validated = _validate_fuzzy_hit(candidate, matched_desc, pair_index, client, first_call)
        outcome = "PASS" if validated else "NO_MATCH"
        print(f"      [csv_fuzzy] Gemini call #{gemini_calls}: score={score}  candidate={candidate[:40]!r}  → {outcome}  ({time.time()-t_call:.1f}s)")
        if not validated:
            continue

        if ct not in text:
            print(f"      [csv_fuzzy] {ct!r} not in text — skipping dead enrichment")
            seen_urls.add((pair_index, dedup_key))
            continue

        english = rows[idx].get("description_en", "").strip() or rows[idx].get("englishTitle", "").strip()
        if not english:
            continue

        hits.append(KeywordEnrichment(
            pair_index=pair_index,
            original_term=ct,
            english_equivalent=english,
            url=effective_url,
            source="csv_fuzzy",
            source_label="FGS Glossary (fuzzy)",
            category=rows[idx].get("category", ""),
        ))
        seen_urls.add((pair_index, dedup_key))

    print(
        f"      [csv_fuzzy] summary: {no_match_score} below threshold | "
        f"{filtered_url} url-dedup | {filtered_density} density-filtered | "
        f"{filtered_dead} pre-gemini dead | "
        f"{gemini_calls} Gemini call(s) → {len(hits)} hit(s)"
    )
    return hits


def _llm_track(
    pair_index: int,
    text: str,
    chinese_terms: list[str],
    descriptions_clean: list[str],
    rows: list[dict],
    seen_urls: set[tuple[int, str]],
    client: genai.Client,
    first_call: list[bool],
    nti_dict: dict[str, tuple[str, str]],
    original_text: str | None = None,
) -> list[KeywordEnrichment]:
    """Ask Gemini to identify terms, then CSV exact → fuzzy → NTI Reader → DILA → web fallback.

    text: paragraph passed to Gemini (may be annotated so Gemini sees what's covered)
    original_text: used for term-presence checks; defaults to text if not supplied
    """
    _orig = original_text if original_text is not None else text
    prompt = _LLM_IDENTIFY_PROMPT.format(paragraph=text)
    raw = _gemini(prompt, client, first_call)
    if not raw:
        return []

    _LLM_MIN_LEN = 2
    gemini_terms = [t.strip() for t in raw.splitlines() if t.strip() and len(t.strip()) >= _LLM_MIN_LEN]
    all_raw_terms = [t.strip() for t in raw.splitlines() if t.strip()]
    short_dropped = [t for t in all_raw_terms if len(t) < _LLM_MIN_LEN]
    print(f"      [llm] Gemini returned {len(all_raw_terms)} term(s): {all_raw_terms}")
    if short_dropped:
        print(f"      [llm] {len(short_dropped)} dropped (too short < {_LLM_MIN_LEN} chars): {short_dropped}")
    hits: list[KeywordEnrichment] = []

    for term in gemini_terms:
        if _SKIP_CANDIDATE.search(term):
            print(f"      [llm] {term!r} skipped (attribution/year pattern)")
            continue
        if term not in _orig:
            print(f"      [llm] {term!r} not in text — skipping (hallucination)")
            continue

        # Gate 1: exact chineseTerm match
        matched_row = None
        containment_match = False
        for row in rows:
            ct = row.get("chineseTerm", "").strip()
            if ct and ct == term:
                matched_row = row
                break

        if matched_row is not None:
            print(f"      [llm] {term!r} → exact CSV match (dedup bridge to csv_exact)")
        else:
            # Gate 2: containment — prefix/suffix relationships between the term and longer FGS entries
            best: tuple[int, dict] | None = None
            for row in rows:
                ct = row.get("chineseTerm", "").strip()
                if len(ct) < 4 or ct == term:
                    continue
                if (ct.startswith(term) or ct.endswith(term)
                        or term.startswith(ct) or term.endswith(ct)):
                    if best is None or len(ct) > best[0]:
                        best = (len(ct), row)
            if best:
                matched_row = best[1]
                containment_match = True
                ct_matched = matched_row.get("chineseTerm", "").strip()
                print(f"      [llm] containment match: {term!r} ↔ {ct_matched!r}")
            else:
                print(f"      [llm] {term!r} → no exact/containment CSV match")

        if matched_row is None:
            # Fuzzy fallback
            result = process.extractOne(
                term, descriptions_clean, scorer=fuzz.partial_ratio,
                score_cutoff=_MATCH_CUTOFF,
            )
            if result is not None:
                _, score, idx = result
                corpus_entry = descriptions_clean[idx]
                density_ok = corpus_entry and len(term) / len(corpus_entry) >= _MIN_DENSITY
                print(f"      [llm] {term!r} → fuzzy score={score} against {rows[idx].get('chineseTerm','')!r}"
                      f"  density_ok={density_ok}")
                if density_ok:
                    matched_desc = rows[idx].get("description_zh", "") or rows[idx].get("chineseTerm", "")
                    validated = _validate_fuzzy_hit(term, matched_desc, pair_index, client, first_call)
                    print(f"      [llm] {term!r} → fuzzy Gemini validation: {'PASS' if validated else 'NO_MATCH'}")
                    if validated:
                        matched_row = rows[idx]
            else:
                print(f"      [llm] {term!r} → fuzzy: no match above cutoff ({_MATCH_CUTOFF})")

        if matched_row is None:
            # NTI Reader → HBReader → FGS bilingual → DILA → web lookup fallback
            hit = _nti_lookup(term, nti_dict)
            source_tag = "nti"
            if not hit:
                hit = _hbreader_lookup(term)
                source_tag = "hbreader"
            if not hit:
                hit = _fgs_bilingual_lookup(term, client, first_call)
                source_tag = "fgs_bilingual"
            if not hit:
                hit = _fgsitc_lookup(term)
                source_tag = "fgsitc"
            if not hit:
                hit = _dila_lookup(term)
                source_tag = "dila"
            if not hit and len(term) >= 3:
                web_result = _web_lookup(term, _orig, client, first_call)
                if web_result:
                    web_en, web_url = web_result
                    web_en = web_en.strip()[:200]
                    domain = _get_domain(web_url)
                    hit = (web_en, web_url, f"Web ({domain})")
                    source_tag = "web_search"
            if hit:
                english_eq, hit_url, hit_label = hit
                print(f"      [llm] {term!r} → {source_tag} hit: {english_eq!r}  ({hit_label})")
                if (pair_index, hit_url) not in seen_urls:
                    seen_urls.add((pair_index, hit_url))
                    hits.append(KeywordEnrichment(
                        pair_index=pair_index,
                        original_term=term,
                        english_equivalent=english_eq,
                        url=hit_url,
                        source=source_tag,
                        source_label=hit_label,
                    ))
                else:
                    print(f"      [llm] {term!r} → {source_tag} hit url-dedup, skipping")
            else:
                print(f"      [llm] {term!r} → no match in FGS, NTI, DILA, or web — dropped")
            continue

        raw_url = matched_row.get("url", "").strip()
        is_nil = raw_url.upper() == "NIL"
        effective_url = "" if is_nil else raw_url
        ct = matched_row.get("chineseTerm", term).strip()
        dedup_key = f"nil:{ct}" if is_nil else raw_url
        if not is_nil and not raw_url:
            print(f"      [llm] {term!r} → CSV match has no URL — skipping")
            continue
        if (pair_index, dedup_key) in seen_urls:
            print(f"      [llm] {term!r} → url-dedup (already matched by earlier track)")
            continue

        english = matched_row.get("description_en", "").strip() or matched_row.get("englishTitle", "").strip()
        if not english:
            print(f"      [llm] {term!r} → CSV match has no English — skipping")
            continue

        # For containment matches, emit the term as it appears in the text
        original_term = term if containment_match else ct

        if original_term not in _orig:
            print(f"      [llm] {original_term!r} not in text after matching — skipping")
            continue

        print(f"      [llm] {term!r} → emitting: {english!r}")
        hits.append(KeywordEnrichment(
            pair_index=pair_index,
            original_term=original_term,
            english_equivalent=english,
            url=effective_url,
            source="llm",
            source_label="FGS Glossary",
            category=matched_row.get("category", ""),
            display_term=ct if containment_match else "",
        ))
        seen_urls.add((pair_index, dedup_key))

    return hits


def _lookup_sanskrit(
    chinese_term: str,
    english_title: str,
    client: genai.Client,
    first_call: list[bool],
) -> str | None:
    """Return the Sanskrit title for a Buddhist canonical text via Wikipedia lookup."""
    results = _search_urls(f"{chinese_term} {english_title} wikipedia")
    for url, _ in results:
        if "zh.wikipedia.org" not in url:
            continue
        soup = _fetch_page(url)
        if not soup:
            continue
        for p in soup.find_all("p")[:8]:
            text = p.get_text()
            m = re.search(r"梵[語文][：:]\s*([A-Za-zāīūṃṇśṣḍṭḥĀĪŪṂṆŚṢḌṬḤṛṝḷ][A-Za-zāīūṃṇśṣḍṭḥĀĪŪṂṆŚṢḌṬḤṛṝḷ\s\-]+)", text)
            if m:
                sanskrit = m.group(1).strip().rstrip(",.")
                if _SANSKRIT_RE.search(f"({sanskrit})"):
                    return sanskrit
    return None


_PUB_CAT_KEYS = ("Publication", "出版", "One Stroke", "一筆字", "Calligraphy", "書法", "Poetry", "詩偈", "偈")


def _is_publication(enr: KeywordEnrichment, text: str) -> bool:
    """Return True if this enrichment should be treated as a publication title."""
    cat = enr.category
    if any(k in cat for k in _PUB_CAT_KEYS):
        return True
    if f"《{enr.original_term}》" in text:
        return True
    return False


def _collect_italic_spans(
    translation: str,
    enrichments: list[KeywordEnrichment],
    original_text: str,
) -> list[ItalicSpan]:
    """Return spans that need italics in the translated paragraph."""
    spans: list[ItalicSpan] = []
    seen: set[str] = set()

    for enr in enrichments:
        if _is_publication(enr, original_text):
            title = enr.english_equivalent
            if title in translation and title not in seen:
                spans.append(ItalicSpan(text=title, kind="publication_title"))
                seen.add(title)

    for m in _SANSKRIT_RE.finditer(translation):
        term = m.group(1)
        if term not in seen:
            spans.append(ItalicSpan(text=term, kind="sanskrit_term"))
            seen.add(term)

    return spans


def _merge_enrichments(text: str, enrichments: list[KeywordEnrichment]) -> list[KeywordEnrichment]:
    """Merge overlapping enrichments from different tracks.

    Longer spans win; shorter overlapping spans are added as alternatives on the winner.
    """
    sorted_enr = sorted(enrichments, key=lambda e: len(e.original_term), reverse=True)
    winners: list[KeywordEnrichment] = []
    winner_spans: list[tuple[int, int]] = []

    for enr in sorted_enr:
        pos = text.find(enr.original_term)
        end = pos + len(enr.original_term) if pos != -1 else -1
        overlap_idx = (
            next(
                (i for i, (s, e) in enumerate(winner_spans)
                 if s != -1 and (s <= pos < e or s < end <= e)),
                None,
            )
            if pos != -1 else None
        )
        if overlap_idx is not None:
            existing_alt_keys = {(a[0], a[3]) for a in winners[overlap_idx].alternatives}
            if (enr.english_equivalent, enr.url) not in existing_alt_keys:
                winners[overlap_idx].alternatives.append((
                    enr.english_equivalent, enr.source, enr.source_label, enr.url,
                ))
        else:
            winners.append(enr)
            winner_spans.append((pos, end))

    return winners


def _annotate(text: str, enrichments: list[KeywordEnrichment]) -> str:
    """Insert ([term], [label], [url]) after each term's first occurrence, longest first."""
    sorted_enr = sorted(enrichments, key=lambda e: len(e.original_term), reverse=True)
    annotated = text
    inserted_terms: set[str] = set()

    for enr in sorted_enr:
        term = enr.original_term
        label_term = enr.display_term or term
        if term in inserted_terms:
            continue
        pos = annotated.find(term)
        if pos == -1:
            continue
        if _is_publication(enr, text):
            if enr.sanskrit:
                label = f"publication title: {enr.english_equivalent} ({enr.sanskrit})"
            else:
                label = f"publication title: {enr.english_equivalent}"
        elif enr.source == "nti":
            label = f"{enr.english_equivalent} — ref. only"
        else:
            label = enr.english_equivalent
        if enr.alternatives:
            alt_parts = []
            for alt_en, alt_src, _alt_lbl, alt_url in enr.alternatives:
                alt_label = f"{alt_en} — ref. only" if alt_src == "nti" else alt_en
                alt_parts.append(f"[{alt_label}], [{alt_url}]")
            annotation = f"([{label_term}], [{label}], [{enr.url}] | {' | '.join(alt_parts)})"
        else:
            annotation = f"([{label_term}], [{label}], [{enr.url}])"
        insert_at = pos + len(term)
        annotated = annotated[:insert_at] + annotation + annotated[insert_at:]
        inserted_terms.add(term)

    return annotated


def keyword_enrichment(state: PipelineState) -> dict:
    pairs = state.get("paragraph_pairs", [])
    if not pairs:
        print("\nKeyword enrichment: no paragraph pairs — skipping.")
        return {}

    _t0_setup = time.time()
    descriptions, descriptions_clean, rows = _load_csv()
    chinese_terms = [r.get("chineseTerm", "") for r in rows]
    nti_dict = _load_nti_dict()
    client = _init_client()
    first_call = [True]
    style_guide = _load_style_guide()
    print(f"[M5] setup (CSV load, NTI load, Gemini client): {time.time() - _t0_setup:.1f}s")
    if nti_dict:
        print(f"NTI Reader: {len(nti_dict)} terms loaded.")

    # Seed dedup set from M3 quotation matches
    seen_urls: set[tuple[int, str]] = {
        (qm.pair_index, qm.glossary_url)
        for qm in state.get("quotation_matches", [])
        if qm.approval_status == "approved" and qm.glossary_url
    }

    all_enrichments: list[KeywordEnrichment] = []
    annotated_paragraphs: list[dict] = []
    grounded_translations: list[dict] = []

    _acc: dict[str, float] = {
        "csv_exact": 0.0, "csv_fuzzy": 0.0, "llm_track": 0.0,
        "nti_pass": 0.0, "sanskrit": 0.0, "translation": 0.0,
    }

    print(f"\nKeyword enrichment: {len(pairs)} paragraph(s)\n")

    for pair in pairs:
        if _quota_exhausted:
            print(f"\n  Gemini quota exhausted — stopping keyword enrichment after pair {pair.index - 1}.")
            break
        text = pair.chinese_text
        idx = pair.index
        is_heading = "。" not in text
        print(f"  [Pair {idx}] M5 track timings:")

        # ── CSV exact ────────────────────────────────────────────────────────
        _t0 = time.time()
        exact_hits = _csv_exact_scan(idx, text, rows, seen_urls, nti_dict)
        _dt = time.time() - _t0
        _acc["csv_exact"] += _dt
        print(f"    csv_exact:   {_dt:.2f}s  ({len(exact_hits)} hit(s))")

        # ── CSV fuzzy ────────────────────────────────────────────────────────
        _t0 = time.time()
        fuzzy_hits = _csv_fuzzy_scan(
            idx, text, descriptions, descriptions_clean, rows,
            seen_urls, client, first_call,
        )
        _dt = time.time() - _t0
        _acc["csv_fuzzy"] += _dt
        print(f"    csv_fuzzy:   {_dt:.2f}s  ({len(fuzzy_hits)} hit(s))")

        # ── LLM track (includes web lookup fallback) ──────────────────────────
        _t0 = time.time()
        llm_hits = _llm_track(
            idx, text, chinese_terms, descriptions_clean, rows,
            seen_urls, client, first_call, nti_dict,
        )
        _dt = time.time() - _t0
        _acc["llm_track"] += _dt
        print(f"    llm_track:   {_dt:.2f}s  ({len(llm_hits)} hit(s))")

        # ── NTI Reader pass for unmatched M2 quotations ───────────────────────
        _t0 = time.time()
        unmatched_qms = [
            qm for qm in state.get("quotation_matches", [])
            if qm.pair_index == idx and not qm.english_equivalent
        ]
        nti_hits: list[KeywordEnrichment] = []
        for qm in unmatched_qms:
            term = qm.detected_quotation.strip()
            if not term or len(term) < 2 or _SKIP_CANDIDATE.search(term):
                continue
            hit = _nti_lookup(term, nti_dict)
            if hit:
                english_eq, hit_url, hit_label = hit
                if (idx, hit_url) not in seen_urls:
                    seen_urls.add((idx, hit_url))
                    nti_hits.append(KeywordEnrichment(
                        pair_index=idx,
                        original_term=term,
                        english_equivalent=english_eq,
                        url=hit_url,
                        source="nti",
                        source_label=hit_label,
                    ))
        _dt = time.time() - _t0
        _acc["nti_pass"] += _dt
        print(f"    nti_pass:    {_dt:.2f}s  ({len(nti_hits)} hit(s), {len(unmatched_qms)} unmatched quotation(s))")

        pair_enrichments = _merge_enrichments(
            text, exact_hits + fuzzy_hits + llm_hits + nti_hits
        )

        # ── Sanskrit lookup ───────────────────────────────────────────────────
        _t0 = time.time()
        _sanskrit_attempts = 0
        if not is_heading:
            for enr in pair_enrichments:
                if enr.sanskrit or not _is_publication(enr, text):
                    continue
                if _SANSKRIT_RE.search(enr.english_equivalent):
                    continue
                _sanskrit_attempts += 1
                sanskrit = _lookup_sanskrit(enr.original_term, enr.english_equivalent, client, first_call)
                if sanskrit:
                    enr.sanskrit = sanskrit
                    print(f"    [sanskrit] {enr.original_term} → {sanskrit}")
        _dt = time.time() - _t0
        _acc["sanskrit"] += _dt
        print(f"    sanskrit:    {_dt:.2f}s  ({_sanskrit_attempts} publication(s) checked)")

        all_enrichments.extend(pair_enrichments)

        n_exact = sum(1 for e in exact_hits if e.source == "csv_exact")
        n_contain = sum(1 for e in exact_hits if e.source == "csv_contain")
        n_fuzzy = len(fuzzy_hits)
        n_llm = sum(1 for e in llm_hits if e.source == "llm")
        n_nti = sum(1 for e in llm_hits if e.source == "nti") + sum(1 for e in nti_hits if e.source == "nti")
        n_fgsitc = sum(1 for e in llm_hits if e.source == "fgsitc")
        n_dila = sum(1 for e in llm_hits if e.source == "dila") + sum(1 for e in nti_hits if e.source == "dila")
        n_web = sum(1 for e in llm_hits if e.source == "web_search")
        n_alt = sum(len(e.alternatives) for e in pair_enrichments)
        total = len(pair_enrichments)
        contain_str = f" | {n_contain} csv_contain" if n_contain else ""
        alt_str = f" | {n_alt} alt" if n_alt else ""
        print(f"  [Pair {idx}] {total} keyword(s) — {n_exact} csv_exact{contain_str} | {n_fuzzy} csv_fuzzy | {n_llm} llm | {n_nti} nti | {n_fgsitc} fgsitc | {n_dila} dila | {n_web} web{alt_str}")
        for enr in pair_enrichments:
            label = f" ({enr.source_label})" if enr.source_label and enr.source not in ("csv_exact", "csv_contain", "csv_fuzzy", "llm") else ""
            alt_note = f"  [{len(enr.alternatives)} alt(s)]" if enr.alternatives else ""
            print(f"    [{enr.source}] {enr.original_term} → {enr.english_equivalent[:60]}{label}{alt_note}")

        # ── Annotated paragraph ───────────────────────────────────────────────
        annotated = _annotate(text, pair_enrichments)
        annotated_paragraphs.append({"pair_index": idx, "text": annotated})

        # ── Grounded translation ──────────────────────────────────────────────
        _t0 = time.time()
        if pair_enrichments and not is_heading:
            draft_text = "[No draft available]" if state.get("no_draft") else pair.english_draft
            approved_qms = [
                qm for qm in state.get("quotation_matches", [])
                if qm.pair_index == idx and qm.approval_status == "approved" and qm.english_equivalent
            ]
            if approved_qms:
                qp_lines = "\n".join(
                    f'- 「{qm.detected_quotation}」→ "{qm.english_equivalent}"'
                    for qm in approved_qms
                )
                quoted_phrases_block = (
                    "\nQuoted phrase translations — use these exact English renderings "
                    "when the quoted text appears in the paragraph:\n" + qp_lines + "\n"
                )
            else:
                quoted_phrases_block = ""

            # Build [FN:N] marker instruction so Gemini places footnote refs correctly.
            fn_refs = pair.footnote_refs if pair else []
            if fn_refs and pair and pair.chinese_elements:
                zh_with_markers = "".join(
                    f"[FN:{el['text']}]"
                    if el.get("textStyle", {}).get("baselineOffset") == "SUPERSCRIPT"
                    else el.get("text", "")
                    for el in pair.chinese_elements
                )
                fn_instruction = (
                    "\nFootnote markers: The Chinese source contains footnote reference(s) "
                    "shown as [FN:N] in the marked-up version below. In your English "
                    "translation, insert the identical [FN:N] marker immediately after the "
                    "period of the English sentence that corresponds to the Chinese sentence "
                    "where the marker appears. Do not add a space before [FN:N].\n"
                    f"Chinese with markers: {zh_with_markers}\n"
                )
            else:
                fn_instruction = ""

            prompt = _TRANSLATE_PROMPT.format(
                style_guide=style_guide, annotated=annotated, original=text,
                english_draft=draft_text, quoted_phrases=quoted_phrases_block,
                fn_instruction=fn_instruction,
            )
            raw = _gemini(prompt, client, first_call)
            if raw:
                analysis = ""
                translation = raw
                if "TRANSLATION:" in raw:
                    parts = raw.split("TRANSLATION:", 1)
                    if "ANALYSIS:" in parts[0]:
                        analysis = parts[0].replace("ANALYSIS:", "").strip()
                    translation = parts[1].strip()
                translation = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', translation)
                translation = re.sub(r'—([^—]+)—', r', \1,', translation)
                translation = translation.replace('—', ', ')
                translation = re.sub(r'([,\.])([A-Za-z])', r'\1 \2', translation)
                # Extract [FN:N] positions before stripping them from the text.
                fn_positions: dict[int, int] = {}
                offset = 0
                for m in re.finditer(r'\[FN:(\d+)\]', translation):
                    fn_positions[int(m.group(1))] = m.start() - offset
                    offset += len(m.group(0))
                if fn_positions:
                    translation = re.sub(r'\[FN:\d+\]', '', translation)
                italic_spans = _collect_italic_spans(translation, pair_enrichments, text)
                grounded_translations.append({"pair_index": idx, "text": translation, "italic_spans": italic_spans, "analysis": analysis, "fn_positions": fn_positions})
                if analysis:
                    print(f"    → Analysis: {analysis[:120]}{'…' if len(analysis) > 120 else ''}")
                span_summary = f" | {len(italic_spans)} italic span(s)" if italic_spans else ""
                print(f"    → Translation: {translation[:100]}{'…' if len(translation) > 100 else ''}{span_summary}")
            else:
                print(f"    → Translation: [unavailable — Gemini error]")
        else:
            grounded_translations.append({"pair_index": idx, "text": pair.english_draft, "italic_spans": [], "analysis": "", "fn_positions": {}})
            print(f"    → No keywords found; using existing English draft.")
        _dt = time.time() - _t0
        _acc["translation"] += _dt
        print(f"    translation: {_dt:.2f}s")

    csv_exact_total = sum(1 for e in all_enrichments if e.source == "csv_exact")
    csv_contain_total = sum(1 for e in all_enrichments if e.source == "csv_contain")
    csv_fuzzy_total = sum(1 for e in all_enrichments if e.source == "csv_fuzzy")
    llm_total = sum(1 for e in all_enrichments if e.source == "llm")
    nti_total = sum(1 for e in all_enrichments if e.source == "nti")
    hbreader_total = sum(1 for e in all_enrichments if e.source == "hbreader")
    fgsitc_total = sum(1 for e in all_enrichments if e.source == "fgsitc")
    fgs_bilingual_total = sum(1 for e in all_enrichments if e.source == "fgs_bilingual")
    dila_total = sum(1 for e in all_enrichments if e.source == "dila")
    web_search_total = sum(1 for e in all_enrichments if e.source == "web_search")
    alt_total = sum(len(e.alternatives) for e in all_enrichments)
    pairs_with_kw = len({e.pair_index for e in all_enrichments})
    print(
        f"\nKeyword enrichment complete: {len(all_enrichments)} total "
        f"({csv_exact_total} csv_exact | {csv_contain_total} csv_contain | {csv_fuzzy_total} csv_fuzzy | "
        f"{llm_total} llm | {nti_total} nti | {hbreader_total} hbreader | {fgsitc_total} fgsitc | {fgs_bilingual_total} fgs_bilingual | {dila_total} dila | {web_search_total} web"
        + (f" | {alt_total} alternative gloss(es)" if alt_total else "")
        + f") across {pairs_with_kw} paragraph(s)."
    )

    _total_tracked = sum(_acc.values())
    print(
        f"\n[M5] Track breakdown (all paragraphs combined):\n"
        f"  csv_exact:   {_acc['csv_exact']:.1f}s\n"
        f"  csv_fuzzy:   {_acc['csv_fuzzy']:.1f}s\n"
        f"  llm_track:   {_acc['llm_track']:.1f}s\n"
        f"  nti_pass:    {_acc['nti_pass']:.1f}s\n"
        f"  sanskrit:    {_acc['sanskrit']:.1f}s\n"
        f"  translation: {_acc['translation']:.1f}s\n"
        f"  ─────────────────────────\n"
        f"  tracked total: {_total_tracked:.1f}s"
    )

    return {
        "keyword_enrichments": all_enrichments,
        "annotated_paragraphs": annotated_paragraphs,
        "grounded_translations": grounded_translations,
    }
