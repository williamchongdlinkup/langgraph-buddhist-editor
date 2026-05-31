import json
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from google import genai

from state import Footnote, PipelineState, QuotationMatch

load_dotenv()

_CSV_PATHS = [
    "01 fgsihb_all_forAutomation.csv",
    "foguangpedia/foguangpedia_corpus.csv",
]
_PRIOR_FOOTNOTES_PATH = "prior_footnotes.txt"
_METADATA_STANDARDS_PATH = "metadata_standards.json"
_MODEL = "gemini-3.1-flash-lite"
_SECONDS_PER_CALL = 4

# Chinese codepoint range used to detect whether a string is still in Chinese
_CJK_RE = re.compile(r"[一-鿿]")

# Chinese → English for publisher names and cities used in metadata_standards.json
_PUBLISHER_EN: dict[str, str] = {
    "佛光文化事業有限公司": "Fo Guang Cultural Enterprise Co., Ltd.",
    "佛光出版社": "Fo Guang Publishing",
    "佛光山宗務委員會": "Fo Guang Shan Religious Affairs Committee",
}
_LOCATION_EN: dict[str, str] = {
    "高雄": "Kaohsiung",
    "台北": "Taipei",
    "臺北": "Taipei",
}

# Fixed format examples drawn from prior_footnotes.txt for the translation prompt
_TRANSLATION_EXAMPLES = """\
- Chinese canonical text (Taishō): (Later Qin Dynasty) Kumārajīva, trans., \
Lotus Sūtra, scroll 1, T.0262, 9: 7a.
- Taishō without dynasty: As taught by Maitreya Bodhisattva, Yogācārabhūmi Śāstra, \
trans. Xuanzang, T. 30, p. 504b.
- Complete Works entry (single series): Venerable Master Hsing Yun, \
"Where Is the Future of Buddhism? (Lecture 3)," in Humanistic Buddhism Essays 5, \
expanded edition, vol. 32 of The Complete Works of Venerable Master Hsing Yun \
(Kaohsiung: Fo Guang Cultural Enterprise Co., Ltd., 2017), 231.
- Complete Works entry (named numbered sub-series, e.g. 星雲大師全集70．佛教叢書28．人間佛教2): \
Venerable Master Hsing Yun, "Title," in Humanistic Buddhism 2, Buddhism Series, \
no. 28, expanded edition, vol. 70 of The Complete Works of Venerable Master Hsing Yun \
(Kaohsiung: Fo Guang Cultural Enterprise Co., Ltd., 2017), page.
- Complete Works 隨堂開示錄 entry (drop the 集會共修/共修講座 thematic sub-category — \
it is a grouping label within the volume, not a series title; omit it when an article \
title is already present): Venerable Master Hsing Yun, "Article Title," in Collection \
of Talks from Dharma Services 17, expanded edition, vol. 140 of The Complete Works of \
Venerable Master Hsing Yun (Kaohsiung: Fo Guang Cultural Enterprise Co., Ltd., 2017), \
page.
- Diary entry: Venerable Master Hsing Yun, "Four Stages of Life (1994/04.16–04.30)," \
in Venerable Master Hsing Yun's Diaries 19, expanded edition, vol. 299 of \
The Complete Works of Venerable Master Hsing Yun \
(Kaohsiung: Fo Guang Cultural Enterprise Co., Ltd., 2017), 296.
- Chinese-language journal article (no author): "Report on the Preparatory Work for \
the Buddha's Light Association," Awakening the World Periodical, nos. 1190–1191 \
(March 1991): 41.
- Chinese-language journal article (with author): Author, "Article Title," Journal Name, \
vol. X, no. Y (Month Year): page.
- Chapter in a non-FGS edited book: Author, "Chapter Title," in Book Title, \
ed. Editor (Place: Publisher, Year), page.
- Chinese-language thesis or dissertation: Author, "Title" (master's thesis / PhD \
dissertation, Institution, Year), page.
- Chinese newspaper article (with author and URL): Author, "Title," Newspaper Name, \
Month Day, Year, URL.
- Chinese newspaper article (no URL): Author, "Title," Newspaper Name, Month Day, Year.
- Chinese-language book (non-FGS): Author, Title (Place: Publisher, Year), page.
- Chinese website: "Title," Website Name, Date, URL.\
"""

_TRANSLATE_PROMPT = """\
You are a citations editor for Studies on Humanistic Buddhism, a peer-reviewed journal \
following the Chicago Manual of Style and American English spelling.

Convert the following Chinese bibliographic citation to a properly formatted English footnote.

Chinese citation:
{chinese_citation}

Established English titles for terms found in this citation — USE THESE EXACTLY, \
do not translate or romanize them differently:
{known_terms}

Rules:
1. Chicago Manual of Style footnote format. Plain text only — no markdown italics.
2. Buddhist canonical texts: include dynasty in parentheses, translator, \
Taishō number (T.XXXX, vol: page column).
3. For 星雲大師全集 entries: use the established title and publisher info above.
4. Translate Chinese article/chapter titles to English; do not romanize them.
5. Use proper diacritics for Sanskrit (Śākyamuni, prajñā, etc.).
6. Return ONLY the formatted citation — no explanation, no markdown.

Format examples:
{examples}\
"""

_EDITOR_FOOTNOTE_PROMPT = """\
You are a citations editor for Studies on Humanistic Buddhism, a peer-reviewed journal \
following the Chicago Manual of Style and American English spelling.

Construct an editor's footnote citation identifying the source of an English translation \
used in the article. The citation will be enclosed in square brackets with "-Ed." appended.

Glossary / Foguangpedia entry:
- English title: {englishTitle}
- Chinese term: {chineseTerm}
- Category: {category}
- English description (first 400 chars, may contain OCR artifacts): {description_en}
- References / source publication: {references}
- Other sources (English series name): {other_sources}
- URL: {url}

Supplementary prior translations for context (same publication series, if any):
{prior_context}

Rules:
1. Chicago Manual of Style footnote format.
2. If the description contains translator info ("English translation: Name" or \
"trans. Name"), include "trans. Name."
3. If the references field has an English title after 》, use it as the publication name.
4. For fgsihb.org URLs: end with "Available online at {url}."
5. For books.masterhsingyun.org URLs: treat as web article and include the URL.
6. Author is "Venerable Master Hsing Yun" unless the description clearly names another.
7. Do NOT include the square brackets or "-Ed." — those are added automatically.
8. Return ONLY the citation text — no explanation.

Example output style:
Venerable Master Hsing Yun, "Six Points of Reverent Harmony," \
365 Days for Travelers: Wisdom from Chinese Literary and Buddhist Classics, \
trans. Zhi Yue (Kaohsiung: Venerable Master Hsing Yun Public Education Trust Fund, 2015). \
Available online at https://www.fgsihb.org/dictionary/search-result/00293/?__locale=en.\
"""


def _load_term_glossary() -> list[tuple[str, str]]:
    """Load (chineseTerm, englishTitle) pairs from both CSVs, longest-first.

    Used to look up established English titles before calling Gemini, so
    Gemini receives hard constraints like 星雲大師全集 → The Complete Works of
    Venerable Master Hsing Yun rather than guessing its own translation.
    """
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in _CSV_PATHS:
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path, dtype=str, encoding="utf-8", encoding_errors="replace").fillna("")
            for _, row in df.iterrows():
                ct = str(row.get("chineseTerm", "")).strip()
                et = str(row.get("englishTitle", "")).strip()
                if ct and et and ct not in seen:
                    seen.add(ct)
                    pairs.append((ct, et))
        except Exception:
            pass
    return sorted(pairs, key=lambda x: len(x[0]), reverse=True)


def _load_metadata_standards() -> list[dict]:
    try:
        with open(_METADATA_STANDARDS_PATH, encoding="utf-8") as f:
            return json.load(f).get("publications", [])
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _extract_known_terms(
    citation: str,
    term_glossary: list[tuple[str, str]],
    standards: list[dict],
) -> str:
    """Scan citation for known Chinese terms and return their established English titles.

    Returns a bullet-point string ready to embed in the Gemini prompt.
    Scans longest terms first so more specific matches take precedence.
    """
    hits: list[str] = []
    matched_spans: list[tuple[int, int]] = []  # track already-claimed char ranges

    for ct, et in term_glossary:
        pos = citation.find(ct)
        if pos == -1:
            continue
        end = pos + len(ct)
        # Skip if this span overlaps an already-matched longer term
        if any(s <= pos < e or s < end <= e for s, e in matched_spans):
            continue
        matched_spans.append((pos, end))
        hits.append(f"  {ct} → {et}")

    # Publisher / location / year from metadata_standards.json
    for pub in standards:
        match_key = pub.get("match", "")
        if match_key and match_key in citation:
            loc = _LOCATION_EN.get(pub.get("location", ""), pub.get("location", ""))
            pub_en = _PUBLISHER_EN.get(pub.get("publisher", ""), pub.get("publisher", ""))
            year = pub.get("year", "")
            hits.append(f"  {match_key} publisher info: ({loc}: {pub_en}, {year})")

    return "\n".join(hits) if hits else "(none found in glossary)"


def _init_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise ValueError("GEMINI_API_KEY is not set in .env")
    return genai.Client(api_key=api_key)


def _load_library() -> tuple[list[str], list[str], dict[str, str]]:
    """Load prior_footnotes.txt.

    Returns (keys, originals, url_index) where url_index maps URL-keyed
    entries (stored by previous editor's footnote runs) directly.
    """
    keys: list[str] = []
    originals: list[str] = []
    url_index: dict[str, str] = {}
    try:
        with open(_PRIOR_FOOTNOTES_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if "\t" not in line:
                    continue
                key, _, original = line.partition("\t")
                key = key.strip()
                original = original.strip() or key
                if key:
                    keys.append(key)
                    originals.append(original)
                    if key.startswith("http"):
                        url_index[key] = original
    except FileNotFoundError:
        pass
    return keys, originals, url_index


def _save_to_library(key: str, citation: str) -> None:
    if not key or not citation:
        return
    normalized_key = re.sub(r"\s+", " ", key).strip()
    with open(_PRIOR_FOOTNOTES_PATH, "a", encoding="utf-8") as f:
        f.write(f"{normalized_key}\t{citation}\n")


def _is_chinese(text: str) -> bool:
    cjk_count = len(_CJK_RE.findall(text))
    return cjk_count / max(len(text), 1) > 0.15


def _load_csv_by_url() -> dict[str, dict]:
    dfs = [pd.read_csv(p, dtype=str, encoding="utf-8", encoding_errors="replace", on_bad_lines="skip").fillna("") for p in _CSV_PATHS if os.path.exists(p)]
    if not dfs:
        return {}
    df = pd.concat(dfs, ignore_index=True)
    return {str(row["url"]).strip(): row.to_dict() for _, row in df.iterrows() if row.get("url")}


def _gemini_call(
    prompt: str,
    client: genai.Client,
    first_call: list[bool],
    fallback: str,
) -> str:
    if not first_call[0]:
        time.sleep(_SECONDS_PER_CALL)
    first_call[0] = False
    for attempt in range(3):
        try:
            response = client.models.generate_content(model=_MODEL, contents=prompt)
            result = response.text.strip()
            # Strip markdown bold/italic that Gemini sometimes outputs despite instructions
            result = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', result)
            if not result.endswith(".") and not result.endswith("]"):
                result += "."
            return result
        except Exception as e:
            err_str = str(e)
            retry_match = re.search(r"retry[^0-9]*(\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
            wait = float(retry_match.group(1)) + 2 if retry_match else 30
            if attempt < 2:
                print(f"  Rate limit hit — waiting {wait:.0f}s then retrying (attempt {attempt + 1}/3)…")
                time.sleep(wait)
            else:
                print(f"  Warning: Gemini error after 3 attempts ({e}); using fallback.")
                return fallback
    return fallback


def _translate_chinese_footnote(
    chinese_citation: str,
    known_terms: str,
    client: genai.Client,
    first_call: list[bool],
) -> str:
    prompt = _TRANSLATE_PROMPT.format(
        chinese_citation=chinese_citation,
        known_terms=known_terms,
        examples=_TRANSLATION_EXAMPLES,
    )
    fallback = chinese_citation + " [translation unavailable]"
    result = _gemini_call(prompt, client, first_call, fallback)
    if not result.endswith("[in Chinese]"):
        result = result.rstrip() + " [in Chinese]"
    return result


def _build_editor_citation(
    row: dict,
    prior_context: str,
    client: genai.Client,
    first_call: list[bool],
) -> str:
    url = row.get("url", "")
    prompt = _EDITOR_FOOTNOTE_PROMPT.format(
        englishTitle=row.get("englishTitle", ""),
        chineseTerm=row.get("chineseTerm", ""),
        category=row.get("category", ""),
        description_en=row.get("description_en", "")[:400],
        references=row.get("references", ""),
        other_sources=row.get("other_sources", ""),
        url=url,
        prior_context=prior_context or "(none)",
    )
    fallback = f'"{row.get("englishTitle", "Unknown")}," Fo Guang Shan International Buddhist Dictionary. Available online at {url}.'
    citation = _gemini_call(prompt, client, first_call, fallback)
    # Guard: strip any trailing -Ed. Gemini may have included despite instructions
    citation = re.sub(r'\s*-\s*Ed\.?\s*$', '', citation).strip()
    if not citation.endswith('.'):
        citation += '.'
    return f"[{citation} -Ed.]"


def _find_prior_context(series_hints: list[str], keys: list[str], originals: list[str]) -> str:
    """Return up to 3 prior_footnotes entries whose key contains any series hint."""
    hits: list[str] = []
    for hint in series_hints:
        if not hint:
            continue
        hint_lower = hint.lower()
        for key, orig in zip(keys, originals):
            if hint_lower in key.lower() and orig not in hits:
                hits.append(orig)
            if len(hits) >= 3:
                break
        if len(hits) >= 3:
            break
    return "\n".join(f"- {h}" for h in hits)



def _mark_source_url(footnotes: list[Footnote]) -> None:
    for fn in footnotes:
        if fn.bibliographic_info and not fn.source_type:
            fn.source_type = "source_url"


def bibliographic_enrichment(state: PipelineState) -> dict:
    footnotes: list[Footnote] = state["footnotes"]
    _mark_source_url(footnotes)

    # Early exit before loading any heavy resources
    phase1_candidates = [
        fn for fn in footnotes
        if fn.source_type == "source_url" and fn.bibliographic_info and _is_chinese(fn.bibliographic_info)
    ]
    approved_matches_early = [
        qm for qm in state.get("quotation_matches", [])
        if qm.approval_status == "approved" and qm.english_equivalent and qm.glossary_url
    ]
    if not phase1_candidates and not approved_matches_early:
        print("\nBibliographic enrichment: nothing to process — skipping.")
        return {}

    lib_keys, lib_originals, url_index = _load_library()
    url_to_row = _load_csv_by_url()
    term_glossary = _load_term_glossary()
    standards = _load_metadata_standards()
    client = _init_client()
    first_call = [True]

    # Build a fast lookup dict from the library for Phase 1 cache hits
    lib_key_index: dict[str, str] = {
        re.sub(r"\s+", " ", k).strip(): orig
        for k, orig in zip(lib_keys, lib_originals)
        if not k.startswith("http")
    }

    # ── Phase 1: translate Chinese-text footnotes to English ─────────────────
    phase1_count = 0
    for fn in footnotes:
        if fn.source_type != "source_url" or not fn.bibliographic_info:
            continue
        if not _is_chinese(fn.bibliographic_info):
            continue  # Already English

        normalized_key = re.sub(r"\s+", " ", fn.bibliographic_info).strip()

        # Check library cache before calling Gemini
        if normalized_key in lib_key_index:
            fn.bibliographic_info = lib_key_index[normalized_key]
            print(f"  [Fn {fn.reference_number}] Library cache: {fn.bibliographic_info[:100]}")
            phase1_count += 1
            continue

        known_terms = _extract_known_terms(fn.bibliographic_info, term_glossary, standards)
        print(f"  [Fn {fn.reference_number}] Translating: {fn.bibliographic_info[:80]}…")
        if known_terms != "(none found in glossary)":
            print(f"    Known terms: {known_terms.strip()}")
        translated = _translate_chinese_footnote(fn.bibliographic_info, known_terms, client, first_call)
        _save_to_library(normalized_key, translated)
        fn.bibliographic_info = translated
        phase1_count += 1
        print(f"    → {translated[:100]}")

    if phase1_count:
        print(f"\n  Phase 1 complete: {phase1_count} Chinese footnote(s) translated.\n")

    # ── Phase 2: editor's footnotes for approved M3 quotation matches ────────
    approved_matches: list[QuotationMatch] = [
        qm for qm in state.get("quotation_matches", [])
        if qm.approval_status == "approved"
        and qm.english_equivalent
        and qm.glossary_url
        and "fgsihb.org" not in qm.glossary_url
    ]

    if not approved_matches:
        if not phase1_count:
            print("\nBibliographic enrichment: nothing to process — skipping.")
        return {}

    # Deduplicate by (pair_index, glossary_url)
    seen: set[tuple[int, str]] = set()
    unique_matches: list[QuotationMatch] = []
    for qm in approved_matches:
        key = (qm.pair_index, qm.glossary_url)
        if key not in seen:
            seen.add(key)
            unique_matches.append(qm)

    print(f"Bibliographic enrichment: constructing {len(unique_matches)} editor's footnote(s).\n")

    next_ref = max((fn.reference_number for fn in footnotes), default=0) + 1
    new_footnotes: list[Footnote] = []

    for qm in unique_matches:
        # Check library cache by exact URL key first
        if qm.glossary_url in url_index:
            citation = url_index[qm.glossary_url]
            print(f"  [Editor fn {next_ref}] Library cache (pair {qm.pair_index}): {citation[:100]}")
        else:
            row = url_to_row.get(qm.glossary_url)
            if not row:
                print(f"  Warning: no CSV row for URL {qm.glossary_url} — skipping.")
                continue

            # Build prior context: look for entries from the same series
            series_hints = [
                row.get("other_sources", ""),
                # Extract English title after 》 from references
                re.sub(r"^.*》\s*", "", row.get("references", "")).strip(),
            ]
            prior_context = _find_prior_context(series_hints, lib_keys, lib_originals)

            citation = _build_editor_citation(row, prior_context, client, first_call)
            _save_to_library(qm.glossary_url, citation)
            print(f"  [Editor fn {next_ref}] New (pair {qm.pair_index}): {citation[:100]}")

        fn = Footnote(
            reference_number=next_ref,
            bibliographic_info=citation,
            source_type="editor",
            pair_index=qm.pair_index,
        )
        new_footnotes.append(fn)
        next_ref += 1

    total_source_url = sum(1 for fn in footnotes if fn.source_type == "source_url")
    total_empty = sum(1 for fn in footnotes if not fn.bibliographic_info)
    print(
        f"\nBibliographic enrichment complete: "
        f"{total_source_url} source_url | {len(new_footnotes)} editor | "
        f"{phase1_count} translated | {total_empty} empty"
    )

    return {"footnotes": footnotes + new_footnotes}
