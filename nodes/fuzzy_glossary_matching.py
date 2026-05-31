import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from google import genai
from rapidfuzz import fuzz, process

from state import PipelineState, QuotationMatch

load_dotenv()

_CSV_PATHS = [
    "01 fgsihb_all_forAutomation.csv",
    "foguangpedia/foguangpedia_corpus.csv",
]
_MODEL = "gemini-3.1-flash-lite"
_SECONDS_PER_CALL = 4
_MIN_PHRASE_LEN = 4

# Two-track matching strategy:
#   Short quotations (10–50 chars): partial_ratio at high cutoff — finds the
#     quotation appearing nearly verbatim *inside* a description (e.g. couplets
#     embedded in the description_zh of a term entry like 弘法).
#   Long quotations (>50 chars): fuzz.ratio — the quotation must resemble the
#     description as a whole, not just be a substring.
_SHORT_QUOTATION_MAX = 50
_SHORT_MATCH_CUTOFF = 90
_LONG_MATCH_CUTOFF = 70

# Density guard applies to long-track only (partial_ratio is already substring-anchored).
_MIN_DENSITY = 0.02

_EXTRACTION_PROMPT = """\
You are a specialist in Chinese Buddhist literature.

The following is a description from the FGS glossary:
{description_zh}

A passage was detected in a document:
{detected_quotation}

Extract the exact phrase or citation from the glossary description that most directly \
corresponds to the detected passage. Return only the extracted phrase, nothing else.
If no phrase in the description corresponds to the detected passage, return exactly: NO_MATCH"""

_NO_MATCH_SENTINEL = "NO_MATCH"

# ： included so that 1、與佛接心：... splits into 與佛接心 as a standalone candidate
_PUNCT = re.compile(r"[，。！？；：]")
_QUOTE_MARKS = re.compile(r"[「」『』]")

# Arabic-to-Chinese numeral map for list-marker normalisation (；2、 → 二、).
# Glossary descriptions store numbered lists with Chinese numerals; source documents
# sometimes use Arabic numerals with semicolon separators, causing a ~5% score gap
# that pushes partial_ratio below the 90-point cutoff.
_ARABIC_ZH = {"1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
               "6": "六", "7": "七", "8": "八", "9": "九"}
_LIST_MARKER_RE = re.compile(r"；(\d)、")

# Candidates matching these patterns are never meaningful glossary terms:
# - standalone years (e.g. 1945年) — match author birth years in descriptions
# - short attribution phrases (e.g. 大師表示, 但大師說) — narrative connectors
_SKIP_CANDIDATE = re.compile(
    r"^\d{4}年\d*$"                               # standalone year
    r"|^.{2,10}(?:表示|說道?|指出|提及|提到|談到|謂|云)$"  # attribution phrase ≤ 10 chars
)


def _init_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise ValueError("GEMINI_API_KEY is not set in .env")
    return genai.Client(api_key=api_key)


def _strip_pinyin(text: str) -> str:
    """Remove pinyin romanization lines and numbering from description_zh, keeping only Chinese."""
    lines = text.split("\n")
    chinese_lines = [l for l in lines if re.search(r"[一-鿿]", l)]
    stripped = [re.sub(r"^\d+\.\s*", "", l).strip() for l in chinese_lines]
    return " ".join(stripped)


def _candidate_phrases(text: str, full_min_len: int = 3, clause_splits: bool = True) -> list[str]:
    """Generate all candidate phrases to try matching against the glossary.

    Yields (in order): full text, inner-quoted content, and optionally clause splits.
    All candidates are deduplicated, stripped of quotation marks, and length-filtered.
    full_min_len applies only to the top-level text; sub-phrases use _MIN_PHRASE_LEN.
    Pass clause_splits=False when matching whole quotations (M4b) to avoid sub-term
    fishing — clause-level term matching is handled by M5.
    """
    seen: set[str] = set()
    result: list[str] = []

    def add(phrase: str, min_len: int = _MIN_PHRASE_LEN) -> None:
        p = _QUOTE_MARKS.sub("", phrase).strip()
        # Strip leading list markers like 1、 2、
        p = re.sub(r"^\d+[、．.]\s*", "", p).strip()
        if p and len(p) >= min_len and p not in seen and not _SKIP_CANDIDATE.search(p):
            seen.add(p)
            result.append(p)

    add(text, min_len=full_min_len)
    # If the text uses Arabic list markers (；2、；3、), also try a variant with
    # Chinese numerals (二、三、) so it aligns with glossary description_zh format.
    if _LIST_MARKER_RE.search(text):
        normalised = _LIST_MARKER_RE.sub(
            lambda m: _ARABIC_ZH.get(m.group(1), m.group(1)) + "、", text
        )
        add(normalised, min_len=full_min_len)
    for p in re.findall(r"『([^』]+)』", text):
        add(p)
    inner_stripped = re.sub(r"^「|」$", "", text)
    for p in re.findall(r"「([^「」]+)」", inner_stripped):
        add(p)
    if clause_splits:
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
        clean_desc = _strip_pinyin(desc)
        if clean_desc and len(clean_desc) >= _MIN_PHRASE_LEN:
            clean = clean_desc
        elif clean_desc:
            # Short description (e.g. 走出去, 3 chars): combine with chineseTerm so the
            # description content stays matchable without losing the term anchor.
            combined = clean_desc + " " + term
            clean = combined if len(combined) >= _MIN_PHRASE_LEN else ""
        else:
            # No description: use chineseTerm as fallback
            clean = term if len(term) >= _MIN_PHRASE_LEN else ""
        descriptions_clean.append(clean)
    rows = df.to_dict(orient="records")
    return descriptions, descriptions_clean, rows


def _match_candidates(
    pair_index: int,
    candidates: list[str],
    descriptions: list[str],
    descriptions_clean: list[str],
    rows: list[dict],
    client: genai.Client,
    seen_pair_csv: set[tuple[int, int]],
    first_gemini_call: list[bool],
) -> list[tuple[str, str, str, float, int]]:
    """Fuzzy-match candidates against the glossary, validate each hit with Gemini.

    Returns a list of approved hits: (candidate, matched_desc, english, score, csv_idx).
    Updates seen_pair_csv with confirmed (pair_index, csv_idx) pairs to avoid duplicates
    across passes.
    """
    approved: list[tuple[str, str, str, float, int]] = []
    seen_indices = {idx for (pi, idx) in seen_pair_csv if pi == pair_index}

    for candidate in candidates:
        short_track = len(candidate) <= _SHORT_QUOTATION_MAX
        scorer = fuzz.partial_ratio if short_track else fuzz.ratio
        cutoff = _SHORT_MATCH_CUTOFF if short_track else _LONG_MATCH_CUTOFF

        result = process.extractOne(
            candidate, descriptions_clean, scorer=scorer, score_cutoff=cutoff
        )
        if result is None:
            continue
        _, score, idx = result
        if idx in seen_indices:
            continue
        # Density check: applied to both tracks. Short couplets (e.g. 向困難挑戰, 5 chars)
        # are intentional when found inside a concise glossary definition, but are noise
        # when they appear trivially as substrings of a 10,000-char book chapter.
        corpus_entry = descriptions_clean[idx]
        if corpus_entry and len(candidate) / len(corpus_entry) < _MIN_DENSITY:
            continue
        seen_indices.add(idx)

        matched_desc = descriptions[idx] or rows[idx]["chineseTerm"]
        track_label = "partial" if short_track else "ratio"

        if not first_gemini_call[0]:
            time.sleep(_SECONDS_PER_CALL)
        first_gemini_call[0] = False

        prompt = _EXTRACTION_PROMPT.format(
            description_zh=matched_desc, detected_quotation=candidate
        )
        try:
            response = client.models.generate_content(model=_MODEL, contents=prompt)
            llm_phrase = response.text.strip()
        except Exception as e:
            print(f"  [Pair {pair_index}] Gemini error ({e}); skipping candidate.")
            continue

        if _NO_MATCH_SENTINEL in llm_phrase:
            print(f"  [Pair {pair_index}] [{track_label}:{score:.0f}] NO_MATCH from Gemini — skipped")
            continue

        english = rows[idx]["description_en"] or rows[idx]["englishTitle"]
        seen_pair_csv.add((pair_index, idx))
        approved.append((candidate, matched_desc, english, score, idx, track_label))

    return approved


_MIN_QUOTATION_LEN = 10  # shorter spans are single terms/labels — handled by M5


def fuzzy_glossary_matching(state: PipelineState) -> dict:
    quotation_matches = state.get("quotation_matches", [])

    if not quotation_matches:
        print("\nFuzzy glossary matching: no quotation matches to process.")
        return {}

    descriptions, descriptions_clean, rows = _load_csv()
    client = _init_client()

    approved = 0
    skipped = 0
    too_short = 0
    extra_matches: list[QuotationMatch] = []
    seen_pair_csv: set[tuple[int, int]] = set()
    first_gemini_call = [True]

    eligible = [m for m in quotation_matches if len(m.detected_quotation) >= _MIN_QUOTATION_LEN]
    too_short = len(quotation_matches) - len(eligible)
    print(f"\nFuzzy glossary matching: {len(quotation_matches)} detected quotation(s) "
          f"({too_short} short terms skipped, {len(eligible)} eligible)\n")

    for match in eligible:
        candidates = _candidate_phrases(match.detected_quotation, clause_splits=False)
        hits = _match_candidates(
            match.pair_index, candidates, descriptions, descriptions_clean,
            rows, client, seen_pair_csv, first_gemini_call,
        )

        if not hits:
            display_q = match.detected_quotation[:60] + ("…" if len(match.detected_quotation) > 60 else "")
            print(f"  No match [Pair {match.pair_index}]: 「{display_q}」 — skipped")
            skipped += 1
            continue

        candidate, matched_desc, english, score, csv_idx, track_label = hits[0]
        display_q = candidate[:60] + ("…" if len(candidate) > 60 else "")
        qualifier = "" if candidate == _QUOTE_MARKS.sub("", match.detected_quotation).strip() else f" (via 「{display_q}」)"
        print(f"  Auto-approved [Pair {match.pair_index}] [{track_label}:{score:.0f}]{qualifier}: → {english}")

        match.matched_phrase = candidate
        match.matched_glossary_entry = matched_desc
        match.match_confidence = score
        match.english_equivalent = english
        match.llm_extracted_phrase = candidate
        match.approval_status = "approved"
        match.glossary_url = rows[csv_idx]["url"]
        approved += 1

        for candidate, matched_desc, english, score, csv_idx, track_label in hits[1:]:
            display_q = candidate[:60] + ("…" if len(candidate) > 60 else "")
            print(f"  Auto-approved [Pair {match.pair_index}] [{track_label}:{score:.0f}] (via 「{display_q}」): → {english}")
            extra_matches.append(QuotationMatch(
                pair_index=match.pair_index,
                detected_quotation=match.detected_quotation,
                matched_phrase=candidate,
                matched_glossary_entry=matched_desc,
                match_confidence=score,
                english_equivalent=english,
                llm_extracted_phrase=candidate,
                approval_status="approved",
                glossary_url=rows[csv_idx]["url"],
            ))
            approved += 1

    parts = [f"{approved} approved"]
    if skipped:
        parts.append(f"{skipped} no match")
    if too_short:
        parts.append(f"{too_short} short terms deferred to M5")
    print(f"\nFuzzy glossary matching complete: {', '.join(parts)}.")
    return {"quotation_matches": extra_matches} if extra_matches else {}
