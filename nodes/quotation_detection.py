import json
import os
import re
import time

from dotenv import load_dotenv
from google import genai

from state import GeminiQuotaExhausted, PipelineState, QuotationMatch

load_dotenv()

_PROMPT_TEMPLATE = """\
You are a specialist in Chinese Buddhist literature.

Your task: given a Chinese paragraph, find every span of text that is a cited or attributed passage — a complete saying, teaching, verse, named principle, or formal doctrine that the author is quoting OR referencing from an external source (a scripture, a master's writing, an inscription, a published article, a named institutional tenet, etc.).

This includes text inside quotation marks AND unquoted text that the author is clearly citing as a named principle or formal doctrine belonging to a specific person, institution, or text.

INCLUDE spans like these:
- 「弘法是家務，利生是事業」 — a complete attributed teaching (quoted)
- 「一山五嶺天下少，兩院七眾世間稀」 — an inscribed couplet being cited (quoted)
- 「做一個精明強幹的出家僧眾，既能弘法也就能護法，求法更是應行之事。做一個熱忱為教的在家信眾，既能護法也就算幫助弘法。」 — a multi-sentence passage quoted from a published article
- 以文化弘揚佛法、以教育培養人才、以共修淨化人心、以慈善福利社會 — an unquoted formal set of named objectives/principles being cited; the author is attributing this to an institution or named source, not expressing it as their own words
- 大會中由星雲法師遴選聘請各組組長為：一、法務組熊養和（長者）；二、總務組李決和（長者）；… — an entire paragraph that is a verbatim transcription from a primary source document (meeting minutes, official records, constitutions, organizational documents), recognizable by structured numbered/lettered lists (一、二、三… or similar) that read as direct records rather than the author's own prose

DO NOT include spans like these:
- 「護持佛法」 — a short verb phrase used as a label, not a complete attributed saying
- 「勝義僧」 — a Buddhist term being defined
- 「摩迦」 — a name or pen name
- 《維摩詰經》 — a scripture title
- 「宜蘭念佛會章程」、「宜蘭念佛會信徒申請助念須知」、「宜蘭念佛會成立以來工作報告」 — official document/record/report titles listed as items in a sentence; these are titles being referenced, not passages being quoted. The key signal is that they are short noun phrases ending in words like 章程、須知、報告、名單、明細表、項目 and appear in a series
- General narrative description or analysis written by the author in their own voice

Span rules:
- Each separate pair of quotation marks (「...」 or 『...』) that qualifies is a separate entry.
- If one pair of quotation marks spans multiple sentences, return its entire contents as ONE entry.
- For unquoted attributed principles, return only the cited span itself — not the surrounding narrative sentence.
- For a verbatim transcription that constitutes the entire paragraph, return the full paragraph text as one entry.
- A paragraph may yield multiple entries; return all that qualify.

Return ONLY a JSON object: {{"quotations": ["span1", "span2", ...]}} or {{"quotations": []}} if none qualify.

Paragraph:
{chinese_text}"""

_MODEL = "gemini-3.1-flash-lite"
_SECONDS_PER_CALL = 4


def _is_quota_error(err_str: str) -> bool:
    return "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower()


def _init_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise ValueError("GEMINI_API_KEY is not set in .env")
    return genai.Client(api_key=api_key)


_ATTRIBUTION_VERBS = re.compile(
    r"[說道]|提到|表示|指出|寫到|寫道|曾說|回憶|認為|形容|強調|呼籲|建議|主張|宣稱|聲稱"
)


def _likely_has_quotation(text: str) -> bool:
    """Return True if this paragraph is worth sending to Gemini for quotation detection.

    Skip paragraphs that have no signals of attributed speech or citation:
    - Too short to contain a meaningful quotation (section headings, list labels)
    - No quotation marks, no attribution verbs, and no colon introducing a quote
    """
    if len(text) < 20:
        return False
    if "「" in text or "』" in text:
        return True
    if _ATTRIBUTION_VERBS.search(text):
        return True
    # Colon in a longer paragraph often introduces a quotation or attributed list
    if "：" in text and len(text) >= 50:
        return True
    return False


def _extract_marked_quotes(text: str) -> list[str]:
    """Extract content of all top-level 「...」 spans from Chinese text."""
    return re.findall(r"「([^「」]+)」", text)


def _find_source_quotations(chinese_text: str, source_quotations: list[str]) -> list[str]:
    """Return quotation spans confirmed by the source URL for this paragraph.

    Forward: source quotation is a substring of the paragraph (e.g. a single
    inline citation within a longer paragraph).
    Reverse: the entire paragraph is contained within a source block quotation
    (e.g. one numbered item from a multi-paragraph bold block). In this case
    the paragraph itself is the quotation span.
    """
    matches = []
    for q in source_quotations:
        if q in chinese_text:
            matches.append(q)
        elif chinese_text in q:
            matches.append(chinese_text)
    return matches


def quotation_detection(state: PipelineState) -> dict:
    client = _init_client()
    pairs = state["paragraph_pairs"]
    source_quotations = state.get("source_quotations", [])
    corrections = state.get("text_corrections", {})
    matches: list[QuotationMatch] = []

    skipped_gemini = 0
    gemini_call_count = 0
    first_gemini = True

    print(f"\nQuotation detection: {len(pairs)} paragraph(s) total\n")

    try:
        for pair in pairs:
            chinese_text = corrections.get(pair.index, pair.chinese_text)

            # Source URL match takes priority — skip Gemini entirely
            source_found = _find_source_quotations(chinese_text, source_quotations)
            if source_found:
                print(f"  [Pair {pair.index}] {len(source_found)} quotation(s) from source URL(s):")
                for span in source_found:
                    print(f"    「{span[:60]}{'…' if len(span) > 60 else ''}」")
                    matches.append(QuotationMatch(pair_index=pair.index, detected_quotation=span))
                continue

            # Baseline: extract all explicitly 「」-marked spans
            marked = _extract_marked_quotes(chinese_text)
            seen_spans: set[str] = set(marked)
            for span in marked:
                matches.append(QuotationMatch(pair_index=pair.index, detected_quotation=span))

            # Gemini: supplement with unquoted/unmarked attributions
            if not _likely_has_quotation(chinese_text):
                skipped_gemini += 1
                if marked:
                    print(f"  [Pair {pair.index}] {len(marked)} marked quote(s); skipped Gemini")
                    for span in marked:
                        print(f"    「{span[:60]}{'…' if len(span) > 60 else ''}」")
                continue

            if not first_gemini:
                time.sleep(_SECONDS_PER_CALL)
            first_gemini = False
            gemini_call_count += 1

            prompt = _PROMPT_TEMPLATE.format(chinese_text=chinese_text)
            raw = None
            for attempt in range(3):
                try:
                    response = client.models.generate_content(model=_MODEL, contents=prompt)
                    raw = response.text.strip()
                    break
                except Exception as e:
                    err_str = str(e)
                    if _is_quota_error(err_str):
                        raise GeminiQuotaExhausted(str(e)) from e
                    retry_match = re.search(r"retry[^0-9]*(\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
                    wait = float(retry_match.group(1)) + 2 if retry_match else 30
                    if attempt < 2:
                        print(f"  [Pair {pair.index}] Rate limit hit — waiting {wait:.0f}s then retrying (attempt {attempt + 1}/3)…")
                        time.sleep(wait)
                    else:
                        print(f"  [Pair {pair.index}] Gemini error after 3 attempts ({e}); using marked spans only.")
                        if marked:
                            for span in marked:
                                print(f"    「{span[:60]}{'…' if len(span) > 60 else ''}」")
            if raw is None:
                continue

            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            try:
                data = json.loads(raw)
                gemini_spans = data.get("quotations", [])
            except (json.JSONDecodeError, AttributeError):
                gemini_spans = []

            _MARKS = re.compile(r"^[「『]|[」』]$")
            new_from_gemini = []
            for span in gemini_spans:
                normalized = _MARKS.sub("", span).strip()
                if normalized not in seen_spans:
                    seen_spans.add(normalized)
                    matches.append(QuotationMatch(pair_index=pair.index, detected_quotation=normalized))
                    new_from_gemini.append(normalized)

            all_spans = marked + new_from_gemini
            if all_spans:
                label_parts = []
                if marked:
                    label_parts.append(f"{len(marked)} marked")
                if new_from_gemini:
                    label_parts.append(f"{len(new_from_gemini)} from Gemini")
                print(f"  [Pair {pair.index}] {len(all_spans)} quotation(s) detected ({', '.join(label_parts)}):")
                for span in all_spans:
                    print(f"    「{span[:60]}{'…' if len(span) > 60 else ''}」")
            else:
                print(f"  [Pair {pair.index}] No quotations.")

    except GeminiQuotaExhausted as e:
        print(f"\n  [quotation_detection] Gemini quota exhausted — stopping early ({e}).")
        print(f"  Retaining {len(matches)} match(es) from paragraphs processed so far.")

    print(f"\n  Pre-filter summary: {skipped_gemini} paragraph(s) skipped Gemini, "
          f"{gemini_call_count} sent to Gemini")

    return {"quotation_matches": matches}
