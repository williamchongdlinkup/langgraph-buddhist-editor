"""Compare inline-annotation (A), separate-list (B), and dual-panel (C) translation approaches.

For each paragraph:
  - Run Tracks 1, 2, 3 to collect enrichments
  - A: Gemini sees annotated Chinese only (current approach)
  - B: Gemini sees clean Chinese + a structured term list
  - C: Gemini sees clean Chinese to translate, PLUS the annotated version as a reference panel
  - Print all three translations for manual evaluation
"""
import sys
import time
sys.stdout.reconfigure(encoding="utf-8")

from nodes.ingest import ingest
from nodes.keyword_enrichment import (
    _csv_exact_scan, _csv_fuzzy_scan, _llm_track,
    _load_csv, _load_nti_dict, _init_client,
    _annotate, _merge_enrichments, _load_style_guide,
    _gemini, _TRANSLATE_PROMPT, KeywordEnrichment,
)

# ── Dual-panel prompt (C) ─────────────────────────────────────────────────────

_TRANSLATE_DUAL_PROMPT = """\
You are a specialist translator of Chinese Buddhist texts for Studies on Humanistic Buddhism, \
a peer-reviewed journal.

{style_guide}

---

Translate the original Chinese paragraph below. \
A second, annotated version of the same paragraph is provided as a term reference — \
do not translate the annotated version; use it only to look up preferred English equivalents \
for technical terms as you translate the original.

Three annotation types in the reference version:
- ([term], [english equivalent], [url]) — FGS-standard or corpus-verified equivalent. \
Use it when it fits the register and context. If the annotated rendering clearly belongs \
to a different register or usage, exercise contextual judgment rather than applying it mechanically.
- ([term], [publication title: Title], [url]) — cited work; treat the English as the \
official title.
- ([term], [english equivalent — ref. only], [url]) — NTI Reader general gloss; \
use as background context only, prefer FGS/corpus rendering if available.

When the reference annotation lists multiple alternatives separated by " | ", \
choose the rendering that best fits the institutional or doctrinal context of the sentence.
{quoted_phrases}
Original Chinese (translate this):
{original}

Annotated reference (term lookup only — do not translate this):
{annotated}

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
TRANSLATION: [fluent English following the style guide above]

Return only these two labelled blocks — no other text.\
"""

# ── Separate-list prompt (B) ──────────────────────────────────────────────────

_TRANSLATE_LIST_PROMPT = """\
You are a specialist translator of Chinese Buddhist texts for Studies on Humanistic Buddhism, \
a peer-reviewed journal.

{style_guide}

---

Below is a Chinese paragraph followed by a reference list of technical terms \
and their preferred English renderings.

Reference terms:
{term_list}

Guidelines for using the reference list:
- Terms marked [FGS standard] are authoritative equivalents from the FGS glossary or \
corpus. Use them when they fit the register and context of the sentence. If a rendering \
clearly belongs to a different register or usage, exercise contextual judgment rather \
than applying it mechanically.
- Terms marked [NTI — ref. only] are general Buddhist dictionary glosses, not \
FGS-standardised. Use as background context only; prefer FGS renderings where available.
- When a term has multiple alternatives listed, choose the one that best fits the \
institutional or doctrinal context of the sentence.
- Terms marked [publication title] identify a cited work; treat the English as the \
official title.
{quoted_phrases}
Chinese paragraph:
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
TRANSLATION: [fluent English following the style guide above]

Return only these two labelled blocks — no other text.\
"""


def _build_term_list(enrichments: list[KeywordEnrichment], original_text: str) -> str:
    """Build a structured reference list from merged enrichments."""
    import re
    _is_pub = lambda e: "Publication" in e.category or "出版" in e.category or f"《{e.original_term}》" in original_text
    lines = []
    for enr in sorted(enrichments, key=lambda e: len(e.original_term), reverse=True):
        if enr.source == "nti":
            tag = "[NTI — ref. only]"
        elif _is_pub(enr):
            tag = "[publication title]"
        else:
            tag = "[FGS standard]"
        primary = f"- {enr.original_term} → {enr.english_equivalent}"
        if enr.alternatives:
            alt_strs = []
            for alt_en, alt_src, _, _ in enr.alternatives:
                alt_tag = " (NTI)" if alt_src == "nti" else " (FGS)"
                alt_strs.append(f"{alt_en}{alt_tag}")
            primary += f"  [also: {'; '.join(alt_strs)}]"
        primary += f"  {tag}"
        lines.append(primary)
    return "\n".join(lines) if lines else "(none)"


# ── Setup ─────────────────────────────────────────────────────────────────────

initial_state = {
    "doc_id": "1LdPLHUYWfTg2H9r3dRBDij6SRm5KeBaD-Y2-YszcoFs",
    "no_draft": False,
    "source_urls": [],
    "source_quotations": [],
    "source_text_blocks": [],
    "text_corrections": {},
    "paragraph_pairs": [],
    "footnotes": [],
    "quotation_matches": [],
    "keyword_enrichments": [],
    "annotated_paragraphs": [],
    "grounded_translations": [],
    "verification_results": [],
}

print("Running M1 (ingest)...")
t0 = time.time()
state = {**initial_state, **ingest(initial_state)}
print(f"Ingest: {time.time() - t0:.1f}s\n")

pairs = state.get("paragraph_pairs", [])
print(f"{len(pairs)} paragraph pair(s)\n")

print("Loading CSV, NTI dict, Gemini client, style guide...")
t0 = time.time()
descriptions, descriptions_clean, rows = _load_csv()
chinese_terms = [r.get("chineseTerm", "") for r in rows]
nti_dict = _load_nti_dict()
client = _init_client()
style_guide = _load_style_guide()
first_call = [True]
print(f"Setup: {time.time() - t0:.1f}s  ({len(rows)} FGS rows, {len(nti_dict)} NTI terms)\n")

seen_urls: set[tuple[int, str]] = set()

# ── Per-paragraph ─────────────────────────────────────────────────────────────

for pair in pairs:
    is_heading = "。" not in pair.chinese_text
    print(f"{'═'*70}")
    print(f"[Pair {pair.index}] {pair.chinese_text[:100]}{'…' if len(pair.chinese_text) > 100 else ''}\n")

    # Track 1
    exact_hits = _csv_exact_scan(pair.index, pair.chinese_text, rows, seen_urls, nti_dict)
    print(f"  Track 1: {len(exact_hits)} hit(s)")

    # Track 2
    fuzzy_hits = _csv_fuzzy_scan(
        pair.index, pair.chinese_text,
        descriptions, descriptions_clean, rows,
        seen_urls, client, first_call,
    )
    print(f"  Track 2: {len(fuzzy_hits)} hit(s)")

    # Track 3
    merged_12 = _merge_enrichments(pair.chinese_text, exact_hits + fuzzy_hits)
    annotated_12 = _annotate(pair.chinese_text, merged_12)
    llm_hits = _llm_track(
        pair.index, annotated_12,
        chinese_terms, descriptions_clean, rows,
        seen_urls, client, first_call, nti_dict,
        original_text=pair.chinese_text,
    )
    print(f"  Track 3: {len(llm_hits)} hit(s)")

    enrichments = _merge_enrichments(pair.chinese_text, exact_hits + fuzzy_hits + llm_hits)
    n_alt = sum(len(e.alternatives) for e in enrichments)
    print(f"  Merged: {len(enrichments)} enrichment(s), {n_alt} alternative gloss(es)\n")

    if is_heading or not enrichments:
        print("  [Heading or no enrichments — skipping translation]\n")
        continue

    annotated_text = _annotate(pair.chinese_text, enrichments)
    draft = pair.english_draft or "[No draft available]"

    print(f"{'─'*70}")
    print("EXISTING EDIT (baseline)\n")
    print(draft)
    print()

    # ── Approach A: Inline annotations ────────────────────────────────────────
    print(f"{'─'*70}")
    print("APPROACH A — Inline annotations\n")
    print(f"Annotated text:\n{annotated_text}\n")

    prompt_a = _TRANSLATE_PROMPT.format(
        style_guide=style_guide,
        annotated=annotated_text,
        original=pair.chinese_text,
        english_draft=draft,
        quoted_phrases="",
    )
    t0 = time.time()
    raw_a = _gemini(prompt_a, client, first_call)
    dt_a = time.time() - t0

    analysis_a, translation_a = "", raw_a or "[Gemini error]"
    if raw_a and "TRANSLATION:" in raw_a:
        parts = raw_a.split("TRANSLATION:", 1)
        translation_a = parts[1].strip()
        if "ANALYSIS:" in parts[0]:
            analysis_a = parts[0].replace("ANALYSIS:", "").strip()

    print(f"Analysis ({dt_a:.1f}s):\n{analysis_a}\n")
    print(f"Translation A:\n{translation_a}\n")

    # ── Approach B: Separate list ─────────────────────────────────────────────
    print(f"{'─'*70}")
    print("APPROACH B — Separate reference list\n")

    term_list = _build_term_list(enrichments, pair.chinese_text)
    print(f"Term list:\n{term_list}\n")

    prompt_b = _TRANSLATE_LIST_PROMPT.format(
        style_guide=style_guide,
        term_list=term_list,
        original=pair.chinese_text,
        english_draft=draft,
        quoted_phrases="",
    )
    t0 = time.time()
    raw_b = _gemini(prompt_b, client, first_call)
    dt_b = time.time() - t0

    analysis_b, translation_b = "", raw_b or "[Gemini error]"
    if raw_b and "TRANSLATION:" in raw_b:
        parts = raw_b.split("TRANSLATION:", 1)
        translation_b = parts[1].strip()
        if "ANALYSIS:" in parts[0]:
            analysis_b = parts[0].replace("ANALYSIS:", "").strip()

    print(f"Analysis ({dt_b:.1f}s):\n{analysis_b}\n")
    print(f"Translation B:\n{translation_b}\n")

    # ── Approach C: Dual-panel (clean original + annotated reference) ─────────
    print(f"{'─'*70}")
    print("APPROACH C — Dual-panel (translate original, refer to annotated)\n")

    prompt_c = _TRANSLATE_DUAL_PROMPT.format(
        style_guide=style_guide,
        original=pair.chinese_text,
        annotated=annotated_text,
        english_draft=draft,
        quoted_phrases="",
    )
    t0 = time.time()
    raw_c = _gemini(prompt_c, client, first_call)
    dt_c = time.time() - t0

    analysis_c, translation_c = "", raw_c or "[Gemini error]"
    if raw_c and "TRANSLATION:" in raw_c:
        parts = raw_c.split("TRANSLATION:", 1)
        translation_c = parts[1].strip()
        if "ANALYSIS:" in parts[0]:
            analysis_c = parts[0].replace("ANALYSIS:", "").strip()

    print(f"Analysis ({dt_c:.1f}s):\n{analysis_c}\n")
    print(f"Translation C:\n{translation_c}\n")

    # ── Side-by-side summary ──────────────────────────────────────────────────
    print(f"{'─'*70}")
    print("COMPARISON SUMMARY\n")
    print(f"EXISTING EDIT:\n{draft}\n")
    print(f"A (inline):     \n{translation_a}\n")
    print(f"B (list):       \n{translation_b}\n")
    print(f"C (dual-panel): \n{translation_c}\n")
