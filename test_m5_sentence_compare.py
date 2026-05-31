"""Sentence-by-sentence comparison: Approach C (dual-panel) vs the existing human edit.

Splits the paragraph on 。, filters enrichments per sentence, calls Gemini once per
sentence using the dual-panel format, then prints C vs the existing edit side by side.
"""
import re
import sys
import time
sys.stdout.reconfigure(encoding="utf-8")

from nodes.ingest import ingest
from nodes.keyword_enrichment import (
    _csv_exact_scan, _csv_fuzzy_scan, _llm_track,
    _load_csv, _load_nti_dict, _init_client,
    _annotate, _merge_enrichments, _load_style_guide,
    _gemini, KeywordEnrichment,
)

# ── Sentence-level dual-panel prompt ─────────────────────────────────────────
# Lighter than the full paragraph prompt: no sentence-structure ANALYSIS block,
# just a clean translation with term lookup from the annotated reference.

_SENTENCE_DUAL_PROMPT = """\
You are a specialist translator of Chinese Buddhist texts for Studies on Humanistic Buddhism, \
a peer-reviewed journal.

{style_guide}

---

Translate the Chinese sentence below. An annotated reference version of the same sentence \
is provided — use it only to look up preferred English equivalents for technical terms. \
Do not translate the annotated version.

Annotation types in the reference:
- ([term], [english equivalent], [url]) — FGS-standard equivalent; use when contextually apt.
- ([term], [publication title: Title], [url]) — cited work title.
- ([term], [english equivalent — ref. only], [url]) — NTI Reader general gloss; \
background context only, prefer FGS rendering if available.
- Multiple alternatives separated by " | ": choose the rendering that best fits the \
institutional or doctrinal context; prefer the first (primary) option.

Chinese 「」 brackets: (1) direct speech/cited text — retain quotation marks; \
(2) named entities — drop quotation marks, treat as proper noun.

Original sentence (translate this):
{original}

Annotated reference (term lookup only):
{annotated}

Return only the translation — no labels, no analysis.\
"""


def _split_chinese_sentences(text: str) -> list[str]:
    """Split on 。, keeping the punctuation with each sentence."""
    parts = re.split(r'(。)', text)
    sentences = []
    i = 0
    while i < len(parts):
        chunk = parts[i]
        if i + 1 < len(parts) and parts[i + 1] == '。':
            chunk += '。'
            i += 2
        else:
            i += 1
        chunk = chunk.strip()
        if chunk:
            sentences.append(chunk)
    return sentences


def _split_english_sentences(text: str) -> list[str]:
    """Split English text into sentences on '. ' boundaries."""
    # Split on period followed by space and capital letter, or end of string
    parts = re.split(r'(?<=\.)\s+(?=[A-Z])', text.strip())
    return [p.strip() for p in parts if p.strip()]


def _filter_enrichments(
    sentence: str,
    enrichments: list[KeywordEnrichment],
) -> list[KeywordEnrichment]:
    """Return only enrichments whose original_term appears in this sentence."""
    return [e for e in enrichments if e.original_term in sentence]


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
    if is_heading:
        print(f"[Pair {pair.index}] Heading — skipping.\n")
        continue

    print(f"{'═'*70}")
    print(f"[Pair {pair.index}]\n")

    # Collect enrichments for the full paragraph
    exact_hits = _csv_exact_scan(pair.index, pair.chinese_text, rows, seen_urls, nti_dict)
    fuzzy_hits = _csv_fuzzy_scan(
        pair.index, pair.chinese_text,
        descriptions, descriptions_clean, rows,
        seen_urls, client, first_call,
    )
    merged_12 = _merge_enrichments(pair.chinese_text, exact_hits + fuzzy_hits)
    annotated_12 = _annotate(pair.chinese_text, merged_12)
    llm_hits = _llm_track(
        pair.index, annotated_12,
        chinese_terms, descriptions_clean, rows,
        seen_urls, client, first_call, nti_dict,
        original_text=pair.chinese_text,
    )
    enrichments = _merge_enrichments(pair.chinese_text, exact_hits + fuzzy_hits + llm_hits)
    print(f"  {len(enrichments)} enrichment(s), {sum(len(e.alternatives) for e in enrichments)} alternative(s)\n")

    # Split into sentences
    zh_sentences = _split_chinese_sentences(pair.chinese_text)
    en_sentences = _split_english_sentences(pair.english_draft or "")

    print(f"  Chinese: {len(zh_sentences)} sentence(s)  |  Existing edit: {len(en_sentences)} sentence(s)\n")

    # Print existing edit sentences numbered for reference
    print("EXISTING EDIT (reference):")
    for i, s in enumerate(en_sentences, 1):
        print(f"  [{i}] {s}")
    print()

    # Per-sentence loop
    for i, zh_sent in enumerate(zh_sentences, 1):
        print(f"{'─'*70}")
        print(f"Sentence {i} (Chinese):\n  {zh_sent}\n")

        sent_enrichments = _filter_enrichments(zh_sent, enrichments)
        if sent_enrichments:
            annotated_sent = _annotate(zh_sent, sent_enrichments)
        else:
            annotated_sent = zh_sent

        print(f"  [{len(sent_enrichments)} term(s) annotated]")
        if sent_enrichments:
            for e in sent_enrichments:
                alt_note = f"  +{len(e.alternatives)} alt(s)" if e.alternatives else ""
                print(f"    · {e.original_term} → {e.english_equivalent[:55]}{alt_note}")
        print()

        prompt = _SENTENCE_DUAL_PROMPT.format(
            style_guide=style_guide,
            original=zh_sent,
            annotated=annotated_sent,
        )
        t0 = time.time()
        translation_c = _gemini(prompt, client, first_call) or "[Gemini error]"
        dt = time.time() - t0
        # Strip any accidental label prefix
        translation_c = re.sub(r'^TRANSLATION:\s*', '', translation_c.strip())

        print(f"C ({dt:.1f}s):\n  {translation_c}\n")

        # Print matching existing edit sentence(s)
        # Best-effort: sentence i maps to en_sentences[i-1] if available;
        # if the last Chinese sentence maps to multiple English sentences, show all remaining.
        if i == len(zh_sentences) and len(en_sentences) >= i:
            existing = "  /  ".join(en_sentences[i - 1:])
        elif i <= len(en_sentences):
            existing = en_sentences[i - 1]
        else:
            existing = "(no corresponding existing sentence)"

        print(f"Existing edit:\n  {existing}\n")
