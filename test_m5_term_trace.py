"""Trace exactly which FGS rows are matched, their categories, and what annotation label
each enrichment receives — revealing where conceptual-term logic vs publication-title
logic is applied correctly or incorrectly.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from nodes.ingest import ingest
from nodes.keyword_enrichment import (
    _csv_exact_scan, _load_csv, _load_nti_dict,
    _merge_enrichments, _is_publication, _annotate,
    KeywordEnrichment,
)

initial_state = {
    "doc_id": "1LdPLHUYWfTg2H9r3dRBDij6SRm5KeBaD-Y2-YszcoFs",
    "no_draft": False,
    "source_urls": [], "source_quotations": [], "source_text_blocks": [],
    "text_corrections": {}, "paragraph_pairs": [], "footnotes": [],
    "quotation_matches": [], "keyword_enrichments": [], "annotated_paragraphs": [],
    "grounded_translations": [], "verification_results": [],
}

state = {**initial_state, **ingest(initial_state)}
pairs = state.get("paragraph_pairs", [])

descriptions, descriptions_clean, rows = _load_csv()
nti_dict = _load_nti_dict()

# Build URL → full row lookup for tracing
url_to_row: dict[str, dict] = {}
for row in rows:
    url = row.get("url", "").strip()
    if url:
        url_to_row[url] = row

# Derive what annotation label _annotate would assign
def label_for(enr: KeywordEnrichment, text: str) -> str:
    if _is_publication(enr, text):
        if enr.sanskrit:
            return f"publication title: {enr.english_equivalent} ({enr.sanskrit})"
        return f"publication title: {enr.english_equivalent}"
    elif enr.source == "nti":
        return f"{enr.english_equivalent} — ref. only"
    else:
        return enr.english_equivalent

seen_urls: set[tuple[int, str]] = set()

for pair in pairs:
    if "。" not in pair.chinese_text:
        continue

    exact_hits = _csv_exact_scan(pair.index, pair.chinese_text, rows, seen_urls, nti_dict)
    enrichments = _merge_enrichments(pair.chinese_text, exact_hits)

    print(f"Paragraph {pair.index} — {len(enrichments)} enrichment(s) from Track 1\n")
    print(f"{'term':<14} {'chars':>5}  {'source':<12}  {'label → Gemini':<52}  category")
    print("─" * 120)

    for enr in enrichments:
        label = label_for(enr, pair.chinese_text)
        row = url_to_row.get(enr.url, {})
        category = row.get("category", enr.source_label or "")
        flag = ""
        if enr.source == "csv_exact" and not _is_publication(enr, pair.chinese_text):
            # Check if the category suggests this is actually a titled work, not a concept
            cat_lower = category.lower()
            if any(k in cat_lower for k in ("calligraphy", "poetry", "一筆字", "poem", "song", "偈")):
                flag = "  ⚠ TITLED WORK — treated as conceptual term"
        print(f"  {enr.original_term:<12} {len(enr.original_term):>5}  [{enr.source:<10}]  {label:<52}  {category}{flag}")
        if enr.alternatives:
            for alt_en, alt_src, alt_lbl, alt_url in enr.alternatives:
                alt_row = url_to_row.get(alt_url, {})
                alt_cat = alt_row.get("category", alt_lbl or "")
                alt_flag = ""
                if alt_src not in ("nti",):
                    alt_cat_lower = alt_cat.lower()
                    if any(k in alt_cat_lower for k in ("calligraphy", "poetry", "一筆字", "poem", "song", "偈")):
                        alt_flag = "  ⚠ TITLED WORK"
                print(f"    ↳ alt [{alt_src:<9}]  {alt_en:<52}  {alt_cat}{alt_flag}")

    print()

    # Now show per-sentence breakdown
    import re
    sentences = [s.strip() + "。" for s in pair.chinese_text.split("。") if s.strip()]
    print("Per-sentence term mapping:\n")
    for i, sent in enumerate(sentences, 1):
        sent_enr = [e for e in enrichments if e.original_term in sent]
        print(f"  S{i}: {sent[:70]}{'…' if len(sent) > 70 else ''}")
        if not sent_enr:
            print("       (no enrichments)")
        for e in sent_enr:
            label = label_for(e, pair.chinese_text)
            row = url_to_row.get(e.url, {})
            category = row.get("category", "")
            cat_lower = category.lower()
            is_titled = any(k in cat_lower for k in ("calligraphy", "poetry", "一筆字", "poem", "song", "偈"))
            flag = "  ⚠ TITLED WORK" if is_titled and e.source != "nti" and not _is_publication(e, pair.chinese_text) else ""
            print(f"       · {e.original_term:<12}  [{e.source:<10}]  → \"{label[:50]}\"{flag}")
        print()
