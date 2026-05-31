"""Run M1 (ingest) then Track 1 (CSV exact scan) only — no Gemini calls."""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from nodes.ingest import ingest
from nodes.keyword_enrichment import _csv_exact_scan, _load_csv

initial_state = {
    "doc_id": "1LdPLHUYWfTg2H9r3dRBDij6SRm5KeBaD-Y2-YszcoFs",
    "no_draft": True,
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
state = {**initial_state, **ingest(initial_state)}

pairs = state.get("paragraph_pairs", [])
print(f"Ingest complete: {len(pairs)} paragraph pair(s)\n")

print("Loading CSV...")
descriptions, descriptions_clean, rows = _load_csv()
print(f"CSV loaded: {len(rows)} rows\n")

seen_urls: set[tuple[int, str]] = set()

for pair in pairs:
    hits = _csv_exact_scan(pair.index, pair.chinese_text, rows, seen_urls)
    print(f"[Pair {pair.index}] Chinese: {pair.chinese_text[:80]}{'…' if len(pair.chinese_text) > 80 else ''}")
    if hits:
        for h in hits:
            print(f"  ✓ [{h.source}] {h.original_term} → {h.english_equivalent[:80]}")
            print(f"    url: {h.url}")
    else:
        print(f"  (no exact matches)")
    print()
