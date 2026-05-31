"""Run M1 (ingest) then Track 1 + Track 2 with per-track timing."""
import sys
import time
sys.stdout.reconfigure(encoding="utf-8")

from nodes.ingest import ingest
from nodes.keyword_enrichment import (
    _csv_exact_scan, _csv_fuzzy_scan, _load_csv, _load_nti_dict, _init_client
)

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
t0 = time.time()
state = {**initial_state, **ingest(initial_state)}
print(f"Ingest: {time.time() - t0:.1f}s\n")

pairs = state.get("paragraph_pairs", [])
print(f"{len(pairs)} paragraph pair(s)\n")

print("Loading CSV, NTI dict, and Gemini client...")
t0 = time.time()
descriptions, descriptions_clean, rows = _load_csv()
nti_dict = _load_nti_dict()
client = _init_client()
first_call = [True]
print(f"Setup: {time.time() - t0:.1f}s  ({len(rows)} FGS rows, {len(nti_dict)} NTI terms)\n")

seen_urls: set[tuple[int, str]] = set()
total_exact = 0
total_fuzzy = 0
t_exact_total = 0.0
t_fuzzy_total = 0.0

for pair in pairs:
    print(f"{'─'*60}")
    print(f"[Pair {pair.index}] {pair.chinese_text[:80]}{'…' if len(pair.chinese_text) > 80 else ''}\n")

    # Track 1
    t0 = time.time()
    exact_hits = _csv_exact_scan(pair.index, pair.chinese_text, rows, seen_urls, nti_dict)
    dt_exact = time.time() - t0
    t_exact_total += dt_exact
    total_exact += len(exact_hits)
    print(f"  Track 1 — csv_exact: {dt_exact:.2f}s  ({len(exact_hits)} hit(s))")
    for h in exact_hits:
        print(f"    ✓ {h.original_term} → {h.english_equivalent[:60]}")

    # Track 2
    t0 = time.time()
    fuzzy_hits = _csv_fuzzy_scan(
        pair.index, pair.chinese_text,
        descriptions, descriptions_clean, rows,
        seen_urls, client, first_call,
    )
    dt_fuzzy = time.time() - t0
    t_fuzzy_total += dt_fuzzy
    total_fuzzy += len(fuzzy_hits)
    print(f"  Track 2 — csv_fuzzy: {dt_fuzzy:.2f}s  ({len(fuzzy_hits)} hit(s))")
    for h in fuzzy_hits:
        print(f"    ✓ {h.original_term} → {h.english_equivalent[:60]}")
    print()

print(f"{'═'*60}")
print(f"Total  Track 1: {t_exact_total:.2f}s  →  {total_exact} hit(s)")
print(f"Total  Track 2: {t_fuzzy_total:.2f}s  →  {total_fuzzy} hit(s)")
print(f"Grand total:    {t_exact_total + t_fuzzy_total:.2f}s  →  {total_exact + total_fuzzy} hit(s)")
