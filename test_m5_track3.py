"""Run M1 then Tracks 1, 2, and 3 with per-track timing."""
import sys
import time
sys.stdout.reconfigure(encoding="utf-8")

from nodes.ingest import ingest
from nodes.keyword_enrichment import (
    _csv_exact_scan, _csv_fuzzy_scan, _llm_track,
    _load_csv, _load_nti_dict, _init_client, _annotate, _merge_enrichments,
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
chinese_terms = [r.get("chineseTerm", "") for r in rows]
nti_dict = _load_nti_dict()
client = _init_client()
first_call = [True]
print(f"Setup: {time.time() - t0:.1f}s  ({len(rows)} FGS rows, {len(nti_dict)} NTI terms)\n")

seen_urls: set[tuple[int, str]] = set()
totals = {"exact": 0, "fuzzy": 0, "llm": 0}
times  = {"exact": 0.0, "fuzzy": 0.0, "llm": 0.0}

for pair in pairs:
    print(f"{'─'*60}")
    print(f"[Pair {pair.index}] {pair.chinese_text[:80]}{'…' if len(pair.chinese_text) > 80 else ''}\n")

    # Track 1
    t0 = time.time()
    exact_hits = _csv_exact_scan(pair.index, pair.chinese_text, rows, seen_urls, nti_dict)
    dt = time.time() - t0
    times["exact"] += dt
    totals["exact"] += len(exact_hits)
    print(f"  Track 1 — csv_exact+nti+contain: {dt:.2f}s  ({len(exact_hits)} hit(s))")
    for h in exact_hits:
        alt_note = f"  [{len(h.alternatives)} alt(s)]" if h.alternatives else ""
        print(f"    ✓ [{h.source}] {h.original_term} → {h.english_equivalent[:60]}{alt_note}")

    # Track 2
    t0 = time.time()
    fuzzy_hits = _csv_fuzzy_scan(
        pair.index, pair.chinese_text,
        descriptions, descriptions_clean, rows,
        seen_urls, client, first_call,
    )
    dt = time.time() - t0
    times["fuzzy"] += dt
    totals["fuzzy"] += len(fuzzy_hits)
    print(f"  Track 2 — csv_fuzzy: {dt:.2f}s  ({len(fuzzy_hits)} hit(s))")
    for h in fuzzy_hits:
        print(f"    ✓ {h.original_term} → {h.english_equivalent[:60]}")

    # Track 3 — pass annotated text so Gemini sees what's already covered,
    # but check term presence against the original Chinese text
    merged_12 = _merge_enrichments(pair.chinese_text, exact_hits + fuzzy_hits)
    annotated = _annotate(pair.chinese_text, merged_12)
    t0 = time.time()
    llm_hits = _llm_track(
        pair.index, annotated,
        chinese_terms, descriptions_clean, rows,
        seen_urls, client, first_call, nti_dict,
        original_text=pair.chinese_text,
    )
    dt = time.time() - t0
    times["llm"] += dt
    totals["llm"] += len(llm_hits)
    print(f"  Track 3 — llm_track: {dt:.2f}s  ({len(llm_hits)} hit(s))")
    for h in llm_hits:
        print(f"    ✓ [{h.source}] {h.original_term} → {h.english_equivalent[:60]}")
    # Show any alternatives produced by Track 1 merging
    for h in merged_12:
        if h.alternatives:
            for alt_en, alt_src, alt_lbl, alt_url in h.alternatives:
                print(f"    ↳ alt [{alt_src}] {h.original_term} → {alt_en[:60]}")
    print()

print(f"{'═'*60}")
print(f"Total  Track 1: {times['exact']:.2f}s  →  {totals['exact']} hit(s)")
print(f"Total  Track 2: {times['fuzzy']:.2f}s  →  {totals['fuzzy']} hit(s)")
print(f"Total  Track 3: {times['llm']:.2f}s  →  {totals['llm']} hit(s)")
print(f"Grand total:    {sum(times.values()):.2f}s  →  {sum(totals.values())} hit(s)")
