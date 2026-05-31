"""Step-by-step audit of _web_lookup for a given term."""
import sys
import os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "nodes"))

from keyword_enrichment import (
    _init_client, _gemini, _verify_cooccurrence, _discover_candidates,
    _score_candidate, _WEB_KNOWN_PROMPT, _SEED_GENERIC,
    _search_snippets, _get_domain, _domain_tier, _DISQUALIFIED_DOMAINS,
)

client = _init_client()
first_call = [True]

term = "組織網絡"
context = "二、佛光山──發展信眾組織網絡"

print("=" * 60)
print(f"AUDIT: {term}")
print(f"Context: {context}")
print("=" * 60)

# ── Step 1: Gemini confidence check ──────────────────────────────
print("\n── Step 1: Gemini confidence check ──")
prompt = _WEB_KNOWN_PROMPT.format(term=term, context=context[:300])
raw = _gemini(prompt, client, first_call)
print(f"Raw response: {raw!r}")

line = raw.strip().splitlines()[0] if raw else ""
known_answer = line[6:].strip() if line.upper().startswith("KNOWN:") else None
seed_words   = line[8:].strip() if line.upper().startswith("UNKNOWN:") else None
if not known_answer and not seed_words:
    seed_words = line.strip()
print(f"  → known_answer: {known_answer!r}")
print(f"  → seed_words:   {seed_words!r}")

# ── Step 2: Verify KNOWN answer ───────────────────────────────────
if known_answer:
    print(f"\n── Step 2: Verify KNOWN answer: {known_answer!r} ──")
    query = f'"{term}" "{known_answer}"'
    print(f"  DDG query: {query}")
    results = _search_snippets(query, n=5)
    print(f"  Raw results ({len(results)}):")
    for url, title, snippet in results:
        domain = _get_domain(url)
        tier = _domain_tier(domain)
        disq = " [DISQUALIFIED]" if domain in _DISQUALIFIED_DOMAINS else ""
        print(f"    T{tier}{disq}  {domain}")
        print(f"       title:   {title[:80]}")
        print(f"       snippet: {snippet[:100]}")
    confirmed, best_url = _verify_cooccurrence(term, known_answer)
    print(f"  → confirmed={confirmed}  best_url={best_url}")

    if not confirmed:
        # Extract fallback seed
        distinctive = [
            w for w in known_answer.split()
            if len(w) >= 4 and w.lower() not in _SEED_GENERIC
        ]
        seed_words = " ".join(distinctive[:2]) if distinctive else known_answer.split()[0]
        print(f"  → Fallback seed extracted: {seed_words!r}")
        print(f"     (from {known_answer!r}, filtering: {_SEED_GENERIC & {w.lower() for w in known_answer.split()}})")

# ── Step 3: Discover candidates ───────────────────────────────────
print(f"\n── Step 3: Discover candidates (seed: {seed_words!r}) ──")
query = f'"{term}" "{seed_words}"'
print(f"  DDG query: {query}")
raw_results = _search_snippets(query, n=10)
print(f"  Raw results ({len(raw_results)}):")
for url, title, snippet in raw_results:
    domain = _get_domain(url)
    disq = " [DISQUALIFIED]" if domain in _DISQUALIFIED_DOMAINS else ""
    print(f"    {domain}{disq}")
    print(f"      title:   {title[:80]}")
    print(f"      snippet: {snippet[:120]}")
candidates = _discover_candidates(term, seed_words)
print(f"  → Candidates extracted: {candidates}")

# ── Step 4: Score each candidate ─────────────────────────────────
print("\n── Step 4: Score each candidate ──")
for candidate in candidates:
    query = f'"{term}" "{candidate}"'
    print(f"\n  Candidate: {candidate!r}")
    print(f"  DDG query: {query}")
    raw_results = _search_snippets(query, n=8)
    print(f"  Raw results ({len(raw_results)}):")
    for url, title, snippet in raw_results:
        domain = _get_domain(url)
        tier = _domain_tier(domain)
        disq = " [DISQUALIFIED]" if domain in _DISQUALIFIED_DOMAINS else ""
        print(f"    T{tier}{disq}  {domain}")
        print(f"       title:   {title[:80]}")
    t1, t2, t3, t3d, best_url = _score_candidate(term, candidate)
    print(f"  → T1={t1} T2={t2} T3={t3} T3-domains={t3d}  best={best_url}")
