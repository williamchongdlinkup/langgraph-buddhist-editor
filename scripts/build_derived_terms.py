"""scripts/build_derived_terms.py

Generates derived_terms.csv: short CJK component terms inferred from compound
glossary entries that share a common prefix.

For example, if the glossary has many entries starting with 國際佛光會
(BLIA Anthem, BLIA Chunghua Headquarters, etc.) but no standalone entry for
國際佛光會 itself, this script derives:

  國際佛光會  ->  Buddha's Light International Association

The derived CSV uses the same column format as the main glossary and is loaded
alongside it at runtime. URLs point back to the source compound entry.

Usage: python scripts/build_derived_terms.py
Output: derived_terms.csv (project root, next to the main glossary)
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# ── Configuration ─────────────────────────────────────────────────────────────

GLOSSARY_PATH = Path("01 fgsihb_all_forAutomation.csv")
OUTPUT_PATH = Path("derived_terms.csv")

MIN_CJK_LEN = 4       # minimum characters in a derived component term
MIN_CLUSTER = 2       # minimum compounds sharing a prefix to derive from
MIN_EN_CHARS = 6      # minimum characters in the derived English
MIN_EN_TOKENS = 3     # minimum whitespace-separated tokens in the derived English
MAX_EN_CHARS = 80     # maximum characters in the derived English (drops over-specific event titles)
MAJORITY = 0.6        # fraction of cluster that must share the English prefix

# Expand these abbreviations before extracting common prefixes so that
# "BLIA Anthem" and "Buddha's Light International Association World HQ" both
# normalise to "Buddha's Light International Association …".
_ABBR_EXPAND = {
    "BLIA": "Buddha's Light International Association",
    "FGS":  "Fo Guang Shan",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def is_all_cjk(s: str) -> bool:
    return bool(s) and all("一" <= c <= "鿿" or "㐀" <= c <= "䶿" for c in s)


def strip_parens(s: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", s).strip()


def expand_abbr(s: str) -> str:
    for abbr, full in _ABBR_EXPAND.items():
        s = re.sub(r"\b" + re.escape(abbr) + r"\b", full, s)
    return s


def best_english(titles: list[str], threshold: float = MAJORITY) -> str:
    """Return the longest English prefix shared by >= threshold of titles.

    Applies abbreviation expansion and parenthetical stripping first so that
    "BLIA Anthem" and "Buddha's Light International Association …" both
    contribute to the same prefix.
    """
    normalised = [expand_abbr(strip_parens(t)).split() for t in titles if strip_parens(t).strip()]
    if not normalised:
        return ""
    max_len = max(len(t) for t in normalised)
    for n in range(max_len, 0, -1):
        counts = Counter(tuple(t[:n]) for t in normalised if len(t) >= n)
        top_prefix, top_count = counts.most_common(1)[0]
        if top_count / len(normalised) >= threshold:
            result = " ".join(top_prefix).rstrip(" -–:,")
            # Reject if the last token is a dangling function word or possessive
            _STOPWORDS = {"the", "a", "an", "of", "in", "for", "by", "at",
                          "to", "on", "with", "from", "and", "but",
                          "pure", "land", "verse", "day", "lecture",
                          "my", "its", "our", "your", "their", "his", "her",
                          "this", "that", "which", "what"}
            last_tok = result.split()[-1]
            # Normalise curly/straight apostrophe before checking possessive
            last_norm = last_tok.replace("’", "'").replace("‘", "'").lower()
            is_possessive = last_norm.endswith("'s")
            if last_tok.lower() in _STOPWORDS or is_possessive:
                continue
            if len(result) >= MIN_EN_CHARS:
                return result
    return ""


# ── Core logic ────────────────────────────────────────────────────────────────

def load_glossary(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [row for row in csv.DictReader(f) if row.get("chineseTerm", "").strip()]


def build_derived(rows: list[dict]) -> list[dict]:
    exact_terms: set[str] = {r["chineseTerm"].strip() for r in rows}
    # Map exact term -> first English token (used to filter redundant extensions)
    exact_en_first: dict[str, str] = {
        r["chineseTerm"].strip(): r["englishTitle"].strip().split()[0].lower()
        for r in rows
        if r["chineseTerm"].strip() and r["englishTitle"].strip()
    }

    # Map each prefix -> list of (compound_term, english, url)
    clusters: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for row in rows:
        ct  = row["chineseTerm"].strip()
        eng = row["englishTitle"].strip()
        url = row["url"].strip()
        if not eng:
            continue
        for plen in range(MIN_CJK_LEN, len(ct)):
            prefix = ct[:plen]
            if is_all_cjk(prefix):
                clusters[prefix].append((ct, eng, url))

    # Derive English for each candidate prefix
    candidates: dict[str, tuple[str, str, str]] = {}  # prefix -> (english, url, source_compound)
    for prefix, compounds in clusters.items():
        if prefix in exact_terms:
            continue
        # Deduplicate by chineseTerm
        seen: set[str] = set()
        unique = [(ct, e, u) for ct, e, u in compounds if ct not in seen and not seen.add(ct)]  # type: ignore[func-returns-value]
        if len(unique) < MIN_CLUSTER:
            continue
        en = best_english([e for _, e, _ in unique])
        if not en:
            continue
        # Skip cross-reference artifacts and vague single-token results
        if en.startswith(";") or en.startswith("see "):
            continue
        if len(en.split()) < MIN_EN_TOKENS:
            continue
        if len(en) > MAX_EN_CHARS:
            continue
        # Skip if an exact term is a proper prefix of this derived term and
        # shares the same English head word — the exact term already covers it.
        dominated = any(
            prefix.startswith(et) and et != prefix
            and exact_en_first.get(et, "") == en.split()[0].lower()
            for et in exact_terms
            if len(et) < len(prefix)
        )
        if dominated:
            continue
        # Choose URL from the compound with the shortest remainder (most closely related)
        source = min(unique, key=lambda x: len(x[0]) - len(prefix))
        candidates[prefix] = (en, source[2], source[0])

    # Shadowing: for each pair (T, T') where T is shorter, T' starts with T,
    # and both derive the same English, decide which to keep using cluster overlap.
    #
    # If >= OVERLAP_THRESHOLD of T's compounds also start with T', then T is
    # mostly a fragment of T' (e.g. 國際佛光 is mostly 國際佛光會 entries) →
    # shadow T and keep the longer, more specific T'.
    #
    # Otherwise T appears in genuinely distinct contexts → shadow T' instead.
    OVERLAP_THRESHOLD = 0.7
    shadowed: set[str] = set()
    for prefix, (en, _, _) in candidates.items():
        if prefix in shadowed:
            continue
        for other_prefix, (other_en, _, _) in candidates.items():
            if other_prefix == prefix or not other_prefix.startswith(prefix):
                continue
            if other_en != en:
                continue
            # Compute overlap: what fraction of T's compounds also start with T'?
            prefix_compounds = {ct for ct, _e, _u in clusters[prefix]}
            overlap = sum(1 for ct in prefix_compounds if ct.startswith(other_prefix))
            ratio = overlap / len(prefix_compounds) if prefix_compounds else 0
            if ratio >= OVERLAP_THRESHOLD:
                shadowed.add(prefix)       # T is mostly a fragment of T' → keep T'
            else:
                shadowed.add(other_prefix) # T appears diversely → T' is the fragment

    derived: list[dict] = []
    for prefix, (en, url, src_compound) in candidates.items():
        if prefix in shadowed:
            continue
        derived.append({
            "url":           url,
            "chineseTerm":   prefix,
            "englishTitle":  en,
            "category":      "derived",
            "description_zh": "",
            "description_en": "",
            "references":    "",
            "other_sources": f"derived: {src_compound}",
        })

    derived.sort(key=lambda d: d["chineseTerm"])
    return derived


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    rows = load_glossary(GLOSSARY_PATH)
    print(f"Loaded {len(rows)} glossary entries from {GLOSSARY_PATH}.")

    derived = build_derived(rows)
    print(f"Derived {len(derived)} component terms.")

    fieldnames = ["url", "chineseTerm", "englishTitle", "category",
                  "description_zh", "description_en", "references", "other_sources"]
    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(derived)

    print(f"Written to {OUTPUT_PATH}\n")
    print(f"{'CJK term':<22}  {'Derived English':<52}  {'Source compound'}")
    print("-" * 100)
    for d in derived:
        print(f"  {d['chineseTerm']:<20}  {d['englishTitle']:<52}  {d['other_sources'][len('derived: '):]}")


if __name__ == "__main__":
    main()
