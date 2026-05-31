#!/usr/bin/env python3
"""Step-by-step pipeline audit.

Calls each node function directly (bypassing LangGraph), prints full
state snapshots before and after each node, and explains every decision.
"""

import json
import sys
import time
from dataclasses import asdict, is_dataclass

sys.stdout.reconfigure(encoding="utf-8")

from nodes.ingest import ingest
from nodes.url_detection import url_detection
from nodes.source_scraping import source_scraping
from nodes.source_verification import source_verification
from nodes.quotation_detection import quotation_detection
from nodes.fuzzy_glossary_matching import fuzzy_glossary_matching
from nodes.bibliographic_enrichment import bibliographic_enrichment
from nodes.keyword_enrichment import keyword_enrichment

DOC_ID = "1LdPLHUYWfTg2H9r3dRBDij6SRm5KeBaD-Y2-YszcoFs"

# Fields that use operator.add in PipelineState (LangGraph concatenates lists)
_ADDITIVE_FIELDS = {
    "paragraph_pairs",
    "quotation_matches",
    "keyword_enrichments",
    "annotated_paragraphs",
    "grounded_translations",
    "verification_results",
}


def _to_json(obj):
    """Recursively convert dataclasses / lists / dicts to JSON-serialisable form."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, list):
        return [_to_json(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _to_json(v) for k, v in obj.items()}
    return obj


def _dump_value(label: str, value, indent: int = 4):
    pad = " " * indent
    ser = _to_json(value)
    if isinstance(ser, list) and len(ser) == 0:
        print(f"{pad}{label}: (empty list)")
    elif isinstance(ser, dict) and len(ser) == 0:
        print(f"{pad}{label}: (empty dict)")
    elif isinstance(ser, (str, int, float, bool)) or ser is None:
        print(f"{pad}{label}: {ser!r}")
    else:
        formatted = json.dumps(ser, ensure_ascii=False, indent=indent + 2)
        print(f"{pad}{label}:")
        for line in formatted.splitlines():
            print(f"{pad}  {line}")


# Which state fields each node reads (for the "INPUTS" snapshot)
_NODE_READS: dict[str, list[str]] = {
    "ingest":                   ["doc_id", "no_draft"],
    "url_detection":            ["paragraph_pairs", "source_urls"],
    "source_scraping":          ["source_urls", "footnotes"],
    "source_verification":      ["paragraph_pairs", "source_text_blocks", "text_corrections"],
    "quotation_detection":      ["paragraph_pairs", "source_quotations", "text_corrections"],
    "fuzzy_glossary_matching":  ["quotation_matches"],
    "bibliographic_enrichment": ["footnotes", "quotation_matches"],
    "keyword_enrichment":       ["paragraph_pairs", "quotation_matches"],
}

_SEP  = "=" * 72
_DASH = "-" * 72


def run_node(name: str, fn, state: dict) -> dict:
    print(f"\n\n{_SEP}")
    print(f"  NODE: {name.upper()}")
    print(_SEP)

    # ── Inputs ────────────────────────────────────────────────────────────────
    print(f"\n{'─'*30} INPUTS {'─'*30}")
    for key in _NODE_READS.get(name, []):
        _dump_value(key, state.get(key, "(not set)"))

    # ── Run ───────────────────────────────────────────────────────────────────
    print(f"\n{'─'*30} RUNNING {'─'*29}")
    t0 = time.time()
    result = fn(state)
    elapsed = time.time() - t0
    print(f"\n[completed in {elapsed:.2f}s]")

    # ── Outputs ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*30} OUTPUTS (delta) {'─'*24}")
    if not result:
        print("    (no state changes returned)")
    else:
        for key, val in result.items():
            _dump_value(key, val)

    # ── Merge into state ──────────────────────────────────────────────────────
    if result:
        for key, val in result.items():
            if key in _ADDITIVE_FIELDS and isinstance(val, list):
                state[key] = state.get(key, []) + val
            else:
                state[key] = val

    # ── Post-merge snapshot of changed fields ─────────────────────────────────
    if result:
        print(f"\n{'─'*30} STATE AFTER MERGE {'─'*22}")
        for key in result:
            _dump_value(f"state[{key!r}]", state[key])

    return state


def main():
    state: dict = {
        "doc_id":              DOC_ID,
        "no_draft":            True,
        "source_urls":         [],
        "source_quotations":   [],
        "source_text_blocks":  [],
        "text_corrections":    {},
        "paragraph_pairs":     [],
        "footnotes":           [],
        "quotation_matches":   [],
        "keyword_enrichments": [],
        "annotated_paragraphs": [],
        "grounded_translations": [],
        "verification_results": [],
    }

    print(_SEP)
    print("  PIPELINE AUDIT — full trace, every decision")
    print(f"  Doc ID: {DOC_ID}")
    print(_SEP)
    print("\nInitial state:")
    for k, v in state.items():
        _dump_value(k, v)

    nodes = [
        ("ingest",                   ingest),
        ("url_detection",            url_detection),
        ("source_scraping",          source_scraping),
        ("source_verification",      source_verification),
        ("quotation_detection",      quotation_detection),
        ("fuzzy_glossary_matching",  fuzzy_glossary_matching),
        ("bibliographic_enrichment", bibliographic_enrichment),
        ("keyword_enrichment",       keyword_enrichment),
    ]

    for name, fn in nodes:
        state = run_node(name, fn, state)

    print(f"\n\n{_SEP}")
    print("  FINAL STATE — all fields")
    print(_SEP)
    for key, val in state.items():
        _dump_value(key, val)

    print(f"\n{_SEP}")
    print("  AUDIT COMPLETE")
    print(_SEP)


if __name__ == "__main__":
    main()
