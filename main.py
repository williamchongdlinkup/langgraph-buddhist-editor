import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from graph import app, peek_app
from state import GeminiQuotaExhausted


def _print_peek(result: dict) -> None:
    pairs = result["paragraph_pairs"]
    footnotes = result["footnotes"]
    source_quotations = result.get("source_quotations", [])

    print(f"\n{'=' * 60}")
    print(f"PEEK — {len(pairs)} paragraph pair(s)  |  {len(footnotes)} footnote(s)  |  {len(source_quotations)} source block quotation(s)")
    print(f"{'=' * 60}\n")

    for pair in pairs:
        zh = pair.chinese_text
        en = pair.english_draft
        zh_preview = zh[:80] + "…" if len(zh) > 80 else zh
        en_preview = en[:80] + "…" if len(en) > 80 else en
        refs = f"  refs: {pair.footnote_refs}" if pair.footnote_refs else ""
        print(f"[{pair.index:>2}] ZH: {zh_preview}")
        print(f"      EN: {en_preview}{refs}")

    if footnotes:
        print(f"\n{'─' * 60}")
        enriched = [fn for fn in footnotes if fn.bibliographic_info]
        print(f"Footnotes ({len(enriched)}/{len(footnotes)} enriched):\n")
        for fn in footnotes:
            if fn.bibliographic_info:
                info = fn.bibliographic_info
                preview = info[:100] + "…" if len(info) > 100 else info
                print(f"  [{fn.reference_number}] {preview}")
            else:
                print(f"  [{fn.reference_number}] (no content found)")

    if source_quotations:
        print(f"\n{'─' * 60}")
        print(f"Source block quotations ({len(source_quotations)}):\n")
        for q in source_quotations:
            preview = q[:100] + "…" if len(q) > 100 else q
            print(f"  · {preview}")


def main():
    parser = argparse.ArgumentParser(description="LangGraph bilingual editing pipeline")
    parser.add_argument("doc_id", help="Google Doc ID to process")
    parser.add_argument(
        "--sources",
        nargs="*",
        default=[],
        metavar="URL",
        help="Source URLs to scrape for block quotations. Overrides auto-detection from source_article_list.txt.",
    )
    parser.add_argument(
        "--peek",
        action="store_true",
        help="Preview extracted pairs and footnotes without running quotation detection",
    )
    parser.add_argument(
        "--use-draft",
        action="store_true",
        help="Pass the existing English draft to Gemini as a reference (for polished human edits only)",
    )
    parser.add_argument(
        "--output-doc",
        default="",
        metavar="DOC_ID_OR_URL",
        help="Google Doc ID (or URL) to write translations into. If omitted, output is printed only.",
    )
    args = parser.parse_args()

    # Accept either a raw doc ID or a full Google Docs URL
    import re as _re
    _gdoc_match = _re.search(r"/document/d/([a-zA-Z0-9_-]+)", args.doc_id)
    doc_id = _gdoc_match.group(1) if _gdoc_match else args.doc_id

    _out_match = _re.search(r"/document/d/([a-zA-Z0-9_-]+)", args.output_doc)
    output_doc_id = _out_match.group(1) if _out_match else args.output_doc

    initial_state = {
        "doc_id": doc_id,
        "output_doc_id": output_doc_id,
        "no_draft": not args.use_draft,
        "source_urls": args.sources,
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

    if args.peek:
        result = peek_app.invoke(initial_state)
        _print_peek(result)
        return

    try:
        result = app.invoke(initial_state)
    except GeminiQuotaExhausted as e:
        print(f"\nGemini quota exhausted — pipeline stopped early ({e}).")
        print("Partial results have been written to the output doc (if --output-doc was provided).")
        return

    pairs = result["paragraph_pairs"]
    footnotes = result["footnotes"]

    print(f"\nTotal paragraph pairs: {len(pairs)}")
    print(f"Total footnotes: {len(footnotes)}\n")
    print("=" * 60)

    for pair in pairs:
        print(f"\n[Pair {pair.index}]")
        print(f"  ZH: {pair.chinese_text}")
        print(f"  EN: {pair.english_draft}")
        if pair.footnote_refs:
            print(f"  Footnote refs: {pair.footnote_refs}")

    if footnotes:
        print("\n" + "=" * 60)
        numbers = [fn.reference_number for fn in footnotes]

        source_url  = [fn for fn in footnotes if fn.source_type == "source_url"]
        editor      = [fn for fn in footnotes if fn.source_type == "editor"]
        still_empty = [fn for fn in footnotes if not fn.bibliographic_info]

        summary = (
            f"{len(source_url)} source_url | {len(editor)} editor | "
            f"{len(still_empty)} empty"
        )
        print(f"\nFootnotes ({len(footnotes)} total — {summary}):")
        for fn in footnotes:
            tag = f"[{fn.source_type}] " if fn.source_type else ""
            pair_tag = f" (pair {fn.pair_index})" if fn.pair_index is not None else ""
            if fn.bibliographic_info:
                print(f"  [{fn.reference_number}]{pair_tag} {tag}{fn.bibliographic_info}")
            else:
                print(f"  [{fn.reference_number}] (no bibliographic info)")

        print("\n" + "=" * 60)
        print("\nFootnote continuity check:")
        lo, hi = min(numbers), max(numbers)
        missing = [n for n in range(lo, hi + 1) if n not in set(numbers)]
        if missing:
            print(f"  Range: {lo}–{hi}  |  Detected: {len(numbers)}  |  Missing: {missing}")
        else:
            print(f"  Range: {lo}–{hi}  |  All {len(numbers)} footnotes present — no gaps.")

    matches = result["quotation_matches"]
    print("\n" + "=" * 60)
    print("\nQuotation detection results:")
    pairs_with_matches = {}
    for m in matches:
        pairs_with_matches.setdefault(m.pair_index, []).append(m)
    if pairs_with_matches:
        for idx in sorted(pairs_with_matches):
            for m in pairs_with_matches[idx]:
                display = m.matched_phrase or m.detected_quotation
                suffix = f"  → {m.english_equivalent}" if m.english_equivalent else ""
                print(f"  [Pair {idx}]  「{display}」{suffix}")
    else:
        print("  No quotations detected.")
    print(
        f"\nTotal quotations detected: {len(matches)} across "
        f"{len(pairs_with_matches)} paragraph(s).\n"
        f"Paragraphs with no quotations: {len(pairs) - len(pairs_with_matches)}."
    )

    # ── Keyword enrichment & grounded translations ────────────────────────────
    enrichments = result.get("keyword_enrichments", [])
    annotated = {e["pair_index"]: e["text"] for e in result.get("annotated_paragraphs", [])}
    translations = {e["pair_index"]: e["text"] for e in result.get("grounded_translations", [])}

    if enrichments or translations:
        print("\n" + "=" * 60)
        csv_exact = sum(1 for e in enrichments if e.source == "csv_exact")
        csv_fuzzy = sum(1 for e in enrichments if e.source == "csv_fuzzy")
        llm = sum(1 for e in enrichments if e.source == "llm")
        pairs_kw = len({e.pair_index for e in enrichments})
        print(
            f"\nKeyword enrichments: {len(enrichments)} total "
            f"({csv_exact} csv_exact | {csv_fuzzy} csv_fuzzy | {llm} llm) "
            f"across {pairs_kw} paragraph(s).\n"
        )
        for pair in pairs:
            idx = pair.index
            if idx in annotated:
                print(f"[Pair {idx}] Annotated paragraph:")
                print(f"  {annotated[idx]}\n")
            if idx in translations:
                print(f"[Pair {idx}] Grounded translation:")
                print(f"  {translations[idx]}\n")


if __name__ == "__main__":
    main()
