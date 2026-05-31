"""Write grounded_translations to an output Google Doc."""
import os
import re

from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build

from state import Footnote, ItalicSpan, ParagraphPair, PipelineState

load_dotenv()

_WRITE_SCOPES = ["https://www.googleapis.com/auth/documents"]

_STYLE_MAP = {
    "NORMAL_TEXT": "NORMAL_TEXT",
    "HEADING_1": "HEADING_1",
    "HEADING_2": "HEADING_2",
    "HEADING_3": "HEADING_3",
    "HEADING_4": "HEADING_4",
    "HEADING_5": "HEADING_5",
    "HEADING_6": "HEADING_6",
    "TITLE": "TITLE",
    "SUBTITLE": "SUBTITLE",
}

_BATCH_SIZE = 500  # Google Docs API batchUpdate request limit

# ── Footnote italic-span detection (Chicago Manual style) ─────────────────────
# Each pattern captures one group: the publication title to italicize.
_Q = chr(0x22)  # ASCII double-quote — avoids editor smart-quote auto-correction

_FN_ITALIC_PATS = [
    # Series title: “vol. N of The Complete Works … (“
    re.compile(r'\bvol\.\s*\d+\s+of\s+(.+?)(?=\s*\()'),
    # Book/collection title: …,” in Title, expanded edition / vol. N / (
    re.compile(
        ',' + _Q + r'\s+in\s+(.+?)'
        r'(?=,\s*(?:expanded\s+edition|abridged|revised|vol\.\s*\d)|\s*\()'
    ),
    # Periodical/journal name: …,” Journal, nos./vol./bare-number
    re.compile(',' + _Q + r'\s+(?!in\s)(.+?)(?=,\s*(?:nos?\.\s*\d|vol\.\s*\d|\d{3,}))'),
    # Journal with volume number directly after name: …,” Journal NN, no.
    re.compile(',' + _Q + r'\s+(?!in\s)(.+?)(?=\s+\d+,\s*no\.)'),
]


def _find_footnote_italic_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) char offsets of publication titles in a footnote string."""
    raw: list[tuple[int, int]] = []
    for pat in _FN_ITALIC_PATS:
        for m in pat.finditer(text):
            raw.append((m.start(1), m.end(1)))
    raw.sort()
    merged: list[tuple[int, int]] = []
    for s, e in raw:
        if merged and s < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _get_write_service():
    creds_path = os.getenv("GOOGLE_CREDENTIALS_PATH")
    if not creds_path:
        raise ValueError("GOOGLE_CREDENTIALS_PATH not set in .env")
    creds = service_account.Credentials.from_service_account_file(
        creds_path, scopes=_WRITE_SCOPES
    )
    return build("docs", "v1", credentials=creds)


def _utf16_len(s: str) -> int:
    """Return the number of UTF-16 code units in s (what Docs API counts)."""
    return sum(2 if ord(c) > 0xFFFF else 1 for c in s)


def _utf16_find(haystack: str, needle: str) -> int:
    """Return the UTF-16 code-unit offset of needle in haystack, or -1 if absent."""
    char_idx = haystack.find(needle)
    if char_idx == -1:
        return -1
    return _utf16_len(haystack[:char_idx])


def _build_text_style_request(start: int, end: int, ts: dict) -> dict:
    """Return an updateTextStyle request for the given range.

    baselineOffset is always emitted explicitly (NONE when not SUPERSCRIPT/SUBSCRIPT)
    so that inserted text never inherits a stale superscript from its context.
    """
    style: dict = {}
    fields: list[str] = []

    if ts.get("bold"):
        style["bold"] = True
        fields.append("bold")
    if ts.get("italic"):
        style["italic"] = True
        fields.append("italic")
    if ts.get("underline"):
        style["underline"] = True
        fields.append("underline")
    if ts.get("strikethrough"):
        style["strikethrough"] = True
        fields.append("strikethrough")
    baseline = ts.get("baselineOffset", "NONE")
    style["baselineOffset"] = baseline if baseline in ("SUPERSCRIPT", "SUBSCRIPT") else "NONE"
    fields.append("baselineOffset")
    if "fontSize" in ts:
        style["fontSize"] = ts["fontSize"]
        fields.append("fontSize")
    if "weightedFontFamily" in ts:
        style["weightedFontFamily"] = ts["weightedFontFamily"]
        fields.append("weightedFontFamily")

    return {
        "updateTextStyle": {
            "range": {"startIndex": start, "endIndex": end},
            "textStyle": style,
            "fields": ",".join(fields),
        }
    }


_PARA_COPY_FIELDS = ("alignment", "lineSpacing", "spaceAbove", "spaceBelow",
                     "indentFirstLine", "indentStart")


def _build_para_style_request(start: int, end: int, named_style: str, para_style: dict) -> dict | None:
    """Return an updateParagraphStyle request, or None if nothing to set."""
    ps: dict = {}
    fields: list[str] = []

    mapped = _STYLE_MAP.get(named_style, "NORMAL_TEXT")
    if mapped != "NORMAL_TEXT":
        ps["namedStyleType"] = mapped
        fields.append("namedStyleType")

    for f in _PARA_COPY_FIELDS:
        if f in para_style:
            ps[f] = para_style[f]
            fields.append(f)

    if not fields:
        return None
    return {
        "updateParagraphStyle": {
            "range": {"startIndex": start, "endIndex": end},
            "paragraphStyle": ps,
            "fields": ",".join(fields),
        }
    }


def gdocs_writer(state: PipelineState) -> dict:
    output_doc_id = state.get("output_doc_id", "").strip()
    if not output_doc_id:
        print("\nGDocs writer: no --output-doc provided — skipping write.")
        return {}

    grounded_translations = state.get("grounded_translations", [])
    if not grounded_translations:
        print("\nGDocs writer: no translations to write — skipping.")
        return {}

    paragraph_pairs: list[ParagraphPair] = state.get("paragraph_pairs", [])
    pair_by_index = {p.index: p for p in paragraph_pairs}
    footnotes: list[Footnote] = state.get("footnotes", [])
    fn_by_number = {fn.reference_number: fn for fn in footnotes}

    service = _get_write_service()
    doc = service.documents().get(documentId=output_doc_id).execute()
    content = doc["body"]["content"]
    doc_end = content[-1]["endIndex"] - 1

    sorted_translations = sorted(grounded_translations, key=lambda x: x["pair_index"])

    requests = []
    cursor = doc_end

    # (en_newline_pos, sorted_refs) — collected during paragraph insertion, processed after
    footnote_insertion_points: list[tuple[int, list[int]]] = []

    for gt in sorted_translations:
        idx = gt["pair_index"]
        text = gt["text"]
        italic_spans = gt.get("italic_spans", [])
        pair = pair_by_index.get(idx)

        # ── Chinese paragraph with original formatting ────────────────────────
        if pair and pair.chinese_text:
            zh_elements = (
                pair.chinese_elements
                if pair.chinese_elements
                else [{"text": pair.chinese_text, "textStyle": {}}]
            )
            zh_start = cursor
            for el in zh_elements:
                el_text = el.get("text", "")
                if not el_text:
                    continue
                el_utf16_len = _utf16_len(el_text)
                requests.append({
                    "insertText": {"location": {"index": cursor}, "text": el_text}
                })
                requests.append(
                    _build_text_style_request(cursor, cursor + el_utf16_len, el.get("textStyle", {}))
                )
                cursor += el_utf16_len

            requests.append({
                "insertText": {"location": {"index": cursor}, "text": "\n"}
            })
            cursor += 1

            zh_ps_req = _build_para_style_request(
                zh_start, cursor,
                pair.style,
                pair.chinese_para_style,
            )
            if zh_ps_req:
                requests.append(zh_ps_req)

        # ── English paragraph ─────────────────────────────────────────────────
        para_text = text + "\n"
        para_start = cursor
        para_utf16_len = _utf16_len(para_text)
        requests.append({
            "insertText": {"location": {"index": cursor}, "text": para_text}
        })
        cursor += para_utf16_len
        en_newline_pos = cursor - 1  # position of the \n character

        en_style = pair.english_style if pair else "NORMAL_TEXT"
        en_para_style = pair.english_para_style if pair else {}
        en_ps_req = _build_para_style_request(para_start, cursor, en_style, en_para_style)
        if en_ps_req:
            requests.append(en_ps_req)

        # Apply italic formatting
        for span in italic_spans:
            span_text = span.text if isinstance(span, ItalicSpan) else span.get("text", "")
            if not span_text:
                continue
            local_offset = _utf16_find(text, span_text)
            if local_offset == -1:
                print(
                    f"    [gdocs_writer] Warning: italic span '{span_text[:40]}' "
                    f"not found in pair {idx} translation"
                )
                continue
            span_start = para_start + local_offset
            span_end = span_start + _utf16_len(span_text)
            requests.append({
                "updateTextStyle": {
                    "range": {"startIndex": span_start, "endIndex": span_end},
                    "textStyle": {"italic": True},
                    "fields": "italic",
                }
            })

        # Collect footnote refs for this paragraph (original + editor)
        original_refs = [
            r for r in (pair.footnote_refs if pair else [])
            if fn_by_number.get(r) and fn_by_number[r].bibliographic_info
        ]
        editor_refs = [
            fn.reference_number for fn in footnotes
            if fn.source_type == "editor"
            and fn.pair_index == idx
            and fn.bibliographic_info
        ]
        fn_positions = gt.get("fn_positions", {})
        for ref in sorted(set(original_refs)):
            if ref in fn_positions:
                char_pos = fn_positions[ref]
                abs_pos = para_start + _utf16_len(text[:char_pos])
            else:
                abs_pos = en_newline_pos
            footnote_insertion_points.append((abs_pos, [ref]))
        for ref in sorted(set(editor_refs)):
            footnote_insertion_points.append((en_newline_pos, [ref]))

    if not requests:
        print("\nGDocs writer: nothing to write.")
        return {}

    # ── Phase 1: send all paragraph text in batches ───────────────────────────
    n_pairs = len(sorted_translations)
    n_italics = sum(1 for r in requests if "updateTextStyle" in r)
    for i in range(0, len(requests), _BATCH_SIZE):
        service.documents().batchUpdate(
            documentId=output_doc_id,
            body={"requests": requests[i: i + _BATCH_SIZE]},
        ).execute()

    print(
        f"\nGDocs writer: wrote {n_pairs} paragraph pair(s) with {n_italics} italic span(s) "
        f"to https://docs.google.com/document/d/{output_doc_id}/edit"
    )

    # ── Phase 2: create actual Google Docs footnotes ──────────────────────────
    # Process back-to-front so earlier positions are not shifted by later insertions.
    footnote_insertion_points.sort(key=lambda x: -x[0])

    all_create_reqs: list[dict] = []
    all_fn_list: list[Footnote] = []

    for marker_pos, refs in footnote_insertion_points:
        # Insert in reverse ref order so markers appear in ascending order in the doc.
        for ref in sorted(refs, reverse=True):
            fn = fn_by_number.get(ref)
            if fn and fn.bibliographic_info:
                all_create_reqs.append({
                    "createFootnote": {"location": {"index": marker_pos}}
                })
                all_fn_list.append(fn)

    if all_create_reqs:
        create_reply = service.documents().batchUpdate(
            documentId=output_doc_id,
            body={"requests": all_create_reqs},
        ).execute()

        footnote_ids = [
            r["createFootnote"]["footnoteId"]
            for r in create_reply.get("replies", [])
        ]

        body_reqs: list[dict] = []
        italic_reqs: list[dict] = []
        for fn_id, fn in zip(footnote_ids, all_fn_list):
            body_reqs.append({
                "insertText": {
                    "location": {"segmentId": fn_id, "index": 1},
                    "text": fn.bibliographic_info,
                }
            })
            for char_start, char_end in _find_footnote_italic_spans(fn.bibliographic_info):
                seg_start = 1 + _utf16_len(fn.bibliographic_info[:char_start])
                seg_end = 1 + _utf16_len(fn.bibliographic_info[:char_end])
                italic_reqs.append({
                    "updateTextStyle": {
                        "range": {
                            "segmentId": fn_id,
                            "startIndex": seg_start,
                            "endIndex": seg_end,
                        },
                        "textStyle": {"italic": True},
                        "fields": "italic",
                    }
                })

        # insertText must precede updateTextStyle for the same segment — keep in order.
        all_fn_body_reqs = body_reqs + italic_reqs
        if all_fn_body_reqs:
            for i in range(0, len(all_fn_body_reqs), _BATCH_SIZE):
                service.documents().batchUpdate(
                    documentId=output_doc_id,
                    body={"requests": all_fn_body_reqs[i: i + _BATCH_SIZE]},
                ).execute()

        n_fn_italics = len(italic_reqs)
        print(
            f"GDocs writer: created {len(all_create_reqs)} footnote(s)"
            + (f" with {n_fn_italics} italic span(s)" if n_fn_italics else "") + "."
        )

    return {}
