import os
import re

from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build

from state import Footnote, ParagraphPair, PipelineState

load_dotenv()

SCOPES = ["https://www.googleapis.com/auth/documents.readonly"]
FOOTNOTE_PATTERN = re.compile(r"(\d{1,3}(?:[,，、]\s*\d{1,3})*)\s*$")
# Inline refs after Chinese sentence-end punctuation or closing brackets.
# 〉《》 added for article/book title citations: 〈文章名〉22一文, 《書名》39一書
# Lookahead: allow ref before a 4-digit year (e.g. 。128 2019年), or before any
# char that is not a digit or a unit suffix. 世 alone was too broad — tightened
# to 世紀 so that 128世間 is accepted while 19世紀 is still rejected.
INLINE_FN_RE = re.compile(
    r"(?<=[。！？」）】；，〉》])\s*(\d{1,3})"
    r"(?=\d{4}年|(?!\d)(?!年|月|日|世紀|個|萬|千|百|億|元|條|頁|、))"
)
# Inline refs between CJK text and either punctuation or a non-unit CJK character.
# e.g. 共識126、十項開放127， (before punctuation)
#      拜佛34等相關活動 (before non-unit CJK like 等)
INLINE_FN_CJK_RE = re.compile(
    r"(?<=[一-鿿])(\d{1,3})"
    r"(?=[。！？」）】；，、]|(?=[一-鿿])(?!年|月|日|世紀|個|萬|千|百|億|元|條|頁|種|次|位|名|篇|章|節))"
)
# Asterisk refs: *N notation (e.g. 「...修行』。」*1 然而, *176 2024年).
# Same year-aware lookahead as INLINE_FN_RE to handle *176 2024年 → ref 176.
ASTERISK_FN_RE = re.compile(r"(?<!\d)\*(\d{1,3})(?=\d{4}年|[^\d]|$)")
SECTION_NUMBER_RE = re.compile(r"^第[一二三四五六七八九十百千]+[節章]$")
# Symbols/emoji that are unexpected inside Chinese text — likely font encoding artifacts
_SUSPICIOUS_CHAR_RE = re.compile(
    r"[☀-➿"       # misc symbols, dingbats (includes chess pieces like ♛)
    r"⬀-⯿"        # misc symbols and arrows
    r"\U0001F000-\U0010FFFF]"  # supplementary plane: emoji, pictographs (includes 🖂)
)
BILINGUAL_SEP_RE = re.compile(r"^(.{1,10}?)\s{2,}([A-Z].+)$")
SECTION_BILINGUAL_RE = re.compile(r"^(第[一二三四五六七八九十百千]+[節章])\s*([A-Z].+)$")
CJK_THRESHOLD = 0.15


def _get_docs_service():
    creds_path = os.getenv("GOOGLE_CREDENTIALS_PATH")
    if not creds_path:
        raise ValueError("GOOGLE_CREDENTIALS_PATH not set in .env")
    creds = service_account.Credentials.from_service_account_file(
        creds_path, scopes=SCOPES
    )
    return build("docs", "v1", credentials=creds)


def _split_if_bilingual(text: str, style: str, elements: list[dict], para_style: dict) -> list[dict]:
    """Split bilingual headers (e.g. '前言  Preface', '第一節 Section One') into two dicts."""
    has_cjk = any("一" <= c <= "鿿" for c in text)
    has_latin = any("A" <= c <= "z" for c in text)
    if not (has_cjk and has_latin):
        return [{"text": text, "style": style, "elements": elements, "para_style": para_style}]
    # Section number + English title (e.g. '第一節 Section One', '第二節Section Two')
    m = SECTION_BILINGUAL_RE.match(text)
    if m:
        zh_part, en_part = m.group(1).strip(), m.group(2).strip()
        if zh_part and en_part:
            return [
                {"text": zh_part, "style": style, "elements": elements, "para_style": para_style},
                {"text": en_part, "style": style, "elements": elements, "para_style": para_style},
            ]
    # General bilingual header separated by 2+ spaces (e.g. '前言  Preface')
    m = BILINGUAL_SEP_RE.match(text)
    if m:
        zh_part, en_part = m.group(1).strip(), m.group(2).strip()
        if zh_part and en_part:
            return [
                {"text": zh_part, "style": style, "elements": elements, "para_style": para_style},
                {"text": en_part, "style": style, "elements": elements, "para_style": para_style},
            ]
    return [{"text": text, "style": style, "elements": elements, "para_style": para_style}]


_PARA_STYLE_FIELDS = ("alignment", "lineSpacing", "spaceAbove", "spaceBelow",
                      "indentFirstLine", "indentStart")


def _extract_paragraphs(document: dict) -> list[dict]:
    """Return list of {text, style, para_style, elements} dicts for every non-empty paragraph."""
    result = []
    for element in document.get("body", {}).get("content", []):
        if "paragraph" not in element:
            continue
        para = element["paragraph"]
        ps = para.get("paragraphStyle", {})
        style = ps.get("namedStyleType", "NORMAL_TEXT")
        para_style = {f: ps[f] for f in _PARA_STYLE_FIELDS if f in ps}
        elements = []
        for pe in para.get("elements", []):
            if "textRun" in pe:
                content = pe["textRun"]["content"].replace("\x0b", " ")
                ts = pe["textRun"].get("textStyle", {})
                elements.append({"text": content, "textStyle": ts})
        text = "".join(el["text"] for el in elements).strip()
        if text:
            result.extend(_split_if_bilingual(text, style, elements, para_style))
    return result


def _is_chinese(text: str) -> bool:
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    return cjk / max(len(text), 1) > CJK_THRESHOLD


def _merge_section_numbers(paragraphs: list[dict]) -> list[dict]:
    """Merge standalone 第X節 headers with the next paragraph only if it's pure Chinese."""
    merged = []
    i = 0
    while i < len(paragraphs):
        p = paragraphs[i]
        if SECTION_NUMBER_RE.match(p["text"]) and i + 1 < len(paragraphs):
            next_p = paragraphs[i + 1]
            next_cjk_ratio = sum(1 for c in next_p["text"] if "一" <= c <= "鿿") / max(len(next_p["text"]), 1)
            if next_cjk_ratio > 0.5:
                merged.append({
                    "text": p["text"] + " " + next_p["text"],
                    "style": p["style"],
                    "para_style": p.get("para_style", {}),
                    "elements": (
                        p.get("elements", [])
                        + [{"text": " ", "textStyle": {}}]
                        + next_p.get("elements", [])
                    ),
                })
                i += 2
                continue
        merged.append(p)
        i += 1
    return merged


def _detect_and_strip_footnotes(text: str) -> tuple[str, list[int]]:
    refs: list[int] = []

    # Trailing numbers at end of paragraph (e.g. "...text 105")
    match = FOOTNOTE_PATTERN.search(text)
    if match:
        refs.extend(int(n.strip()) for n in re.split(r"[,，、]", match.group(1)))
        text = text[: match.start()].rstrip()

    # Inline numbers after Chinese punctuation (e.g. "」106在當時", "。110大師")
    inline_matches = list(INLINE_FN_RE.finditer(text))
    if inline_matches:
        refs.extend(int(m.group(1)) for m in inline_matches)
        for m in reversed(inline_matches):
            text = text[: m.start()] + text[m.end() :]

    # Inline numbers between CJK text and Chinese punctuation (e.g. "共識126、", "開放127，")
    cjk_matches = list(INLINE_FN_CJK_RE.finditer(text))
    if cjk_matches:
        refs.extend(int(m.group(1)) for m in cjk_matches)
        for m in reversed(cjk_matches):
            text = text[: m.start()] + text[m.end() :]

    # Asterisk notation (e.g. "*1", "*105")
    asterisk_matches = list(ASTERISK_FN_RE.finditer(text))
    if asterisk_matches:
        refs.extend(int(m.group(1)) for m in asterisk_matches)
        for m in reversed(asterisk_matches):
            text = text[: m.start()] + text[m.end() :]

    return text.strip(), sorted(set(refs))


def _strip_fn_refs_from_elements(cleaned_text: str, raw_elements: list[dict]) -> list[dict]:
    """Align raw API runs onto cleaned_text (which had footnote refs stripped).

    Characters matching cleaned_text are emitted with their original textStyle.
    Stripped footnote-ref digits are emitted as superscript runs so they are
    preserved in the output document.  Other dropped characters (asterisks,
    stray whitespace) are silently skipped.
    """
    result = []
    clean_pos = 0
    clean_len = len(cleaned_text)
    for el in raw_elements:
        normal_chars: list[str] = []
        super_chars: list[str] = []
        base_ts = el.get("textStyle", {})

        for ch in el.get("text", ""):
            if clean_pos < clean_len and cleaned_text[clean_pos] == ch:
                if super_chars:
                    result.append({"text": "".join(super_chars), "textStyle": {"baselineOffset": "SUPERSCRIPT"}})
                    super_chars = []
                normal_chars.append(ch)
                clean_pos += 1
            elif ch.isdigit():
                if normal_chars:
                    result.append({"text": "".join(normal_chars), "textStyle": base_ts})
                    normal_chars = []
                super_chars.append(ch)
            # else: skip (asterisks, spaces stripped by .rstrip(), etc.)

        if normal_chars:
            result.append({"text": "".join(normal_chars), "textStyle": base_ts})
        if super_chars:
            result.append({"text": "".join(super_chars), "textStyle": {"baselineOffset": "SUPERSCRIPT"}})

    return result


def ingest(state: PipelineState) -> dict:
    service = _get_docs_service()
    document = service.documents().get(documentId=state["doc_id"]).execute()

    raw = _extract_paragraphs(document)
    raw = _merge_section_numbers(raw)

    zh_paras = [p for p in raw if _is_chinese(p["text"])]
    en_paras = [p for p in raw if not _is_chinese(p["text"])]

    n_pairs = min(len(zh_paras), len(en_paras))
    if len(zh_paras) != len(en_paras):
        print(
            f"Warning: {len(zh_paras)} Chinese paragraphs vs {len(en_paras)} English. "
            f"Pairing {n_pairs}; {abs(len(zh_paras) - len(en_paras))} unmatched paragraph(s) skipped."
        )

    paragraph_pairs: list[ParagraphPair] = []
    footnotes_dict: dict[int, Footnote] = {}

    for i in range(n_pairs):
        chinese_raw = zh_paras[i]["text"]
        english_raw = en_paras[i]["text"]

        chinese_text, refs = _detect_and_strip_footnotes(chinese_raw)

        for ref in refs:
            if ref not in footnotes_dict:
                footnotes_dict[ref] = Footnote(reference_number=ref)

        raw_elements = zh_paras[i].get("elements", [])
        chinese_elements = _strip_fn_refs_from_elements(chinese_text, raw_elements)

        pair = ParagraphPair(
            index=len(paragraph_pairs),
            chinese_text=chinese_text,
            english_draft=english_raw,
            footnote_refs=refs,
            style=zh_paras[i]["style"],
            english_style=en_paras[i].get("style", "NORMAL_TEXT"),
            chinese_elements=chinese_elements,
            chinese_para_style=zh_paras[i].get("para_style", {}),
            english_para_style=en_paras[i].get("para_style", {}),
        )
        paragraph_pairs.append(pair)

        suspects = _SUSPICIOUS_CHAR_RE.findall(chinese_text)
        if suspects:
            chars = ", ".join(f"U+{ord(c):04X} '{c}'" for c in dict.fromkeys(suspects))
            print(f"  Warning [Pair {pair.index}]: suspicious character(s) in Chinese text — {chars}")
            print(f"    Likely font encoding artifact. Fix in Google Doc before running pipeline.")

    return {
        "paragraph_pairs": paragraph_pairs,
        "footnotes": sorted(footnotes_dict.values(), key=lambda f: f.reference_number),
    }
