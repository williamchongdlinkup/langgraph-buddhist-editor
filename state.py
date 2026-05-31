import operator
from dataclasses import dataclass, field
from typing import Annotated, TypedDict


@dataclass
class Footnote:
    reference_number: int
    bibliographic_info: str = ""
    source_type: str = ""
    pair_index: int | None = None  # set for editor's footnotes; None for original Chinese-text footnotes


@dataclass
class ParagraphPair:
    index: int
    chinese_text: str
    english_draft: str
    footnote_refs: list[int] = field(default_factory=list)
    style: str = "NORMAL_TEXT"           # Chinese paragraph namedStyleType
    english_style: str = "NORMAL_TEXT"   # English paragraph namedStyleType
    chinese_elements: list[dict] = field(default_factory=list)   # per-run {"text", "textStyle"}
    chinese_para_style: dict = field(default_factory=dict)       # alignment, lineSpacing, spaceAbove/Below
    english_para_style: dict = field(default_factory=dict)       # alignment, lineSpacing, indentFirstLine/Start, etc.


@dataclass
class QuotationMatch:
    pair_index: int
    detected_quotation: str
    matched_phrase: str | None = None        # sub-phrase of detected_quotation that hit the glossary
    matched_glossary_entry: str | None = None
    llm_extracted_phrase: str | None = None
    english_equivalent: str | None = None
    match_confidence: float | None = None
    approval_status: str = "pending"
    glossary_url: str | None = None


@dataclass
class KeywordEnrichment:
    pair_index: int
    original_term: str        # Chinese term as it appears in the paragraph
    english_equivalent: str   # English rendering used in the annotation
    url: str                  # source URL for this annotation
    source: str               # "csv_exact" | "csv_contain" | "csv_fuzzy" | "llm" | "nti" | "dila" | "external"
    source_label: str = ""    # human-readable attribution, e.g. "FGS Glossary", "NTI Reader (component: 勝義)", "Wikipedia (zh)"
    category: str = ""        # CSV category field (e.g. "Publication 出版")
    sanskrit: str = ""        # Sanskrit title, if looked up externally (canonical texts only)
    display_term: str = ""    # full CSV chineseTerm for containment matches; shown to Gemini in place of original_term
    alternatives: list = field(default_factory=list)
    # alternatives: list of (english_equivalent, source, source_label, url) tuples
    # populated by _merge_enrichments when a shorter/lower-priority span overlaps this one


@dataclass
class ItalicSpan:
    text: str   # exact English string to italicize in the translated paragraph
    kind: str   # "publication_title" | "sanskrit_term"


class GeminiQuotaExhausted(Exception):
    """Raised when the Gemini API returns a quota/resource-exhausted error."""


class PipelineState(TypedDict):
    doc_id: str
    output_doc_id: str
    no_draft: bool
    source_urls: list[str]
    source_quotations: list[str]
    source_text_blocks: list[str]
    text_corrections: dict          # {pair_index: corrected_chinese_text}
    paragraph_pairs: Annotated[list[ParagraphPair], operator.add]
    footnotes: list[Footnote]
    quotation_matches: Annotated[list[QuotationMatch], operator.add]
    keyword_enrichments: Annotated[list, operator.add]
    annotated_paragraphs: Annotated[list, operator.add]
    grounded_translations: Annotated[list, operator.add]
    verification_results: Annotated[list, operator.add]
