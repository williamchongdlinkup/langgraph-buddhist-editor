"""One-time script to seed prior_footnotes.txt from verified editing docs.

Reads the 7 source Google Docs, extracts all footnote citation texts from the
Google Docs footnote objects (document["footnotes"]), deduplicates, and writes
prior_footnotes.txt as a TSV: {normalized_key}\t{original_citation}.

Run from the project root:
    python scripts/seed_prior_footnotes.py
"""

import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build

load_dotenv()

SCOPES = ["https://www.googleapis.com/auth/documents.readonly"]
OUTPUT_FILE = "prior_footnotes.txt"

_DOC_IDS = [
    "1woE52mPLilCn4mENTwwkfsZIuv-4XhVD4Q0WzLARwx0",
    "1rH0AHpVwctonHtivo1CU6FyPsK3MWFgzAuGyfAq-VBk",
    "1VU2wyttnahFoRWsFOL4tGbN-VD9MmsXaGdXLGOSfwIk",
    "1KYWyxhRgUQVtU-zX4BpTachaf5k--ccOM2oKZaQF4hk",
    "1RfdDRaKl-_98eCpeayMVeCQKslo9-zULkyHRvjMHJYs",
    "1dIVUIinhM8T2dR6QuiXqCF04RtJe1Ha7pPdmIudsCwE",
    "1x_3_bZRMRtnLDpfsYnpz24YmyXoxkkT4KSw0lDhzyUU",
]


def _get_service():
    creds_path = os.getenv("GOOGLE_CREDENTIALS_PATH")
    if not creds_path:
        raise ValueError("GOOGLE_CREDENTIALS_PATH not set in .env")
    creds = service_account.Credentials.from_service_account_file(
        creds_path, scopes=SCOPES
    )
    return build("docs", "v1", credentials=creds)


def _text_from_elements(elements: list) -> str:
    """Extract plain text from a list of structural elements."""
    parts = []
    for elem in elements:
        if "paragraph" not in elem:
            continue
        for pe in elem["paragraph"].get("elements", []):
            if "textRun" in pe:
                parts.append(pe["textRun"]["content"])
    return "".join(parts).replace("\x0b", " ").strip()


def _normalize(text: str) -> str:
    """Whitespace-collapse for use as a fuzzy lookup key."""
    return re.sub(r"\s+", " ", text).strip()


def _walk_body(elements: list, id_to_number: dict[str, int]) -> None:
    """Recursively scan body elements for footnoteReference markers."""
    for elem in elements:
        if "paragraph" in elem:
            for pe in elem["paragraph"].get("elements", []):
                fn_ref = pe.get("footnoteReference", {})
                if fn_ref:
                    fn_id = fn_ref.get("footnoteId", "")
                    fn_num_str = fn_ref.get("footnoteNumber", "")
                    if fn_id and fn_num_str:
                        try:
                            id_to_number[fn_id] = int(fn_num_str)
                        except ValueError:
                            pass
        if "table" in elem:
            for row in elem["table"].get("tableRows", []):
                for cell in row.get("tableCells", []):
                    _walk_body(cell.get("content", []), id_to_number)


def _extract_footnotes(document: dict) -> dict[int, str]:
    """Return {reference_number: citation_text} for all footnotes in a document."""
    id_to_number: dict[str, int] = {}
    _walk_body(document.get("body", {}).get("content", []), id_to_number)

    result: dict[int, str] = {}
    for fn_id, fn_data in document.get("footnotes", {}).items():
        number = id_to_number.get(fn_id)
        if number is None:
            continue
        text = _text_from_elements(fn_data.get("content", []))
        if text:
            result[number] = text

    return result


def main() -> None:
    service = _get_service()
    all_citations: dict[str, str] = {}  # normalized_key → original

    print(f"Seeding {OUTPUT_FILE} from {len(_DOC_IDS)} source docs...\n")

    for doc_id in _DOC_IDS:
        print(f"  {doc_id[:30]}…", end=" ", flush=True)
        try:
            document = service.documents().get(documentId=doc_id).execute()
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        footnotes = _extract_footnotes(document)
        new = 0
        for _, text in sorted(footnotes.items()):
            key = _normalize(text)
            if key and key not in all_citations:
                all_citations[key] = text
                new += 1

        print(f"{len(footnotes)} footnote(s), {new} new unique")

    print(f"\nTotal unique citations: {len(all_citations)}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for key, original in sorted(all_citations.items()):
            f.write(f"{key}\t{original}\n")

    print(f"Written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
