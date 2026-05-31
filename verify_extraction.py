import sys
import re
import os

sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build

load_dotenv()

SCOPES = ["https://www.googleapis.com/auth/documents.readonly"]
FOOTNOTE_PATTERN = re.compile(r"(\d+(?:[,，、]\s*\d+)*)\s*$")
DOC_ID = "1FstF3NdtEeZ2U_eWrGcVaGHVBSEjtDf0vvtBfXz7S9k"

creds = service_account.Credentials.from_service_account_file(
    os.getenv("GOOGLE_CREDENTIALS_PATH"), scopes=SCOPES
)
service = build("docs", "v1", credentials=creds)
document = service.documents().get(documentId=DOC_ID).execute()

# Collect raw paragraphs exactly as ingest.py does
raw = []
for element in document.get("body", {}).get("content", []):
    if "paragraph" not in element:
        continue
    runs = []
    for pe in element["paragraph"].get("elements", []):
        if "textRun" in pe:
            runs.append(pe["textRun"]["content"])
    text = "".join(runs).strip()
    if text:
        raw.append(text)

print(f"Raw paragraphs from API : {len(raw)}")
print(f"Expected pairs          : {len(raw) // 2}")
print(f"Remainder (unpaired)    : {len(raw) % 2}")
print()

# Check every Chinese paragraph (even index) for footnote stripping
footnote_issues = []
pairing_issues = []

for i in range(0, len(raw) - 1, 2):
    zh_raw = raw[i]
    en_raw = raw[i + 1]
    pair_idx = i // 2

    # Verify footnote stripping doesn't eat real text
    match = FOOTNOTE_PATTERN.search(zh_raw)
    if match:
        stripped_num = match.group(1)
        cleaned = zh_raw[: match.start()].rstrip()
        # Flag if what was stripped looks like it might be real text (non-digit chars)
        if re.search(r"[^\d,，、\s]", stripped_num):
            footnote_issues.append((pair_idx, zh_raw, stripped_num))

    # Flag if the EN paragraph looks Chinese or ZH looks English
    # (simple heuristic: count CJK codepoints)
    zh_cjk = sum(1 for c in zh_raw if "一" <= c <= "鿿")
    en_cjk = sum(1 for c in en_raw if "一" <= c <= "鿿")
    zh_ratio = zh_cjk / max(len(zh_raw), 1)
    en_ratio = en_cjk / max(len(en_raw), 1)

    if zh_ratio < 0.1 and len(zh_raw) > 10:
        pairing_issues.append((pair_idx, "ZH slot looks non-Chinese", zh_raw[:80]))
    if en_ratio > 0.3 and len(en_raw) > 10:
        pairing_issues.append((pair_idx, "EN slot looks Chinese", en_raw[:80]))

# Report
print("=== PAIRING CHECK ===")
if pairing_issues:
    for idx, msg, snippet in pairing_issues:
        print(f"  [Pair {idx}] {msg}: {snippet!r}")
else:
    print("  All pairs look correctly ordered (ZH then EN).")

print()
print("=== FOOTNOTE STRIPPING CHECK ===")
footnotes_detected = []
for i in range(0, len(raw) - 1, 2):
    match = FOOTNOTE_PATTERN.search(raw[i])
    if match:
        footnotes_detected.append((i // 2, raw[i][-30:].strip(), match.group(1)))

if footnotes_detected:
    print(f"  {len(footnotes_detected)} footnote(s) detected and stripped:")
    for pair_idx, tail, refs in footnotes_detected:
        print(f"    [Pair {pair_idx}] ...{tail!r}  →  ref(s): {refs}")
else:
    print("  No footnotes detected.")

if footnote_issues:
    print("\n  WARNINGS — possible over-stripping:")
    for pair_idx, zh_raw, stripped in footnote_issues:
        print(f"    [Pair {pair_idx}] stripped {stripped!r} from: {zh_raw[-50:]!r}")

print()
print("=== SPOT-CHECK: First 5 pairs ===")
for i in range(0, min(10, len(raw) - 1), 2):
    pair_idx = i // 2
    zh = raw[i]
    en = raw[i + 1]
    m = FOOTNOTE_PATTERN.search(zh)
    zh_clean = zh[: m.start()].rstrip() if m else zh
    print(f"[Pair {pair_idx}]")
    print(f"  ZH raw : {zh!r}")
    print(f"  ZH clean: {zh_clean!r}")
    print(f"  EN     : {en!r}")
    print()

print("=== SPOT-CHECK: Last 5 pairs ===")
end = len(raw) - (len(raw) % 2)
for i in range(max(0, end - 10), end, 2):
    pair_idx = i // 2
    zh = raw[i]
    en = raw[i + 1]
    m = FOOTNOTE_PATTERN.search(zh)
    zh_clean = zh[: m.start()].rstrip() if m else zh
    print(f"[Pair {pair_idx}]")
    print(f"  ZH raw : {zh!r}")
    print(f"  ZH clean: {zh_clean!r}")
    print(f"  EN     : {en!r}")
    print()
