import re

from state import PipelineState

_SUSPICIOUS_CHAR_RE = re.compile(
    r"[☀-➿"          # misc symbols (chess pieces, etc.)
    r"⬀-⯿"           # misc symbols and arrows
    r"\U0001F000-\U0010FFFF]"  # supplementary plane (emoji, pictographs)
)

_CONTEXT_WINDOW = 15  # chars of left/right context used to locate each suspicious char


def _find_replacement(pos: int, doc_text: str, source_blocks: list[str]) -> str | None:
    """Return the correct character(s) to replace doc_text[pos].

    Extracts up to _CONTEXT_WINDOW clean characters on each side of the
    suspicious char, then scans source blocks for a block where that left
    context appears immediately before some clean text which is immediately
    followed by the right context.  Whatever sits between the two contexts
    in the source is the replacement.
    """
    left  = _SUSPICIOUS_CHAR_RE.sub("", doc_text[max(0, pos - _CONTEXT_WINDOW):pos])
    right = _SUSPICIOUS_CHAR_RE.sub("", doc_text[pos + 1:pos + 1 + _CONTEXT_WINDOW])

    if not left and not right:
        return None

    for block in source_blocks:
        search_from = 0
        while True:
            # Locate left context (or start of block if left is empty)
            if left:
                left_idx = block.find(left, search_from)
                if left_idx == -1:
                    break
                insert_start = left_idx + len(left)
            else:
                insert_start = 0

            if right:
                right_idx = block.find(right, insert_start)
                if right_idx == -1:
                    if left:
                        search_from = left_idx + 1
                        continue
                    break
                candidate = block[insert_start:right_idx]
            else:
                candidate = block[insert_start:insert_start + 3]

            if candidate and not _SUSPICIOUS_CHAR_RE.search(candidate):
                return candidate

            if left:
                search_from = left_idx + 1
            else:
                break

    return None


def source_verification(state: PipelineState) -> dict:
    pairs = state["paragraph_pairs"]
    source_blocks = state.get("source_text_blocks", [])

    suspicious = [
        (pair, list(dict.fromkeys(_SUSPICIOUS_CHAR_RE.findall(pair.chinese_text))))
        for pair in pairs
        if _SUSPICIOUS_CHAR_RE.search(pair.chinese_text)
    ]

    if not suspicious:
        print("\nSource verification: no suspicious characters — skipping HITL.")
        return {"text_corrections": {}}

    print(f"\nSource verification: {len(suspicious)} paragraph(s) with suspicious characters.\n")
    corrections: dict[int, str] = {}

    for pair, suspects in suspicious:
        chars = ", ".join(f"U+{ord(c):04X} '{c}'" for c in suspects)
        print(f"[Pair {pair.index}] Suspicious character(s): {chars}")

        if not source_blocks:
            print(f"  (no source text available — keeping doc text)\n")
            continue

        # Process each suspicious character individually
        occurrences = [(m.start(), m.group()) for m in _SUSPICIOUS_CHAR_RE.finditer(pair.chinese_text)]
        parts: list[str] = []
        prev = 0
        fixed: list[tuple[int, str, str]] = []
        unfixed: list[tuple[int, str]] = []

        for pos, char in occurrences:
            parts.append(pair.chinese_text[prev:pos])
            replacement = _find_replacement(pos, pair.chinese_text, source_blocks)
            if replacement:
                parts.append(replacement)
                fixed.append((pos, char, replacement))
            else:
                parts.append(char)   # preserve original if source doesn't resolve it
                unfixed.append((pos, char))
            prev = pos + 1

        parts.append(pair.chinese_text[prev:])
        corrected = "".join(parts)

        for pos, char, repl in fixed:
            print(f"  pos {pos}: {char!r} → {repl!r}")
        for pos, char in unfixed:
            print(f"  pos {pos}: {char!r} → not found in source (kept)")

        if fixed:
            corrections[pair.index] = corrected
            status = "fully corrected" if not unfixed else "partially corrected"
            print(f"  → Pair {pair.index}: {status} "
                  f"({len(fixed)} fix(es), {len(unfixed)} unfixed).\n")
        else:
            print(f"  → Pair {pair.index}: no corrections found in source.\n")

    total = len(corrections)
    if total:
        print(f"Source verification complete: {total} paragraph(s) corrected.")
    else:
        print("Source verification complete: no corrections applied.")

    return {"text_corrections": corrections}
