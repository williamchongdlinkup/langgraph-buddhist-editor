"""Quick test for the redesigned _web_lookup against 高雄佛教堂."""
import sys
import os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "nodes"))

from keyword_enrichment import _web_lookup, _init_client

client = _init_client()
first_call = [True]

term = "高雄佛教堂"
context = "高雄佛教堂是星雲大師早期弘法的重要據點之一，於一九五○年代建立。"

print(f"Testing _web_lookup for: {term!r}")
print(f"Context: {context}\n")

result = _web_lookup(term, context, client, first_call)

print()
if result:
    print(f"RESULT: {result[0]!r}")
    print(f"URL:    {result[1]}")
else:
    print("RESULT: None (no match found)")
