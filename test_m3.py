"""Quick M1-M3 test: ingest → url_detection → source_scraping → source_verification."""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from langgraph.graph import END, StateGraph
from nodes.ingest import ingest
from nodes.url_detection import url_detection
from nodes.source_scraping import source_scraping
from nodes.source_verification import source_verification
from state import PipelineState

graph = StateGraph(PipelineState)
graph.add_node("ingest", ingest)
graph.add_node("url_detection", url_detection)
graph.add_node("source_scraping", source_scraping)
graph.add_node("source_verification", source_verification)
graph.set_entry_point("ingest")
graph.add_edge("ingest", "url_detection")
graph.add_edge("url_detection", "source_scraping")
graph.add_edge("source_scraping", "source_verification")
graph.add_edge("source_verification", END)
app = graph.compile()

initial_state = {
    "doc_id": "1UwJc1yzPGCBgZXUx9sClmnEK-UaCN2m5CqW_FdN6qss",
    "no_draft": True,
    "source_urls": [],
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

result = app.invoke(initial_state)
corrections = result.get("text_corrections", {})
pairs = result["paragraph_pairs"]

print(f"\n{'='*60}")
print(f"text_corrections: {len(corrections)} pair(s) corrected")
for idx, corrected in corrections.items():
    pair = next((p for p in pairs if p.index == idx), None)
    original = pair.chinese_text if pair else "(not found)"
    print(f"\n[Pair {idx}]")
    print(f"  ORIGINAL:  {original}")
    print(f"  CORRECTED: {corrected}")
