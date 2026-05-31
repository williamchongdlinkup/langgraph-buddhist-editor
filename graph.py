import time as _time

from langgraph.graph import END, StateGraph

from nodes.bibliographic_enrichment import bibliographic_enrichment
from nodes.fuzzy_glossary_matching import fuzzy_glossary_matching
from nodes.gdocs_writer import gdocs_writer
from nodes.ingest import ingest
from nodes.keyword_enrichment import keyword_enrichment
from nodes.quotation_detection import quotation_detection
from nodes.source_scraping import source_scraping
from nodes.source_verification import source_verification
from nodes.url_detection import url_detection
from state import PipelineState

# Milestone labels printed after each boundary node.
_MILESTONES: dict[str, str] = {
    "ingest":                   "M1",
    "url_detection":            "M1+M2",
    "source_verification":      "M1–M3",
    "bibliographic_enrichment": "M1–M4",
    "keyword_enrichment":       "M1–M5",
    "gdocs_writer":             "M1–M6 (full pipeline)",
}

# Mutable container so the closure can share state across wrapped nodes.
_t: dict = {"start": None, "nodes": {}}


def _timed(name: str, fn):
    def wrapper(state):
        if name == "ingest":
            _t["start"] = _time.time()
            _t["nodes"].clear()
        t0 = _time.time()
        result = fn(state)
        node_elapsed = _time.time() - t0
        _t["nodes"][name] = node_elapsed
        pipeline_elapsed = _time.time() - _t["start"]
        print(f"\n[TIMING] {name}: {node_elapsed:.1f}s")
        if name in _MILESTONES:
            label = _MILESTONES[name]
            print(f"[TIMING] ── {label} cumulative: {pipeline_elapsed:.1f}s ──────────────")
        return result
    return wrapper


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("ingest",                   _timed("ingest",                   ingest))
    graph.add_node("url_detection",            _timed("url_detection",            url_detection))
    graph.add_node("source_scraping",          _timed("source_scraping",          source_scraping))
    graph.add_node("source_verification",      _timed("source_verification",      source_verification))
    graph.add_node("quotation_detection",      _timed("quotation_detection",      quotation_detection))
    graph.add_node("fuzzy_glossary_matching",  _timed("fuzzy_glossary_matching",  fuzzy_glossary_matching))
    graph.add_node("bibliographic_enrichment", _timed("bibliographic_enrichment", bibliographic_enrichment))
    graph.add_node("keyword_enrichment",       _timed("keyword_enrichment",       keyword_enrichment))
    graph.add_node("gdocs_writer",             _timed("gdocs_writer",             gdocs_writer))
    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "url_detection")
    graph.add_edge("url_detection", "source_scraping")
    graph.add_edge("source_scraping", "source_verification")
    graph.add_edge("source_verification", "quotation_detection")
    graph.add_edge("quotation_detection", "fuzzy_glossary_matching")
    graph.add_edge("fuzzy_glossary_matching", "bibliographic_enrichment")
    graph.add_edge("bibliographic_enrichment", "keyword_enrichment")
    graph.add_edge("keyword_enrichment", "gdocs_writer")
    graph.add_edge("gdocs_writer", END)
    return graph.compile()


def build_peek_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("ingest",          _timed("ingest",          ingest))
    graph.add_node("url_detection",   _timed("url_detection",   url_detection))
    graph.add_node("source_scraping", _timed("source_scraping", source_scraping))
    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "url_detection")
    graph.add_edge("url_detection", "source_scraping")
    graph.add_edge("source_scraping", END)
    return graph.compile()


def build_m4_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("ingest",                   _timed("ingest",                   ingest))
    graph.add_node("url_detection",            _timed("url_detection",            url_detection))
    graph.add_node("source_scraping",          _timed("source_scraping",          source_scraping))
    graph.add_node("source_verification",      _timed("source_verification",      source_verification))
    graph.add_node("quotation_detection",      _timed("quotation_detection",      quotation_detection))
    graph.add_node("fuzzy_glossary_matching",  _timed("fuzzy_glossary_matching",  fuzzy_glossary_matching))
    graph.add_node("bibliographic_enrichment", _timed("bibliographic_enrichment", bibliographic_enrichment))
    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "url_detection")
    graph.add_edge("url_detection", "source_scraping")
    graph.add_edge("source_scraping", "source_verification")
    graph.add_edge("source_verification", "quotation_detection")
    graph.add_edge("quotation_detection", "fuzzy_glossary_matching")
    graph.add_edge("fuzzy_glossary_matching", "bibliographic_enrichment")
    graph.add_edge("bibliographic_enrichment", END)
    return graph.compile()


app = build_graph()
peek_app = build_peek_graph()
m4_app = build_m4_graph()
