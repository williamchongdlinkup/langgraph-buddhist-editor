# Buddhist Text Editing Pipeline

A stateful agent pipeline built with **LangGraph** that automates the scholarly editing of bilingual Buddhist texts. It reads a Chinese–English document pair from Google Docs, runs it through a multi-stage enrichment graph, and writes the annotated result back — handling quotation detection, glossary matching, source verification, bibliographic formatting, and AI-assisted keyword enrichment end-to-end.

Built for the editorial workflows of Buddhist publishing teams producing English translations of Chinese Dharma texts.

---

## Architecture

The pipeline is a directed LangGraph graph. Each node is a discrete, testable function; shared state (`PipelineState`) flows between them.

```mermaid
graph TD
    A([Google Docs Input]) --> B[ingest]
    B --> C[url_detection]
    C --> D[source_scraping]
    D --> E[source_verification]
    E --> F[quotation_detection]
    F --> G[fuzzy_glossary_matching]
    G --> H[bibliographic_enrichment]
    H --> I[keyword_enrichment]
    I --> J[gdocs_writer]
    J --> K([Google Docs Output])

    style A fill:#f5f5f5,stroke:#ccc
    style K fill:#f5f5f5,stroke:#ccc
```

| Node | What it does |
|---|---|
| `ingest` | Reads the Google Doc, pairs each Chinese paragraph with its English draft |
| `url_detection` | Extracts any source URLs embedded in the document |
| `source_scraping` | Fetches and extracts text blocks from those source URLs using Playwright |
| `source_verification` | Cross-checks document claims against scraped source content |
| `quotation_detection` | Identifies Chinese block quotations; uses two-track fuzzy matching against the FGS glossary (short: `partial_ratio` ≥ 90; long: `ratio` ≥ 70), with Gemini as fallback extractor |
| `fuzzy_glossary_matching` | Matches Buddhist terms against the local corpus using RapidFuzz, resolves overlapping spans, records confidence scores and source URLs |
| `bibliographic_enrichment` | Formats footnotes to the project's bibliographic metadata standards |
| `keyword_enrichment` | Multi-source enrichment: CSV exact → fuzzy → LLM (Gemini). Annotates each paragraph with English equivalents and sources. Attaches Sanskrit for canonical texts. |
| `gdocs_writer` | Writes annotated paragraphs and enriched footnotes back to the output Google Doc, preserving paragraph styles |

A lighter `--peek` graph (ingest → url_detection → source_scraping) is also available for quickly previewing extracted pairs without running the full pipeline.

---

## Key Design Decisions

**Why LangGraph over a simple chain?**  
The pipeline needs branching (not all documents have source URLs), per-node timing instrumentation, and the ability to run sub-graphs (peek, M4 debug graph) against the same node implementations. LangGraph's `StateGraph` gives explicit control over this without custom orchestration code.

**Two-track quotation matching**  
Short quotations (≤ 50 chars) appear verbatim *inside* glossary description fields — `partial_ratio` catches this. Longer quotations resemble the description *as a whole* — `ratio` is better there. Using a single metric for both produced too many false positives.

**Span merging in keyword enrichment**  
When multiple glossary terms overlap in a paragraph (e.g. 人間 is a substring of 人間佛教), the enrichment step resolves them by keeping the most specific match and attaching alternatives, rather than letting both annotate the same span.

**Gemini as LLM fallback**  
CSV exact/fuzzy matching handles well-attested terms. Gemini (`gemini-2.0-flash-lite`) handles rare or compound terms not in the corpus, and provides the initial phrase extraction for ambiguous quotations.

---

## Tech Stack

- **[LangGraph](https://github.com/langchain-ai/langgraph)** — stateful agent graph orchestration
- **[Google Gemini API](https://ai.google.dev/)** — LLM for keyword enrichment and quotation extraction
- **[Google Docs API](https://developers.google.com/docs/api)** — document read and write
- **[RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)** — high-performance fuzzy string matching for glossary lookup
- **[Playwright](https://playwright.dev/python/)** — headless browser scraping for source articles
- **[pandas](https://pandas.pydata.org/)** — glossary CSV loading and filtering
- **[pdfplumber](https://github.com/jsvine/pdfplumber)** + **[python-docx](https://python-docx.readthedocs.io/)** — source document extraction
- **[Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/)** — HTML parsing for web sources

---

## Corpus & Data

The pipeline depends on a local Buddhist terminology corpus to perform glossary matching and keyword enrichment. The corpus is built from several sources:

| Source | Description | How to build |
|---|---|---|
| [FGS IHB Glossary](https://www.fgsihb.org/) | ~7,000-entry Chinese–English glossary from the Fo Guang Shan International Herald | `scripts/scrape_fgs_glossary.py` |
| [FGSITC Glossary](https://www.fgsitc.org/glossary) | Structured glossary from the FGS International Translation Center | `scripts/scrape_fgsitc_glossary.py` |
| [HBreader](https://hbreader.org/) | Humanistic Buddhism bilingual article corpus | `scripts/scrape_hbreader_corpus.py` |
| [Foguang Pedia](https://books.masterhsingyun.org/) | Bilingual corpus from Venerable Master Hsing Yun's published works | `scripts/build_foguangpedia_corpus.py` |
| NTI Buddhist Terms | CC-BY-SA 3.0 © Fo Guang Shan 2021 — term database included in repo | `nti_buddhist_terms.txt` |

> **Note:** The scraped corpus files are not included in this repository as the content belongs to the respective organizations. Run the scripts in `scripts/` to build your own local corpus, or obtain data directly from the source organizations.

---

## Setup

**Prerequisites**
- Python 3.11+
- A Google Cloud project with the **Google Docs API** enabled
- A Google Cloud **service account** with Docs read/write access ([instructions](https://developers.google.com/workspace/guides/create-credentials))
- A **Gemini API key** ([Google AI Studio](https://aistudio.google.com/))
- Playwright browsers installed (`playwright install chromium`)

**Steps**

```bash
# 1. Clone the repo
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

# 2. Install dependencies
pip install -r requirements.txt
playwright install chromium

# 3. Configure credentials
cp .env.example .env
# Edit .env and fill in your GEMINI_API_KEY and GOOGLE_CREDENTIALS_PATH

# 4. Build the corpus (required for glossary matching)
python scripts/scrape_fgs_glossary.py
python scripts/scrape_fgsitc_glossary.py
# (see scripts/ for full list)
```

---

## Usage

```bash
# Run the full pipeline on a Google Doc
python main.py <GOOGLE_DOC_ID>

# Write output to a separate Google Doc
python main.py <GOOGLE_DOC_ID> --output-doc <OUTPUT_DOC_ID>

# Preview extracted paragraph pairs without running the full pipeline
python main.py <GOOGLE_DOC_ID> --peek

# Pass the existing English draft to Gemini as a reference
python main.py <GOOGLE_DOC_ID> --use-draft

# Provide source URLs manually (overrides auto-detection)
python main.py <GOOGLE_DOC_ID> --sources https://example.com/article
```

The doc ID is the string in the Google Docs URL: `https://docs.google.com/document/d/<DOC_ID>/edit`

---

## Project Structure

```
├── main.py                   # CLI entry point and output formatting
├── graph.py                  # LangGraph graph definition (full, peek, M4 sub-graphs)
├── state.py                  # PipelineState and dataclasses (ParagraphPair, Footnote, etc.)
├── requirements.txt
│
├── nodes/                    # One file per graph node
│   ├── ingest.py
│   ├── url_detection.py
│   ├── source_scraping.py
│   ├── source_verification.py
│   ├── quotation_detection.py
│   ├── fuzzy_glossary_matching.py
│   ├── bibliographic_enrichment.py
│   ├── keyword_enrichment.py
│   └── gdocs_writer.py
│
├── scripts/                  # Corpus-building and data prep utilities
│   ├── scrape_fgs_glossary.py
│   ├── scrapeIHBGlossary_bruteIterationParallelizedSmartIdExpansion.py
│   ├── scrape_fgsitc_glossary.py
│   ├── scrape_hbreader_corpus.py
│   ├── build_foguangpedia_corpus.py
│   ├── build_derived_terms.py
│   ├── seed_prior_footnotes.py
│   └── ...
│
├── nti_buddhist_terms.txt    # CC-BY-SA 3.0 © Fo Guang Shan 2021
├── translation_style_guide.txt
├── metadata_standards.json
├── source_article_list.txt
│
├── .env.example              # Credentials template
└── .gitignore
```

---

## Data Attribution

`nti_buddhist_terms.txt` is © Fo Guang Shan 佛光山 2021 and licensed under the [Creative Commons Attribution-Share Alike 3.0 License](https://creativecommons.org/licenses/by-sa/3.0/).

All other data sources (FGS IHB, FGSITC, HBreader, Foguang Pedia) are the property of their respective organizations. This repository includes only the scraping scripts; corpus data must be built locally.
