# MUTCD Q&A

**[Try the live app](https://mutcd-q.streamlit.app/)**

![MUTCD Q&A answering "HAWK signal at a midblock crossing" with Section 4J.01](docs/demo.png)

Search the MUTCD 11th Edition (with Revision 1) in plain English and get the matching sections, with paragraph numbers, provision types and page numbers.

Example: *"When are countdown pedestrian signals required?"* returns Section 4I.04, Paragraph 1 (Standard): required where the pedestrian change interval is more than 7 seconds.

## Problem

The MUTCD runs to 1,162 pages. Engineers look up the same provisions again and again: warrants, mounting heights, marking widths, crosswalk rules. Ctrl+F only works when you know the exact wording. This tool finds sections from a question written in your own words and tells you whether each provision is a Standard (shall), Guidance (should), Option (may) or Support.

## Results

50 test questions, each with a known correct section (`eval/questions.json`). They cover all nine Parts of the Manual.

| Mode | Top-1 | Top-3 | Top-5 | MRR |
|---|---|---|---|---|
| BM25 (keyword) | 76% | 88% | 92% | 0.826 |
| Hybrid (BM25 + embeddings) | **82%** | **94%** | **98%** | **0.881** |

Top-k accuracy is the share of questions where the correct section appears in the first k results. Questions BM25 misses are mostly ones where the question's wording differs from the Manual's, such as "fluorescent pink" (Section 1D.05 lists it in a 13-color code) or "definition of a crosswalk" (Section 1C.02 holds 200+ definitions). Adding embeddings lifted top-1 accuracy by 6 points and top-5 by 6 points, and put the correct section in the top 5 for 49 of 50 questions. The one remaining miss is "fluorescent pink": Section 1D.05 lists all 13 colors in a single paragraph, so the pink entry is diluted by the other twelve. Hybrid results were run on CPU (encoding 6,758 paragraphs took about 3 minutes; later runs load cached embeddings).

## Method

1. **Parse** (`src/mutcd_qa/parse.py`). The parser reads the PDF with pypdfium2 and builds a list of section titles from the table of contents. It then walks the body and splits it into sections, provision types and numbered paragraphs. It removes page headers, figure text and table text. Long paragraphs, such as the definitions list, are split into overlapping windows. Output: 6,758 paragraph chunks across 946 sections.
2. **Retrieve** (`src/mutcd_qa/retrieve.py`).
   - BM25 keyword scoring over section number, title and paragraph text.
   - Dense retrieval with `BAAI/bge-small-en-v1.5` (runs on CPU or GPU).
   - Hybrid ranking with reciprocal rank fusion.
   - Section scores are the best chunk score within each section.
   - A section number typed in the query (for example "4C.02") is looked up directly.
   - Common acronyms are expanded (PHB, RRFB, TTC, APS, sharrow and others).
3. **Answer** (optional, `src/mutcd_qa/answer.py`). With an Anthropic API key set, Claude writes an answer using only the retrieved paragraphs and cites each claim as [Section P#].
4. **Evaluate** (`src/mutcd_qa/evaluate.py`). Reports top-1, top-3 and top-5 accuracy and MRR, and lists every question where the correct section was not ranked first.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 1. Parse (only needed if you change the parser; data/chunks.jsonl is included)
#    Download the PDF from https://mutcd.fhwa.dot.gov and save it as data/mutcd11th.pdf
set PYTHONPATH=src                # macOS/Linux: export PYTHONPATH=src
python -m mutcd_qa.parse --pdf data/mutcd11th.pdf

# 2. Evaluate
python -m mutcd_qa.evaluate --mode bm25
python -m mutcd_qa.evaluate --mode hybrid     # first run downloads the model and caches embeddings

# 3. Ask from the command line
python -m mutcd_qa.ask "minimum clearance under an overhead signal head"

# 4. Web app
streamlit run app.py
```

Optional answers: set `ANTHROPIC_API_KEY` before running the app or the CLI.

## Limitations

- Tables and figures are skipped during parsing. Questions answered only by a table (for example, sign sizes in Table 2B-1) find the section that points to the table, not the values in it.
- The parser found 946 of the 952 sections listed in the table of contents. It missed 2C.65, 2E.13, 2F.08, 2F.09, 6H.34 and 9D.01.
- The 50 questions were written by the author. A larger set written by other engineers would test the system better.
- This is a research tool, not a substitute for the official Manual. Always confirm against the MUTCD and your state supplement.

## Next steps

- Parse tables into structured rows (sign sizes, warrant volumes, taper lengths).
- Add state MUTCD supplements, starting with Tennessee.
- Fine-tune the embedding model on question and section pairs.
- Grow the test set to 200 questions with reviewers outside the project.

## Data

The MUTCD is published by FHWA and is in the public domain. `data/chunks.jsonl` is derived from the 11th Edition with Revision 1 (December 2025).
