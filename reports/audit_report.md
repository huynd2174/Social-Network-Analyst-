# Repository audit: before and after the Dec 2026 upgrade

Scores are a self-assessment against the rubric in the upgrade brief
(Data Analysis 25, Business Understanding 15, Technical Implementation 15,
Data Visualization 15, Reproducibility 10, Documentation 10, Portfolio Value
10). They are judgements, not measurements; the evidence column says what
each is based on.

## Before (main @ `8fa6ccf`, Dec 2025)

| Area | Score | Evidence |
|---|---:|---|
| Data Analysis | 11/25 | Small world, PageRank and Louvain on the full graph only. "Small world" claimed with clustering 0.056 and no null model. PageRank top-5 were genre/occupation hubs. No data-quality analysis. |
| Business Understanding | 5/15 | No stated questions or recommendations; results listed without interpretation. |
| Technical Implementation | 8/15 | Large pipeline (crawler, NER, relation extraction, Neo4j, chatbot), but `merge_and_import_neo4j.py` did not compile, chatbot required `torch` and `neo4j` to import, member matching bug (72.1% on its own benchmark), hard-coded Neo4j password defaults. |
| Data Visualization | 5/15 | Two PNGs (bar charts) at the repository root; empty cells in the notebook. |
| Reproducibility | 3/10 | No root requirements file, no tests, no seeds in the notebook, Neo4j and GPU-oriented dependencies, Colab-specific paths. |
| Documentation | 5/10 | Many Vietnamese guides; README mixed and partly outdated (`outputs/` folder referenced but absent). |
| Portfolio Value | 6/10 | Interesting domain and an end-to-end system, but no verifiable results a recruiter can check quickly. |
| **Total** | **43/100** | |

## After (branch `upgrade/graph-analytics-retrieval`)

| Area | Score | What changed |
|---|---:|---|
| Data Analysis | 22/25 | Quality audit (isolates, schema violations, duplicates, NER provenance), entity resolution, three graph views, five centralities with rank correlation, small-world test against two nulls, three community methods with stability and resolution checks, brokers, company alignment with a shuffle baseline. |
| Business Understanding | 11/15 | Six research questions, findings tied to evidence, recommendations with limits. The "business" is a knowledge-graph product, not revenue. |
| Technical Implementation | 13/15 | Tested package, five retrievers plus fusion, dev-only tuning, paired bootstrap, deterministic fact checker (97.7% / 97.9% held-out). |
| Data Visualization | 13/15 | Nine figures with one palette, annotated values, an interactive Plotly view. |
| Reproducibility | 9/10 | Run All on CPU in ~1.5 min, seeds, Kaggle path discovery (simulated, not yet run on kaggle.com), CI, pinned versions recorded. |
| Documentation | 9/10 | English README with results, methodology, data dictionary, Kaggle guide, changelog, Vietnamese interview guide. |
| Portfolio Value | 9/10 | Headline numbers are verifiable from committed metrics files. |
| **Total** | **86/100** | |

## Issues found and status

| Issue | Status |
|---|---|
| Substring member matching (Jin → Ahn Yu-jin) | Fixed, test added |
| Same-company questions routed to "which group" branch | Fixed |
| `GraphRAG` regex `(G)I-dle` crashed entity extraction | Fixed (escaped parentheses), test added |
| `merge_and_import_neo4j.py` syntax errors | Fixed (indentation only) |
| Chatbot import needs torch / neo4j | Fixed (lazy imports) |
| Neo4j password defaults in code | Replaced by `NEO4J_PASSWORD` |
| 113 duplicate entities | Merged in the analysis layer; source JSON unchanged |
| 68 schema-violating edges | Dropped in the analysis layer; listed in the notebook |
| 1,920 isolated nodes | Reported; not fixed (needs re-extraction) |
| NER false entities (SBS, Soompi, SOLO…) | Reported with provenance; not removed |
| Benchmark labels contradicted by the graph (61 questions) | Listed in `data/benchmark_results.json`; labels kept |
| Data leakage in evaluation | None found: α tuned on dev only; the benchmark split is by hashed id |
