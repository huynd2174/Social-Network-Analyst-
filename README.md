# Social Network Analytics, Community Detection and Knowledge Graph-based Retrieval

A knowledge graph of the K-pop industry (artists, groups, companies, songs,
albums) extracted from Vietnamese Wikipedia, analysed as a social network and
used as the retrieval layer of a question-answering chatbot.

**Original project:** Oct–Dec 2025 (university course project).
**Upgrade:** Dec 2026: offline graph analytics, community detection, retrieval
evaluation, data-quality fixes, tests and a Kaggle-ready notebook. See
[CHANGELOG.md](CHANGELOG.md).

## Original project and what this upgrade changes

The upgrade keeps the original pipeline and builds on it. Every analysis the
original project ran is re-run in full inside the new notebook before anything
is changed, so every new result sits next to what the 2025 code produced:

* **Section 5b**: all cells of `notebooks/network_analysis.ipynb`, code
  unchanged, with their printouts and four charts (the PageRank chart cell used
  to fail because `outputs/` did not exist; the folder is now created first).
* **Section 6b**: `network_analysis_algorithms.py` on the full merged graph,
  with its whole log, small-world statistics, PageRank top 20 / by type,
  degree and betweenness top 10, and top 10 communities.
* **Section 6c**: `advanced_community_analysis.py` `main()`: five algorithms,
  density / conductance / cut ratio, hubs and bridges, company communities,
  resolution sweep and its figure.
* **Section 6d**: the 10 shortest-path queries of `batch_shortest_path_runner.py`
  (NetworkX instead of Neo4j, which is not available offline; 8 of 10 lengths
  match the recorded Neo4j run, the other 2 are shorter).
* **Section 6e**: the 2,199-question chatbot benchmark (`run_benchmark.py`).

| Original component (2025) | What it does | What the upgrade does with it |
|---|---|---|
| `src/korean_music_bfs.py`, `src/run_ner.py`, `src/run_relationship_extraction.py`, `src/merge_and_import_neo4j.py` | Crawl Vietnamese Wikipedia, extract entities and relations, merge into `merged_kpop_data.json`, import to Neo4j | Kept. Fixed three indentation errors that stopped the merge script from compiling; Neo4j password read from `NEO4J_PASSWORD`. The merged JSON is the input of all new analysis. |
| `src/network_analysis_algorithms.py`, `notebooks/network_analysis.ipynb` | Small world, PageRank and Louvain on one graph of all node types | Kept and run as the baseline. Each result is revisited: attribute hubs removed before PageRank, small world tested against sampled null models, Louvain run on the connected entity graph and compared with two other methods, seeds and companies. Adds a data-quality audit and entity resolution the original lacked. |
| `src/chatbot/graph_rag.py` (`GraphRAG.retrieve_context`) | Chatbot retrieval: entity extraction, 1–2 hop subgraph expansion | Kept and evaluated as the baseline retriever. Fixed a regex that crashed entity extraction on some names. The new graph retriever keeps the same idea (link entities, follow edges) and replaces the fixed top-5-neighbour expansion with personalized PageRank. |
| `src/chatbot/knowledge_graph.py`, `chatbot.py` | Graph access and answer routing | Fixed substring name matching and question routing; added `fact_checker.py`; chatbot imports without torch/neo4j. |
| `src/advanced_community_analysis.py` | Five community algorithms and community quality measures | Run in full (Section 6c); its algorithm comparison is extended with NMI/ARI, seed stability and company alignment on the cleaned graph. |
| `src/batch_shortest_path_runner.py`, `src/shortest_path_neo4j.py` | Shortest paths between 10 pairs in Neo4j | Same pairs solved offline (Section 6d) and compared with attribute-free evidence paths that cite facts (Section 16.5). |
| `src/chatbot/evaluation*.py`, `data/kpop_eval_2000_multihop_max3hop.json` | Generated benchmark | Reused as is for both the chatbot benchmark and the retrieval evaluation, with a fixed dev / held-out split. |

| Result | Original code | Upgrade |
|---|---|---|
| PageRank #1 | *Diễn viên* (occupation) | JYP Entertainment (entity graph) |
| Small world | σ = 42.6 from random-graph formulas, full graph | σ = 8.4 against a degree-preserving null, artist network |
| Communities | 1,829 (isolated nodes counted), Q = 0.621, one run | 28 on the connected entity graph, Q = 0.788 ± 0.001 over 10 seeds, ARI 0.54 with companies |
| Retrieval NDCG@10 (held-out) | 0.782 (original GraphRAG) | 0.898 (relation-weighted graph PPR) |
| Full evidence in top 10 | 53.1% | 88.0% |
| Original retriever's entity matching | any 3-letter word matched inside titles ("nhóm" → "10cm (nhóm nhạc)" in 43% of dev questions) | whole-phrase matching: NDCG@10 0.782 → 0.836, 3× faster |
| Chatbot benchmark accuracy | 72.1% | 97.8% |

## Executive summary

* Built a 4,735-node / 6,107-edge knowledge graph from Vietnamese Wikipedia
  (BFS crawl, rule-based NER, relation extraction). An audit found 1,920
  isolated nodes, 68 schema-violating edges and 113 duplicate entities, which
  the new cleaning step resolves or reports.
* Network analysis on the cleaned graph: Louvain finds 28 communities
  (modularity 0.788, stable across 10 seeds) that correspond to agency
  ecosystems (SM, JYP, YG, HYBE, Cube); they agree with management companies
  far above chance (ARI 0.54 vs 0.01 for shuffled labels). The artist
  collaboration network is a small world even against a degree-preserving
  null model (σ = 8.4).
* Retrieval benchmark on 2,199 questions (1,121 held out): graph retrieval
  (entity linking + personalized PageRank) reaches **NDCG@10 0.895** and
  retrieves the complete evidence chain for **84.5%** of questions, against
  0.782 / 53.1% for the original chatbot retriever and 0.749 / 59.4% for the
  best BM25 variant. Weighting membership and management edges 4× (tuned on
  dev, after error analysis) lifts the evidence rate to **88.0%** and 3-hop
  evidence from 74.6% to 85.8%. Equal-weight hybrid fusion is worse than graph
  retrieval alone.
* Chatbot fixes (name matching, a deterministic fact checker): graph-only
  benchmark accuracy **72.1% → 97.8%** (held-out half 71.2% → 97.9%).
* A bug in the original retriever's entity extraction (query words matched
  inside entity titles) was fixed in place: held-out NDCG@10 0.782 → 0.836,
  full evidence 53.1% → 65.7%, latency 10 → 3 ms.

Everything runs on a CPU without Neo4j, GPUs or API keys.

## Business problem

A GraphRAG chatbot is only as good as (1) the graph it reads and (2) its
ability to retrieve the right part of that graph. This project asks:

1. How clean is an automatically extracted knowledge graph, and what breaks?
2. Who are the central actors and which communities exist in the K-pop network?
3. Does graph-based retrieval beat plain text search for multi-hop questions,
   and by how much?

## Key findings

| Area | Finding | Evidence |
|---|---|---|
| Data quality | 41% of raw nodes have no edge (61% of songs, 59% of albums) | `reports/metrics/data_quality.csv` |
| Data quality | Rule-based NER created false "artists" (*SBS*, *Soompi*, *SOLO*) that rank in the top 12 by betweenness | notebook §11, §14 |
| Centrality | Attribute hubs (*actor*, *R&B*) dominate PageRank on the raw graph; on the entity graph the top nodes are BTS, JYP Entertainment, Girls' Generation, T-ara, EXO | `03_pagerank_attribute_hubs.png` |
| Centrality | Degree, betweenness and PageRank agree (Spearman 0.87–0.93); eigenvector centrality does not (0.30–0.54) | `centrality_spearman.csv` |
| Small world | Artist network: transitivity 0.517 vs 0.051 (degree-preserving null), path length 3.34 vs 2.78 | `small_world_test.csv` |
| Communities | Louvain Q = 0.788 ± 0.001 over 10 seeds; label propagation Q = 0.634 with 363 communities | `community_methods.csv` |
| Retrieval | Graph retrieval NDCG@10 0.895 (0.898 relation-weighted, AllEvidence@10 88.0%) vs 0.782 for the original GraphRAG (+0.113, 95% CI 0.101–0.125) and 0.749 for BM25 | `retrieval_heldout_summary.csv`, `retrieval_bootstrap.csv` |
| Retrieval | Adding relation sentences to BM25 documents: NDCG@10 0.436 → 0.749 | same |

## Dataset and data source

| File | Content |
|---|---|
| `data/merged_kpop_data.json` | Knowledge graph: 4,735 nodes (8 types), 6,107 edges (12 relation types) |
| `data/kpop_eval_2000_multihop_max3hop.json` | 2,199 generated questions with gold entities, 1–3 hops |
| `data/korean_artists_graph_bfs.json` | Raw BFS crawl (1,692 nodes) used by the chatbot |
| `data/enrichment_text_data.json` | Wikipedia article text for 1,260 nodes |

Source: Vietnamese Wikipedia (CC BY-SA 4.0), crawled in Nov 2025. Details in
[docs/data_dictionary.md](docs/data_dictionary.md).

**Caveat:** the benchmark questions were generated from the same graph with
templates. Scores measure how well a method reads this graph, not accuracy on
free-form questions.

## Technology stack

Python (tested on 3.13), NetworkX, pandas, NumPy, SciPy, scikit-learn, Matplotlib,
Seaborn, Plotly, Jupyter (nbformat / nbclient), pytest, GitHub Actions.
Original pipeline: requests + BeautifulSoup crawler, rule-based and
transformer NER, Neo4j, Streamlit chatbot (optional components).

## Project architecture

```mermaid
flowchart LR
    A[Vietnamese Wikipedia] -->|BFS crawler| B[Raw graph JSON]
    B -->|rule-based + ML NER| C[Entities]
    B -->|relation extraction| D[Relations]
    C & D -->|merge| E[merged_kpop_data.json]
    E -->|optional| N[(Neo4j)]
    E --> F[graph_analytics.data<br/>quality checks, entity resolution, cleaning]
    F --> G[analysis<br/>centrality, small world, communities]
    F --> H[retrieval<br/>BM25, TF-IDF, LSA, graph PPR, RRF]
    G & H --> I[notebooks/00_complete_analysis.ipynb<br/>reports/figures, reports/metrics]
    E --> J[Chatbot<br/>fact checker + GraphRAG]
```

## Methodology

1. **Quality and cleaning.** Schema validation against 20 allowed
   (type, relation, type) triples; conservative entity resolution; removal of
   self-loops, duplicates and schema violations.
2. **Three graph views.** Full KG; entity graph (no genre / occupation /
   instrument hubs); artist collaboration projection.
3. **Network analysis.** Five centrality measures, degree distribution,
   assortativity, small-world test against Erdős–Rényi and degree-preserving
   nulls, three community detection methods with stability and resolution
   checks, participation coefficient, alignment with management companies.
4. **Retrieval evaluation.** Hash-based dev / held-out split (same as the
   chatbot benchmark); PPR damping chosen on dev; all reported metrics on
   held-out; paired bootstrap confidence intervals; error analysis.

Full details: [docs/methodology.md](docs/methodology.md).

## Visualization gallery

| | |
|---|---|
| ![Communities](reports/figures/07_network_communities.png) | ![Retrieval](reports/figures/09_retrieval_comparison.png) |
| Louvain communities of the entity graph (size = PageRank) | Held-out retrieval quality |
| ![PageRank](reports/figures/03_pagerank_attribute_hubs.png) | ![Centrality](reports/figures/04_centrality_ranks.png) |
| Attribute hubs distort PageRank | Agreement between centrality measures |

More in [reports/figures](reports/figures). An interactive view of the largest
community is saved to `reports/interactive/largest_community.html`.

## Model performance

**Retrieval** (held-out, 1,121 questions, 4,622 candidate entities; latency =
median per query on a 4-core x86 CPU):

| Retriever | MRR | Recall@10 | NDCG@10 | AllEvidence@10 | Hidden-entity recall@10 | Latency (ms) |
|---|---|---|---|---|---|---|
| Original GraphRAG (2025, keyword mode) | 0.876 | 0.815 | 0.782 | 0.531 | 0.187 | 10.2 |
| Original GraphRAG + strict entity matching | 0.887 | 0.887 | 0.836 | 0.657 | 0.371 | 3.0 |
| BM25 (name + infobox) | 0.528 | 0.576 | 0.436 | 0.298 | 0.085 | 0.10 |
| BM25 (+ relation sentences) | 0.829 | 0.844 | 0.749 | 0.594 | 0.330 | 0.11 |
| TF-IDF char 3–5 | 0.713 | 0.753 | 0.630 | 0.466 | 0.228 | 2.4 |
| Dense LSA-256 | 0.577 | 0.499 | 0.436 | 0.181 | 0.193 | 3.9 |
| Graph (linking + PPR, α = 0.9) | 0.926 | 0.950 | 0.895 | 0.845 | 0.717 | 1.2 |
| **Graph (relation-weighted PPR: member/managed ×4, α = 0.9)** | 0.916 | **0.962** | **0.898** | **0.880** | **0.790** | 1.2 |
| Cascade (weighted graph → BM25 fallback) | 0.916 | 0.962 | 0.898 | 0.880 | 0.790 | 1.2 |
| Hybrid RRF (BM25 + LSA) | 0.726 | 0.648 | 0.578 | 0.313 | 0.267 | 4.3 |
| Hybrid RRF (BM25 + Graph) | 0.911 | 0.919 | 0.866 | 0.754 | 0.553 | 1.6 |
| Hybrid RRF (BM25 + LSA + Graph) | 0.851 | 0.860 | 0.763 | 0.634 | 0.470 | 5.7 |

*AllEvidence@10*: every gold entity is in the top 10. *Hidden-entity recall*:
recall on gold entities not named in the question (about 20% of all gold
entities), which can only be reached through relations. Relation weights were
chosen on the dev half from a 48-point grid (`retrieval_relation_weight_tuning_dev.csv`);
against unweighted PPR they add +3.6 points AllEvidence@10 (95% CI 2.3–4.9) but
only +0.003 NDCG@10, and slightly lower MRR (0.916 vs 0.926). The cascade equals
the weighted graph because the linker finds an entity in every benchmark
question, so its BM25 fallback never fires. Neural dense retrieval
with the original chatbot's embedding model (`paraphrase-multilingual-MiniLM-L12-v2`)
was run on Kaggle only (`RUN_NEURAL_DENSE=1`, needs internet): NDCG@10 0.403,
AllEvidence@10 0.143, hidden-entity recall 0.087, 69 ms median per query on CPU,
so it is weaker than BM25 on this entity-centric task; fusing it with the
weighted graph by RRF lowers NDCG@10 to 0.733, and the graph → neural cascade
equals the graph alone (0.898).

**Chatbot** (graph-only mode, `python src/run_benchmark.py`):

| | Before | After |
|---|---|---|
| All 2,199 questions | 72.1% | **97.8%** |
| Held-out half (1,121) | 71.2% | **97.9%** |
| Labelmates (multiple choice) | 40.3% | 97.6% |
| Mean response time | 74 ms | 1.0 ms |

Fixes: whole-word member matching (*Jin* no longer matches *Ahn Yu-jin*),
routing of "same company" questions, and a deterministic fact checker based on
set operations over graph neighbours, and whole-phrase entity matching in
`GraphRAG` (`entity_matching="strict"`). 28 of the 48 remaining errors come from
benchmark labels that state memberships the graph does not support.

## Recommendations

1. Gate rule-based NER entities (require a Wikipedia page or confidence > 0.8)
   before they enter the graph.
2. Link or remove the 1,920 isolated nodes; the chatbot cannot answer
   anything about them.
3. Use graph retrieval as the first stage of GraphRAG; use text search only as
   a fallback when entity linking finds nothing, not as an equal-weight fusion.
4. Index relation sentences for any text retriever.

## Repository structure

```
├── README.md, CHANGELOG.md, requirements.txt
├── data/                        # graph, benchmark and intermediate JSON
├── notebooks/
│   ├── 00_complete_analysis.ipynb   # main notebook (Run All, CPU)
│   ├── network_analysis.ipynb       # original 2025 notebook (kept)
│   └── run_chatbot_colab.ipynb      # original chatbot demo (kept)
├── src/
│   ├── graph_analytics/         # data, analysis, retrieval, plots, original-code baseline (new)
│   ├── chatbot/                 # GraphRAG chatbot + fact checker
│   ├── run_benchmark.py         # chatbot benchmark
│   └── *.py                     # crawler, NER, relation extraction, Neo4j import
├── scripts/                     # notebook builder, Kaggle dataset builder
├── tests/                       # pytest
├── reports/                     # figures, metrics, executive summary, audit
├── docs/                        # methodology, data dictionary, Kaggle guide, interview guide (vi)
└── .github/workflows/ci.yml
```

## How to run on Kaggle

1. `python scripts/build_kaggle_dataset.py` creates `dist/kaggle_dataset/`
   with the two data files and the `graph_analytics` package.
2. Upload that folder as a private Kaggle Dataset and attach it to a new
   notebook (or import `notebooks/00_complete_analysis.ipynb`).
3. Run All. CPU is enough; internet is not needed.

Step-by-step: [docs/kaggle_guide.md](docs/kaggle_guide.md). The notebook has
not been published on Kaggle yet, so there is no public Kaggle link.

## How to run locally

```bash
pip install -r requirements.txt
python -m pytest tests                       # 34 tests
python scripts/build_notebook.py --execute   # regenerate and run the notebook
QUICK_RUN=1 python scripts/build_notebook.py --execute --output /tmp/quick.ipynb
python src/run_benchmark.py                  # chatbot benchmark
```

The original crawling, NER and Neo4j pipeline is documented in
[docs/README.md](docs/README.md) and the Vietnamese guides in `docs/`.

## Testing status

| Component | Status |
|---|---|
| `notebooks/00_complete_analysis.ipynb` | Tested locally with the full dataset (Python 3.13, networkx 3.7), clean kernel, Run All, no errors; also with `QUICK_RUN=1` |
| `src/graph_analytics`, chatbot fact checker | 34 pytest tests pass locally and in CI |
| Kaggle | Tested on Kaggle (16 Dec 2026, private notebook, CPU, Python 3.13.18): repository cloned at `7c9525f`, 32 tests passed, the notebook ran end to end in 1,102 s with neural dense retrieval switched on (`RUN_NEURAL_DENSE=1`; 332 s without it at `2db4f48`). Headline metrics match the local run; the relation-weighted PPR differs slightly (AllEvidence@10 0.884 vs 0.880 locally) because near-tied dev configurations can rank differently across library versions. The Kaggle Dataset upload path (`docs/kaggle_guide.md`) was only simulated locally. |
| Crawler, NER, Neo4j import | Static validation only (compiles); not re-run |

## Limitations

* Coverage and errors of Vietnamese Wikipedia and of rule-based extraction.
* Template-generated benchmark favours graph retrieval and contains some wrong labels.
* Entity resolution is heuristic; merges are listed for manual review.
* Clustering of the artist projection is partly an artefact of clique construction.
* Neural dense retrieval was run on Kaggle only (one model, CPU); no end-to-end answer evaluation with an LLM.

## Future improvements

* Learn relation weights per question type instead of one global setting.
* Fine-tune an embedding model on entity descriptions, since the off-the-shelf one is weaker than BM25 here.
* A small hand-written test set of free-form questions.
* Temporal network analysis using debut years.

## References

Blondel et al. (2008) Louvain; Raghavan et al. (2007) label propagation;
Clauset, Newman & Moore (2004); Watts & Strogatz (1998); Humphries & Gurney
(2008) small-world-ness; Guimerà & Amaral (2005) participation coefficient;
Page et al. (1999) PageRank; Robertson & Zaragoza (2009) BM25; Cormack et al.
(2009) reciprocal rank fusion; Deerwester et al. (1990) LSA; Hagberg et al.
(2008) NetworkX.

## Author and contributors

Duc Huy Nguyen ([@huynd2174](https://github.com/huynd2174)), VNU University of
Engineering and Technology. The Dec 2026 upgrade was developed with AI coding
assistance (Claude); every reported number was produced by the code in this repository.
