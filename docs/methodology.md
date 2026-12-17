# Methodology

All code is in `src/graph_analytics/`; the notebook calls it in order. Seed 42
everywhere randomness is involved.

## 0. Baseline: the original code (`original.py`)

`network_analysis_algorithms.py` is imported and its `load_graph_data`,
`build_networkx_graph`, `analyze_small_world`, `analyze_pagerank` and
`analyze_communities` are called exactly as its `main()` does (stdout
captured). The chatbot's `GraphRAG.retrieve_context` is wrapped as a retriever:
semantic search is switched off so it runs offline (keyword mode), its
returned entities and relationship endpoints form the ranking, and ids are
mapped from the chatbot graph to the merged graph. Every upgraded result is
reported next to these baselines.

**Fix inside the original retriever.** Error analysis of that baseline showed
that its last entity-extraction rule matched every query word of 3+ letters
inside entity titles, qualifier included, so "nhóm" (group) seeded
"10cm (nhóm nhạc)" in 462 of 1,078 dev questions, and lowercase words after
keywords were looked up because the context patterns used `re.IGNORECASE`.
`GraphRAG(entity_matching="strict")` replaces that rule with whole-phrase
matching of names without qualifiers (longest match first) and requires a
capitalised name after keywords. Both settings are evaluated; the chatbot uses
"strict". A variant that added personalized-PageRank neighbours inside the
original pipeline was tried on dev only and dropped (NDCG@10 0.842 → 0.833).

## 1. Data quality and cleaning (`data.py`)

* **Schema.** 20 allowed (source type, relation, target type) triples
  (`SCHEMA`). Edges outside it are counted and dropped.
* **Entity resolution.** Two rules, chosen to be conservative:
  1. same node type and same name after case folding and removing a
     parenthetical that only restates the type (`(nhóm nhạc)`, `(ca sĩ)`,
     `(Artist)`, `(album)`, `(EP)`, `(bài hát)`, `(rapper)`…);
  2. an `Artist` whose name equals a `Company` name is an NER error and is
     merged into the company.
  The node with the most edges keeps its id; edges are rewritten and
  de-duplicated. 113 nodes were merged; all merges are exported for review.
* **Node provenance** (`node_source`): crawled page, Wikipedia link, group
  infobox member list, or rule-based NER. Used to flag unreliable nodes.

## 2. Graph views

| View | Definition | Why |
|---|---|---|
| Full KG | all node types, simple undirected graph, relation types kept on the edge | baseline, retrieval candidate set |
| Entity graph | Artist, Group, Company, Song, Album | attribute nodes (genre, occupation, instrument) are categorical values; as hubs they dominate PageRank and connect unrelated people |
| Artist network | artist–artist edges when two artists share a group, sub-unit, song or album; weight = number shared | person-to-person social network for the small-world test |

Centrality and communities use the **largest connected component** of the
entity graph, because closeness and eigenvector centrality and path lengths
are not meaningful across components.

## 3. Network statistics and centrality (`analysis.py`)

* Density, degree statistics, components, average clustering, transitivity,
  degree assortativity, type-mixing matrix.
* Degree distribution plotted as a CCDF on log-log axes; a discrete power-law
  MLE exponent is reported as a descriptive hint only (no goodness-of-fit
  claim).
* Degree, exact betweenness, closeness, PageRank (α = 0.85), eigenvector
  centrality; Spearman correlation between them.

## 4. Small-world test

σ = (C / C_rand) / (L / L_rand) (Humphries & Gurney, 2008) with C =
transitivity and L = average shortest path estimated by BFS from 500 random
sources. Two nulls, 5 samples each: Erdős–Rényi G(n, m), and degree-preserving
rewiring with 5·m double edge swaps. The degree-preserving null is the
stricter comparison because it keeps hubs.

## 5. Community detection

* Louvain (resolution 1.0), label propagation (semi-synchronous), greedy
  modularity (Clauset–Newman–Moore).
* Compared on modularity, coverage, performance, number of communities,
  singletons, share of nodes in the 10 largest, NMI and ARI vs Louvain, runtime.
* Louvain stability: 10 seeds, ARI against seed 0. Resolution sweep 0.5–3.0.
* Profiles: size, internal density, node-type mix, top PageRank nodes.
* Participation coefficient (Guimerà & Amaral, 2005) and betweenness to find brokers.
* Alignment with management companies on the 297 groups/artists in the
  component that have exactly one `MANAGED_BY` company: NMI, ARI and purity,
  with a label-shuffle baseline. ARI is the headline number because NMI and
  purity reward many small communities.

## 6. Retrieval evaluation (`retrieval.py`)

**Task.** Query = question text (the generator's `Company_` prefixes removed).
Candidates = all 4,622 entities. Relevant = the question's gold `entities`,
mapped through entity resolution. Multiple-choice options are *not* added to
the query.

**Entity documents.** Display name, type, up to 600 characters of infobox text
and (optionally) one Vietnamese sentence per relation, e.g. *"NCT Dream trực
thuộc công ty Avex Trax."*

**Retrievers.**
* BM25 (k1 = 1.5, b = 0.75), implemented on a sparse matrix.
* TF-IDF on character 3–5-grams (`char_wb`), cosine.
* LSA: word 1–2-gram TF-IDF → TruncatedSVD (256) → cosine.
* Graph: longest-match dictionary entity linking (aliases ≤ 3 characters are
  case-sensitive; aliases shorter than 2 are ignored), then personalized
  PageRank from the linked seeds on the full graph with attribute nodes
  masked out of propagation; linked seeds get +1 so they rank first.
* Relation-weighted graph: same, but each edge's transition weight is the
  largest weight among its relations; `MEMBER_OF`/`SUBUNIT_OF` and
  `MANAGED_BY` get w ≥ 1, all other relations 1. Motivated by the error
  analysis of the unweighted version (companies behind groups with many songs).
* Cascade: the weighted graph ranking first; BM25 fills slots only when the
  graph returns fewer than K entities (no linked seed).
* RRF: Σ 1 / (60 + rank), top 100 of each retriever.

**Protocol.** md5(id) mod 2 split (same as `src/run_benchmark.py`): dev 1,078,
held-out 1,121. Only the PPR damping α was tuned, on dev, by NDCG@10 over
{0.3, 0.5, 0.7, 0.85, 0.9, 0.95} → 0.9. For the relation-weighted graph,
(w_member, w_managed, α) were tuned on dev by the same criterion over
{1, 2, 4, 8}² × {0.85, 0.9, 0.95} → (4, 4, 0.9); the held-out half was only
evaluated after this choice. RRF k = 60 is the literature default, not tuned.

**Metrics.** MRR; Recall@K, Precision@K, NDCG@K (binary gains) for K = 1, 3, 5,
10; AllEvidence@K = 1 if all gold entities are in the top K; hidden recall@10
on gold entities whose name does not appear in the question. Latency =
wall-clock `search()` time, median and p95. Paired bootstrap (2,000 resamples
of held-out questions) for differences between retrievers.

**Known biases.** Questions are template-generated from this graph, so the
graph retriever has a structural advantage, and gold sets for "which group
shares a company with X" contain one of many valid answers.

## 7. Chatbot benchmark (`src/run_benchmark.py`)

Graph-only mode (no LLM). Accuracy over all 2,199 questions, dev / held-out
halves, per category and per hop count. Questions whose own label states a
membership absent from the graph are listed separately.
