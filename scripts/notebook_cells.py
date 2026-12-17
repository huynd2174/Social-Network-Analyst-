# Cell list for notebooks/00_complete_analysis.ipynb (see build_notebook.py).
# ("md", text) is a Markdown cell, ("code", text) a code cell.

CELLS = []
md = lambda s: CELLS.append(("md", s))
code = lambda s: CELLS.append(("code", s))

md(r"""
# Social Network Analytics, Community Detection and Knowledge Graph-based Retrieval

**K-pop knowledge graph built from Vietnamese Wikipedia**

| | |
|---|---|
| Author | Duc Huy Nguyen (huynd2174) |
| Original project | Oct–Dec 2025, university course project |
| This notebook | Dec 2026 upgrade: graph analytics, community detection, retrieval evaluation |
| Runtime | CPU only, no API keys, no Neo4j. Full run ≈ 4–6 min on a 4-core CPU; `QUICK_RUN=True` for a smoke test |

## 1. Project overview

The original project crawled Vietnamese Wikipedia, extracted entities (artists,
groups, companies, songs, albums) and their relations, loaded them into Neo4j
and built a GraphRAG chatbot on top. This notebook answers two questions about
that graph, using only open-source Python on a laptop or a Kaggle CPU kernel:

1. **What does the network look like?** Who are the most central actors, is it
   a small world, and do its communities match the agencies that manage the artists?
2. **Does the graph structure actually help retrieval?** On 2,199 benchmark
   questions, we compare lexical (BM25, TF-IDF), dense (LSA) and graph-based
   retrieval, and hybrids of them, with standard IR metrics on a held-out split.

Every number in this notebook is computed by the cells below from the data in
the repository. Nothing is copied from elsewhere.
""")

md(r"""
## 2. Context

A knowledge graph is only as useful as its structure is reliable. For a
question-answering product built on it, three things matter:

* **Data quality**: duplicated or mislabeled entities silently break answers
  (an earlier bug matched BTS member *Jin* to *Ahn Yu-jin*).
* **Structure**: central nodes and communities tell us which parts of the graph
  carry most questions and where coverage is thin.
* **Retrieval**: a GraphRAG system first has to *find* the right entities. If
  graph retrieval does not beat plain text search, the graph is not earning its keep.

## 3. Research questions

| # | Question | Section |
|---|---|---|
| RQ1 | How clean is the extracted graph, and what does entity resolution change? | 7–8 |
| RQ2 | How is the network structured (degree distribution, components, assortativity)? | 10 |
| RQ3 | Which artists, groups and companies are most central, and do centrality measures agree? | 11 |
| RQ4 | Is the artist collaboration network a small world when compared with proper null models? | 12 |
| RQ5 | Which communities exist, how stable are they, and do they follow management companies? | 13–14 |
| RQ6 | Does graph-based retrieval find the evidence for multi-hop questions better than BM25 / dense retrieval? | 16 |
""")

md(r"""
## 4. Dataset

| File | Content | Size |
|---|---|---|
| `merged_kpop_data.json` | Knowledge graph: 4,735 nodes, 6,107 edges, 8 node types, 12 relation types. Built by BFS crawling of Vietnamese Wikipedia (`src/korean_music_bfs.py`), rule-based NER and relation extraction, then merged (`src/merge_and_import_neo4j.py`). | 3.0 MB |
| `kpop_eval_2000_multihop_max3hop.json` | 2,199 questions (true/false, yes/no, multiple choice), 1–3 hops, generated from the graph with the gold entities each answer depends on. | 1.4 MB |

**Source and licence.** Text comes from Vietnamese Wikipedia (CC BY-SA 4.0).
The graph was extracted automatically, so it contains extraction errors; Section 7 measures them.

**Important caveat on the benchmark.** The questions were generated from this
same graph with fixed templates. They measure how well a method reads *this
graph*, not real-world accuracy on free-form questions.
""")

md(r"""
## 5. Environment setup

The notebook looks for the data and the `graph_analytics` package in this order:
`$KPOP_DATA_DIR`, the local repository (`data/`, `src/`), then any folder under
`/kaggle/input/`. Outputs go to `/kaggle/working/outputs` on Kaggle and to
`reports/` in the repository otherwise.
""")

code(r"""
import os, sys, json, time, platform, random, warnings
from pathlib import Path

QUICK_RUN = os.environ.get("QUICK_RUN", "0") == "1"   # True: 300 questions, fewer random graphs
SEED = 42
random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)

def find_package(name="graph_analytics"):
    here = Path.cwd().resolve()
    for folder in [here, *here.parents]:
        if (folder / "src" / name / "__init__.py").is_file():
            return folder / "src"
    kaggle = Path("/kaggle/input")
    if kaggle.is_dir():
        for init in sorted(kaggle.rglob(f"{name}/__init__.py")):
            return init.parent.parent
    raise FileNotFoundError("Add the repository's src/graph_analytics folder (see docs/kaggle_guide.md)")

sys.path.insert(0, str(find_package()))

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from graph_analytics import data as D, analysis as A, retrieval as R, plots as V

np.random.seed(SEED)
V.set_style()
pd.set_option("display.max_columns", 30); pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

DATA_DIR = D.find_data_dir()
ON_KAGGLE = Path("/kaggle/working").is_dir()
if ON_KAGGLE:
    OUT = Path("/kaggle/working/outputs")
else:
    OUT = find_package().parent / "reports"
FIG, MET = OUT / "figures", OUT / "metrics"
for p in (FIG, MET, OUT / "interactive"):
    p.mkdir(parents=True, exist_ok=True)

print(f"Python {platform.python_version()} | networkx {nx.__version__} | pandas {pd.__version__} | numpy {np.__version__}")
print(f"CPU: {platform.processor() or platform.machine()} | cores: {os.cpu_count()}")
print(f"Data: {DATA_DIR}\nOutputs: {OUT}\nQUICK_RUN={QUICK_RUN}")
""")

md(r"""
## 5b. The original 2025 notebook, run in full

The original project's analysis notebook (`notebooks/network_analysis.ipynb`)
is reproduced below **cell by cell, with its code unchanged** (its Vietnamese
comments and printouts included), so every step and number of the original
can be checked before anything is upgraded. Two things are set up around it
and do not change its logic:

* it reads `data/korean_artists_graph_bfs.json` by relative path, so it runs
  in a working folder whose `data/` points at the dataset;
* its PageRank cells save figures to `outputs/`, a folder the original
  repository did not contain (the chart cell failed with *No such file or
  directory*), so the folder is created first.

The original sets Matplotlib to the non-interactive `Agg` backend and saves its
charts to files; they are shown after the cells that create them. The cells
after the original part reset the plotting backend and the working folder.
""")

code(r"""
import shutil
ORIG_WORK = OUT / "original_notebook_run"
(ORIG_WORK / "outputs").mkdir(parents=True, exist_ok=True)
(ORIG_WORK / "data").mkdir(exist_ok=True)
src_graph = DATA_DIR / "korean_artists_graph_bfs.json"
dst_graph = ORIG_WORK / "data" / src_graph.name
if not dst_graph.exists():
    shutil.copyfile(src_graph, dst_graph)
NOTEBOOK_CWD = Path.cwd()
os.chdir(ORIG_WORK)
print(f"Running the original notebook in {ORIG_WORK}")
""")

# ---- original notebook cells, read from notebooks/network_analysis.ipynb at build time ----
import json as _json
import re
from pathlib import Path as _Path
_orig = _json.loads((_Path(__file__).resolve().parents[1] / "notebooks" / "network_analysis.ipynb").read_text(encoding="utf-8"))
for _i, _c in enumerate(_orig["cells"]):
    _src = "".join(_c["source"]).strip()
    if not _src:
        continue
    if _c["cell_type"] == "markdown":
        _src = re.sub(r"^#{1,6} ", "#### ", _src, flags=re.M)  # keep the original headings below this notebook's
        md(f"*Original notebook, cell {_i}:*\n\n{_src}")
    else:
        code(f"# Original notebook cell {_i} (unchanged)\n{_src}")

code(r"""
# Back to this notebook's settings after the original part.
import matplotlib
from IPython.display import Image
matplotlib.use("module://matplotlib_inline.backend_inline")
V.set_style()
os.chdir(NOTEBOOK_CWD)
for png in ["small_world_analysis.png", "outputs/pagerank_analysis.png", "outputs/pagerank_by_type.png", "community_analysis.png"]:
    f = ORIG_WORK / png
    print(("shown: " if f.exists() else "not created: ") + png)
    if f.exists():
        display(Image(filename=str(f), width=900))
""")

md(r"""
## 6. Data loading
""")

code(r"""
prep = D.prepare(DATA_DIR)
raw_nodes, raw_edges = prep["raw_nodes"], prep["raw_edges"]
nodes, edges, mapping = prep["nodes"], prep["edges"], prep["mapping"]
questions = D.load_benchmark(DATA_DIR)

raw_types = pd.Series([d["label"] for d in raw_nodes.values()]).value_counts()
raw_rels = pd.Series([e["type"] for e in raw_edges]).value_counts()
print(f"Raw graph: {len(raw_nodes):,} nodes, {len(raw_edges):,} edges | benchmark: {len(questions):,} questions")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
V.hbar(axes[0], raw_types.index, raw_types.values, colors=[V.TYPE_COLORS[t] for t in raw_types.index],
       title="Nodes by type", xlabel="nodes")
V.hbar(axes[1], raw_rels.index, raw_rels.values, title="Edges by relation", xlabel="edges")
plt.tight_layout(); V.save(fig, FIG, "01_node_edge_types"); plt.show()
""")

md(r"""
## 6b. Baseline: the original 2025 analysis, run unchanged

This upgrade builds on the original code rather than replacing it. Before
changing anything, we run the original pipeline exactly as
`src/network_analysis_algorithms.py` (and `notebooks/network_analysis.ipynb`)
does: `load_graph_data` merges the BFS crawl, the NER entities and the
extracted relations, `build_networkx_graph` builds one undirected graph, and
`analyze_small_world`, `analyze_pagerank` and `analyze_communities` produce the
three results the original project reported.

Every later section starts from one of these results and says what the
original did, what was wrong or missing, and what changed.
""")

code(r"""
from graph_analytics import original as ORIG
orig = ORIG.run_original_analysis(DATA_DIR)
osw, opr, ocm = orig["small_world"], orig["pagerank"], orig["communities"]
baseline = pd.DataFrame([
    ("Graph (original loader)", f"{osw['total_nodes']:,} nodes, {osw['total_edges']:,} edges"),
    ("Largest component", f"{osw['largest_component_size']:,} nodes ({osw['largest_component_percentage']:.1f}%)"),
    ("Average path length (LCC)", f"{osw['average_path_length']:.3f}"),
    ("Clustering coefficient", f"{osw['clustering_coefficient']:.4f}"),
    ("Small-world sigma (theoretical random-graph formulas)", f"{osw['small_world_sigma']:.1f}"),
    ("Small-world verdict", str(osw["is_small_world"])),
    ("PageRank top 5", ", ".join(n["node"] for n in opr["top_nodes"][:5])),
    ("Louvain communities / modularity", f"{ocm['total_communities']:,} / {ocm['modularity']:.4f}"),
], columns=["original result", "value"]).set_index("original result")
display(baseline)
print(f"Original pipeline runtime: {orig['runtime_s']:.1f} s")
baseline.to_csv(MET / "original_baseline.csv")
""")

md(r"""
### 6b.1 Every result of the original script, in full

The table above is a summary. The cells below show everything
`network_analysis_algorithms.py` computes, as the original reported it:
the complete printed log, the small-world statistics, PageRank (top 20, by
node type, best node per type), degree and betweenness top 10, and the
community sizes, types and top 10 communities.
""")

code(r"""
print(orig["log"])
""")

code(r"""
sw_full = pd.Series({k: v for k, v in osw.items()}, name="value").to_frame()
display(sw_full)
pr_top = pd.DataFrame(opr["top_nodes"][:20])
print("PageRank, top 20 (original full graph)"); display(pr_top)
pr_label = pd.DataFrame(opr["pagerank_by_label"]).T.sort_values("average", ascending=False)
print("Mean PageRank by node type"); display(pr_label)
print("Highest-PageRank node of each type"); display(pd.DataFrame(opr["top_by_label"]).T)
cent10 = pd.DataFrame({"degree": [d["node"] for d in opr["degree_centrality_top10"]],
                       "degree score": [d["score"] for d in opr["degree_centrality_top10"]],
                       "betweenness": [d["node"] for d in opr["betweenness_centrality_top10"]],
                       "betweenness score": [d["score"] for d in opr["betweenness_centrality_top10"]]},
                      index=range(1, 11))
print("Degree and betweenness centrality, top 10"); display(cent10)
pr_top.to_csv(MET / "original_pagerank_top20.csv", index=False)
cent10.to_csv(MET / "original_centrality_top10.csv")
""")

code(r"""
print(f"Communities: {ocm['total_communities']:,} (method: {ocm['method']}), modularity {ocm['modularity']:.4f}")
print("Community sizes:", ocm["community_sizes"]); print("Community types:", ocm["community_types"])
top_comm = pd.DataFrame([{"community": c["id"], "size": c["size"], "dominant type": c["dominant_label"],
                          "dominant share %": round(c["dominant_label_percentage"], 1),
                          "type mix": c["label_distribution"], "sample nodes": ", ".join(c["sample_nodes"])}
                         for c in ocm["top_communities"]]).set_index("community")
display(top_comm)
top_comm.to_csv(MET / "original_top_communities.csv")
""")

md(r"""
### 6c. The original advanced community analysis, run in full

`src/advanced_community_analysis.py` (`main()`, unchanged) runs five
community algorithms (Louvain, greedy modularity, label propagation,
asynchronous label propagation, 3-clique percolation; Girvan–Newman when the
graph is small enough), compares them, and for the best one reports internal
and external density, conductance and cut ratio per community, hub and bridge
nodes, company- and group-centred communities, and a resolution sweep. It
reads `data/korean_artists_graph_bfs.json` and writes its results and figure
relative to the working folder, so it runs in its own folder here.
""")

code(r"""
adv = ORIG.run_original_advanced_communities(DATA_DIR, OUT / "original_advanced_run")
print(adv["log"])
print(f"Runtime {adv['runtime_s']:.1f} s")
""")

code(r"""
from IPython.display import Image
ar = adv["results"]
print("Algorithms compared (original graph):"); display(pd.DataFrame(ar["comparison"]).T)
q = ar["quality"]
print({k: v for k, v in q.items() if k != "communities_detail"})
display(pd.DataFrame(q["communities_detail"]).set_index("rank").head(10))
print("Hub nodes of the largest communities")
display(pd.DataFrame([{"community": c["community_id"], "size": c["size"],
                       "hubs": ", ".join(h["node"] for h in c["hubs"])} for c in ar["structure"]["hub_nodes"]]))
print("Bridge nodes:", [b if isinstance(b, str) else b.get("node") for b in ar["structure"].get("bridge_nodes", [])])
print("Company-centred communities")
display(pd.DataFrame(ar["semantic"]["company_communities"])[["rank", "size", "main_company", "groups"]])
print("Resolution sweep"); display(pd.DataFrame(ar["hierarchical"]["levels"])[["resolution", "num_communities", "modularity"]])
pd.DataFrame(ar["comparison"]).T.to_csv(MET / "original_advanced_algorithms.csv")
display(Image(filename=str(adv["figure"]), width=900))
""")

md(r"""
### 6d. The original shortest-path queries

`src/batch_shortest_path_runner.py` asked Neo4j for the shortest path between
10 node pairs and saved the answers to `docs/batch_shortest_paths_results.md`
(December 2025). Neo4j is not available offline, so the same 10 pairs are
solved here with NetworkX on the original undirected graph and printed with the
original `format_path`. The recorded Neo4j lengths are shown next to them;
Section 16.5 repeats the pairs with the upgraded, attribute-free evidence paths.
""")

code(r"""
osp = ORIG.original_shortest_paths(orig["graph"])
rec = ORIG.recorded_shortest_paths(find_package().parent / "docs" / "batch_shortest_paths_results.md") \
    if (find_package().parent / "docs" / "batch_shortest_paths_results.md").exists() else {}
sp_table = pd.DataFrame([{"source": r["source"], "target": r["target"], "hops (NetworkX, now)": r["length"],
                          "hops (Neo4j, Dec 2025)": rec.get((r["source"], r["target"])),
                          "path": " → ".join(orig["graph"].nodes[n].get("title", n) for n in (r["path"] or []))}
                         for r in osp], index=range(1, len(osp) + 1))
display(sp_table)
for i, r in enumerate(osp, 1):
    print(f"## {i}. {r['source']} → {r['target']}\n{r['text']}\n")
sp_table.to_csv(MET / "original_shortest_paths.csv")
""")

md(r"""
### 6e. The chatbot benchmark

The original project evaluated the GraphRAG chatbot on 2,199 generated
multi-hop questions (`data/kpop_eval_2000_multihop_max3hop.json`).
`src/run_benchmark.py` runs that evaluation in graph-only mode (no LLM) and
reports accuracy overall, on the dev / held-out halves, by category and by
number of hops. The chatbot code on this branch includes the fixes described in
`CHANGELOG.md`; the original `main` branch scored 72.1% on the same run.
""")

code(r"""
bench_py = find_package() / "run_benchmark.py"
if bench_py.exists():
    import importlib
    bench_cwd = Path.cwd()
    os.chdir(DATA_DIR.parent)  # the chatbot reads data/... by relative path
    try:
        RB = importlib.import_module("run_benchmark")
        sys.argv = ["run_benchmark.py", "--dataset", str(DATA_DIR / "kpop_eval_2000_multihop_max3hop.json"),
                    "--output", str(MET / "chatbot_benchmark.json")]
        t = time.perf_counter()
        RB.main()
        print(f"Benchmark runtime {time.perf_counter() - t:.1f} s")
    finally:
        os.chdir(bench_cwd)
    bench = json.loads((MET / "chatbot_benchmark.json").read_text(encoding="utf-8"))
    display(pd.DataFrame(bench["breakdown"]).T)
else:
    print("src/run_benchmark.py not found; skipped")
""")

md(r"""
**What the baseline shows.** The original code runs and its numbers reproduce
the ones saved in `data/network_analysis_results.json` (Dec 2025) closely; small
differences come from the loader including slightly different files. Three
issues are visible already and are the starting points of the upgrade:

1. The PageRank top 5 is mostly genres and occupations (Section 11).
2. The small-world verdict compares with *formulas* for a random graph, not
   with sampled null models, and on a graph where hub attributes inflate
   connectivity (Section 12).
3. Louvain reports ~1,800 "communities" because every isolated node counts as
   one; 1,800 of the graph's nodes have no edge at all (Sections 7 and 13).
""")

md(r"""
## 7. Data quality assessment

**What:** count dangling edges, self-loops, duplicates, relations that violate
the schema (e.g. `Artist —MEMBER_OF→ Artist`), isolated nodes and duplicated entities.

**Why:** centrality and community results inherit every extraction error, and
retrieval cannot find an entity that is split across two nodes.
""")

code(r"""
quality = D.quality_report(raw_nodes, raw_edges)
viol = D.schema_violations(raw_nodes, raw_edges)
quality.loc[len(quality)] = ["Nodes merged by entity resolution", len(mapping)]
display(quality)
print("Schema violations by pattern:")
display(viol.groupby(["source_type", "relation", "target_type"]).size().rename("edges")
        .sort_values(ascending=False).to_frame())
display(viol.head(8))
quality.to_csv(MET / "data_quality.csv", index=False)
""")

code(r"""
deg_raw = pd.Series(0, index=list(raw_nodes))
for e in raw_edges:
    deg_raw[e["source"]] += 1; deg_raw[e["target"]] += 1
iso = pd.Series([raw_nodes[n]["label"] for n in deg_raw[deg_raw == 0].index]).value_counts()
iso_share = (iso / raw_types.reindex(iso.index)).rename("share_of_type")
display(pd.concat([iso.rename("isolated_nodes"), iso_share], axis=1))
""")

md(r"""
## 8. Data cleaning and entity resolution

Cleaning rules, all in `src/graph_analytics/data.py`:

1. **Entity resolution (conservative).** Merge nodes of the *same type* whose
   names are equal after case folding and dropping qualifiers that only restate
   the type (`Golden Child (Artist)` → `Golden Child`, `4minute` → `4Minute`).
   Qualifiers that distinguish works (`Big Bang (album 2006)`) are kept. An
   `Artist` node whose name equals a `Company` (NER mistake, e.g. `SM Entertainment`)
   is merged into the company. The node with the most edges keeps its id.
2. **Edge cleaning.** Drop self-loops, duplicates and schema violations.

The merges are listed below so they can be reviewed by hand.
""")

code(r"""
merges = pd.DataFrame([(k, v, raw_nodes[k]["label"], raw_nodes[v]["label"]) for k, v in mapping.items()],
                      columns=["merged_id", "canonical_id", "merged_type", "canonical_type"])
print(f"{len(merges)} nodes merged; by type:")
display(merges["merged_type"].value_counts().to_frame("merged"))
display(merges.sample(12, random_state=SEED))
print(f"Edges: raw {len(raw_edges):,} -> clean {len(edges):,} ({len(raw_edges) - len(edges):,} removed)")
merges.to_csv(MET / "entity_resolution_merges.csv", index=False)
""")

md(r"""
## 9. Graph construction

Three views of the same data, each for a specific question:

| View | Nodes | Used for |
|---|---|---|
| **Full KG** | all types incl. genres, occupations, instruments | showing why attribute hubs distort centrality; retrieval candidates |
| **Entity graph** | Artist, Group, Company, Song, Album | centrality and community detection |
| **Artist collaboration network** | artists; linked if they share a group, song or album | small-world analysis (a classic social network) |

Genres and occupations are *attributes*, not actors: "R&B" or "actor" connects
hundreds of unrelated people. Section 11 shows what they do to PageRank.
""")

code(r"""
G_full = D.build_graph(nodes, edges)
G_ent = D.build_graph(nodes, edges, D.CORE_TYPES)
G_lcc = D.largest_component(G_ent)
P_art = D.artist_projection(nodes, edges)
P_lcc = D.largest_component(P_art)
name = lambda n: D.display_name(n)

stats = pd.DataFrame({"Full KG": A.basic_stats(G_full), "Entity graph": A.basic_stats(G_ent),
                      "Entity graph (LCC)": A.basic_stats(G_lcc),
                      "Artist network": A.basic_stats(P_art), "Artist network (LCC)": A.basic_stats(P_lcc)})
display(stats)
stats.to_csv(MET / "graph_statistics.csv")
""")

md(r"""
## 10. Exploratory analysis of network structure
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for G, label, color in [(G_ent, "Entity graph", V.SLOTS[0]), (P_art, "Artist network", V.SLOTS[1])]:
    dd = A.degree_distribution(G)
    dd = dd[dd["degree"] > 0]
    axes[0].loglog(dd["degree"], dd["ccdf"], marker="o", ms=4, lw=1.5, color=color, label=label)
axes[0].set(title="Degree distribution (CCDF, log-log)", xlabel="degree k", ylabel="P(K ≥ k)")
axes[0].legend()
mix = A.type_mixing(G_ent)
sns.heatmap(mix, annot=True, fmt=",d", cmap=V.SEQ_CMAP, cbar=False, ax=axes[1], linewidths=1, linecolor="white")
axes[1].set_title("Edges between node types (entity graph)")
plt.tight_layout(); V.save(fig, FIG, "02_degree_distribution_mixing"); plt.show()
for G, label in [(G_ent, "Entity graph"), (P_art, "Artist network")]:
    print(label, A.powerlaw_vs_lognormal_hint(G, k_min=3))
""")

md(r"""
## 11. Centrality analysis

**What:** five centrality measures on the largest connected component of the
entity graph. Betweenness is exact (no sampling) because the component is small.

| Measure | Intuition |
|---|---|
| Degree | number of direct relations |
| Betweenness | how often a node lies on shortest paths between others (a broker) |
| Closeness | how few hops to reach everyone |
| PageRank | importance inherited from important neighbours |
| Eigenvector | being connected to well-connected nodes |

**Original:** `analyze_pagerank` ranked the full graph, so the top 5 were
genres and occupations (baseline table above). **Upgrade:** five measures on
the entity graph, with the original full-graph ranking shown next to it.
""")

code(r"""
pr_full = pd.Series(nx.pagerank(G_full)).sort_values(ascending=False).head(12)
cent = A.centrality_table(G_lcc)
print("Runtime (s):", {k: round(v, 2) for k, v in cent.attrs["timings_s"].items()})
pr_ent = cent["pagerank"].sort_values(ascending=False).head(12)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
V.hbar(axes[0], [name(n) for n in pr_full.index], pr_full.values,
       colors=[V.TYPE_COLORS[G_full.nodes[n]["label"]] for n in pr_full.index], fmt="{:.4f}",
       title="PageRank, full KG (attribute hubs included)", xlabel="PageRank")
V.hbar(axes[1], [name(n) for n in pr_ent.index], pr_ent.values,
       colors=[V.TYPE_COLORS[G_lcc.nodes[n]["label"]] for n in pr_ent.index], fmt="{:.4f}",
       title="PageRank, entity graph (LCC)", xlabel="PageRank")
V.type_legend(axes[0], ["Artist", "Group", "Company", "Genre", "Occupation"])
V.type_legend(axes[1], ["Group", "Company"])
plt.tight_layout(); V.save(fig, FIG, "03_pagerank_attribute_hubs"); plt.show()
cent.to_csv(MET / "centrality_entity_lcc.csv")
""")

code(r"""
metrics = ["degree_centrality", "betweenness", "closeness", "pagerank", "eigenvector"]
top_union = pd.Index([])
for m in metrics:
    top_union = top_union.union(A.top_by(cent, m, 8).index)
ranks = cent[metrics].rank(ascending=False).loc[top_union]
ranks = ranks.loc[ranks.mean(axis=1).sort_values().index]
ranks.index = [f"{name(n)} ({cent.loc[n, 'label']})" for n in ranks.index]

fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.3, 1]})
sns.heatmap(ranks.clip(upper=50), annot=ranks.astype(int), fmt="d", cmap=V.SEQ_CMAP + "_r", cbar=False,
            ax=axes[0], linewidths=1, linecolor="white")
axes[0].set_title("Rank under each measure (1 = most central)")
corr = A.rank_correlation(cent, metrics)
sns.heatmap(corr, annot=True, fmt=".2f", cmap=V.SEQ_CMAP, vmin=0, vmax=1, ax=axes[1], cbar=False,
            linewidths=1, linecolor="white")
axes[1].set_title("Spearman correlation")
plt.tight_layout(); V.save(fig, FIG, "04_centrality_ranks"); plt.show()
corr.to_csv(MET / "centrality_spearman.csv")
""")

code(r"""
cent["source"] = pd.Series({n: G_lcc.nodes[n]["source"] for n in G_lcc})
rows = []
for label in ("Artist", "Group", "Company"):
    for m in ("pagerank", "betweenness"):
        top = A.top_by(cent, m, 5, label)
        rows.append({"type": label, "measure": m,
                     "top 5 (source of node)": ", ".join(f"{name(n)} [{cent.loc[n, 'source']}]" for n in top.index)})
display(pd.DataFrame(rows))
src_counts = pd.crosstab(cent["label"], cent["source"])
print("Where the nodes of the entity graph (LCC) come from:"); display(src_counts)
""")

md(r"""
## 12. Small-world test

**What:** compare the artist collaboration network (largest component) with two
null models of the same size:

* **Erdős–Rényi G(n, m):** same number of nodes and edges, random wiring.
* **Degree-preserving rewiring:** same degree sequence, edges shuffled by
  double edge swaps. This is the stricter baseline: it keeps hubs.

The small-world coefficient σ = (C / C_rand) / (L / L_rand) uses transitivity C
and average shortest path L (estimated from 500 BFS sources). σ well above 1
means high clustering with short paths.

**Caveat:** linking all members of a group creates cliques by construction,
which inflates clustering. The degree-preserving null keeps the degrees but
not the cliques, so part of the gap comes from how the projection is built.

**Original:** `analyze_small_world` declared the full graph a small world
(C = 0.055, σ ≈ 43) by comparing with textbook formulas for a random graph.
**Upgrade:** the same σ definition, but computed against sampled null models
and on the artist network, where "small world" has a social meaning.
""")

code(r"""
n_random = 2 if QUICK_RUN else 5
t = time.perf_counter()
sw = A.small_world_test(P_lcc, n_random=n_random, path_sample=300 if QUICK_RUN else 500, seed=SEED)
print(f"{n_random} random graphs per null, {time.perf_counter() - t:.1f} s")
display(sw)
sw.to_csv(MET / "small_world_test.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
labels = ["Observed", "Erdős–Rényi", "Degree-preserving"]
cols = [V.SLOTS[0], V.OTHER, "#8c8c8c"]
for ax, col, title in [(axes[0], "C", "Transitivity C"), (axes[1], "L", "Average shortest path L")]:
    ax.bar(labels, sw[col].values, color=cols, width=0.6, edgecolor="white")
    for i, v in enumerate(sw[col].values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title); ax.grid(axis="x", visible=False)
plt.tight_layout(); V.save(fig, FIG, "05_small_world"); plt.show()
""")

md(r"""
## 13. Community detection

**Methods** (all in NetworkX, seeded):

* **Louvain:** greedy modularity optimisation with multi-level aggregation.
* **Label propagation:** each node adopts its neighbours' majority label; fast, no objective.
* **Greedy modularity (Clauset–Newman–Moore):** agglomerative merging.

**Original:** `analyze_communities` ran Louvain once on the full graph,
isolated nodes included (≈1,800 communities, Q ≈ 0.62). **Upgrade:** the same
Louvain call on the cleaned entity graph's largest component, compared with two
other methods, checked across seeds and resolutions, and validated against companies.

We compare modularity Q, coverage, performance, number and size of communities,
and the agreement with Louvain (NMI, ARI). Then we check Louvain's stability
over 10 seeds and its sensitivity to the resolution parameter.
""")

code(r"""
parts = A.detect_communities(G_lcc, seed=SEED)
comp = A.compare_partitions(G_lcc, parts)
display(comp)
comp.to_csv(MET / "community_methods.csv")
stab = A.louvain_stability(G_lcc, seeds=range(3 if QUICK_RUN else 10))
print(f"Louvain over {len(stab)} seeds: Q = {stab.modularity.mean():.4f} ± {stab.modularity.std():.4f}, "
      f"communities {stab.communities.min()}–{stab.communities.max()}, "
      f"ARI vs seed 0 (excluding itself) = {stab.ARI_vs_seed0.iloc[1:].mean():.3f}")
sweep = A.resolution_sweep(G_lcc, (0.5, 1.0, 1.5, 2.0, 3.0), seed=SEED)
display(sweep)
stab.to_csv(MET / "louvain_stability.csv", index=False); sweep.to_csv(MET / "louvain_resolution.csv", index=False)
""")

code(r"""
louvain = parts["louvain"]
profile = A.community_profile(G_lcc, louvain, cent, top=10, name_fn=name)
display(profile)
profile.to_csv(MET / "louvain_top_communities.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1, 1.3]})
for i, (m, comms) in enumerate(parts.items()):
    sizes = sorted((len(c) for c in comms), reverse=True)
    axes[0].plot(range(1, len(sizes) + 1), sizes, marker="o", ms=3, lw=1.5, color=V.SLOTS[i], label=m)
axes[0].set(xscale="log", yscale="log", title="Community size by rank", xlabel="rank", ylabel="nodes")
axes[0].legend()
share = profile[[c for c in profile.columns if c.startswith("n_")]]
share = share.div(share.sum(axis=1), axis=0)
share.columns = [c[2:] for c in share.columns]
share.index = [f"C{i} ({profile.loc[i, 'size']}): {profile.loc[i, 'top_groups'].split(',')[0]}" for i in share.index]
sns.heatmap(share, annot=True, fmt=".0%", cmap=V.SEQ_CMAP, cbar=False, ax=axes[1], linewidths=1, linecolor="white")
axes[1].set_title("Node-type mix of the 10 largest Louvain communities")
plt.tight_layout(); V.save(fig, FIG, "06_communities"); plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(13, 11))
label_nodes = list(cent["pagerank"].sort_values(ascending=False).head(18).index)
V.draw_communities(G_lcc, louvain, cent["pagerank"].to_dict(), label_nodes, name_fn=name, top=8, seed=SEED, ax=ax,
                   title="Entity graph (largest component): 8 largest Louvain communities in colour, size = PageRank")
handles = [plt.Line2D([], [], marker="o", ls="", color=V.SLOTS[i], markersize=8,
                      label=f"C{i}: {profile.loc[i, 'top_groups'].split(',')[0]} ({profile.loc[i, 'size']})")
           for i in range(8)] + [plt.Line2D([], [], marker="o", ls="", color=V.OTHER, markersize=8, label="other communities")]
ax.legend(handles=handles, loc="lower left", fontsize=8, ncol=3)
V.save(fig, FIG, "07_network_communities"); plt.show()
""")

md(r"""
## 14. Bridges and company alignment

**Bridges.** The participation coefficient (Guimerà & Amaral, 2005) measures how
evenly a node's links spread across communities (0 = all inside one). Nodes with
both high betweenness and high participation connect otherwise separate scenes.

**Company alignment.** If the K-pop network is organised around agencies,
Louvain communities should line up with management companies. We test this on
groups and artists that have exactly one `MANAGED_BY` company.
""")

code(r"""
part = A.participation_coefficient(G_lcc, louvain)
cent["participation"] = pd.Series(part)
bridges = cent[cent["degree"] >= 5].assign(score=lambda d: d["betweenness"].rank(pct=True) * d["participation"])
bridges = bridges.sort_values("score", ascending=False).head(10)
display(bridges[["label", "source", "degree", "betweenness", "participation"]].rename(index=name))
verified = cent[(cent["degree"] >= 5) & (cent["source"] != "ner")].assign(
    score=lambda d: d["betweenness"].rank(pct=True) * d["participation"]).sort_values("score", ascending=False).head(10)
print("Same ranking without rule-based NER nodes:")
display(verified[["label", "source", "degree", "betweenness", "participation"]].rename(index=name))

fig, ax = plt.subplots(figsize=(9, 5.5))
sub = cent[cent["degree"] >= 2]
for label in ("Artist", "Group", "Company", "Song", "Album"):
    s = sub[sub["label"] == label]
    ax.scatter(s["participation"], s["betweenness"], s=14, alpha=0.7, color=V.TYPE_COLORS[label], label=label,
               edgecolors="white", linewidths=0.3)
for n in bridges.index[:8]:
    ax.annotate(name(n), (cent.loc[n, "participation"], cent.loc[n, "betweenness"]), fontsize=8,
                xytext=(4, 3), textcoords="offset points")
ax.set(yscale="log", xlabel="participation coefficient", ylabel="betweenness (log)",
       title="Brokers between communities (nodes with degree ≥ 2)")
ax.legend(fontsize=8)
V.save(fig, FIG, "08_bridges"); plt.show()
""")

code(r"""
company_of = {}
for n in G_lcc:
    if G_lcc.nodes[n]["label"] in ("Group", "Artist"):
        comps = [m for m in G_lcc.neighbors(n) if G_lcc.nodes[m]["label"] == "Company"]
        if len(comps) == 1:
            company_of[n] = comps[0]
align = {}
for m, comms in parts.items():
    align[m] = A.company_alignment(G_lcc, comms, company_of)
# Baseline: shuffle the community labels (same sizes) to show what chance gives.
rng = np.random.default_rng(SEED)
labels_ = A.partition_labels(louvain, list(G_lcc))
shuffled = rng.permutation(labels_)
shuf_comms = [set(np.array(list(G_lcc))[shuffled == c]) for c in np.unique(shuffled)]
align["louvain, labels shuffled"] = A.company_alignment(G_lcc, shuf_comms, company_of)
align = pd.DataFrame(align).T
display(align)
align.to_csv(MET / "community_company_alignment.csv")
""")

md(r"""
## 15. Interactive exploration

An interactive Plotly view of the largest Louvain community (hover for name,
type, PageRank and degree). It is saved as a standalone HTML file; GitHub does
not render it inline, so download it or open the notebook on Kaggle.
""")

code(r"""
fig_i = V.plotly_subgraph(G_lcc, list(louvain[0]), cent["pagerank"].to_dict(), name_fn=name, seed=SEED,
                          title=f"Largest Louvain community ({len(louvain[0])} nodes)")
if fig_i is None:
    print("plotly not installed; skipping the interactive view")
else:
    path = OUT / "interactive" / "largest_community.html"
    fig_i.write_html(path, include_plotlyjs="cdn")
    print(f"saved {path}")
    if ON_KAGGLE:
        fig_i.show()
""")

md(r"""
## 16. Retrieval evaluation: does the graph help?

**Task.** For each benchmark question, rank all 4,622 entities so that the
question's gold evidence entities (1–4 per question) come first. About 20% of
gold entities are **not named in the question**: for "Is Jisung under Fantagio
via NCT Dream?" the gold set includes NCT Dream's *actual* company. Those can
only be found by following relations.

**Retrievers** (`src/graph_analytics/retrieval.py`):

| Retriever | How it scores an entity |
|---|---|
| BM25 (name+infobox) | Okapi BM25 over the entity's name, type and infobox text |
| BM25 (+relations) | same, plus one sentence per relation (“NCT Dream trực thuộc công ty Avex Trax.”) |
| TF-IDF char 3–5 | cosine on character n-grams, robust to spelling variants |
| Dense LSA-256 | TF-IDF → truncated SVD (256 dims), cosine; an offline dense baseline |
| Graph (linking + PPR) | dictionary entity linking, then personalized PageRank from the linked seeds |
| Hybrid RRF | reciprocal rank fusion (k = 60) of several retrievers |
| **Original GraphRAG (2025)** | the chatbot's own `GraphRAG.retrieve_context`, run unchanged in keyword mode: pattern / dictionary entity extraction, 1–2 hop subgraph expansion, relation scoring |
| Original GraphRAG + strict entity matching | the same code with one fix: entity names must match as whole phrases (the original matched any 3-letter query word inside any title, so *nhóm* pulled in "10cm (nhóm nhạc)") |

The original retriever is the baseline to beat: the new graph retriever keeps
its idea (find entities in the question, then follow edges) and replaces the
fixed "top 5 neighbours / top 10 relations" expansion with personalized
PageRank over the whole graph.

**Protocol.** The same hash split as `src/run_benchmark.py`: **dev** (1,078
questions) is used to choose the PPR damping α; every reported number is on the
**held-out** half (1,121 questions). Metrics: Recall@K, Precision@K, MRR,
NDCG@K, *AllEvidence@K* (all gold entities in the top K, i.e. the full reasoning
chain was retrieved) and *hidden recall@10* (recall on gold entities not named in
the question). Latency is wall-clock per query on this machine's CPU.

**Neural dense retrieval** (e.g. multilingual MiniLM, used by the original
chatbot) needs a model download, so it is an optional cell that is off by
default (`RUN_NEURAL_DENSE=1` turns it on). It was run once on Kaggle
(CPU, 16 Dec 2026): NDCG@10 0.403, AllEvidence@10 0.143, weaker than BM25.
Those numbers come from that run, not from this notebook's default output.
""")

code(r"""
qs = questions
if QUICK_RUN:
    qs = [questions[i] for i in np.random.default_rng(SEED).choice(len(questions), 300, replace=False)]
dev_q = [q for q in qs if R.is_dev(q["id"])]
print(f"{len(qs)} questions: dev {len(dev_q)}, held-out {len(qs) - len(dev_q)}")

t = time.perf_counter()
docs_plain = R.entity_documents(nodes, edges, with_relations=False)
docs_rel = R.entity_documents(nodes, edges, with_relations=True)
bm25_plain = R.BM25Retriever(docs_plain, name="BM25 (name+infobox)")
bm25 = R.BM25Retriever(docs_rel, name="BM25 (+relations)")
char = R.TfidfRetriever(docs_rel)
lsa = R.LSARetriever(docs_rel, dim=256, seed=SEED)
print(f"Indexes built in {time.perf_counter() - t:.1f} s over {len(docs_rel):,} entities")
""")

md(r"""
### 16.1 Choosing α on the dev split
""")

code(r"""
alphas = [0.3, 0.5, 0.7, 0.85, 0.9, 0.95]
tune = []
for a in alphas:
    g = R.GraphRetriever(G_full, alpha=a, name=f"alpha={a}")
    res = R.evaluate([g], dev_q, mapping)
    tune.append({"alpha": a, **res[["MRR", "Recall@10", "NDCG@10", "AllEvidence@10", "hidden_recall@10"]].mean()})
tune = pd.DataFrame(tune).set_index("alpha")
best_alpha = float(tune["NDCG@10"].idxmax())
display(tune)
print(f"Selected alpha = {best_alpha} (highest dev NDCG@10)")
tune.to_csv(MET / "retrieval_alpha_tuning_dev.csv")
""")

md(r"""
**Relation-aware PPR.** Error analysis of the first version (Section 16.4)
showed that the most common miss is a company two hops away behind a group
with many songs: the random walk spends its mass on `SINGS` / `RELEASED`
edges. We therefore let membership (`MEMBER_OF`, `SUBUNIT_OF`) and management
(`MANAGED_BY`) edges carry a higher weight and tune the two weights and α on
**dev only**, with the same criterion (NDCG@10).
""")

code(r"""
import itertools
grid = list(itertools.product([1, 2, 4, 8], [1, 2, 4, 8], [0.85, 0.9, 0.95]))
if QUICK_RUN:
    grid = [(1, 1, 0.9), (4, 4, 0.9)]
wtune = []
for w_mem, w_mgr, a in grid:
    g = R.GraphRetriever(G_full, alpha=a, relation_weights={"MEMBER_OF": w_mem, "SUBUNIT_OF": w_mem, "MANAGED_BY": w_mgr})
    res = R.evaluate([g], dev_q, mapping)
    wtune.append({"w_member": w_mem, "w_managed": w_mgr, "alpha": a,
                  **res[["NDCG@10", "AllEvidence@10", "hidden_recall@10"]].mean()})
wtune = pd.DataFrame(wtune).sort_values("NDCG@10", ascending=False)
best_w = wtune.iloc[0]
display(wtune.head(8))
print(f"Selected on dev: MEMBER_OF/SUBUNIT_OF x{best_w.w_member:g}, MANAGED_BY x{best_w.w_managed:g}, alpha {best_w.alpha}")
wtune.to_csv(MET / "retrieval_relation_weight_tuning_dev.csv", index=False)
""")

md(r"""
### 16.2 Held-out results
""")

code(r"""
graph = R.GraphRetriever(G_full, alpha=best_alpha)
original_rag = ORIG.OriginalGraphRAGRetriever(DATA_DIR, nodes.keys(), mapping)
# Same original code with one fix: whole-phrase entity matching (GraphRAG(entity_matching="strict")).
strict_rag = ORIG.OriginalGraphRAGRetriever(DATA_DIR, nodes.keys(), mapping,
                                            name="Original GraphRAG + strict entity matching", entity_matching="strict")
typed = R.GraphRetriever(G_full, alpha=float(best_w.alpha), name="Graph (relation-weighted PPR)",
                         relation_weights={"MEMBER_OF": best_w.w_member, "SUBUNIT_OF": best_w.w_member,
                                           "MANAGED_BY": best_w.w_managed})
cascade = R.CascadeRetriever(typed, bm25, name="Cascade (weighted graph -> BM25 fallback)")
retrievers = [original_rag, strict_rag, bm25_plain, bm25, char, lsa, graph, typed, cascade,
              R.RRFRetriever([bm25, lsa], name="Hybrid RRF (BM25 + LSA)"),
              R.RRFRetriever([bm25, graph], name="Hybrid RRF (BM25 + Graph)"),
              R.RRFRetriever([bm25, lsa, graph], name="Hybrid RRF (BM25 + LSA + Graph)")]
t = time.perf_counter()
results = R.evaluate(retrievers, qs, mapping)
print(f"Evaluated {len(retrievers)} retrievers x {len(qs)} questions in {time.perf_counter() - t:.1f} s")
summary = R.summarize(results, "held_out")
cols = ["MRR", "Recall@1", "Recall@5", "Recall@10", "Precision@5", "NDCG@10", "AllEvidence@5", "AllEvidence@10",
        "hidden_recall@10", "latency_ms_median", "latency_ms_p95", "queries"]
display(summary[cols].style.format("{:.3f}").format("{:.0f}", subset=["queries"])
        .background_gradient(cmap=V.SEQ_CMAP, subset=cols[:9]))
summary.to_csv(MET / "retrieval_heldout_summary.csv")
results.to_csv(MET / "retrieval_per_question.csv.gz", index=False, compression="gzip")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
order = summary["NDCG@10"].sort_values().index
y = np.arange(len(order))
axes[0].barh(y + 0.2, summary.loc[order, "NDCG@10"], height=0.4, color=V.SLOTS[0], label="NDCG@10", edgecolor="white")
axes[0].barh(y - 0.2, summary.loc[order, "AllEvidence@10"], height=0.4, color=V.SLOTS[1], label="AllEvidence@10",
             edgecolor="white")
for yi, n in zip(y, order):
    axes[0].text(summary.loc[n, "NDCG@10"] + 0.01, yi + 0.2, f"{summary.loc[n, 'NDCG@10']:.3f}", va="center", fontsize=8)
    axes[0].text(summary.loc[n, "AllEvidence@10"] + 0.01, yi - 0.2, f"{summary.loc[n, 'AllEvidence@10']:.3f}",
                 va="center", fontsize=8)
axes[0].set_yticks(y, order); axes[0].set_xlim(0, 1.1); axes[0].grid(axis="y", visible=False)
axes[0].set_title("Held-out retrieval quality"); axes[0].legend(loc="lower right")
ks = [1, 3, 5, 10]
show = [original_rag.name, "BM25 (+relations)", "Graph (linking + PPR)", "Graph (relation-weighted PPR)"]
for i, rname in enumerate(show):
    axes[1].plot(ks, [summary.loc[rname, f"Recall@{k}"] for k in ks], marker="o", lw=2, ms=6, color=V.SLOTS[i],
                 label=rname)
axes[1].set(title="Recall@K (held-out)", xlabel="K", ylabel="recall", xticks=ks, ylim=(0, 1))
axes[1].legend(fontsize=8)
plt.tight_layout(); V.save(fig, FIG, "09_retrieval_comparison"); plt.show()
""")

md(r"""
### 16.3 Where does the graph help? Breakdown and significance
""")

code(r"""
held = results[results["split"] == "held_out"]
focus = [original_rag.name, strict_rag.name, "BM25 (+relations)", "Graph (linking + PPR)", "Graph (relation-weighted PPR)", "Hybrid RRF (BM25 + LSA + Graph)"]
by_hops = held[held.retriever.isin(focus)].pivot_table(index="hops", columns="retriever", values="AllEvidence@10")[focus]
by_cat = held[held.retriever.isin(focus)].pivot_table(index="category", columns="retriever", values="AllEvidence@10")[focus]
print("AllEvidence@10 by number of hops (held-out)"); display(by_hops)
print("AllEvidence@10 by question category (held-out)"); display(by_cat)

tests = []
for a, b in [(strict_rag.name, original_rag.name), ("Graph (relation-weighted PPR)", "Graph (linking + PPR)"), ("Cascade (weighted graph -> BM25 fallback)", "Graph (relation-weighted PPR)"), ("Graph (linking + PPR)", original_rag.name), ("Graph (linking + PPR)", "BM25 (+relations)"), ("Graph (linking + PPR)", "Hybrid RRF (BM25 + LSA + Graph)"),
             ("BM25 (+relations)", "BM25 (name+infobox)")]:
    for m in ("NDCG@10", "AllEvidence@10"):
        tests.append({"A": a, "B": b, "metric": m, **R.bootstrap_ci(results, m, a, b, n=1000 if QUICK_RUN else 2000)})
tests = pd.DataFrame(tests)
print("Paired bootstrap, mean(A - B) with 95% CI, held-out questions"); display(tests)
tests.to_csv(MET / "retrieval_bootstrap.csv", index=False)
""")

md(r"""
### 16.4 Error analysis (graph retriever, held-out)
""")

code(r"""
by_id = {q["id"]: q for q in qs}
g_res = held[held.retriever == graph.name]
fails = g_res[g_res["AllEvidence@10"] < 1]
print(f"{len(fails)} of {len(g_res)} held-out questions miss at least one gold entity in the top 10")
display(fails.groupby(["category", "hops"]).size().rename("questions").to_frame())

def diagnose(q):
    text = R.normalize_query(q["question"])
    gold = [mapping.get(e, e) for e in q["entities"]]
    linked = graph.linker.link(text)
    top = graph.search(text, 10)
    missing = [g for g in gold if g not in top]
    reasons = []
    for m in missing:
        if not any(nx.has_path(G_full, s, m) for s in linked if s in G_full):
            reasons.append("not connected to any linked entity")
        elif q["category"] == "labelmates" and m not in text:
            reasons.append("one of many labelmates (open answer set)")
        else:
            reasons.append("reachable but ranked below 10")
    return {"id": q["id"], "question": text[:110], "missing": ", ".join(name(m) for m in missing),
            "reason": "; ".join(sorted(set(reasons)))}

diag = pd.DataFrame([diagnose(by_id[i]) for i in fails["id"]])
display(diag["reason"].value_counts().to_frame("questions"))
display(diag.head(10))
diag.to_csv(MET / "retrieval_graph_failures.csv", index=False)
""")

md(r"""
### 16.5 Explaining a connection with cited facts

Retrieval finds the entities; a GraphRAG answer should also show *why* they are
connected. `evidence_path` returns the shortest path between two entities
(skipping genre / occupation hubs) and the original directed facts for every hop.
""")

code(r"""
for a, b in [("Jimin", "Company_HYBE"), ("Jungkook", "Jimin"), ("Taeyeon", "Company_SM Entertainment"),
             ("BLACKPINK", "BTS")]:
    a, b = mapping.get(a, a), mapping.get(b, b)
    ev = R.evidence_path(G_full, edges, a, b, max_hops=4)
    if not ev["found"]:
        print(f"{name(a)} -> {name(b)}: {ev['reason']}")
        continue
    print(f"{name(a)} -> {name(b)} ({len(ev['path']) - 1} hops)")
    for hop in ev["facts"]:
        print("   ", " | ".join(f"{name(s)} -[{r}]-> {name(t)}" for s, r, t in hop))
""")

md(r"""
The same 10 pairs the original asked Neo4j (Section 6d), now on the cleaned
graph with attribute hubs skipped. Original paths such as BLACKPINK → Pop
(genre) or a route through *Pop* or *Hip hop* connect almost anything; the
evidence paths only use relations between real entities and cite the facts.
""")

code(r"""
def resolve(n):
    for c in (n, *(f"{p}_{n}" for p in ("Company", "Genre", "Occupation", "Instrument"))):
        c = mapping.get(c, c)
        if c in G_full:
            return c
    return None

rows = []
for r in osp:
    a, b = resolve(r["source"]), resolve(r["target"])
    ev = R.evidence_path(G_full, edges, a, b, max_hops=6) if a and b else {"found": False, "reason": "not in graph", "path": []}
    attr_target = G_full.nodes[b].get("label") in D.ATTRIBUTE_TYPES if b else False
    rows.append({"pair": f"{r['source']} → {r['target']}", "original hops": r["length"],
                 "original path": " → ".join(orig["graph"].nodes[n].get("title", n) for n in (r["path"] or [])),
                 "evidence hops": len(ev["path"]) - 1 if ev["found"] else None,
                 "evidence path": " → ".join(name(n) for n in ev["path"]) if ev["found"] else ev["reason"],
                 "target is an attribute": attr_target})
paths_vs = pd.DataFrame(rows, index=range(1, len(rows) + 1))
display(paths_vs)
paths_vs.to_csv(MET / "shortest_paths_original_vs_evidence.csv")
""")

md(r"""
**What the 10 paths show.** Skipping attribute hubs removes the routes through
*Nhạc sĩ* (songwriter) and *Pop*, so Pdogg → Bekuh Boom becomes a 5-hop chain
through BTS, Universal Music and BLACKPINK instead of "both are songwriters".
Two paths expose data errors that no algorithm fixes: BTS → BLACKPINK runs
through a rule-based edge *Jisoo MEMBER_OF BTS* (confidence 0.7), and
BLACKPINK has no `MANAGED_BY` edge to YG Entertainment (only YGEX, Interscope,
Universal Music and Polydor), so the shortest route to YG goes through Psy.
""")

code(r"""
# Optional: neural dense retrieval with the embedding model the original
# chatbot uses. Off by default because it downloads the model (needs internet,
# e.g. on Kaggle). Enable with RUN_NEURAL_DENSE=1.
RUN_NEURAL_DENSE = os.environ.get("RUN_NEURAL_DENSE", "0") == "1"
if RUN_NEURAL_DENSE:
    from sentence_transformers import SentenceTransformer

    class NeuralRetriever(R.Retriever):
        def __init__(self, docs, model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
            self.name, self.ids = f"Dense {model.split('/')[-1]}", list(docs)
            self.model = SentenceTransformer(model)
            self.emb = self.model.encode([docs[i][:512] for i in self.ids], batch_size=64,
                                         normalize_embeddings=True, show_progress_bar=True)
        def scores(self, query):
            return self.emb @ self.model.encode([query], normalize_embeddings=True)[0]

    t = time.perf_counter()
    neural = NeuralRetriever(docs_rel)
    print(f"Encoded {len(docs_rel):,} entities in {time.perf_counter() - t:.0f} s")
    extra = R.evaluate([neural, R.RRFRetriever([neural, typed], name="Hybrid RRF (Neural + weighted graph)"),
                        R.CascadeRetriever(typed, neural, name="Cascade (weighted graph -> Neural)")], qs, mapping)
    neural_summary = R.summarize(extra, "held_out")[cols]
    display(neural_summary)
    neural_summary.to_csv(MET / "retrieval_neural_heldout.csv")
else:
    print("Skipped (set the environment variable RUN_NEURAL_DENSE=1 to run).")
""")

code(r"""
# Machine-readable summary of the headline numbers.
summary_json = {
    "generated_with": {"networkx": nx.__version__, "quick_run": QUICK_RUN, "seed": SEED},
    "data": {"raw_nodes": len(raw_nodes), "raw_edges": len(raw_edges), "merged_nodes": len(mapping),
             "clean_nodes": len(nodes), "clean_edges": len(edges),
             "schema_violations": int(len(viol)), "isolated_raw_nodes": int((deg_raw == 0).sum())},
    "entity_graph_lcc": {k: float(v) for k, v in A.basic_stats(G_lcc).items()},
    "artist_network_lcc": {k: float(v) for k, v in A.basic_stats(P_lcc).items()},
    "small_world": sw.reset_index().to_dict(orient="records"),
    "communities": comp.reset_index().to_dict(orient="records"),
    "louvain_stability": {"modularity_mean": float(stab.modularity.mean()), "modularity_std": float(stab.modularity.std()),
                          "ari_mean": float(stab.ARI_vs_seed0.iloc[1:].mean())},
    "company_alignment": align.reset_index().rename(columns={"index": "method"}).to_dict(orient="records"),
    "original_baseline": {"small_world": {k: v for k, v in osw.items() if not isinstance(v, (list, dict))},
                          "pagerank_top5": [n["node"] for n in opr["top_nodes"][:5]],
                          "communities": {k: v for k, v in ocm.items() if not isinstance(v, (list, dict))}},
    "retrieval_alpha": best_alpha,
    "retrieval_heldout": summary[cols].reset_index().to_dict(orient="records"),
}
with open(MET / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary_json, f, ensure_ascii=False, indent=2, default=float)
print(f"Saved {MET / 'summary.json'}")
print("Figures:", sorted(p.name for p in FIG.glob("*.png")))
""")


md(r"""
### 16.6 Original vs upgraded, side by side
""")

code(r"""
lcc_louvain = comp.loc["louvain"]
rows = [
    ("PageRank #1", f"{opr['top_nodes'][0]['node']} (full graph)", f"{name(pr_ent.index[0])} (entity graph)"),
    ("Small-world test", f"sigma {osw['small_world_sigma']:.1f} vs formulas, full graph",
     f"sigma {sw.loc['degree_preserving', 'sigma']:.1f} vs degree-preserving null, artist network"),
    ("Communities", f"{ocm['total_communities']:,} (isolates counted), Q {ocm['modularity']:.3f}, 1 run",
     f"{int(lcc_louvain['communities'])} on LCC, Q {lcc_louvain['modularity']:.3f}, ARI vs companies {align.loc['louvain', 'ARI']:.2f}"),
    ("Retrieval NDCG@10 (held-out)", f"{summary.loc[original_rag.name, 'NDCG@10']:.3f} original GraphRAG",
     f"{summary.loc[typed.name, 'NDCG@10']:.3f} relation-weighted graph PPR"),
    ("Retrieval AllEvidence@10", f"{summary.loc[original_rag.name, 'AllEvidence@10']:.3f}",
     f"{summary.loc[typed.name, 'AllEvidence@10']:.3f}"),
    ("Hidden-entity recall@10", f"{summary.loc[original_rag.name, 'hidden_recall@10']:.3f}",
     f"{summary.loc[typed.name, 'hidden_recall@10']:.3f}"),
    ("Retrieval latency (median ms)", f"{summary.loc[original_rag.name, 'latency_ms_median']:.1f}",
     f"{summary.loc[typed.name, 'latency_ms_median']:.1f}"),
]
versus = pd.DataFrame(rows, columns=["", "original code (2025)", "upgrade (2026)"]).set_index("")
display(versus)
versus.to_csv(MET / "original_vs_upgrade.csv")
""")

md(r"""
## 17. Key findings

All numbers come from the cells above (full run, `QUICK_RUN=False`, seed 42).
Retrieval numbers are on the 1,121 held-out questions.

**Original vs upgrade.** The original code was run unchanged (Section 6b)
and each result was revisited: PageRank #1 moves from *Diễn viên* (actor) to
JYP Entertainment once attribute hubs are removed; the small-world claim holds
against a sampled degree-preserving null (σ 8.4) but the original σ ≈ 43 came
from formulas; Louvain's ~1,800 "communities" become 28 real ones on the
connected entity graph (Q 0.621 → 0.788). Table in Section 16.6.

**Data quality (RQ1)**
* 1,920 of 4,735 raw nodes (41%) have no edge at all; most are songs (61% of
  all songs) and albums (59%). They were extracted as names but never linked.
* 68 edges break the schema, mostly `Artist —MEMBER_OF→ Artist` (44), caused by
  groups such as *f(x)* and *Seventeen* being typed as artists.
* Entity resolution merged 113 duplicate nodes (50 albums, 31 songs, 18
  companies, 13 artists, 1 group), e.g. `IST Entertainment` → `Company_Ist Entertainment`.
* Rule-based NER created false "artists" that matter: *SOLO*, *Soompi* (a news
  site) and *SBS* (a TV network) rank among the top 12 nodes by betweenness.

**Structure and centrality (RQ2, RQ3)**
* PageRank on the full graph is dominated by attribute hubs (*Diễn viên*/actor,
  *R&B*, *Dance-pop*); after removing them, the top nodes are BTS, JYP
  Entertainment, Girls' Generation, T-ara and EXO.
* The entity graph's largest component has 2,420 nodes and 3,923 edges.
  It is disassortative (r = −0.23): hubs such as groups and companies attach
  to many low-degree songs and artists.
* Degree, betweenness and PageRank agree closely (Spearman 0.87–0.93).
  Eigenvector centrality agrees much less (0.30–0.54) because it concentrates
  on the dense BTS neighbourhood (RM, J-Hope, Pdogg and BTS songs rank 2–8).

**Small world (RQ4)**
* The artist network's largest component (814 artists) has transitivity 0.517
  against 0.017 for Erdős–Rényi and 0.051 for the degree-preserving null, with
  similar path lengths (3.34 vs 2.82 and 2.78). σ = 26.0 against Erdős–Rényi
  and 8.4 against the degree-preserving null, so it is a small world even
  against the stricter baseline, while part of the clustering comes from the
  clique construction.

**Communities (RQ5)**
* Louvain finds 28 communities with modularity 0.788, stable across 10 seeds
  (0.788 ± 0.001, mean ARI 0.77 with seed 0). Greedy modularity reaches a
  similar Q (0.782); label propagation fragments the graph into 363 communities
  (Q = 0.634).
* Communities are recognisable agency ecosystems: SM (EXO, NCT U, Red Velvet),
  JYP (TWICE, 2AM, Wonder Girls), YG (BLACKPINK, 2NE1), HYBE (BTS, TXT), Cube
  (BtoB, 4Minute, Pentagon).
* On 297 groups and artists with a single company, Louvain communities agree
  with the company far above chance (ARI 0.54 vs 0.01 with shuffled labels).
  Label propagation scores higher purity (0.88) only because it makes many
  small communities.
* Without rule-based NER nodes, the strongest brokers between communities
  include I.O.I (a project group whose members came from many agencies),
  Kakao Entertainment and Universal Music (distributors working with many labels).

**Retrieval (RQ6)**
* The original chatbot retriever (`GraphRAG.retrieve_context`, keyword mode)
  is already better than plain BM25 (NDCG@10 0.782), but finds the full
  evidence chain for only 53.1% of questions and only 0.187 of the entities the
  question does not name. Error analysis found the main cause in its entity
  extraction: any query word of 3+ letters was matched inside entity titles,
  so *nhóm* ("group") seeded "10cm (nhóm nhạc)" in 462 of 1,078 dev
  questions. Fixing only that (whole-phrase matching) raises held-out NDCG@10
  to 0.836 (+0.054, 95% CI 0.046–0.061) and full evidence to 65.7% (+12.7
  points), and makes it 3× faster. The chatbot now uses this matching
  (benchmark accuracy 97.7% → 97.8%). Adding personalized-PageRank neighbours
  inside the original pipeline did *not* help on dev (NDCG@10 0.842 → 0.833),
  because the extra entities push out the relation endpoints it ranks next.
  Replacing the whole retriever with personalized PageRank raises these to 0.895,
  84.5% and 0.717 (paired bootstrap +0.113 NDCG@10, 95% CI 0.101–0.125) and is
  8× faster (1.2 vs 10.2 ms median).
* Graph retrieval (entity linking + personalized PageRank, α = 0.9 chosen on
  dev) gets NDCG@10 0.895 and retrieves *every* gold entity in the top 10 for
  84.5% of questions, against 0.749 and 59.4% for the best text retriever
  (BM25 with relation sentences). Paired bootstrap: +0.146 NDCG@10 (95% CI
  0.136–0.157), +25.1 points AllEvidence@10 (95% CI 22.0–28.0).
* The gain is largest where the evidence is not named: recall@10 of hidden
  gold entities is 0.717 for the graph vs 0.330 for BM25, and on 3-hop
  questions AllEvidence@10 is 0.746 vs 0.313.
* Putting relation sentences into the BM25 documents is the cheapest big
  improvement: NDCG@10 0.436 → 0.749.
* Equal-weight RRF *hurts* here: fusing the graph with BM25 and LSA lowers
  NDCG@10 from 0.895 to 0.763, because the weaker rankers push down the
  hidden entities that only the graph finds.
* The offline LSA dense baseline is the weakest (NDCG@10 0.436). The
  original chatbot's neural model (multilingual MiniLM), run separately on
  Kaggle, is no better (NDCG@10 0.403): sentence embeddings blur the entity
  names that these questions turn on.
* Latency on this CPU: graph 1.2 ms median per query, BM25 0.1 ms.
* Of the 174 held-out questions where the graph misses evidence, 68 are
  "which group shares a company with X" questions whose gold answer is one of
  many valid labelmates; 106 are reachable entities ranked below 10, mostly a
  company two hops away behind a group with many songs.
* Acting on that error analysis, giving `MEMBER_OF`/`SUBUNIT_OF` and
  `MANAGED_BY` edges 4× weight (chosen on dev from a 48-point grid) raises
  held-out AllEvidence@10 from 84.5% to 88.0% (+3.6 points, 95% CI 2.3–4.9),
  hidden-entity recall from 0.717 to 0.790 and 3-hop AllEvidence@10 from
  0.746 to 0.858. NDCG@10 moves only slightly (0.895 → 0.898, CI +0.001 to
  +0.006) because the first-ranked entity rarely changes. Failures drop from
  174 to 134.
* A graph-first cascade with BM25 as fallback gives *identical* numbers to
  the weighted graph alone: the entity linker finds at least one entity in
  every benchmark question, so the fallback never fires. It is kept as a
  safety net for questions that name nothing in the graph, not as a gain.
""")

md(r"""
## 18. Recommendations

For whoever maintains this knowledge graph and chatbot:

1. **Gate NER entities before they enter the graph.** Rule-based NER nodes
   without a Wikipedia page include TV networks and websites that become
   top brokers (Section 14). Require a page or a confidence above 0.8, or keep
   them in a separate layer. *Evidence:* 3 of the top 12 betweenness nodes are
   such false entities. *Limit:* a stricter rule also drops some real members.
2. **Link or drop the 1,920 isolated nodes.** 61% of songs and 59% of albums have
   no relation, so the chatbot cannot answer anything about them.
3. **Use graph retrieval as the first stage of GraphRAG; do not fuse it
   equally with text search.** If fusion is needed, weight the graph higher
   or use text search only as a fallback when entity linking finds nothing.
4. **Index relation sentences for text search.** Cheap and +0.31 NDCG@10.
5. **Treat Louvain communities as agency ecosystems** for features like
   "related artists" or for sampling evaluation questions per community.

## 19. Limitations

* The graph covers what Vietnamese Wikipedia covers, extracted automatically
  with rule-based NER; results describe this graph, not the K-pop industry.
* The benchmark questions were generated from the same graph with templates,
  so graph retrieval has a structural advantage, and some labels inherit
  extraction errors (see `data/benchmark_results.json`).
* Entity resolution is rule-based and conservative; the merge list
  (`reports/metrics/entity_resolution_merges.csv`) should be reviewed by hand.
* Small-world clustering is inflated by building cliques from group membership.
* Correlations between centrality measures and communities are descriptive; no
  causal claims are made.
* Neural dense retrieval needs a model download, so the default run reports
  only the offline LSA baseline; the MiniLM numbers come from one Kaggle run.

## 20. Future improvements

* Relation weights learned per question type rather than one global setting.
* Fine-tune an embedding model on entity descriptions; the off-the-shelf one is weaker than BM25 here.
* End-to-end answer accuracy with retrieved context, on hand-written questions.
* Temporal analysis (debut years from infoboxes) to study how agencies' networks grew.

## 21. References

* Blondel, V. D. et al. (2008). Fast unfolding of communities in large networks. *J. Stat. Mech.*
* Raghavan, U. N., Albert, R., Kumara, S. (2007). Near linear time algorithm to detect community structures. *Phys. Rev. E.*
* Clauset, A., Newman, M. E. J., Moore, C. (2004). Finding community structure in very large networks. *Phys. Rev. E.*
* Watts, D. J., Strogatz, S. H. (1998). Collective dynamics of 'small-world' networks. *Nature.*
* Humphries, M. D., Gurney, K. (2008). Network 'small-world-ness'. *PLoS ONE.*
* Guimerà, R., Amaral, L. A. N. (2005). Functional cartography of complex metabolic networks. *Nature.*
* Page, L. et al. (1999). The PageRank citation ranking. Stanford InfoLab.
* Robertson, S., Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond.
* Cormack, G. V., Clarke, C. L. A., Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR.*
* Deerwester, S. et al. (1990). Indexing by latent semantic analysis. *JASIS.*
* Hagberg, A., Schult, D., Swart, P. (2008). NetworkX. *SciPy Conference.*
""")
