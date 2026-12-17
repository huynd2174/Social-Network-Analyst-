"""Run the original (2025) code of this repository as the baseline.

The upgrade builds on two parts of the original project:

* `src/network_analysis_algorithms.py` (used by `notebooks/network_analysis.ipynb`):
  loads the BFS crawl + NER entities + extracted relations, builds one
  undirected graph and runs small-world, PageRank and Louvain analyses.
* `src/chatbot/graph_rag.py`: the chatbot's retrieval layer
  (`GraphRAG.retrieve_context`): pattern-based entity extraction, 1-2 hop
  subgraph expansion, relation scoring.

Both are imported and run unchanged here, so every upgraded number in the
notebook can be put next to what the original code produces on the same data.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .retrieval import Retriever

ORIGINAL_FILES = ("korean_artists_graph_bfs.json", "kpop_ner_result.json", "kpop_relationships_result.json")


@contextlib.contextmanager
def _quiet_and_keep_backend():
    """The original module prints a lot and calls matplotlib.use('Agg') on
    import, which would turn off inline plots in a notebook."""
    import matplotlib
    import matplotlib.pyplot as plt
    backend = matplotlib.get_backend()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            yield buf
    finally:
        if matplotlib.get_backend() != backend:
            plt.switch_backend(backend)


def run_original_analysis(data_dir: Path) -> Dict[str, object]:
    """Run load_graph_data -> build_networkx_graph -> analyze_small_world /
    analyze_pagerank / analyze_communities from network_analysis_algorithms.py,
    exactly as its main() does, and return their results plus the log."""
    data_dir = Path(data_dir)
    t = time.perf_counter()
    with _quiet_and_keep_backend() as log:
        O = importlib.import_module("network_analysis_algorithms")
        nodes, edges = O.load_graph_data(*(str(data_dir / f) for f in ORIGINAL_FILES))
        G = O.build_networkx_graph(nodes, edges, undirected=True)
        small_world = O.analyze_small_world(G)
        pagerank = O.analyze_pagerank(G, top_k=50)
        communities = O.analyze_communities(G, top_k_communities=10)
    return {"graph": G, "small_world": small_world, "pagerank": pagerank, "communities": communities,
            "runtime_s": time.perf_counter() - t, "log": log.getvalue()}


class OriginalGraphRAGRetriever(Retriever):
    """Wraps the original GraphRAG.retrieve_context so it can be scored with
    the same metrics as the new retrievers.

    The original runs on the chatbot's graph (korean_artists_graph_bfs.json)
    whose ids drop the 'Company_' / 'Genre_' prefixes, so returned ids are
    mapped back to the merged graph. Semantic search is switched off
    (keyword mode) so the run is offline and deterministic; with
    sentence-transformers installed the original would also use a MiniLM model.
    Ranking = context entities in the order the original returns them,
    followed by endpoints of the returned relationships."""

    def __init__(self, data_dir: Path, node_ids, mapping: Dict[str, str], name: str = "Original GraphRAG (2025, keyword mode)",
                 **rag_kwargs):
        """rag_kwargs go to GraphRAG, e.g. to run the
        upgraded entity matching (entity_matching="strict")."""
        self.name = name
        self.ids = list(node_ids)
        self.valid = set(self.ids)
        self.mapping = mapping
        with _quiet_and_keep_backend():
            gr = importlib.import_module("chatbot.graph_rag")
            gr.SENTENCE_TRANSFORMERS_AVAILABLE = False
            kg_mod = importlib.import_module("chatbot.knowledge_graph")
            kg = kg_mod.KpopKnowledgeGraph(str(Path(data_dir) / "korean_artists_graph_bfs.json"))
            self.rag = gr.GraphRAG(knowledge_graph=kg, **rag_kwargs)

    def _to_merged_id(self, entity_id: str) -> Optional[str]:
        for candidate in (entity_id, *(f"{p}_{entity_id}" for p in ("Company", "Genre", "Occupation", "Instrument"))):
            candidate = self.mapping.get(candidate, candidate)
            if candidate in self.valid:
                return candidate
        return None

    def search(self, query: str, k: int = 10) -> List[str]:
        with contextlib.redirect_stdout(io.StringIO()):
            ctx = self.rag.retrieve_context(query)
        ranked: List[str] = []
        candidates = [e["id"] for e in ctx.get("entities", [])]
        for rel in ctx.get("relationships", []):
            candidates += [rel.get("source", ""), rel.get("target", "")]
        for c in candidates:
            m = self._to_merged_id(c)
            if m and m not in ranked:
                ranked.append(m)
            if len(ranked) >= k:
                break
        return ranked

    def scores(self, query: str) -> np.ndarray:  # not used; search() is overridden
        raise NotImplementedError


def run_original_advanced_communities(data_dir: Path, work_dir: Path) -> Dict[str, object]:
    """Run `src/advanced_community_analysis.py` main() unchanged.

    It reads data/korean_artists_graph_bfs.json and writes
    data/advanced_community_analysis_results.json and
    outputs/community_analysis_advanced.png relative to the working folder,
    so it runs inside work_dir with a copy of the graph file. Returns the
    saved results, the printed log and the figure path."""
    import json
    import os
    import shutil

    work_dir = Path(work_dir)
    (work_dir / "data").mkdir(parents=True, exist_ok=True)
    graph = work_dir / "data" / "korean_artists_graph_bfs.json"
    if not graph.exists():
        shutil.copyfile(Path(data_dir) / "korean_artists_graph_bfs.json", graph)
    cwd = Path.cwd()
    t = time.perf_counter()
    try:
        os.chdir(work_dir)
        with _quiet_and_keep_backend() as log:
            module = importlib.import_module("advanced_community_analysis")
            module.main()
    finally:
        os.chdir(cwd)
    results = json.loads((work_dir / "data" / "advanced_community_analysis_results.json").read_text(encoding="utf-8"))
    return {"results": results, "log": log.getvalue(), "figure": work_dir / "outputs" / "community_analysis_advanced.png",
            "runtime_s": time.perf_counter() - t}


def original_shortest_paths(G, pairs=None) -> List[Dict[str, object]]:
    """The 10 node pairs of `src/batch_shortest_path_runner.py`, solved with
    NetworkX on the original undirected graph instead of Neo4j (which is not
    available offline). Names are resolved as in the Neo4j import: the node
    id, or the id with a type prefix (Company_, Genre_, ...). Each result is
    formatted with the original `format_path`."""
    import networkx as nx

    runner = _import_runner()
    pairs = pairs or runner.NODE_PAIRS

    def resolve(name: str) -> Optional[str]:
        for candidate in (name, *(f"{p}_{name}" for p in ("Company", "Genre", "Occupation", "Instrument"))):
            if candidate in G:
                return candidate
        return None

    out = []
    for src, tgt in pairs:
        s, t = resolve(src), resolve(tgt)
        row = {"source": src, "target": tgt, "length": None, "path": None, "text": "_Không tìm thấy đường đi._"}
        if s and t and nx.has_path(G, s, t):
            path = nx.shortest_path(G, s, t)
            result = {
                "path_length": len(path) - 1,
                "nodes": [{"name": G.nodes[n].get("title", n), "labels": [G.nodes[n].get("label", "Entity")]} for n in path],
                "relationships": [{"type": G.edges[a, b].get("type", "RELATED")} for a, b in zip(path, path[1:])],
            }
            row.update(length=len(path) - 1, path=path, text=runner.format_path(result))
        out.append(row)
    return out


def recorded_shortest_paths(md_file: Path) -> Dict[tuple, Optional[int]]:
    """Path lengths in docs/batch_shortest_paths_results.md (Neo4j run, Dec 2025)."""
    import re

    lengths, current = {}, None
    for line in Path(md_file).read_text(encoding="utf-8").splitlines():
        m = re.match(r"## \d+\. `(.+)` → `(.+)`", line)
        if m:
            current = (m.group(1), m.group(2))
            lengths[current] = None
            continue
        m = re.search(r"Độ dài: \*\*(\d+)\*\*", line)
        if m and current:
            lengths[current] = int(m.group(1))
    return lengths


def _import_runner():
    """batch_shortest_path_runner imports the Neo4j driver at module level
    (through shortest_path_neo4j); only NODE_PAIRS and format_path are needed,
    so a stub is used when the driver is missing."""
    import sys
    import types

    try:
        return importlib.import_module("batch_shortest_path_runner")
    except ImportError:
        stub = types.ModuleType("shortest_path_neo4j")
        stub.ShortestPathFinder = None
        sys.modules.setdefault("shortest_path_neo4j", stub)
        sys.modules.pop("batch_shortest_path_runner", None)
        return importlib.import_module("batch_shortest_path_runner")
