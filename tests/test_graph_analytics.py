"""Unit tests for src/graph_analytics plus checks on the shipped data."""

import math
import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graph_analytics import analysis as A  # noqa: E402
from graph_analytics import data as D  # noqa: E402
from graph_analytics import retrieval as R  # noqa: E402


def toy():
    nodes = {
        "BTS": {"label": "Group", "infobox": {"Hãng đĩa": "HYBE"}, "url": "u"},
        "Jungkook": {"label": "Artist"},
        "Jimin": {"label": "Artist"},
        "Company_HYBE": {"label": "Company"},
        "HYBE": {"label": "Artist", "properties": {"method": "rule-based"}},  # NER mistake
        "4Minute": {"label": "Group"},
        "4minute": {"label": "Group"},
        "Big Bang (album 2006)": {"label": "Album"},
        "Big Bang (album 2011)": {"label": "Album"},
        "Genre_K-pop": {"label": "Genre"},
    }
    edges = [
        {"source": "Jungkook", "target": "BTS", "type": "MEMBER_OF"},
        {"source": "Jimin", "target": "BTS", "type": "MEMBER_OF"},
        {"source": "Jimin", "target": "BTS", "type": "MEMBER_OF"},  # duplicate
        {"source": "BTS", "target": "Company_HYBE", "type": "MANAGED_BY"},
        {"source": "Jungkook", "target": "HYBE", "type": "MANAGED_BY"},  # Artist->Artist after NER error
        {"source": "Jimin", "target": "Jungkook", "type": "MEMBER_OF"},  # schema violation
        {"source": "BTS", "target": "BTS", "type": "SUBUNIT_OF"},  # self-loop
        {"source": "BTS", "target": "Genre_K-pop", "type": "IS_GENRE"},
        {"source": "4minute", "target": "Genre_K-pop", "type": "IS_GENRE"},
    ]
    return nodes, edges


# ---------------------------------------------------------------- data
def test_display_name_strips_prefix():
    assert D.display_name("Company_HYBE") == "HYBE"
    assert D.display_name("BTS") == "BTS"


def test_quality_report_counts():
    nodes, edges = toy()
    q = dict(D.quality_report(nodes, edges).values)
    assert q["Self-loops"] == 1
    assert q["Duplicate edges (same source, type, target)"] == 1
    assert q["Isolated nodes (no edge)"] == 3  # 4Minute and both Big Bang albums


def test_resolution_merges_case_and_ner_company_but_not_distinct_albums():
    nodes, edges = toy()
    new_nodes, new_edges, mapping = D.resolve_entities(nodes, edges)
    assert mapping["4Minute"] == "4minute"  # keeps the node with more edges
    assert mapping["HYBE"] == "Company_HYBE"
    assert "Big Bang (album 2006)" in new_nodes and "Big Bang (album 2011)" in new_nodes
    assert {"source": "Jungkook", "target": "Company_HYBE", "type": "MANAGED_BY"} in new_edges


def test_clean_edges_removes_bad_edges():
    nodes, edges = toy()
    nodes, edges, _ = D.resolve_entities(nodes, edges)
    clean = D.clean_edges(nodes, edges)
    keys = {(e["source"], e["type"], e["target"]) for e in clean}
    assert ("Jimin", "MEMBER_OF", "Jungkook") not in keys
    assert ("BTS", "SUBUNIT_OF", "BTS") not in keys
    assert len(keys) == len(clean)


def test_artist_projection_links_bandmates():
    nodes, edges = toy()
    P = D.artist_projection(nodes, D.clean_edges(nodes, edges))
    assert P.has_edge("Jimin", "Jungkook") and P["Jimin"]["Jungkook"]["weight"] == 1


def test_node_source():
    assert D.node_source({"url": "x"}) == "wikipedia_page"
    assert D.node_source({"properties": {"url": "x"}}) == "wikipedia_link"
    assert D.node_source({"properties": {"method": "infobox_members"}}) == "infobox_member"
    assert D.node_source({"properties": {"method": "rule-based"}}) == "ner"


def test_find_data_dir_env(tmp_path, monkeypatch):
    (tmp_path / D.GRAPH_FILE).write_text("{}")
    monkeypatch.setenv("KPOP_DATA_DIR", str(tmp_path))
    assert D.find_data_dir() == tmp_path


# ---------------------------------------------------------------- analysis
def test_small_world_detects_watts_strogatz():
    G = nx.connected_watts_strogatz_graph(300, 8, 0.05, seed=1)
    sw = A.small_world_test(G, n_random=2, path_sample=None, seed=1)
    assert sw.loc["erdos_renyi", "sigma"] > 3


def test_company_alignment_perfect_and_partition_labels():
    G = nx.Graph()
    comms = [{"a", "b"}, {"c", "d"}]
    G.add_nodes_from("abcd")
    res = A.company_alignment(G, comms, {"a": "X", "b": "X", "c": "Y", "d": "Y"})
    assert res["ARI"] == pytest.approx(1.0) and res["purity"] == 1.0
    assert list(A.partition_labels(comms, ["a", "c"])) == [0, 1]


def test_participation_coefficient():
    G = nx.Graph([("hub", "a"), ("hub", "b"), ("a", "b")])
    p = A.participation_coefficient(G, [{"hub", "a"}, {"b"}])
    assert p["hub"] == pytest.approx(0.5)


def test_louvain_on_two_cliques():
    G = nx.disjoint_union(nx.complete_graph(6), nx.complete_graph(6))
    G.add_edge(0, 6)
    parts = A.detect_communities(G)
    assert len(parts["louvain"]) == 2
    table = A.compare_partitions(G, parts)
    assert table.loc["louvain", "modularity"] > 0.4


# ---------------------------------------------------------------- retrieval
def test_query_metrics_by_hand():
    m = R.query_metrics(["x", "a", "y", "b"], {"a", "b"}, ks=(2, 4))
    assert m["MRR"] == 0.5
    assert m["Recall@2"] == 0.5 and m["Precision@2"] == 0.5
    assert m["AllEvidence@4"] == 1.0 and m["AllEvidence@2"] == 0.0
    idcg = 1 + 1 / math.log2(3)
    assert m["NDCG@4"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / idcg)


def test_bm25_prefers_matching_document():
    docs = {"a": "BTS là nhóm nhạc", "b": "TWICE là nhóm nhạc nữ", "c": "nhạc cụ guitar"}
    r = R.BM25Retriever(docs)
    assert r.search("TWICE", 3)[0] == "b"
    assert r.search("không có từ này", 3) == []


def test_linker_longest_match_and_case_sensitive_short_names():
    G = nx.Graph()
    G.add_nodes_from(["T-ara", "T-ara N4", "IU (ca sĩ)", "Company_HYBE"])
    linker = R.EntityLinker(G)
    assert linker.link("T-ara N4 thuộc công ty nào?") == ["T-ara N4"]
    assert linker.link("IU thuộc HYBE") == ["IU (ca sĩ)", "Company_HYBE"]
    assert linker.link("iu viết thường") == []


def test_graph_retriever_reaches_two_hop_company():
    nodes, edges = toy()
    nodes, edges, _ = D.resolve_entities(nodes, edges)
    G = D.build_graph(nodes, D.clean_edges(nodes, edges))
    g = R.GraphRetriever(G, alpha=0.9)
    top = g.search("Jimin thuộc công ty nào?", 4)
    assert top[0] == "Jimin" and "Company_HYBE" in top
    x = g.ppr(["Jimin"])
    assert x.sum() == pytest.approx(1.0, abs=1e-6)
    assert x[g.index["Genre_K-pop"]] == 0  # attribute hubs do not propagate


def test_relation_weights_shift_mass_to_company():
    nodes, edges = toy()
    nodes, edges, _ = D.resolve_entities(nodes, edges)
    G = D.build_graph(nodes, D.clean_edges(nodes, edges))
    plain = R.GraphRetriever(G, alpha=0.9)
    typed = R.GraphRetriever(G, alpha=0.9, relation_weights={"MEMBER_OF": 4, "MANAGED_BY": 4})
    c = plain.index["Company_HYBE"]
    x0, x1 = plain.ppr(["Jimin"]), typed.ppr(["Jimin"])
    assert x1.sum() == pytest.approx(1.0, abs=1e-6)
    assert x1[c] >= x0[c]


def test_cascade_keeps_primary_order_and_fills_from_fallback():
    class Fixed(R.Retriever):
        def __init__(self, out, name):
            self.out, self.name, self.ids = out, name, ["a", "b", "c", "d"]

        def search(self, query, k=10):
            return self.out[:k]

    cas = R.CascadeRetriever(Fixed(["b"], "p"), Fixed(["b", "a", "d"], "f"))
    assert cas.search("q", 3) == ["b", "a", "d"]
    assert R.CascadeRetriever(Fixed(["c", "b", "a"], "p"), Fixed(["d"], "f")).search("q", 2) == ["c", "b"]


def test_rrf_combines_rankings():
    docs = {"a": "alpha", "b": "beta", "c": "alpha beta"}
    r1, r2 = R.BM25Retriever(docs, name="r1"), R.TfidfRetriever(docs, analyzer="word", ngram_range=(1, 1), name="r2")
    fused = R.RRFRetriever([r1, r2])
    assert set(fused.search("alpha beta", 3)) <= set(docs)


def test_split_matches_benchmark_script():
    # Same md5 rule as src/run_benchmark.py
    import hashlib
    qid = "Q00001"
    assert R.is_dev(qid) == (int(hashlib.md5(qid.encode()).hexdigest(), 16) % 2 == 0)


# ---------------------------------------------------------------- shipped data
@pytest.fixture(scope="module")
def prepared():
    return D.prepare(D.find_data_dir(ROOT))


def test_real_data_quality_numbers(prepared):
    q = dict(D.quality_report(prepared["raw_nodes"], prepared["raw_edges"]).values)
    assert q["Nodes"] == 4735 and q["Edges"] == 6107
    assert q["Edges violating the schema"] == 68
    assert q["Isolated nodes (no edge)"] == 1920


def test_real_data_clean_graph_is_valid(prepared):
    nodes, edges = prepared["nodes"], prepared["edges"]
    assert all(e["source"] in nodes and e["target"] in nodes for e in edges)
    assert all(e["source"] != e["target"] for e in edges)
    assert D.schema_violations(nodes, edges).empty
    assert all(v in nodes for v in prepared["mapping"].values())


def test_every_benchmark_entity_exists_after_resolution(prepared):
    questions = D.load_benchmark(D.find_data_dir(ROOT))
    mapping, nodes = prepared["mapping"], prepared["nodes"]
    missing = [e for q in questions for e in q["entities"] if mapping.get(e, e) not in nodes]
    assert missing == []
    dev = sum(R.is_dev(q["id"]) for q in questions)
    assert (dev, len(questions) - dev) == (1078, 1121)


def test_evidence_path_cites_directed_facts():
    nodes, edges = toy()
    nodes, edges, _ = D.resolve_entities(nodes, edges)
    edges = D.clean_edges(nodes, edges)
    G = D.build_graph(nodes, edges)
    ev = R.evidence_path(G, edges, "Jimin", "Company_HYBE")
    assert ev["found"] and ev["path"] == ["Jimin", "BTS", "Company_HYBE"]
    assert ev["facts"][0] == [("Jimin", "MEMBER_OF", "BTS")]
    assert not R.evidence_path(G, edges, "Jimin", "nobody")["found"]


def test_original_graphrag_runs_and_maps_ids(prepared):
    """The original 2025 retriever runs unchanged (keyword mode) and its ids map to the merged graph."""
    from graph_analytics import original as O
    data_dir = D.find_data_dir(ROOT)
    r = O.OriginalGraphRAGRetriever(data_dir, prepared["nodes"].keys(), prepared["mapping"])
    top = r.search("Jisung có phải trực thuộc Fantagio qua nhóm NCT Dream không, đúng hay sai?", 10)
    assert "NCT Dream" in top and "Company_Fantagio" in top
    assert all(t in prepared["nodes"] for t in top)
    # (G)I-dle pattern used to crash re.findall with tuple results
    assert isinstance(r.search("TXT và IVE cùng công ty không?", 5), list)


def test_strict_entity_matching_drops_false_seeds(prepared):
    """The original rule matched the word "nhóm" inside "10cm (nhóm nhạc)";
    strict matching only accepts whole entity names."""
    from graph_analytics import original as O
    data_dir = D.find_data_dir(ROOT)
    q = "Eunhyuk có phải trực thuộc SM Entertainment qua nhóm Super Junior-M không, đúng hay sai?"
    orig = O.OriginalGraphRAGRetriever(data_dir, prepared["nodes"].keys(), prepared["mapping"])
    strict = O.OriginalGraphRAGRetriever(data_dir, prepared["nodes"].keys(), prepared["mapping"],
                                         entity_matching="strict")
    names = lambda r: {e["text"] for e in r.rag.extract_entities(q)}
    assert "10cm (nhóm nhạc)" in names(orig)
    found = names(strict)
    assert "10cm (nhóm nhạc)" not in found
    assert {"Eunhyuk", "Super Junior-M", "SM Entertainment"} <= found
    with pytest.raises(ValueError):
        O.OriginalGraphRAGRetriever(data_dir, prepared["nodes"].keys(), prepared["mapping"], entity_matching="fuzzy")


def test_original_shortest_paths_match_recorded_neo4j_run():
    """The 10 pairs of batch_shortest_path_runner, solved offline, mostly
    reproduce the path lengths Neo4j returned in Dec 2025."""
    from graph_analytics import original as O
    G = O.run_original_analysis(D.find_data_dir(ROOT))["graph"]
    paths = O.original_shortest_paths(G)
    recorded = O.recorded_shortest_paths(ROOT / "docs" / "batch_shortest_paths_results.md")
    assert len(paths) == len(recorded) == 10
    same = sum(recorded[(p["source"], p["target"])] == p["length"] for p in paths)
    assert same >= 8
    assert all(p["length"] is None or p["length"] <= recorded[(p["source"], p["target"])] for p in paths)
    assert "Độ dài" in paths[0]["text"]
