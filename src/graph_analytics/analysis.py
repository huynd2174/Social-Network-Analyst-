"""Network statistics, centrality, small-world tests and community detection."""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SEED = 42


# ---------------------------------------------------------------- statistics
def basic_stats(G: nx.Graph) -> Dict[str, float]:
    degrees = np.array([d for _, d in G.degree()])
    comps = [len(c) for c in nx.connected_components(G)]
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G),
        "mean_degree": float(degrees.mean()) if len(degrees) else 0.0,
        "median_degree": float(np.median(degrees)) if len(degrees) else 0.0,
        "max_degree": int(degrees.max()) if len(degrees) else 0,
        "components": len(comps),
        "largest_component_nodes": max(comps) if comps else 0,
        "largest_component_share": max(comps) / G.number_of_nodes() if comps else 0.0,
        "isolated_nodes": sum(1 for c in comps if c == 1),
        "avg_clustering": nx.average_clustering(G),
        "transitivity": nx.transitivity(G),
        "degree_assortativity": nx.degree_assortativity_coefficient(G) if G.number_of_edges() else float("nan"),
    }


def type_mixing(G: nx.Graph) -> pd.DataFrame:
    """Edge counts between node types (symmetric)."""
    counts = Counter()
    for u, v in G.edges():
        a, b = sorted((G.nodes[u]["label"], G.nodes[v]["label"]))
        counts[(a, b)] += 1
    labels = sorted({G.nodes[n]["label"] for n in G})
    m = pd.DataFrame(0, index=labels, columns=labels)
    for (a, b), c in counts.items():
        m.loc[a, b] += c
        if a != b:
            m.loc[b, a] += c
    return m


def path_stats(G: nx.Graph, sample: Optional[int] = None, seed: int = SEED) -> Dict[str, float]:
    """Average shortest path length and diameter on a connected graph.
    With `sample`, BFS runs from that many random sources (estimate)."""
    nodes = list(G)
    if sample and sample < len(nodes):
        rng = np.random.default_rng(seed)
        sources = rng.choice(nodes, size=sample, replace=False)
    else:
        sources = nodes
    total, count, ecc = 0, 0, 0
    for s in sources:
        lengths = nx.single_source_shortest_path_length(G, s)
        total += sum(lengths.values())
        count += len(lengths) - 1
        ecc = max(ecc, max(lengths.values()))
    return {"avg_path_length": total / count, "diameter_lower_bound" if sample else "diameter": ecc}


# ---------------------------------------------------------------- centrality
def centrality_table(G: nx.Graph, betweenness_k: Optional[int] = None, seed: int = SEED) -> pd.DataFrame:
    """Degree, betweenness, closeness, PageRank and eigenvector centrality.
    Closeness and eigenvector are computed per connected component by networkx;
    eigenvector uses the largest component (others get 0)."""
    timings = {}
    t = time.perf_counter(); deg = nx.degree_centrality(G); timings["degree"] = time.perf_counter() - t
    t = time.perf_counter()
    btw = nx.betweenness_centrality(G, k=betweenness_k, seed=seed if betweenness_k else None)
    timings["betweenness"] = time.perf_counter() - t
    t = time.perf_counter(); clo = nx.closeness_centrality(G); timings["closeness"] = time.perf_counter() - t
    t = time.perf_counter(); pr = nx.pagerank(G, alpha=0.85); timings["pagerank"] = time.perf_counter() - t
    t = time.perf_counter()
    lcc = G.subgraph(max(nx.connected_components(G), key=len))
    eig = nx.eigenvector_centrality_numpy(lcc)
    timings["eigenvector"] = time.perf_counter() - t
    df = pd.DataFrame({
        "node": list(G),
        "label": [G.nodes[n].get("label") for n in G],
        "degree": [G.degree(n) for n in G],
        "degree_centrality": [deg[n] for n in G],
        "betweenness": [btw[n] for n in G],
        "closeness": [clo[n] for n in G],
        "pagerank": [pr[n] for n in G],
        "eigenvector": [abs(eig.get(n, 0.0)) for n in G],
    }).set_index("node")
    df.attrs["timings_s"] = timings
    return df


def top_by(df: pd.DataFrame, metric: str, k: int = 10, label: Optional[str] = None) -> pd.DataFrame:
    sub = df if label is None else df[df["label"] == label]
    return sub.sort_values(metric, ascending=False).head(k)


def rank_correlation(df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    return df[list(metrics)].corr(method="spearman")


# ---------------------------------------------------------------- small world
def small_world_test(G: nx.Graph, n_random: int = 5, swaps_per_edge: int = 5,
                     path_sample: Optional[int] = 500, seed: int = SEED) -> pd.DataFrame:
    """Compare clustering and path length of a connected graph with two nulls:
    Erdős–Rényi G(n, m) and a degree-preserving rewiring (double edge swaps).
    sigma = (C / C_rand) / (L / L_rand); sigma > 1 suggests small-world structure."""
    rng = np.random.default_rng(seed)
    n, m = G.number_of_nodes(), G.number_of_edges()
    obs = {"C": nx.transitivity(G), "avg_clustering": nx.average_clustering(G),
           "L": path_stats(G, sample=path_sample, seed=seed)["avg_path_length"]}
    rows = [{"graph": "observed", **obs}]
    for name in ("erdos_renyi", "degree_preserving"):
        vals = []
        for i in range(n_random):
            s = int(rng.integers(1_000_000_000))
            if name == "erdos_renyi":
                R = nx.gnm_random_graph(n, m, seed=s)
            else:
                R = nx.Graph(G)
                nx.double_edge_swap(R, nswap=swaps_per_edge * m, max_tries=swaps_per_edge * m * 20, seed=s)
            R = R.subgraph(max(nx.connected_components(R), key=len)).copy()
            vals.append({"C": nx.transitivity(R), "avg_clustering": nx.average_clustering(R),
                         "L": path_stats(R, sample=path_sample, seed=seed)["avg_path_length"]})
        mean = pd.DataFrame(vals).mean().to_dict()
        rows.append({"graph": name, **mean})
    out = pd.DataFrame(rows).set_index("graph")
    for name in ("erdos_renyi", "degree_preserving"):
        out.loc[name, "sigma"] = (obs["C"] / out.loc[name, "C"]) / (obs["L"] / out.loc[name, "L"])
    return out


def degree_distribution(G: nx.Graph) -> pd.DataFrame:
    counts = Counter(d for _, d in G.degree())
    df = pd.DataFrame(sorted(counts.items()), columns=["degree", "nodes"])
    df["share"] = df["nodes"] / df["nodes"].sum()
    df["ccdf"] = 1 - df["share"].cumsum() + df["share"]
    return df


def powerlaw_vs_lognormal_hint(G: nx.Graph, k_min: int = 2) -> Dict[str, float]:
    """Discrete power-law MLE exponent for the tail (Clauset et al. approximation).
    A descriptive hint only, not a goodness-of-fit test."""
    k = np.array([d for _, d in G.degree() if d >= k_min], dtype=float)
    alpha = 1 + len(k) / np.sum(np.log(k / (k_min - 0.5)))
    return {"k_min": k_min, "tail_nodes": int(len(k)), "alpha_mle": float(alpha)}


# ---------------------------------------------------------------- communities
def partition_labels(communities: Sequence[set], nodes: Sequence) -> np.ndarray:
    index = {}
    for i, comm in enumerate(communities):
        for n in comm:
            index[n] = i
    return np.array([index[n] for n in nodes])


def detect_communities(G: nx.Graph, seed: int = SEED) -> Dict[str, List[set]]:
    """Louvain, label propagation (semi-synchronous, deterministic) and
    greedy modularity. Sorted by community size, largest first."""
    out = {}
    t = time.perf_counter()
    out["louvain"] = nx.community.louvain_communities(G, seed=seed, resolution=1.0)
    out["louvain"].sort(key=len, reverse=True)
    timings = {"louvain": time.perf_counter() - t}
    t = time.perf_counter()
    out["label_propagation"] = sorted(nx.community.label_propagation_communities(G), key=len, reverse=True)
    timings["label_propagation"] = time.perf_counter() - t
    t = time.perf_counter()
    out["greedy_modularity"] = sorted(nx.community.greedy_modularity_communities(G), key=len, reverse=True)
    timings["greedy_modularity"] = time.perf_counter() - t
    detect_communities.last_timings = timings
    return out


def compare_partitions(G: nx.Graph, partitions: Dict[str, List[set]], reference: str = "louvain") -> pd.DataFrame:
    nodes = list(G)
    ref = partition_labels(partitions[reference], nodes)
    timings = getattr(detect_communities, "last_timings", {})
    rows = []
    for name, comms in partitions.items():
        labels = partition_labels(comms, nodes)
        coverage, performance = nx.community.partition_quality(G, comms)
        sizes = [len(c) for c in comms]
        rows.append({
            "method": name,
            "communities": len(comms),
            "modularity": nx.community.modularity(G, comms),
            "coverage": coverage,
            "performance": performance,
            "largest": max(sizes),
            "singletons": sum(1 for s in sizes if s == 1),
            "share_in_top10": sum(sorted(sizes, reverse=True)[:10]) / len(nodes),
            f"NMI_vs_{reference}": normalized_mutual_info_score(ref, labels),
            f"ARI_vs_{reference}": adjusted_rand_score(ref, labels),
            "runtime_s": timings.get(name, float("nan")),
        })
    return pd.DataFrame(rows).set_index("method")


def louvain_stability(G: nx.Graph, seeds: Sequence[int] = range(10)) -> pd.DataFrame:
    """Modularity and agreement (ARI with the first run) across Louvain seeds."""
    nodes = list(G)
    runs = [nx.community.louvain_communities(G, seed=s) for s in seeds]
    base = partition_labels(runs[0], nodes)
    return pd.DataFrame({
        "seed": list(seeds),
        "communities": [len(r) for r in runs],
        "modularity": [nx.community.modularity(G, r) for r in runs],
        "ARI_vs_seed0": [adjusted_rand_score(base, partition_labels(r, nodes)) for r in runs],
    })


def resolution_sweep(G: nx.Graph, resolutions: Sequence[float] = (0.5, 1.0, 1.5, 2.0), seed: int = SEED) -> pd.DataFrame:
    rows = []
    for r in resolutions:
        comms = nx.community.louvain_communities(G, seed=seed, resolution=r)
        rows.append({"resolution": r, "communities": len(comms),
                     "modularity": nx.community.modularity(G, comms),
                     "largest": max(len(c) for c in comms)})
    return pd.DataFrame(rows)


def community_profile(G: nx.Graph, communities: Sequence[set], centrality: pd.DataFrame,
                      top: int = 10, name_fn=lambda n: n) -> pd.DataFrame:
    """Size, node-type mix and most central members of the largest communities."""
    rows = []
    for i, comm in enumerate(communities[:top]):
        labels = Counter(G.nodes[n]["label"] for n in comm)
        sub = centrality.loc[list(comm)].sort_values("pagerank", ascending=False)
        hubs = [name_fn(n) for n in sub.index[:3]]
        companies = [name_fn(n) for n in sub[sub["label"] == "Company"].index[:2]]
        groups = [name_fn(n) for n in sub[sub["label"] == "Group"].index[:3]]
        rows.append({"community": i, "size": len(comm),
                     "internal_density": nx.density(G.subgraph(comm)),
                     **{f"n_{k}": labels.get(k, 0) for k in ("Artist", "Group", "Company", "Song", "Album")},
                     "top_pagerank": ", ".join(hubs), "top_companies": ", ".join(companies),
                     "top_groups": ", ".join(groups)})
    return pd.DataFrame(rows).set_index("community")


def participation_coefficient(G: nx.Graph, communities: Sequence[set]) -> Dict[str, float]:
    """Guimerà–Amaral participation: 1 - sum_s (k_is / k_i)^2. Near 0 = all links
    inside one community; higher = the node bridges several communities."""
    member = {}
    for i, c in enumerate(communities):
        for n in c:
            member[n] = i
    out = {}
    for n in G:
        k = G.degree(n)
        if k == 0:
            out[n] = 0.0
            continue
        per = Counter(member[v] for v in G.neighbors(n))
        out[n] = 1 - sum((c / k) ** 2 for c in per.values())
    return out


def company_alignment(G: nx.Graph, communities: Sequence[set], company_of: Dict[str, str]) -> Dict[str, float]:
    """How well communities line up with management companies for groups and
    artists that have exactly one company. Returns NMI, ARI and purity."""
    member = {}
    for i, c in enumerate(communities):
        for n in c:
            member[n] = i
    nodes = [n for n in company_of if n in member]
    comm = [member[n] for n in nodes]
    comp = [company_of[n] for n in nodes]
    purity_hits = 0
    by_comm: Dict[int, Counter] = {}
    for c, k in zip(comm, comp):
        by_comm.setdefault(c, Counter())[k] += 1
    purity_hits = sum(cnt.most_common(1)[0][1] for cnt in by_comm.values())
    return {"nodes": len(nodes), "companies": len(set(comp)),
            "NMI": normalized_mutual_info_score(comp, comm),
            "ARI": adjusted_rand_score(comp, comm),
            "purity": purity_hits / len(nodes)}
