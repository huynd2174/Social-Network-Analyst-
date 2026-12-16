"""Entity retrieval over the knowledge graph and its evaluation.

Task: given a benchmark question, rank graph entities so that the entities the
answer depends on (the question's `entities` field) come first. Part of that
evidence is never named in the question (for example the real company behind a
false "X belongs to company Y" statement), so it can only be found by
following relations: this is where graph retrieval should help.

Retrievers
- BM25 over an entity document (name, type, infobox, optionally relation sentences)
- TF-IDF on character n-grams (robust to spelling and diacritics variants)
- Dense LSA: TF-IDF -> truncated SVD vectors, cosine similarity
- Graph: dictionary entity linking + personalized PageRank from linked seeds
- Hybrid: reciprocal rank fusion (RRF) of any of the above
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import ATTRIBUTE_TYPES, PAREN_RE, PREFIX_RE, TYPE_QUALIFIER_RE, display_name

QUERY_PREFIX_RE = re.compile(r"(?<!\w)(Company|Genre|Occupation|Instrument)_")
TOKEN_PATTERN = r"(?u)\b\w+\b"
RELATION_PHRASE = {
    "MEMBER_OF": "là thành viên của", "SUBUNIT_OF": "là nhóm nhỏ của", "MANAGED_BY": "trực thuộc công ty",
    "SINGS": "trình bày", "RELEASED": "phát hành", "CONTAINS": "gồm bài hát", "WROTE": "sáng tác",
    "PRODUCED_ALBUM": "sản xuất album", "PRODUCED_SONG": "sản xuất bài hát", "IS_GENRE": "thuộc thể loại",
    "HAS_OCCUPATION": "có nghề nghiệp", "PLAYS": "chơi nhạc cụ",
}


def normalize_query(text: str) -> str:
    """The generator wrote some companies as 'Company_X'; drop the prefix."""
    return QUERY_PREFIX_RE.sub("", text)


def is_dev(question_id: str) -> bool:
    """Same stable split as src/run_benchmark.py."""
    return int(hashlib.md5(question_id.encode()).hexdigest(), 16) % 2 == 0


# ---------------------------------------------------------------- documents
def entity_documents(nodes: Dict[str, dict], edges: List[dict], with_relations: bool = True,
                     max_infobox_chars: int = 600) -> Dict[str, str]:
    rel = defaultdict(list)
    if with_relations:
        for e in edges:
            s, t = display_name(e["source"]), display_name(e["target"])
            sentence = f"{s} {RELATION_PHRASE.get(e['type'], e['type'])} {t}."
            rel[e["source"]].append(sentence)
            rel[e["target"]].append(sentence)
    docs = {}
    for n, d in nodes.items():
        parts = [display_name(n), d.get("label", "")]
        info = d.get("infobox") or {}
        text = " ".join(f"{k}: {v}." for k, v in info.items() if isinstance(v, str))
        parts.append(text[:max_infobox_chars])
        parts.extend(rel.get(n, []))
        docs[n] = " ".join(p for p in parts if p)
    return docs


# ---------------------------------------------------------------- retrievers
class Retriever:
    name = "base"

    def scores(self, query: str) -> np.ndarray:  # one score per entity in self.ids
        raise NotImplementedError

    def search(self, query: str, k: int = 10) -> List[str]:
        s = self.scores(query)
        k = min(k, len(s))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [self.ids[i] for i in top if s[i] > 0]


class BM25Retriever(Retriever):
    """Okapi BM25 on a sparse term matrix (k1=1.5, b=0.75)."""

    def __init__(self, docs: Dict[str, str], k1: float = 1.5, b: float = 0.75, name: str = "BM25"):
        self.name = name
        self.ids = list(docs)
        self.vec = CountVectorizer(token_pattern=TOKEN_PATTERN, lowercase=True)
        tf = self.vec.fit_transform([docs[i] for i in self.ids]).tocsc().astype(np.float32)
        n_docs = tf.shape[0]
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        denom_norm = k1 * (1 - b + b * dl / dl.mean())
        tf = tf.tocoo()
        data = tf.data * (k1 + 1) / (tf.data + denom_norm[tf.row])
        self.weights = sp.csr_matrix((data, (tf.row, tf.col)), shape=tf.shape).tocsc()

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        terms = q.indices
        if len(terms) == 0:
            return np.zeros(len(self.ids), dtype=np.float32)
        return np.asarray(self.weights[:, terms] @ self.idf[terms]).ravel()


class TfidfRetriever(Retriever):
    def __init__(self, docs: Dict[str, str], analyzer: str = "char_wb", ngram_range=(3, 5),
                 name: str = "TF-IDF char 3-5"):
        self.name = name
        self.ids = list(docs)
        self.vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, sublinear_tf=True,
                                   min_df=2, lowercase=True,
                                   token_pattern=TOKEN_PATTERN if analyzer == "word" else None)
        self.matrix = self.vec.fit_transform([docs[i] for i in self.ids])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray((self.matrix @ self.vec.transform([query]).T).todense()).ravel()


class LSARetriever(Retriever):
    """Dense vectors from TF-IDF (word 1-2 grams) + truncated SVD. Offline and
    deterministic; a stand-in for neural sentence embeddings."""

    def __init__(self, docs: Dict[str, str], dim: int = 256, seed: int = 42, name: str = "Dense LSA-256"):
        self.name = name
        self.ids = list(docs)
        self.vec = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        X = self.vec.fit_transform([docs[i] for i in self.ids])
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)
        self.emb = normalize(self.svd.fit_transform(X)).astype(np.float32)

    def scores(self, query: str) -> np.ndarray:
        q = normalize(self.svd.transform(self.vec.transform([query]))).astype(np.float32)
        return np.clip(self.emb @ q.ravel(), 0, None)


class EntityLinker:
    """Longest-match dictionary linker. Aliases: the display name, the name
    without a type qualifier and the name without any parenthetical. Aliases of
    3 characters or fewer must match case-sensitively ("V", "IU")."""

    def __init__(self, G: nx.Graph, min_len: int = 2):
        alias_to = defaultdict(set)
        for n in G:
            name = display_name(n)
            for alias in {name, TYPE_QUALIFIER_RE.sub("", name), PAREN_RE.sub("", name)}:
                alias = alias.strip()
                if len(alias) >= min_len:
                    alias_to[alias].add(n)
        degree = dict(G.degree())
        self.alias_to = {a: sorted(ns, key=lambda n: -degree.get(n, 0)) for a, ns in alias_to.items()}
        long_ = sorted((a for a in self.alias_to if len(a) > 3), key=len, reverse=True)
        short = sorted((a for a in self.alias_to if len(a) <= 3), key=len, reverse=True)
        self.long_re = self._compile(long_, re.IGNORECASE)
        self.short_re = self._compile(short, 0)
        self.lower = defaultdict(list)
        for a in long_:
            self.lower[a.casefold()].append(a)

    @staticmethod
    def _compile(aliases, flags):
        if not aliases:
            return None
        return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, aliases)) + r")(?!\w)", flags)

    def link(self, text: str) -> List[str]:
        """Entities mentioned in the text, ordered by position. Overlapping
        matches keep the longest span."""
        spans = []
        for m in (self.long_re.finditer(text) if self.long_re else ()):
            for alias in self.lower[m.group(0).casefold()]:
                spans.append((m.start(), m.end(), alias))
        for m in (self.short_re.finditer(text) if self.short_re else ()):
            spans.append((m.start(), m.end(), m.group(0)))
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        out, last_end = [], -1
        for start, end, alias in spans:
            if start < last_end:
                continue
            last_end = end
            for n in self.alias_to[alias]:
                if n not in out:
                    out.append(n)
        return out


class GraphRetriever(Retriever):
    """Entity linking + personalized PageRank (PPR).

    Linked entities are the seeds; PPR spreads their mass over the graph so the
    neighbours they are connected to (members, groups, companies) rank next.
    Attribute hubs (genres, occupations, instruments) are excluded from the
    propagation graph because they connect unrelated artists."""

    def __init__(self, G: nx.Graph, alpha: float = 0.5, name: str = "Graph (linking + PPR)",
                 max_iter: int = 30, relation_weights: Optional[Dict[str, float]] = None):
        """relation_weights: optional weight per relation type (default 1). An
        edge carrying several relations takes the largest weight. Higher
        weights make the random walk prefer those relations."""
        self.name = name
        self.alpha = alpha
        self.max_iter = max_iter
        self.relation_weights = dict(relation_weights or {})
        self.ids = list(G)
        self.index = {n: i for i, n in enumerate(self.ids)}
        self.linker = EntityLinker(G)
        prop = [n for n in self.ids if G.nodes[n].get("label") not in ATTRIBUTE_TYPES]
        if self.relation_weights:
            W = nx.Graph()
            W.add_nodes_from(self.ids)
            for u, v, d in G.edges(data=True):
                rels = d.get("relations") or {None}
                W.add_edge(u, v, w=max(self.relation_weights.get(r, 1.0) for r in rels))
            A = nx.to_scipy_sparse_array(W, nodelist=self.ids, weight="w", format="csr").astype(np.float64)
        else:
            A = nx.to_scipy_sparse_array(G, nodelist=self.ids, weight=None, format="csr").astype(np.float64)
        mask = np.zeros(len(self.ids)); mask[[self.index[n] for n in prop]] = 1
        A = sp.diags(mask) @ A @ sp.diags(mask)
        deg = np.asarray(A.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        self.P = (sp.diags(inv) @ A).T.tocsr()  # column-stochastic transition
        self.dangling = deg == 0

    def ppr(self, seeds: Sequence[str]) -> np.ndarray:
        p = np.zeros(len(self.ids))
        idx = [self.index[s] for s in seeds]
        p[idx] = 1.0 / len(idx)
        x = p.copy()
        for _ in range(self.max_iter):
            leaked = x[self.dangling].sum()
            x = self.alpha * (self.P @ x + leaked * p) + (1 - self.alpha) * p
        return x

    def scores(self, query: str) -> np.ndarray:
        seeds = self.linker.link(query)
        if not seeds:
            return np.zeros(len(self.ids))
        s = self.ppr(seeds)
        s[[self.index[n] for n in seeds]] += 1.0  # linked entities first
        return s


class CascadeRetriever(Retriever):
    """Graph first, text as a fallback: take the primary ranking, then fill the
    remaining slots with the fallback ranking. Unlike RRF, the fallback can
    never push a primary result down."""

    def __init__(self, primary: Retriever, fallback: Retriever, name: Optional[str] = None):
        self.primary, self.fallback = primary, fallback
        self.ids = primary.ids
        self.name = name or f"Cascade ({primary.name} -> {fallback.name})"

    def search(self, query: str, k: int = 10) -> List[str]:
        out = self.primary.search(query, k)
        if len(out) < k:
            for n in self.fallback.search(query, k):
                if n not in out:
                    out.append(n)
                if len(out) >= k:
                    break
        return out

    def scores(self, query: str) -> np.ndarray:
        raise NotImplementedError


class RRFRetriever(Retriever):
    """Reciprocal rank fusion: score(d) = sum_r 1 / (k + rank_r(d))."""

    def __init__(self, retrievers: Sequence[Retriever], k: int = 60, depth: int = 100, name: Optional[str] = None):
        self.retrievers = list(retrievers)
        self.k, self.depth = k, depth
        self.ids = self.retrievers[0].ids
        self.index = {n: i for i, n in enumerate(self.ids)}
        self.name = name or "RRF(" + " + ".join(r.name for r in self.retrievers) + ")"

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.ids))
        for r in self.retrievers:
            for rank, n in enumerate(r.search(query, self.depth), start=1):
                s[self.index[n]] += 1.0 / (self.k + rank)
        return s


# ---------------------------------------------------------------- evaluation
def query_metrics(ranked: List[str], gold: set, ks: Sequence[int]) -> Dict[str, float]:
    out = {}
    first = next((i for i, n in enumerate(ranked, 1) if n in gold), None)
    out["MRR"] = 1.0 / first if first else 0.0
    for k in ks:
        top = ranked[:k]
        hits = sum(1 for n in top if n in gold)
        out[f"Recall@{k}"] = hits / len(gold)
        out[f"Precision@{k}"] = hits / k
        dcg = sum(1.0 / math.log2(i + 1) for i, n in enumerate(top, 1) if n in gold)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
        out[f"NDCG@{k}"] = dcg / idcg
        out[f"AllEvidence@{k}"] = float(gold.issubset(top))
    return out


def evaluate(retrievers: Sequence[Retriever], questions: List[dict], mapping: Dict[str, str],
             ks: Sequence[int] = (1, 3, 5, 10), valid_ids: Optional[set] = None) -> pd.DataFrame:
    """One row per (retriever, question) with metrics, latency and metadata."""
    rows = []
    for r in retrievers:
        for q in questions:
            gold = {mapping.get(e, e) for e in q["entities"]}
            if valid_ids is not None:
                gold &= valid_ids
            if not gold:
                continue
            text = normalize_query(q["question"])
            t = time.perf_counter()
            ranked = r.search(text, max(ks))
            ms = (time.perf_counter() - t) * 1000
            named = {g for g in gold if display_name(g).casefold() in text.casefold()
                     or PAREN_RE.sub("", display_name(g)).casefold() in text.casefold()}
            hidden = gold - named
            row = {"retriever": r.name, "id": q["id"], "split": "dev" if is_dev(q["id"]) else "held_out",
                   "hops": q["hops"], "category": q["category"], "latency_ms": ms,
                   "n_gold": len(gold), "n_hidden": len(hidden),
                   "hidden_recall@10": (sum(1 for g in hidden if g in ranked[:10]) / len(hidden)) if hidden else np.nan,
                   **query_metrics(ranked, gold, ks)}
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, split: str = "held_out", ks: Sequence[int] = (1, 3, 5, 10)) -> pd.DataFrame:
    sub = results[results["split"] == split] if split else results
    cols = ["MRR"] + [f"{m}@{k}" for m in ("Recall", "Precision", "NDCG") for k in ks] + \
           [f"AllEvidence@{k}" for k in ks] + ["hidden_recall@10"]
    agg = sub.groupby("retriever", sort=False)[cols].mean()
    lat = sub.groupby("retriever", sort=False)["latency_ms"]
    agg["latency_ms_median"] = lat.median()
    agg["latency_ms_p95"] = lat.quantile(0.95)
    agg["queries"] = sub.groupby("retriever", sort=False).size()
    return agg


def bootstrap_ci(results: pd.DataFrame, metric: str, a: str, b: str, split: str = "held_out",
                 n: int = 2000, seed: int = 42) -> Dict[str, float]:
    """Paired bootstrap of mean(metric_a - metric_b) over the same questions."""
    sub = results[results["split"] == split]
    pa = sub[sub["retriever"] == a].set_index("id")[metric]
    pb = sub[sub["retriever"] == b].set_index("id")[metric]
    diff = (pa - pb.reindex(pa.index)).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return {"mean_diff": float(diff.mean()), "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)), "n": int(len(diff))}


# ---------------------------------------------------------------- explanations
def evidence_path(G: nx.Graph, edges: List[dict], source: str, target: str, max_hops: int = 4,
                  skip_types: Sequence[str] = ATTRIBUTE_TYPES) -> Dict[str, object]:
    """Shortest path between two entities with the original directed facts
    that support each hop, so an answer can cite its evidence. Attribute hubs
    are skipped ("both are actors" is not a meaningful connection)."""
    facts = defaultdict(list)
    for e in edges:
        facts[frozenset((e["source"], e["target"]))].append((e["source"], e["type"], e["target"]))
    H = G.subgraph(n for n in G if G.nodes[n].get("label") not in skip_types or n in (source, target))
    if source not in H or target not in H:
        return {"found": False, "reason": "entity not in graph", "path": [], "facts": []}
    try:
        path = nx.shortest_path(H, source, target)
    except nx.NetworkXNoPath:
        return {"found": False, "reason": "no path", "path": [], "facts": []}
    if len(path) - 1 > max_hops:
        return {"found": False, "reason": f"shortest path longer than {max_hops} hops", "path": path, "facts": []}
    hops = [facts[frozenset((a, b))] for a, b in zip(path, path[1:])]
    return {"found": True, "path": path, "facts": hops}
