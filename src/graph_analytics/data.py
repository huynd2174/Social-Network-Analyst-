"""Locate, load, validate and clean the knowledge graph."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx
import pandas as pd

GRAPH_FILE = "merged_kpop_data.json"
BENCHMARK_FILE = "kpop_eval_2000_multihop_max3hop.json"

# Node types that describe entities (attributes) rather than actors in the network.
ATTRIBUTE_TYPES = ("Genre", "Occupation", "Instrument")
CORE_TYPES = ("Artist", "Group", "Company", "Album", "Song")
PREFIX_RE = re.compile(r"^(Company|Genre|Occupation|Instrument)_")
PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")

# Allowed (source type, relation, target type) triples. Anything else is a
# schema violation produced by the extraction step.
SCHEMA = {
    ("Artist", "MEMBER_OF", "Group"),
    ("Artist", "SUBUNIT_OF", "Group"),
    ("Group", "SUBUNIT_OF", "Group"),
    ("Artist", "MANAGED_BY", "Company"),
    ("Group", "MANAGED_BY", "Company"),
    ("Artist", "SINGS", "Song"),
    ("Group", "SINGS", "Song"),
    ("Artist", "SINGS", "Album"),
    ("Group", "SINGS", "Album"),
    ("Artist", "RELEASED", "Album"),
    ("Group", "RELEASED", "Album"),
    ("Artist", "RELEASED", "Song"),
    ("Album", "CONTAINS", "Song"),
    ("Artist", "WROTE", "Song"),
    ("Artist", "PRODUCED_ALBUM", "Album"),
    ("Artist", "PRODUCED_SONG", "Song"),
    ("Artist", "IS_GENRE", "Genre"),
    ("Group", "IS_GENRE", "Genre"),
    ("Artist", "HAS_OCCUPATION", "Occupation"),
    ("Artist", "PLAYS", "Instrument"),
}


def display_name(node_id: str) -> str:
    """'Company_HYBE' -> 'HYBE'."""
    return PREFIX_RE.sub("", node_id)


def find_data_dir(start: Optional[Path] = None, required: Iterable[str] = (GRAPH_FILE,)) -> Path:
    """Find the folder holding the data files.

    Order: $KPOP_DATA_DIR, ./data and parents (local clone), then every folder
    under /kaggle/input (an attached Kaggle Dataset, at any depth).
    """
    required = tuple(required)

    def ok(folder: Path) -> bool:
        return all((folder / name).is_file() for name in required)

    env = os.environ.get("KPOP_DATA_DIR")
    if env and ok(Path(env)):
        return Path(env)
    here = (start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        for candidate in (folder / "data", folder):
            if ok(candidate):
                return candidate
    kaggle = Path("/kaggle/input")
    if kaggle.is_dir():
        for path in sorted(kaggle.rglob(required[0])):
            if ok(path.parent):
                return path.parent
    raise FileNotFoundError(
        f"Could not find {required} locally or under /kaggle/input. "
        "Set KPOP_DATA_DIR or attach the dataset (see docs/kaggle_guide.md)."
    )


def output_dir(name: str = "outputs") -> Path:
    """/kaggle/working/<name> on Kaggle, ./<name> elsewhere."""
    base = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    path = base / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_raw(data_dir: Path) -> Tuple[Dict[str, dict], List[dict]]:
    with open(Path(data_dir) / GRAPH_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return data["nodes"], data["edges"]


def load_benchmark(data_dir: Path) -> List[dict]:
    with open(Path(data_dir) / BENCHMARK_FILE, encoding="utf-8") as f:
        return json.load(f)["questions"]


def node_source(d: dict) -> str:
    """Where a node came from: its own crawled Wikipedia page, a Wikipedia link
    (companies), a group's member list in an infobox, or rule-based NER on
    article text (least reliable)."""
    if d.get("url") or d.get("infobox"):
        return "wikipedia_page"
    props = d.get("properties") or {}
    if props.get("url"):
        return "wikipedia_link"
    method = props.get("method", "")
    if method == "infobox_members":
        return "infobox_member"
    return "ner" if method else "unknown"


def quality_report(nodes: Dict[str, dict], edges: List[dict]) -> pd.DataFrame:
    """Count each data-quality issue in the raw graph."""
    labels = {n: d.get("label", "Unknown") for n, d in nodes.items()}
    keys = [(e["source"], e["type"], e["target"]) for e in edges]
    dangling = sum(1 for s, _, t in keys if s not in labels or t not in labels)
    triples = [(labels.get(s), r, labels.get(t)) for s, r, t in keys]
    degree = Counter([s for s, _, _ in keys] + [t for _, _, t in keys])
    rows = [
        ("Nodes", len(nodes)),
        ("Edges", len(edges)),
        ("Edges with a missing endpoint", dangling),
        ("Self-loops", sum(1 for s, _, t in keys if s == t)),
        ("Duplicate edges (same source, type, target)", len(keys) - len(set(keys))),
        ("Edges violating the schema", sum(1 for t in triples if t not in SCHEMA)),
        ("Isolated nodes (no edge)", sum(1 for n in nodes if degree[n] == 0)),
        ("Nodes with an infobox", sum(1 for d in nodes.values() if d.get("infobox"))),
    ]
    return pd.DataFrame(rows, columns=["check", "count"])


def schema_violations(nodes: Dict[str, dict], edges: List[dict]) -> pd.DataFrame:
    labels = {n: d.get("label", "Unknown") for n, d in nodes.items()}
    rows = []
    for e in edges:
        triple = (labels.get(e["source"]), e["type"], labels.get(e["target"]))
        if triple not in SCHEMA:
            rows.append({"source": e["source"], "relation": e["type"], "target": e["target"],
                         "source_type": triple[0], "target_type": triple[2]})
    return pd.DataFrame(rows)


def clean_edges(nodes: Dict[str, dict], edges: List[dict]) -> List[dict]:
    """Drop dangling edges, self-loops, duplicates and schema violations."""
    labels = {n: d.get("label") for n, d in nodes.items()}
    seen, kept = set(), []
    for e in edges:
        s, r, t = e["source"], e["type"], e["target"]
        if s not in labels or t not in labels or s == t:
            continue
        if (labels[s], r, labels[t]) not in SCHEMA or (s, r, t) in seen:
            continue
        seen.add((s, r, t))
        kept.append(e)
    return kept


def build_graph(nodes: Dict[str, dict], edges: List[dict], types: Optional[Iterable[str]] = None,
                directed: bool = False) -> nx.Graph:
    """Simple graph restricted to the given node types. Relation types are kept
    on the edge; parallel relations between the same pair are merged."""
    keep = set(types) if types else None
    G = nx.DiGraph() if directed else nx.Graph()
    for n, d in nodes.items():
        if keep is None or d.get("label") in keep:
            G.add_node(n, label=d.get("label", "Unknown"), name=display_name(n), source=node_source(d))
    for e in edges:
        s, t = e["source"], e["target"]
        if s in G and t in G:
            if G.has_edge(s, t):
                G[s][t]["relations"].add(e["type"])
            else:
                G.add_edge(s, t, relations={e["type"]})
    return G


def artist_projection(nodes: Dict[str, dict], edges: List[dict]) -> nx.Graph:
    """Artist-artist network: two artists are linked when they were members of
    the same group or are credited on the same song or album. Edge weight
    counts the shared groups and works."""
    labels = {n: d.get("label") for n, d in nodes.items()}
    shared: Dict[str, set] = {}
    for e in edges:
        if labels.get(e["source"]) != "Artist":
            continue
        if e["type"] in ("MEMBER_OF", "SUBUNIT_OF", "SINGS", "WROTE", "PRODUCED_SONG",
                         "PRODUCED_ALBUM", "RELEASED"):
            shared.setdefault(e["target"], set()).add(e["source"])
    G = nx.Graph()
    G.add_nodes_from((n for n, l in labels.items() if l == "Artist"), label="Artist")
    for hub, artists in shared.items():
        artists = sorted(artists)
        for i, a in enumerate(artists):
            for b in artists[i + 1:]:
                if G.has_edge(a, b):
                    G[a][b]["weight"] += 1
                else:
                    G.add_edge(a, b, weight=1, via=labels[hub])
    return G


def largest_component(G: nx.Graph) -> nx.Graph:
    comp = max(nx.connected_components(G), key=len)
    return G.subgraph(comp).copy()


# Parenthetical qualifiers that only restate the entity type, e.g.
# "Golden Child (Artist)" or "Highlight (nhóm nhạc Hàn Quốc)". Qualifiers that
# distinguish works ("Big Bang (album 2006)") are kept.
TYPE_QUALIFIER_RE = re.compile(
    r"\s*\((?:nhóm nhạc(?: hàn quốc| nữ| nam| nữ hàn quốc| nam hàn quốc)?|ca sĩ(?: hàn quốc)?|"
    r"artist|group|song|album|ep|bài hát|rapper)\)\s*$",
    re.IGNORECASE,
)


def resolution_key(node_id: str) -> str:
    name = TYPE_QUALIFIER_RE.sub("", display_name(node_id))
    return re.sub(r"\s+", " ", name).strip().casefold()


def resolve_entities(nodes: Dict[str, dict], edges: List[dict]):
    """Conservative entity resolution.

    1. Nodes with the same type and the same name once case and type-only
       qualifiers are ignored are merged ("4Minute" = "4minute",
       "Golden Child (Artist)" = "Golden Child").
    2. Rule-based NER created some Artist nodes that are really companies
       ("SM Entertainment"); an Artist whose name equals a Company's is merged
       into the Company.

    The node with the most edges is kept as the canonical id. Returns
    (nodes, edges, mapping) where mapping sends every merged id to its
    canonical id; edges are rewritten and de-duplicated.
    """
    degree = Counter([e["source"] for e in edges] + [e["target"] for e in edges])
    groups: Dict[Tuple[str, str], List[str]] = {}
    for n, d in nodes.items():
        groups.setdefault((d.get("label"), resolution_key(n)), []).append(n)
    mapping: Dict[str, str] = {}
    for members in groups.values():
        if len(members) > 1:
            keep = max(members, key=lambda n: (degree[n], -len(n)))
            for n in members:
                if n != keep:
                    mapping[n] = keep
    companies = {k: v for (label, k), v in groups.items() if label == "Company"}
    for (label, key), members in groups.items():
        if label == "Artist" and key in companies:
            target = max(companies[key], key=lambda n: degree[n])
            target = mapping.get(target, target)
            for n in members:
                mapping[n] = target
    new_nodes = {n: d for n, d in nodes.items() if n not in mapping}
    new_edges, seen = [], set()
    for e in edges:
        s, t = mapping.get(e["source"], e["source"]), mapping.get(e["target"], e["target"])
        key = (s, e["type"], t)
        if key in seen:
            continue
        seen.add(key)
        new_edges.append({**e, "source": s, "target": t})
    return new_nodes, new_edges, mapping


def prepare(data_dir: Path):
    """Raw graph -> entity resolution -> edge cleaning. Returns a dict with
    raw and clean versions so the notebook can report what changed."""
    raw_nodes, raw_edges = load_raw(data_dir)
    nodes, edges, mapping = resolve_entities(raw_nodes, raw_edges)
    edges = clean_edges(nodes, edges)
    return {"raw_nodes": raw_nodes, "raw_edges": raw_edges, "nodes": nodes,
            "edges": edges, "mapping": mapping}
