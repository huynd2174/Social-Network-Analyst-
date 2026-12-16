"""Consistent matplotlib styling and the figures used in the notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
OTHER = "#b3b3b3"
# Categorical slots, fixed order (validated palette from the dataviz guide).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TYPE_COLORS = {"Artist": SLOTS[0], "Group": SLOTS[1], "Company": SLOTS[2], "Song": SLOTS[3],
               "Album": SLOTS[4], "Genre": OTHER, "Occupation": "#8c8c8c", "Instrument": "#5f5f5f"}
SEQ_CMAP = "Blues"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": TEXT, "axes.edgecolor": MUTED, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def save(fig, out_dir: Optional[Path], name: str) -> None:
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.png")


def hbar(ax, labels: Sequence[str], values: Sequence[float], colors=None, fmt: str = "{:,.0f}",
         title: str = "", xlabel: str = "") -> None:
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors or SLOTS[0], height=0.7, edgecolor="white", linewidth=1)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    vmax = max(values) if len(values) else 1
    for yi, v in zip(y, values):
        ax.text(v + vmax * 0.01, yi, fmt.format(v), va="center", fontsize=8, color=MUTED)
    ax.set_xlim(0, vmax * 1.15)
    ax.set_title(title)
    ax.set_xlabel(xlabel)


def type_legend(ax, labels: Sequence[str], loc="lower right") -> None:
    handles = [plt.Line2D([], [], marker="s", ls="", color=TYPE_COLORS[l], markersize=8, label=l) for l in labels]
    ax.legend(handles=handles, loc=loc, fontsize=8)


def draw_communities(G: nx.Graph, communities: Sequence[set], size_by: Dict[str, float],
                     label_nodes: Sequence[str], name_fn=lambda n: n, top: int = 8,
                     seed: int = 42, ax=None, title: str = ""):
    """Spring layout; the `top` largest communities get the categorical slots,
    all others are grey."""
    ax = ax or plt.gca()
    member = {}
    for i, c in enumerate(communities):
        for n in c:
            member[n] = i
    pos = nx.spring_layout(G, seed=seed, k=1.2 / np.sqrt(G.number_of_nodes()), iterations=80)
    colors = [SLOTS[member[n]] if member[n] < top else OTHER for n in G]
    s = np.array([size_by.get(n, 0) for n in G])
    sizes = 6 + 600 * (s / s.max())
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15, width=0.4, edge_color=MUTED)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=sizes, linewidths=0.4, edgecolors="white")
    for n in label_nodes:
        x, y = pos[n]
        ax.text(x, y, name_fn(n), fontsize=7.5, ha="center", va="bottom", color=TEXT,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    ax.set_axis_off()
    ax.set_title(title)
    return pos


def plotly_subgraph(G: nx.Graph, nodes: Sequence[str], size_by: Dict[str, float], name_fn=lambda n: n,
                    seed: int = 42, title: str = ""):
    """Interactive network (hover shows name, type and PageRank). Returns a
    plotly Figure, or None when plotly is not installed."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    H = G.subgraph(nodes)
    pos = nx.spring_layout(H, seed=seed)
    ex, ey = [], []
    for u, v in H.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.6, color=OTHER), hoverinfo="skip",
                             showlegend=False))
    s_max = max(size_by.get(n, 0) for n in H) or 1
    for label in sorted({H.nodes[n]["label"] for n in H}):
        ns = [n for n in H if H.nodes[n]["label"] == label]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers", name=label,
            marker=dict(size=[8 + 30 * size_by.get(n, 0) / s_max for n in ns], color=TYPE_COLORS.get(label, OTHER),
                        line=dict(width=1, color="white")),
            text=[f"{name_fn(n)}<br>{label}<br>PageRank {size_by.get(n, 0):.4f}<br>degree {H.degree(n)}" for n in ns],
            hoverinfo="text"))
    fig.update_layout(title=title, template="simple_white", height=650,
                      xaxis=dict(visible=False), yaxis=dict(visible=False), legend=dict(orientation="h"))
    return fig
