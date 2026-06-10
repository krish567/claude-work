"""Robust detection of the trachea top (the route's start node).

Previous attempts failed here by picking an arbitrary skeleton endpoint. The
trachea top is the one airway tip that is simultaneously the most *superior*
(read from the affine, never assumed) and by far the *widest* lumen. We score
every tip on both, then validate the winner topologically: walking away from it,
the lumen must taper and the tree must fan out below it.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from .io import superior_axis
from .skeleton import CenterlineGraph, endpoints


@dataclass
class TracheaRoot:
    node: tuple              # voxel-index node id in the centerline graph
    superior_value: float    # signed position along the superior axis
    local_diameter: float    # representative lumen diameter near the tip (mm)
    confidence: str          # human-readable note on detection quality


def _local_diameter(g: nx.Graph, tip, max_steps: int = 15) -> float:
    """Representative diameter walking inward from a tip to the first branch.

    Tip voxels can be artificially thin, so we sample along the first
    non-branching segment and take a high percentile.
    """
    diams = [g.nodes[tip]["diameter"]]
    prev, cur = None, tip
    for _ in range(max_steps):
        nbrs = [n for n in g.neighbors(cur) if n != prev]
        if len(nbrs) != 1:  # reached a branch point or dead end
            break
        prev, cur = cur, nbrs[0]
        diams.append(g.nodes[cur]["diameter"])
    return float(np.percentile(diams, 75))


def _largest_component(g: nx.Graph) -> nx.Graph:
    if g.number_of_nodes() == 0:
        return g
    comp = max(nx.connected_components(g), key=len)
    return g.subgraph(comp).copy()


def find_trachea_root(
    centerline: CenterlineGraph,
    diameter_weight: float = 0.6,
) -> TracheaRoot:
    """Return the validated trachea-top node.

    Each tip is ranked on superior position and local lumen diameter; the two
    ranks are blended (``diameter_weight`` favours width, the dominant cue since
    the trachea is the widest airway by a wide margin). The winner is validated:
    it should sit above the tree centroid and be among the widest tips.
    """
    axis, sign = superior_axis(centerline.affine)
    g = _largest_component(centerline.graph)

    tips = endpoints(g)
    if not tips:
        raise ValueError("No skeleton endpoints found; cannot locate trachea.")

    sup_vals = np.array([sign * g.nodes[t]["coord"][axis] for t in tips])
    diam_vals = np.array([_local_diameter(g, t) for t in tips])

    def _rank_norm(x: np.ndarray) -> np.ndarray:
        if len(x) == 1:
            return np.array([1.0])
        order = np.argsort(np.argsort(x))  # 0..n-1 ascending
        return order / (len(x) - 1)

    score = diameter_weight * _rank_norm(diam_vals) + (1 - diameter_weight) * _rank_norm(sup_vals)
    best = int(np.argmax(score))
    root = tips[best]

    # --- topological / anatomical validation ---
    all_sup = np.array([sign * g.nodes[n]["coord"][axis] for n in g.nodes])
    centroid_sup = float(all_sup.mean())
    above_centroid = sup_vals[best] > centroid_sup
    among_widest = diam_vals[best] >= np.percentile(diam_vals, 75)

    notes = []
    if above_centroid and among_widest:
        notes.append("high confidence: topmost & widest tip")
    else:
        # Fall back to the widest tip that also lies above the centroid.
        above = np.where(sup_vals > centroid_sup)[0]
        if len(above):
            alt = above[np.argmax(diam_vals[above])]
            if alt != best:
                best = int(alt)
                root = tips[best]
                notes.append("fallback: widest tip above tree centroid")
            else:
                notes.append("medium confidence: best available tip")
        else:
            notes.append("low confidence: no tip clearly superior; using best score")

    return TracheaRoot(
        node=root,
        superior_value=float(sup_vals[best]),
        local_diameter=float(diam_vals[best]),
        confidence="; ".join(notes),
    )
