"""Centerline extraction and graph construction.

The airway segmentation is thinned to a one-voxel-wide skeleton. Lumen diameter
is recovered from the Euclidean distance transform of the *solid* airway mask
sampled at each skeleton voxel. A voxel-level graph (26-connectivity, physical
edge weights) powers the geodesic search; a branch-level summary supports
node/bifurcation counting and root validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


@dataclass
class CenterlineGraph:
    """Voxel-level centerline graph with geometry baked in.

    Nodes are ``(i, j, k)`` voxel-index tuples. Each node carries ``coord`` (the
    voxel index as a float array) and ``diameter`` (lumen diameter in mm). Each
    edge carries ``length`` (physical distance in mm between the two voxels).
    """

    graph: nx.Graph
    spacing: np.ndarray
    affine: np.ndarray
    skeleton: np.ndarray = field(repr=False)
    diameter_field: np.ndarray = field(repr=False)


def make_skeleton(airway_mask: np.ndarray) -> np.ndarray:
    """Thin a solid airway mask to a 1-voxel centerline (3D)."""
    return skeletonize(airway_mask.astype(bool))


def lumen_diameter_field(airway_mask: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Distance-to-wall (mm) for every voxel, *2 -> local lumen diameter.

    ``distance_transform_edt`` with ``sampling=spacing`` yields the physical
    distance from each interior voxel to the nearest background voxel; doubling
    gives the inscribed-sphere diameter, our lumen-diameter estimate.
    """
    edt = ndi.distance_transform_edt(airway_mask.astype(bool), sampling=spacing)
    return 2.0 * edt


# 26-neighbour offsets (exclude the zero offset).
_OFFSETS = [o for o in product((-1, 0, 1), repeat=3) if o != (0, 0, 0)]


def build_voxel_graph(
    skeleton: np.ndarray,
    diameter_field: np.ndarray,
    spacing: np.ndarray,
    affine: np.ndarray,
) -> CenterlineGraph:
    """Build a 26-connected graph over skeleton voxels.

    Edge weight ``length`` is the physical (mm) distance between adjacent voxel
    centres; node attribute ``diameter`` is sampled from ``diameter_field``.
    """
    spacing = np.asarray(spacing, dtype=float)
    coords = np.argwhere(skeleton)
    coord_set = {tuple(c) for c in coords}

    g = nx.Graph()
    for c in coords:
        node = (int(c[0]), int(c[1]), int(c[2]))
        g.add_node(
            node,
            coord=np.array(node, dtype=float),
            diameter=float(diameter_field[node]),
        )

    shape = skeleton.shape
    for c in coords:
        node = (int(c[0]), int(c[1]), int(c[2]))
        for off in _OFFSETS:
            nb = (node[0] + off[0], node[1] + off[1], node[2] + off[2])
            if not (0 <= nb[0] < shape[0] and 0 <= nb[1] < shape[1] and 0 <= nb[2] < shape[2]):
                continue
            if nb not in coord_set:
                continue
            if g.has_edge(node, nb):
                continue
            phys = np.asarray(off, dtype=float) * spacing
            g.add_edge(node, nb, length=float(np.linalg.norm(phys)))

    return CenterlineGraph(
        graph=g,
        spacing=spacing,
        affine=affine,
        skeleton=skeleton,
        diameter_field=diameter_field,
    )


def node_degrees(g: nx.Graph) -> dict:
    """Map each node to its graph degree (1 = endpoint, >=3 = bifurcation)."""
    return dict(g.degree())


def endpoints(g: nx.Graph) -> list:
    """Return degree-1 nodes (tree tips, including the trachea top)."""
    return [n for n, d in g.degree() if d == 1]


def bifurcations(g: nx.Graph) -> list:
    """Return degree>=3 nodes (branch points)."""
    return [n for n, d in g.degree() if d >= 3]


def build_centerline(
    airway_mask: np.ndarray,
    spacing: np.ndarray,
    affine: np.ndarray,
    skeleton: np.ndarray | None = None,
) -> CenterlineGraph:
    """End-to-end: (optionally thin) -> diameter field -> voxel graph."""
    if skeleton is None:
        skeleton = make_skeleton(airway_mask)
    else:
        skeleton = skeleton.astype(bool)
    diam = lumen_diameter_field(airway_mask, spacing)
    return build_voxel_graph(skeleton, diam, spacing, affine)
