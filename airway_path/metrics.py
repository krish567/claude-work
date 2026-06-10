"""Per-route geometric and clinical metrics.

Everything is computed in millimetres. A route is an ordered list of voxel-index
nodes in the centerline graph (the geodesic from the trachea root to a mass
termination).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np


@dataclass
class RouteMetrics:
    length_mm: float
    n_nodes: int
    n_bifurcations: int
    n_turns: int
    cumulative_angle_deg: float
    min_diameter_mm: float
    mean_diameter_mm: float
    tortuosity: float
    gap_to_surface_mm: float
    gap_to_centroid_mm: float
    diameter_profile: np.ndarray = field(repr=False)


def _world_coords(graph: nx.Graph, path: list, affine: np.ndarray) -> np.ndarray:
    vox = np.array([graph.nodes[n]["coord"] for n in path], dtype=float)
    hom = np.c_[vox, np.ones(len(vox))]
    return (affine @ hom.T).T[:, :3]


def _resample_polyline(points: np.ndarray, step_mm: float) -> np.ndarray:
    """Resample a polyline to roughly uniform arc-length spacing (denoising)."""
    if len(points) < 3:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= step_mm:
        return points[[0, -1]]
    n = max(2, int(total // step_mm) + 1)
    targets = np.linspace(0, total, n)
    out = np.empty((n, 3))
    for d in range(3):
        out[:, d] = np.interp(targets, cum, points[:, d])
    return out


def count_turns(
    world_pts: np.ndarray,
    angle_threshold_deg: float = 35.0,
    resample_step_mm: float = 3.0,
) -> tuple[int, float]:
    """Count direction changes above a threshold and the cumulative bend angle."""
    pts = _resample_polyline(world_pts, resample_step_mm)
    if len(pts) < 3:
        return 0, 0.0
    vecs = np.diff(pts, axis=0)
    norms = np.linalg.norm(vecs, axis=1)
    keep = norms > 1e-6
    vecs = vecs[keep]
    norms = norms[keep]
    if len(vecs) < 2:
        return 0, 0.0
    units = vecs / norms[:, None]
    dots = np.clip(np.sum(units[:-1] * units[1:], axis=1), -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    n_turns = int(np.sum(angles > angle_threshold_deg))
    return n_turns, float(np.sum(angles))


def compute_metrics(
    graph: nx.Graph,
    path: list,
    affine: np.ndarray,
    gap_to_surface_mm: float,
    centroid_world: np.ndarray,
    angle_threshold_deg: float = 35.0,
) -> RouteMetrics:
    """Compute all metrics for one route."""
    length = sum(graph.edges[path[i], path[i + 1]]["length"] for i in range(len(path) - 1))
    diam = np.array([graph.nodes[n]["diameter"] for n in path], dtype=float)
    degrees = dict(graph.degree(path))
    n_bif = sum(1 for n in path if degrees[n] >= 3)

    world = _world_coords(graph, path, affine)
    n_turns, cum_angle = count_turns(world, angle_threshold_deg)

    straight = float(np.linalg.norm(world[-1] - world[0]))
    tortuosity = float(length / straight) if straight > 1e-6 else 1.0
    gap_centroid = float(np.linalg.norm(world[-1] - np.asarray(centroid_world, dtype=float)))

    return RouteMetrics(
        length_mm=float(length),
        n_nodes=len(path),
        n_bifurcations=int(n_bif),
        n_turns=n_turns,
        cumulative_angle_deg=cum_angle,
        min_diameter_mm=float(diam.min()),
        mean_diameter_mm=float(diam.mean()),
        tortuosity=tortuosity,
        gap_to_surface_mm=float(gap_to_surface_mm),
        gap_to_centroid_mm=gap_centroid,
        diameter_profile=diam,
    )
