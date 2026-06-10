"""Geodesic routing from the trachea root to mass terminations.

For each mass we run a single-source Dijkstra from the validated trachea root and
extract the geodesic to every candidate termination. From that set we surface
three labelled routes: the topologically shortest (fewest nodes/turns), the
widest (best minimum lumen diameter), and the one reaching closest to the mass
centroid. All candidate routes are retained too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from .mass import Mass
from .metrics import RouteMetrics, compute_metrics
from .skeleton import CenterlineGraph
from .trachea import TracheaRoot


@dataclass
class Route:
    endpoint: tuple
    path: list
    metrics: RouteMetrics
    labels: list = field(default_factory=list)   # e.g. ["shortest", "widest"]


@dataclass
class MassRoutes:
    mass: Mass
    routes: list                 # all candidate Routes, best-first by length
    selected: dict               # {"shortest"|"widest"|"to_centroid": Route}


def _route_for_candidate(
    centerline: CenterlineGraph,
    path: list,
    mass: Mass,
    endpoint,
    angle_threshold_deg: float,
) -> Route:
    metrics = compute_metrics(
        centerline.graph,
        path,
        centerline.affine,
        gap_to_surface_mm=mass.node_gap_mm.get(endpoint, float("nan")),
        centroid_world=mass.centroid_world,
        angle_threshold_deg=angle_threshold_deg,
    )
    return Route(endpoint=endpoint, path=path, metrics=metrics)


def route_to_masses(
    centerline: CenterlineGraph,
    root: TracheaRoot,
    masses: list[Mass],
    angle_threshold_deg: float = 35.0,
) -> list[MassRoutes]:
    """Compute and select routes for every mass."""
    g = centerline.graph
    # Single-source geodesic from the trachea root to everything reachable.
    _, paths = nx.single_source_dijkstra(g, root.node, weight="length")

    results: list[MassRoutes] = []
    for mass in masses:
        candidates: list[Route] = []
        for ep in mass.candidate_nodes:
            path = paths.get(ep)
            if not path or len(path) < 2:
                continue
            candidates.append(
                _route_for_candidate(centerline, path, mass, ep, angle_threshold_deg)
            )
        if not candidates:
            results.append(MassRoutes(mass=mass, routes=[], selected={}))
            continue

        shortest = min(
            candidates,
            key=lambda r: (r.metrics.n_nodes, r.metrics.n_turns, r.metrics.length_mm),
        )
        widest = max(
            candidates,
            key=lambda r: (r.metrics.min_diameter_mm, -r.metrics.length_mm),
        )
        to_centroid = min(candidates, key=lambda r: r.metrics.gap_to_centroid_mm)

        shortest.labels.append("shortest")
        widest.labels.append("widest")
        to_centroid.labels.append("to_centroid")

        selected = {"shortest": shortest, "widest": widest, "to_centroid": to_centroid}
        candidates.sort(key=lambda r: r.metrics.length_mm)
        results.append(MassRoutes(mass=mass, routes=candidates, selected=selected))

    return results
