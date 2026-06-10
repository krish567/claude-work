"""End-to-end orchestration: masks -> centerline -> root -> routes -> metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import io as _io
from .mass import Mass, analyse_masses
from .pathfinding import MassRoutes, route_to_masses
from .skeleton import CenterlineGraph, build_centerline
from .trachea import TracheaRoot, find_trachea_root


@dataclass
class PipelineResult:
    centerline: CenterlineGraph
    root: TracheaRoot
    masses: list[Mass]
    mass_routes: list[MassRoutes]
    airway_mask: np.ndarray
    mass_mask: np.ndarray
    affine: np.ndarray
    spacing: np.ndarray

    def metrics_table(self) -> pd.DataFrame:
        """One row per (mass, selected route type)."""
        return metrics_dataframe(self.mass_routes)


def run(
    airway_path: str,
    mass_path: str,
    skeleton_path: str | None = None,
    gap_mm: float = 5.0,
    min_mass_voxels: int = 10,
    angle_threshold_deg: float = 35.0,
) -> PipelineResult:
    """Run the full pipeline on co-registered NIfTI segmentations."""
    airway_mask, affine, spacing = _io.load_mask(airway_path)
    mass_mask, _, _ = _io.load_mask(mass_path)

    skeleton = None
    if skeleton_path is not None:
        skeleton, _, _ = _io.load_mask(skeleton_path)

    centerline = build_centerline(airway_mask, spacing, affine, skeleton=skeleton)
    root = find_trachea_root(centerline)
    masses = analyse_masses(mass_mask, centerline, gap_mm=gap_mm, min_voxels=min_mass_voxels)
    mass_routes = route_to_masses(centerline, root, masses, angle_threshold_deg=angle_threshold_deg)

    return PipelineResult(
        centerline=centerline,
        root=root,
        masses=masses,
        mass_routes=mass_routes,
        airway_mask=airway_mask,
        mass_mask=mass_mask,
        affine=affine,
        spacing=spacing,
    )


def metrics_dataframe(mass_routes: list[MassRoutes]) -> pd.DataFrame:
    """Flatten selected routes into a tidy table."""
    rows = []
    for mr in mass_routes:
        if not mr.selected:
            rows.append({"mass": mr.mass.label, "route": "none", "reachable": False})
            continue
        for kind, route in mr.selected.items():
            m = route.metrics
            rows.append(
                {
                    "mass": mr.mass.label,
                    "route": kind,
                    "reachable": True,
                    "length_mm": round(m.length_mm, 2),
                    "n_nodes": m.n_nodes,
                    "n_bifurcations": m.n_bifurcations,
                    "n_turns": m.n_turns,
                    "cumulative_angle_deg": round(m.cumulative_angle_deg, 1),
                    "min_diameter_mm": round(m.min_diameter_mm, 2),
                    "mean_diameter_mm": round(m.mean_diameter_mm, 2),
                    "tortuosity": round(m.tortuosity, 3),
                    "gap_to_surface_mm": round(m.gap_to_surface_mm, 2),
                    "gap_to_centroid_mm": round(m.gap_to_centroid_mm, 2),
                    "n_candidate_routes": len(mr.routes),
                }
            )
    return pd.DataFrame(rows)
