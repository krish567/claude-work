"""Phantom-based validation of the airway -> mass pipeline.

These tests exercise the two historically fragile steps without any real data:
robust trachea-root detection (orientation read from the affine, not assumed)
and a true geodesic route through the airways.
"""

import math

import numpy as np
import pytest

from airway_path import pipeline
from airway_path.io import superior_axis
from airway_path.mass import analyse_masses
from airway_path.phantom import make_phantom
from airway_path.pathfinding import route_to_masses
from airway_path.skeleton import build_centerline
from airway_path.trachea import find_trachea_root


@pytest.fixture(scope="module")
def phantom():
    return make_phantom()


def test_superior_axis_not_assumed(phantom):
    _, _, affine, _ = phantom
    axis, sign = superior_axis(affine)
    assert axis == 0          # superior maps to voxel axis 0, not 2
    assert sign == -1         # increasing index 0 goes inferior


def test_trachea_root_is_top_and_widest(phantom):
    airway, _, affine, spacing = phantom
    cl = build_centerline(airway, spacing, affine)
    root = find_trachea_root(cl)
    # Top of trachea sits at small axis-0 index, not at a peripheral tip (~58).
    assert root.node[0] < 20, f"root at {root.node} is not near the trachea top"
    # Trachea is the widest airway (~diameter 10mm); tips are ~4mm.
    assert root.local_diameter > 6.0


def test_multiple_candidates_and_route_selection(phantom):
    airway, mass, affine, spacing = phantom
    cl = build_centerline(airway, spacing, affine)
    root = find_trachea_root(cl)
    masses = analyse_masses(mass, cl, gap_mm=10.0, min_voxels=10)
    assert len(masses) == 1

    results = route_to_masses(cl, root, masses)
    mr = results[0]
    assert len(mr.routes) >= 2, "expected several airways terminating near the mass"
    assert set(mr.selected) == {"shortest", "widest", "to_centroid"}

    for kind, route in mr.selected.items():
        assert route.path[0] == root.node           # every route starts at trachea top
        assert route.metrics.length_mm > 0
        assert math.isfinite(route.metrics.tortuosity)
        assert route.metrics.tortuosity >= 0.999
        assert route.metrics.min_diameter_mm > 0

    # The "widest" route's bottleneck is no worse than the shortest route's.
    assert (mr.selected["widest"].metrics.min_diameter_mm
            >= mr.selected["shortest"].metrics.min_diameter_mm - 1e-6)


def test_full_pipeline_via_files(tmp_path):
    from airway_path.phantom import write_phantom

    a_path, m_path = write_phantom(str(tmp_path))
    result = pipeline.run(a_path, m_path, gap_mm=10.0)
    df = result.metrics_table()
    assert not df.empty
    assert df["reachable"].all()
    assert {"shortest", "widest", "to_centroid"} <= set(df["route"])
    # Diameter and length columns are populated and sane.
    assert (df["min_diameter_mm"] > 0).all()
    assert (df["length_mm"] > 0).all()
