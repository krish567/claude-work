"""Mass labelling and candidate airway-termination detection.

Each connected mass component is handled independently. A large lesion is
typically reached by *many* terminal airways, so for every mass we collect all
skeleton nodes lying within a small gap of the lesion - these are the candidate
route endpoints that downstream routing chooses between.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .skeleton import CenterlineGraph


@dataclass
class Mass:
    label: int
    voxel_count: int
    centroid_vox: np.ndarray          # (3,) voxel-index centroid
    centroid_world: np.ndarray        # (3,) mm centroid
    candidate_nodes: list = field(default_factory=list)   # nearby skeleton nodes
    node_gap_mm: dict = field(default_factory=dict)        # node -> distance to mass (mm)


def label_masses(mass_mask: np.ndarray, min_voxels: int = 1) -> tuple[np.ndarray, int]:
    """Connected-component label the mass segmentation (26-connectivity)."""
    structure = np.ones((3, 3, 3), dtype=int)
    labels, n = ndi.label(mass_mask.astype(bool), structure=structure)
    if min_voxels > 1:
        for lab in range(1, n + 1):
            if (labels == lab).sum() < min_voxels:
                labels[labels == lab] = 0
    return labels, n


def distance_to_mass_field(mass_component: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Physical (mm) distance from every voxel to the nearest mass voxel."""
    # EDT of the *background* gives distance to the nearest foreground voxel.
    return ndi.distance_transform_edt(~mass_component.astype(bool), sampling=spacing)


def analyse_masses(
    mass_mask: np.ndarray,
    centerline: CenterlineGraph,
    gap_mm: float = 5.0,
    min_voxels: int = 10,
) -> list[Mass]:
    """Per-mass centroid + candidate skeleton terminations within ``gap_mm``.

    If no skeleton node falls within ``gap_mm`` of a mass, the single closest
    node is used so a route can always be attempted.
    """
    labels, n = label_masses(mass_mask, min_voxels=min_voxels)
    nodes = list(centerline.graph.nodes)
    node_coords = np.array([centerline.graph.nodes[nd]["coord"] for nd in nodes], dtype=int)

    masses: list[Mass] = []
    for lab in range(1, n + 1):
        comp = labels == lab
        if comp.sum() < min_voxels:
            continue
        cvox = np.array(ndi.center_of_mass(comp), dtype=float)
        cworld = (centerline.affine @ np.r_[cvox, 1.0])[:3]

        dist_field = distance_to_mass_field(comp, centerline.spacing)
        node_dists = dist_field[node_coords[:, 0], node_coords[:, 1], node_coords[:, 2]]

        within = np.where(node_dists <= gap_mm)[0]
        if len(within) == 0:
            within = np.array([int(np.argmin(node_dists))])

        candidate_nodes = [nodes[i] for i in within]
        node_gap = {nodes[i]: float(node_dists[i]) for i in within}

        masses.append(
            Mass(
                label=lab,
                voxel_count=int(comp.sum()),
                centroid_vox=cvox,
                centroid_world=cworld,
                candidate_nodes=candidate_nodes,
                node_gap_mm=node_gap,
            )
        )
    return masses
