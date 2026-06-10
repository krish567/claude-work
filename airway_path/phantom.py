"""Synthetic airway-tree + mass phantom for testing and notebook demos.

The phantom uses a deliberately non-trivial affine in which the superior
direction maps to voxel axis 0 with *negative* sign, so anything that hard-codes
"axis 2 is up" will fail. The trachea is the widest tube at the top, tapering
into bronchi and subsegmental branches; a blob mass sits near two subsegmental
tips so multiple candidate terminations exist.
"""

from __future__ import annotations

import numpy as np


def _paint_capsule(vol: np.ndarray, p0, p1, radius: float) -> None:
    """Mark voxels within ``radius`` (voxel units) of segment p0->p1."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    seg = p1 - p0
    length2 = float(seg @ seg) or 1.0
    lo = np.floor(np.minimum(p0, p1) - radius - 1).astype(int)
    hi = np.ceil(np.maximum(p0, p1) + radius + 1).astype(int)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array(vol.shape) - 1)
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                p = np.array([i, j, k], float)
                t = np.clip((p - p0) @ seg / length2, 0.0, 1.0)
                proj = p0 + t * seg
                if np.linalg.norm(p - proj) <= radius:
                    vol[i, j, k] = True


def _paint_sphere(vol: np.ndarray, center, radius: float) -> None:
    center = np.asarray(center, float)
    idx = np.argwhere(np.ones(vol.shape, bool))
    mask = np.linalg.norm(idx - center, axis=1) <= radius
    sel = idx[mask]
    vol[sel[:, 0], sel[:, 1], sel[:, 2]] = True


def make_phantom():
    """Return ``(airway_mask, mass_mask, affine, spacing)``."""
    shape = (64, 60, 80)
    airway = np.zeros(shape, dtype=bool)

    b = 30
    # Trachea (wide) at small axis-0 = superior end.
    _paint_capsule(airway, (5, b, 40), (30, b, 40), radius=5)
    # Main bronchi.
    _paint_capsule(airway, (30, b, 40), (48, b, 25), radius=3)   # left
    _paint_capsule(airway, (30, b, 40), (48, b, 55), radius=3)   # right
    # Subsegmental branches (thin tips).
    _paint_capsule(airway, (48, b, 25), (58, b, 18), radius=2)   # LL
    _paint_capsule(airway, (48, b, 25), (58, b, 32), radius=2)   # LR
    _paint_capsule(airway, (48, b, 55), (58, b, 48), radius=2)   # RL
    _paint_capsule(airway, (48, b, 55), (58, b, 62), radius=2)   # RR

    # Mass near the two left subsegmental tips (multiple candidates).
    mass = np.zeros(shape, dtype=bool)
    _paint_sphere(mass, (59, b, 25), radius=8)

    # Affine: voxel axis 0 -> world -Z (superior = small index 0),
    # voxel axis 1 -> world Y, voxel axis 2 -> world X. Anisotropic spacing.
    affine = np.array([
        [0.0, 0.0, 0.8, 0.0],   # world X from voxel axis 2
        [0.0, 0.8, 0.0, 0.0],   # world Y from voxel axis 1
        [-1.0, 0.0, 0.0, 0.0],  # world Z from voxel axis 0 (negative sign)
        [0.0, 0.0, 0.0, 1.0],
    ])
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    return airway, mass, affine, spacing


def write_phantom(directory: str):
    """Write phantom masks as NIfTI files; returns (airway_path, mass_path)."""
    import os

    import nibabel as nib

    airway, mass, affine, spacing = make_phantom()
    os.makedirs(directory, exist_ok=True)
    a_path = os.path.join(directory, "phantom_airways.nii.gz")
    m_path = os.path.join(directory, "phantom_mass.nii.gz")
    for arr, path in [(airway, a_path), (mass, m_path)]:
        img = nib.Nifti1Image(arr.astype(np.uint8), affine)
        img.header.set_zooms(tuple(float(s) for s in spacing))
        nib.save(img, path)
    return a_path, m_path
