"""Image IO and orientation helpers.

All volumes (airway segmentation, mass segmentation, optional skeleton) are
assumed to live in the *same* image space, so a single affine / spacing applies
to everything. Metrics are reported in millimetres using the voxel spacing.
"""

from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np


@dataclass
class Volume:
    """A loaded NIfTI volume plus its geometry."""

    data: np.ndarray            # raw voxel array
    affine: np.ndarray          # 4x4 voxel->world (RAS+) affine
    spacing: np.ndarray         # (3,) voxel size in mm along each voxel axis

    @property
    def shape(self) -> tuple:
        return self.data.shape


def load_volume(path: str) -> Volume:
    """Load a NIfTI file and return data, affine and mm spacing."""
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    affine = img.affine.astype(float)
    spacing = np.asarray(img.header.get_zooms()[:3], dtype=float)
    return Volume(data=data, affine=affine, spacing=spacing)


def load_mask(path: str, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a segmentation as a boolean mask. Returns (mask, affine, spacing)."""
    vol = load_volume(path)
    mask = vol.data > threshold
    return mask, vol.affine, vol.spacing


def superior_axis(affine: np.ndarray) -> tuple[int, int]:
    """Determine which voxel axis points towards the patient's head (+S).

    The superior direction is read from the affine rather than assumed to be
    axis 2. Returns ``(axis_index, sign)`` where ``sign`` is +1 if increasing
    the voxel index moves superior, or -1 if it moves inferior.

    World coordinates follow RAS+ convention, so the world Z component (row 2 of
    the affine's 3x3 rotation block) is the inferior->superior axis.
    """
    rot = affine[:3, :3]
    # For each voxel axis, how much it projects onto world +S (world row 2).
    z_projection = rot[2, :]
    axis = int(np.argmax(np.abs(z_projection)))
    sign = int(np.sign(z_projection[axis])) or 1
    return axis, sign


def voxel_to_world(coords: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map an (N,3) array of voxel indices to world (mm) coordinates."""
    coords = np.asarray(coords, dtype=float)
    homogeneous = np.c_[coords, np.ones(len(coords))]
    return (affine @ homogeneous.T).T[:, :3]


def load_dicom_series(directory: str):
    """Optionally load a DICOM series for an intensity backdrop in viz.

    Returns ``(array, affine, spacing)`` mirroring :func:`load_volume`. Imported
    lazily so the core pipeline does not require SimpleITK.
    """
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(str(directory))
    files = reader.GetGDCMSeriesFileNames(str(directory), ids[0]) if ids else \
        reader.GetGDCMSeriesFileNames(str(directory))
    reader.SetFileNames(files)
    image = reader.Execute()
    data = sitk.GetArrayFromImage(image)  # z, y, x
    spacing = np.asarray(image.GetSpacing(), dtype=float)[::-1]  # -> z, y, x
    return data, None, spacing
