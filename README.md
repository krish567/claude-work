# Airway → Mass Route Finder

Find and visualise navigation routes through the airway tree from the **top of
the trachea** to one or more **lung masses**, with per-route clinical metrics.

Given co-registered segmentations (airway tree + masses, as NIfTI), the pipeline:

1. Reads the **superior direction from the NIfTI affine** (never assumes "axis 2
   is up").
2. Thins the airway mask to a 1-voxel **centerline** and recovers **lumen
   diameter** from the Euclidean distance transform of the solid airway mask.
3. Builds a physical (mm-weighted) **centerline graph**.
4. Robustly locates the **trachea top** — the airway tip that is both the most
   superior *and* the widest, validated topologically against the rest of the
   tree. (This is the step that previously failed.)
5. For each connected mass, collects **all** airway terminations within a small
   gap and computes a true **geodesic (Dijkstra) route** from the trachea top to
   each one — not a straight line from the last node to the nearest voxel.
6. Surfaces three labelled routes per mass: **shortest** (fewest nodes/turns),
   **widest** (best minimum lumen diameter), and **to_centroid** (closest to the
   lesion centre), plus all candidates.
7. Reports metrics: length (mm), node & bifurcation counts, turns, cumulative
   bend angle, min/mean lumen diameter, tortuosity, and residual gap to the
   lesion surface / centroid.
8. Renders interactive 3D in **PyVista** (in JupyterLab) and **Plotly** (inline +
   standalone HTML you can share).

## Install

```bash
pip install -r requirements.txt
```

## Use

Open `notebooks/airway_mass_path.ipynb`, set your file paths in the **Config**
cell, and run all cells. With no paths set it runs on a built-in synthetic
phantom so you can see the full output immediately.

Programmatically:

```python
from airway_path import pipeline, viz

result = pipeline.run("airways.nii.gz", "mass.nii.gz", gap_mm=5.0)
print(result.root.node, result.root.confidence)   # detected trachea top
result.metrics_table()                              # one row per (mass, route)

viz.render_pyvista(result).show()                   # interactive in JupyterLab
viz.render_plotly(result, html_path="routes.html")  # inline + standalone HTML
```

## Package layout

| Module | Responsibility |
| --- | --- |
| `airway_path/io.py` | NIfTI/DICOM IO, affine spacing, superior-axis detection |
| `airway_path/skeleton.py` | Skeletonisation, EDT lumen diameter, centerline graph |
| `airway_path/trachea.py` | Robust trachea-top detection + validation |
| `airway_path/mass.py` | Mass labelling, centroids, candidate terminations |
| `airway_path/pathfinding.py` | Geodesic routing + shortest/widest/centroid selection |
| `airway_path/metrics.py` | Per-route length, turns, diameter, tortuosity, gaps |
| `airway_path/viz.py` | PyVista + Plotly renderers |
| `airway_path/pipeline.py` | End-to-end orchestration + metrics table |
| `airway_path/phantom.py` | Synthetic test/demo data |

## Tests

```bash
python -m pytest tests/ -v
```

The phantom test validates orientation handling, trachea-root detection, and
geodesic routing on synthetic data (with a non-trivial affine), independent of
any real scans.

## Notes / assumptions

- All input segmentations must share the same image space (no registration is
  performed).
- The DICOM series is optional and used only as a visual backdrop.
- `gap_mm` controls how close an airway tip must be to a mass to be treated as a
  termination reaching it — tune per dataset.
