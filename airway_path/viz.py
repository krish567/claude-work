"""Interactive 3D rendering of airways, masses and routes.

Two backends share the same scene:
* :func:`render_pyvista` - rich VTK/trame interaction inside JupyterLab.
* :func:`render_plotly` - browser-native, renders inline and exports a
  self-contained HTML file you can open or share anywhere.

Surfaces come from marching cubes on each mask; vertices are mapped to world
(mm) coordinates with the shared affine so airways, masses and routes align.
"""

from __future__ import annotations

import numpy as np
from skimage import measure

from .pipeline import PipelineResult

# Distinct colours for masses / route types.
_ROUTE_COLORS = {"shortest": "#e6194B", "widest": "#3cb44b", "to_centroid": "#4363d8"}


def _mask_to_mesh(mask: np.ndarray, affine: np.ndarray, level: float = 0.5):
    """Marching-cubes surface in world coordinates. Returns (verts_world, faces)."""
    if mask.sum() == 0:
        return None, None
    verts, faces, _, _ = measure.marching_cubes(mask.astype(float), level=level)
    hom = np.c_[verts, np.ones(len(verts))]
    verts_world = (affine @ hom.T).T[:, :3]
    return verts_world, faces


def _path_world(result: PipelineResult, path: list) -> np.ndarray:
    vox = np.array([result.centerline.graph.nodes[n]["coord"] for n in path], dtype=float)
    hom = np.c_[vox, np.ones(len(vox))]
    return (affine_apply(result.affine, hom))[:, :3]


def affine_apply(affine: np.ndarray, hom: np.ndarray) -> np.ndarray:
    return (affine @ hom.T).T


def _selected_routes(result: PipelineResult, route_kinds):
    """Yield (mass_label, kind, route) for the requested route kinds."""
    for mr in result.mass_routes:
        for kind in route_kinds:
            route = mr.selected.get(kind)
            if route is not None:
                yield mr.mass.label, kind, route


# --------------------------------------------------------------------------- #
# PyVista
# --------------------------------------------------------------------------- #
def render_pyvista(
    result: PipelineResult,
    route_kinds=("shortest", "widest", "to_centroid"),
    jupyter_backend: str = "trame",
    notebook: bool = True,
):
    """Interactive PyVista scene. Returns the plotter (call ``.show()``)."""
    import pyvista as pv

    if jupyter_backend:
        pv.set_jupyter_backend(jupyter_backend)
    pl = pv.Plotter(notebook=notebook)

    av, af = _mask_to_mesh(result.airway_mask, result.affine)
    if av is not None:
        faces = np.c_[np.full(len(af), 3), af].ravel()
        pl.add_mesh(pv.PolyData(av, faces), color="lightblue", opacity=0.18, label="airways")

    mv, mf = _mask_to_mesh(result.mass_mask, result.affine)
    if mv is not None:
        faces = np.c_[np.full(len(mf), 3), mf].ravel()
        pl.add_mesh(pv.PolyData(mv, faces), color="crimson", opacity=0.55, label="mass")

    # Trachea start marker.
    root_world = _path_world(result, [result.root.node])[0]
    pl.add_mesh(pv.Sphere(radius=3.0, center=root_world), color="yellow", label="trachea top")

    for mass_label, kind, route in _selected_routes(result, route_kinds):
        pts = _path_world(result, route.path)
        line = pv.lines_from_points(pts)
        line["diameter"] = route.metrics.diameter_profile
        tube = line.tube(radius=1.2)
        pl.add_mesh(tube, scalars="diameter", cmap="viridis",
                    label=f"mass {mass_label}:{kind}")
        pl.add_mesh(pv.Sphere(radius=2.5, center=pts[-1]), color=_ROUTE_COLORS.get(kind, "white"))

    pl.add_legend()
    pl.add_axes()
    return pl


# --------------------------------------------------------------------------- #
# Plotly
# --------------------------------------------------------------------------- #
def render_plotly(
    result: PipelineResult,
    route_kinds=("shortest", "widest", "to_centroid"),
    html_path: str | None = None,
):
    """Plotly figure (renders inline). Optionally writes a standalone HTML file."""
    import plotly.graph_objects as go

    fig = go.Figure()

    av, af = _mask_to_mesh(result.airway_mask, result.affine)
    if av is not None:
        fig.add_trace(go.Mesh3d(
            x=av[:, 0], y=av[:, 1], z=av[:, 2],
            i=af[:, 0], j=af[:, 1], k=af[:, 2],
            color="lightblue", opacity=0.15, name="airways", showscale=False,
        ))

    mv, mf = _mask_to_mesh(result.mass_mask, result.affine)
    if mv is not None:
        fig.add_trace(go.Mesh3d(
            x=mv[:, 0], y=mv[:, 1], z=mv[:, 2],
            i=mf[:, 0], j=mf[:, 1], k=mf[:, 2],
            color="crimson", opacity=0.5, name="mass", showscale=False,
        ))

    root_world = _path_world(result, [result.root.node])[0]
    fig.add_trace(go.Scatter3d(
        x=[root_world[0]], y=[root_world[1]], z=[root_world[2]],
        mode="markers", marker=dict(size=6, color="gold"), name="trachea top",
    ))

    for mass_label, kind, route in _selected_routes(result, route_kinds):
        pts = _path_world(result, route.path)
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="lines",
            line=dict(width=6, color=route.metrics.diameter_profile, colorscale="Viridis"),
            name=f"mass {mass_label}: {kind}",
        ))

    fig.update_layout(
        scene=dict(aspectmode="data"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=30, b=0),
        title="Airway -> mass routes",
    )
    if html_path:
        fig.write_html(str(html_path), include_plotlyjs="cdn")
    return fig
