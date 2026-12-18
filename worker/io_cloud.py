"""Cloud loading and compact JSON export for the diagnostic worker."""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")
    return str(path)


def _synth_colors(points):
    z = points[:, 2]
    zmin = float(np.percentile(z, 2.0))
    zmax = float(np.percentile(z, 98.0))
    norm = np.clip((z - zmin) / max(zmax - zmin, 1e-6), 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO).reshape(-1, 3)
    return bgr[:, ::-1].astype(np.float64) / 255.0


def load_cloud(path, auto_scale=False):
    """Load a .ply/.pcd/.npz/.npy cloud. Returns (points, colors) with colors 0..1."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in {".npz", ".npy"}:
        with np.load(str(path), allow_pickle=False) as bundle:
            data = {k: bundle[k] for k in bundle.files}
        pts = data.get("points", data.get("xyz"))
        if pts is None:
            for key, value in data.items():
                arr = np.asarray(value)
                if arr.ndim == 2 and arr.shape[1] >= 3 and np.issubdtype(arr.dtype, np.number):
                    pts = arr[:, :3]
                    break
        pts = np.asarray(pts, dtype=np.float64)
        cols = data.get("colors", data.get("rgb", None))
        if cols is not None:
            cols = np.asarray(cols, dtype=np.float64)[:, :3]
    else:
        pcd = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pcd.points, dtype=np.float64)
        cols = np.asarray(pcd.colors, dtype=np.float64) if pcd.has_colors() else None

    if len(pts) == 0:
        raise ValueError(f"No points found in {path}")
    if auto_scale:
        extent = np.ptp(pts, axis=0)
        if np.max(extent) > 2.0:
            pts = pts * 0.001

    if cols is None or len(cols) != len(pts):
        cols = _synth_colors(pts)
    elif float(np.nanmax(cols)) > 1.0:
        cols = np.clip(cols / 255.0, 0.0, 1.0)
    return pts, cols


def load_npz_pair(target_path, scene_path):
    """Load the KinectLab robot_base target.npz + scene.npz pair (meters)."""
    with np.load(target_path, allow_pickle=False) as bundle:
        target = {k: bundle[k] for k in bundle.files}
    with np.load(scene_path, allow_pickle=False) as bundle:
        scene = {k: bundle[k] for k in bundle.files}

    t_meta = json.loads(str(target["metadata"])) if "metadata" in target else {}
    s_meta = json.loads(str(scene["metadata"])) if "metadata" in scene else {}
    for meta in (t_meta, s_meta):
        if meta.get("frame") not in (None, "robot_base"):
            raise ValueError(f"Unexpected cloud frame: {meta.get('frame')}")
        if meta.get("units") not in (None, "m"):
            raise ValueError(f"Unexpected cloud units: {meta.get('units')}")

    target_points = np.asarray(target["points"], dtype=np.float64)
    target_colors = np.asarray(target["colors"], dtype=np.float64)
    scene_points = np.asarray(scene["points"], dtype=np.float64)
    scene_colors = np.asarray(scene["colors"], dtype=np.float64)
    target_mask = np.asarray(scene["target_mask"]).astype(bool)

    if float(np.nanmax(target_colors)) > 1.0:
        target_colors = target_colors / 255.0
    if float(np.nanmax(scene_colors)) > 1.0:
        scene_colors = scene_colors / 255.0

    return {
        "target_points": target_points,
        "target_colors": target_colors,
        "scene_points": scene_points,
        "scene_colors": scene_colors,
        "target_mask": target_mask,
        "metadata": {"frame": "robot_base", "units": "m", "target_meta": t_meta},
    }


def build_cloud_dict(target_points, target_colors, scene_points=None, scene_colors=None, target_mask=None, metadata=None):
    return {
        "target_points": np.asarray(target_points, dtype=np.float64),
        "target_colors": np.asarray(target_colors, dtype=np.float64),
        "scene_points": np.asarray(scene_points, dtype=np.float64) if scene_points is not None else None,
        "scene_colors": np.asarray(scene_colors, dtype=np.float64) if scene_colors is not None else None,
        "target_mask": np.asarray(target_mask).astype(bool) if target_mask is not None else None,
        "metadata": metadata or {},
    }


def compact_cloud(points, colors, max_points=20000, rng=None):
    """Downsample to at most max_points and return [x,y,z,r,g,b] rows (r,g,b 0..255)."""
    points = np.asarray(points, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.float64)
    n = len(points)
    if n > max_points:
        if rng is None:
            idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
        else:
            idx = np.sort(rng.choice(n, max_points, replace=False))
        points = points[idx]
        colors = colors[idx]
    rgb = np.clip(colors[:, :3] * 255.0, 0, 255).astype(np.uint8)
    return [
        [round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5),
         int(c[0]), int(c[1]), int(c[2])]
        for p, c in zip(points, rgb)
    ]


def nn_stats(points):
    """Nearest-neighbour spacing statistics in mm."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return {"nn_mean_mm": None, "nn_median_mm": None, "nn_p90_mm": None}
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=2)
    nn = dists[:, 1] * 1000.0  # mm
    return {
        "nn_mean_mm": float(np.mean(nn)),
        "nn_median_mm": float(np.median(nn)),
        "nn_p90_mm": float(np.percentile(nn, 90)),
    }


def cloud_stats(points, colors):
    points = np.asarray(points, dtype=np.float64)
    extent = np.ptp(points, axis=0)
    stats = {
        "point_count": int(len(points)),
        "extent_mm": [round(float(v * 1000.0), 3) for v in extent],
        "center_m": [round(float(v), 4) for v in np.mean(points, axis=0)],
    }
    stats.update(nn_stats(points))
    return stats
