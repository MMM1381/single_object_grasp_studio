"""Geometry-preserving point-cloud upsampling (no Poisson ballooning)."""

import numpy as np
from scipy.spatial import cKDTree


def _downsample(points, max_points, rng):
    n = len(points)
    if n <= max_points:
        return points
    if rng is None:
        idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
    else:
        idx = np.sort(rng.choice(n, max_points, replace=False))
    return points[idx]


def _dedup(points, eps):
    keys = np.round(points / eps).astype(np.int64)
    _, uidx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(uidx)]


def _knn_midpoint(points, cfg, rng):
    max_edge = float(cfg.upsample_max_edge_mm) / 1000.0
    max_points = int(cfg.upsample_max_points)
    k = int(cfg.upsample_k_neighbors)
    target = min(max_points, max(len(points), int(len(points) * float(cfg.upsample_factor))))
    if target <= len(points):
        return points

    current = np.asarray(points, dtype=np.float64)
    for _ in range(20):
        if len(current) >= target:
            break
        tree = cKDTree(current)
        kk = min(k + 1, len(current))
        dists, idxs = tree.query(current, k=kk)
        nn = dists[:, 1] if kk > 1 else np.array([max_edge])
        eps = max(1e-5, 0.25 * float(np.median(nn)))
        nbr = idxs[:, 1:]
        nd = dists[:, 1:]
        valid = nd <= max_edge
        rows, cols = np.nonzero(valid)
        if rows.size == 0:
            break
        mids = 0.5 * (current[rows] + current[nbr[rows, cols]])
        allp = np.vstack([current, mids])
        deduped = _dedup(allp, eps)
        if len(deduped) <= len(current):
            break
        current = deduped

    return _downsample(current, max_points, rng)


def _local_plane_fill(points, cfg, rng):
    max_edge = float(cfg.upsample_max_edge_mm) / 1000.0
    max_points = int(cfg.upsample_max_points)
    k = int(cfg.upsample_k_neighbors)
    target = min(max_points, max(len(points), int(len(points) * float(cfg.upsample_factor))))
    if target <= len(points):
        return points

    current = np.asarray(points, dtype=np.float64)
    for _ in range(10):
        if len(current) >= target:
            break
        tree = cKDTree(current)
        kk = min(k, len(current))
        dists, idxs = tree.query(current, k=kk)
        if kk > 1:
            eps = max(1e-5, 0.25 * float(np.median(dists[:, 1])))
        else:
            eps = max(1e-5, 0.25 * max_edge)
        new_pts = []
        for i in range(len(current)):
            nbr = current[idxs[i]]
            rel = nbr - current[i]
            # fit a local plane (SVD) and sample the in-plane residual centroid direction
            centered = rel
            if len(centered) < 3:
                continue
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            normal = vh[-1]
            # candidate points: small offsets along the two tangent directions
            for axis in vh[:2]:
                for s in (-max_edge, max_edge):
                    cand = current[i] + axis * s
                    new_pts.append(cand)
        if not new_pts:
            break
        cands = np.asarray(new_pts, dtype=np.float64)
        # only keep candidates within max_edge of the source cloud (no ballooning)
        d, _ = tree.query(cands, k=1)
        keep = d <= max_edge
        cands = cands[keep]
        if not len(cands):
            break
        allp = np.vstack([current, cands])
        deduped = _dedup(allp, eps)
        if len(deduped) <= len(current):
            break
        current = deduped

    return _downsample(current, max_points, rng)


def upsample_cloud(points, cfg, rng=None):
    """Apply the configured upsampling method. Never inflates beyond max_points.
    The 'none' method returns the raw points untouched (no cap/downsample)."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return points
    method = getattr(cfg, "upsample_method", "none")
    if method == "none":
        return points
    if method == "knn_midpoint":
        return _knn_midpoint(points, cfg, rng)
    if method == "local_plane_fill":
        return _local_plane_fill(points, cfg, rng)
    return points


def transfer_colors(src_points, src_colors, dst_points):
    """Nearest-neighbour colour transfer from src to dst."""
    if src_colors is None or len(src_colors) != len(src_points):
        return None
    tree = cKDTree(np.asarray(src_points, dtype=np.float64))
    _, idx = tree.query(np.asarray(dst_points, dtype=np.float64), k=1)
    return np.asarray(src_colors, dtype=np.float64)[idx]
