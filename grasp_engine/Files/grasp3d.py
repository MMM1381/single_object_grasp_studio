import math
import cv2
import numpy as np
import open3d as o3d

from view_plot import load_point_cloud, build_view, get_view_axes
from grasp2d import generate_grasps_for_view
from config import (
    FACTORY_DEFAULTS,
    GRASP_RULE_IDS,
    RULE_TITLES as _RULE_TITLES,
    VIEW_COLORS as _VIEW_COLORS,
    load_config,
)

# Camera intrinsics fallback (the real values come from view_data / cfg.image_size).
_FACTORY_IMAGE_SIZE = float(FACTORY_DEFAULTS["image_size"])
FX = FY = _FACTORY_IMAGE_SIZE / (2.0 * math.tan(math.pi / 6.0))
CX_CAM = CY_CAM = _FACTORY_IMAGE_SIZE / 2.0

# Minimum depth considered valid (meters in camera space). Numeric guard, not tunable.
DEPTH_EPS = 1e-6

# Distinct colors per view to make the combined 3D plot readable.
VIEW_COLORS = dict(_VIEW_COLORS)

# Rule registry (id -> title) shared with the funnel tool and the worker.
RULE_TITLES = dict(_RULE_TITLES)
GRASP_RULES = tuple(RULE_TITLES.items())


def _cfg(cfg):
    """Resolve a config namespace (fall back to factory defaults)."""
    return cfg if cfg is not None else load_config()


def _intrinsics(cfg, fx, fy, cx, cy):
    """Resolve camera intrinsics from cfg when not explicitly supplied."""
    if None in (fx, fy, cx, cy):
        c = _cfg(cfg)
        size = float(c.image_size)
        if fx is None:
            fx = size / (2.0 * math.tan(math.pi / 6.0))
        if fy is None:
            fy = fx
        if cx is None:
            cx = size / 2.0
        if cy is None:
            cy = cx
    return fx, fy, cx, cy


def get_contact_depth_at(depth_map, x, y, max_search_radius=None, cfg=None):
    """
    Sample valid object depth around a 2D coordinate (x, y).
    If the exact pixel is outside the object silhouette, expands search in local rings
    to find the nearest valid surface point on the object contour.
    """
    if max_search_radius is None:
        max_search_radius = int(_cfg(cfg).contact_depth_search_radius)
    h, w = depth_map.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < w and 0 <= yi < h and depth_map[yi, xi] > DEPTH_EPS:
        return float(depth_map[yi, xi])

    for r in range(1, max_search_radius + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = xi + dx, yi + dy
                if 0 <= nx < w and 0 <= ny < h and depth_map[ny, nx] > DEPTH_EPS:
                    return float(depth_map[ny, nx])
    return None


def unproject_cam(u, v, z, fx=None, fy=None, cx=None, cy=None, cfg=None):
    """Back-project image coordinates (u, v) and depth z to camera 3D point."""
    fx, fy, cx, cy = _intrinsics(cfg, fx, fy, cx, cy)
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)


# --- 1. Depth Preprocessing & Angle Math ---
def preprocess_depth(depth_map, cfg=None, ground_tol=None, kernel_size=None,
                     bilateral_d=None, bilateral_sigma_color=None,
                     bilateral_sigma_space=None):
    c = _cfg(cfg)
    if ground_tol is None:
        ground_tol = c.ground_tol
    if kernel_size is None:
        kernel_size = c.morph_kernel_size
    if bilateral_d is None:
        bilateral_d = c.bilateral_d
    if bilateral_sigma_color is None:
        bilateral_sigma_color = c.bilateral_sigma_color
    if bilateral_sigma_space is None:
        bilateral_sigma_space = c.bilateral_sigma_space

    depth = depth_map.astype(np.float32).copy()
    valid = depth > DEPTH_EPS
    if not np.any(valid):
        return depth

    max_d = np.max(depth[valid])
    ground_mask = valid & (depth >= (max_d - ground_tol))
    object_mask = valid & (~ground_mask)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    object_mask_u8 = object_mask.astype(np.uint8) * 255
    object_mask_closed = cv2.morphologyEx(object_mask_u8, cv2.MORPH_CLOSE, kernel) > 0

    smoothed = cv2.bilateralFilter(depth, d=bilateral_d, sigmaColor=bilateral_sigma_color, sigmaSpace=bilateral_sigma_space)
    cleaned_depth = np.zeros_like(smoothed, dtype=np.float32)
    cleaned_depth[object_mask_closed] = smoothed[object_mask_closed]
    cleaned_depth[cleaned_depth < DEPTH_EPS] = 0.0
    return cleaned_depth


def cam_to_world(pt, view):
    right, down, look, eye = view["right"], view["down"], view["look"], view["eye"]
    x, y, z = pt[0], pt[1], pt[2]
    return eye + x * right + y * down + z * look


def _svd_plane_normal(points_3d, sigma_factor=None, cfg=None):
    """Fit a local plane normal to a 3D point patch using outlier-filtered SVD."""
    if sigma_factor is None:
        sigma_factor = _cfg(cfg).svd_sigma_factor
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 3:
        return None

    dists = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
    d_std = float(np.sqrt(np.mean(dists ** 2)))
    if np.isfinite(d_std) and d_std > 1e-6:
        mask = dists <= d_std * float(sigma_factor) * 1.5
        if np.count_nonzero(mask) >= 3:
            pts = pts[mask]

    centered = pts - pts.mean(axis=0)
    try:
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        n = Vt[2, :].astype(np.float64)
    except Exception:
        return None

    n_len = float(np.linalg.norm(n))
    if not np.all(np.isfinite(n)) or n_len < DEPTH_EPS:
        return None
    return n / n_len


def calculate_surface_normal_and_angles(depth_map, cx, cy, theta_deg, w=None,
                                        roi_size=None, sigma_factor=None,
                                        preprocessed_depth=None, cfg=None,
                                        fx=None, fy=None, cx_cam=None, cy_cam=None,
                                        contact_search_radius=None):
    """
    Calculate surface normal, centroid, and grasp depth in camera coordinates.
    When grasp width w is provided, samples physical contact points (p1, p2) along the
    closing axis to compute true 3D contact depths and 3D grasp centroid.
    """
    c = _cfg(cfg)
    if roi_size is None:
        roi_size = c.roi_size
    if sigma_factor is None:
        sigma_factor = c.svd_sigma_factor
    if contact_search_radius is None:
        contact_search_radius = int(c.contact_depth_search_radius)
    fx, fy, cx_cam, cy_cam = _intrinsics(c, fx, fy, cx_cam, cy_cam)

    h, w_img = depth_map.shape[:2]
    cx_int, cy_int = int(round(cx)), int(round(cy))
    if not (0 <= cx_int < w_img and 0 <= cy_int < h):
        return None, None, None, np.array([0, 0, -1]), None, 0.0

    clean_depth = preprocessed_depth if preprocessed_depth is not None else preprocess_depth(depth_map, cfg=c)

    # 1. Sample depths at the two physical contact points (rim/contour)
    z1, z2 = None, None
    if w is not None:
        ang = math.radians(theta_deg)
        dx, dy = math.cos(ang) * w / 2.0, math.sin(ang) * w / 2.0
        p1 = (cx - dx, cy - dy)
        p2 = (cx + dx, cy + dy)
        z1 = get_contact_depth_at(clean_depth, p1[0], p1[1], max_search_radius=contact_search_radius)
        if z1 is None:
            z1 = get_contact_depth_at(depth_map, p1[0], p1[1], max_search_radius=contact_search_radius)
        z2 = get_contact_depth_at(clean_depth, p2[0], p2[1], max_search_radius=contact_search_radius)
        if z2 is None:
            z2 = get_contact_depth_at(depth_map, p2[0], p2[1], max_search_radius=contact_search_radius)

    # 2. Determine 3D grasp center depth and centroid
    zc_raw = float(clean_depth[cy_int, cx_int]) if clean_depth[cy_int, cx_int] > DEPTH_EPS else 0.0
    if zc_raw <= DEPTH_EPS and depth_map[cy_int, cx_int] > DEPTH_EPS:
        zc_raw = float(depth_map[cy_int, cx_int])

    if z1 is not None and z2 is not None:
        P1_3d = unproject_cam(p1[0], p1[1], z1, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
        P2_3d = unproject_cam(p2[0], p2[1], z2, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
        C_3d = (P1_3d + P2_3d) / 2.0
        z_center = float(C_3d[2])
        centroid = C_3d
    elif z1 is not None:
        z_center = float(z1)
        centroid = unproject_cam(cx, cy, z1, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
    elif z2 is not None:
        z_center = float(z2)
        centroid = unproject_cam(cx, cy, z2, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
    elif zc_raw > DEPTH_EPS:
        z_center = zc_raw
        centroid = unproject_cam(cx, cy, z_center, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
    else:
        zc_searched = get_contact_depth_at(depth_map, cx, cy, max_search_radius=contact_search_radius)
        if zc_searched is not None:
            z_center = zc_searched
            centroid = unproject_cam(cx, cy, z_center, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
        else:
            return None, None, None, np.array([0, 0, -1]), None, 0.0

    # 3. Robust local surface normal estimation (adaptive patch)
    curr_roi = max(2, int(roi_size))
    vs, us, zs = [], [], []
    for test_roi in [curr_roi, curr_roi + 2, curr_roi + 4]:
        u_min, u_max = max(0, cx_int - test_roi), min(w_img, cx_int + test_roi + 1)
        v_min, v_max = max(0, cy_int - test_roi), min(h, cy_int + test_roi + 1)
        sub = clean_depth[v_min:v_max, u_min:u_max]
        v_idx, u_idx = np.where(sub > DEPTH_EPS)
        if len(v_idx) >= 6:
            vs = v_idx + v_min
            us = u_idx + u_min
            zs = sub[v_idx, u_idx].astype(np.float64)
            break

    if len(zs) < 4:
        for test_roi in [curr_roi, curr_roi + 2, curr_roi + 4]:
            u_min, u_max = max(0, cx_int - test_roi), min(w_img, cx_int + test_roi + 1)
            v_min, v_max = max(0, cy_int - test_roi), min(h, cy_int + test_roi + 1)
            sub = depth_map[v_min:v_max, u_min:u_max]
            v_idx, u_idx = np.where(sub > DEPTH_EPS)
            if len(v_idx) >= 4:
                vs = v_idx + v_min
                us = u_idx + u_min
                zs = sub[v_idx, u_idx].astype(np.float64)
                break

    if len(zs) < 3:
        normal_cam = np.array([0.0, 0.0, -1.0])
        return 0.0, 0.0, None, normal_cam, centroid, z_center

    xs = (us - cx_cam) * zs / fx
    ys = (vs - cy_cam) * zs / fy
    points = np.stack([xs, ys, zs], axis=1)

    normal_cam = _svd_plane_normal(points, sigma_factor=sigma_factor)
    if normal_cam is None:
        normal_cam = np.array([0.0, 0.0, -1.0])
    elif normal_cam[2] > 0:
        normal_cam = -normal_cam

    yaw_rad = np.radians(theta_deg)
    ccos, ssin = np.cos(yaw_rad), np.sin(yaw_rad)
    nx_rot =  ccos * normal_cam[0] + ssin * normal_cam[1]
    ny_rot = -ssin * normal_cam[0] + ccos * normal_cam[1]
    nz_rot =  normal_cam[2]

    roll = np.degrees(np.arctan2(ny_rot, -nz_rot))
    pitch = np.degrees(np.arctan2(-nx_rot, -nz_rot))

    return roll, pitch, points, normal_cam, centroid, z_center


def calculate_grasp_3d_pose(depth_map, cx, cy, theta_deg, w_2d,
                            roi_size=None, sigma_factor=None,
                            preprocessed_depth=None, cfg=None,
                            fx=None, fy=None, cx_cam=None, cy_cam=None):
    c = _cfg(cfg)
    fx, fy, cx_cam, cy_cam = _intrinsics(c, fx, fy, cx_cam, cy_cam)
    clean_depth = preprocessed_depth if preprocessed_depth is not None else preprocess_depth(depth_map, cfg=c)
    roll, pitch, points, normal_cam, centroid, z_center = calculate_surface_normal_and_angles(
        depth_map, cx, cy, theta_deg, w=w_2d, roi_size=roi_size,
        sigma_factor=sigma_factor, preprocessed_depth=clean_depth, cfg=c,
        fx=fx, fy=fy, cx_cam=cx_cam, cy_cam=cy_cam
    )
    if centroid is None or z_center <= DEPTH_EPS:
        return None

    # Ensure surface normal is strictly a unit vector
    n_norm = float(np.linalg.norm(normal_cam))
    n_unit = normal_cam / n_norm if n_norm > DEPTH_EPS else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    ang = math.radians(theta_deg)
    dx, dy = math.cos(ang) * w_2d / 2.0, math.sin(ang) * w_2d / 2.0
    p1 = (cx - dx, cy - dy)
    p2 = (cx + dx, cy + dy)
    z1 = get_contact_depth_at(clean_depth, p1[0], p1[1], cfg=c) or get_contact_depth_at(depth_map, p1[0], p1[1], cfg=c)
    z2 = get_contact_depth_at(clean_depth, p2[0], p2[1], cfg=c) or get_contact_depth_at(depth_map, p2[0], p2[1], cfg=c)

    if z1 is not None and z2 is not None:
        P1_3d = unproject_cam(p1[0], p1[1], z1, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
        P2_3d = unproject_cam(p2[0], p2[1], z2, fx=fx, fy=fy, cx=cx_cam, cy=cy_cam)
        w_3d = float(np.linalg.norm(P1_3d - P2_3d))
        C_3d = (P1_3d + P2_3d) / 2.0
        d_close = (P1_3d - P2_3d) / (w_3d if w_3d > DEPTH_EPS else 1.0)
    else:
        w_3d = float(w_2d * z_center / fx)
        C_3d = centroid
        d_raw = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        d_ortho = d_raw - np.dot(d_raw, n_unit) * n_unit
        d_len = float(np.linalg.norm(d_ortho))
        d_close = d_ortho / d_len if d_len > 1e-4 else np.array([1.0, 0.0, 0.0])

    return {
        "centroid": C_3d,
        "z_center": float(C_3d[2]),
        "w_3d": w_3d,
        "normal": n_unit,
        "roll": roll,
        "pitch": pitch,
        "d_close": d_close,
        "theta": theta_deg,
    }


def _reject(trace, rule_id, detail="", evaluate_all=False):
    """Record a rule rejection. In standard mode, exits immediately.
    In ablation mode (evaluate_all=True), logs all failing rules in trace['failed_rules'].
    """
    if trace is not None:
        if "rule" not in trace or trace["rule"] is None:
            trace["rule"] = rule_id
            trace["detail"] = detail
        failed = trace.setdefault("failed_rules", {})
        if rule_id not in failed:
            failed[rule_id] = detail
    return False


def build_gripper_from_normal(centroid, normal_cam, theta_deg, w_3d,
                              finger_len=None, wrist_len=None,
                              d_close_vec=None, finger_offset=None, cfg=None):
    c = _cfg(cfg)
    if finger_len is None:
        finger_len = c.finger_len
    if wrist_len is None:
        wrist_len = c.wrist_len
    if finger_offset is None:
        finger_offset = c.finger_radius_m + c.finger_surface_pad_m

    n = np.asarray(normal_cam, dtype=np.float64)
    _norm = float(np.linalg.norm(n))
    if not np.all(np.isfinite(n)) or _norm < DEPTH_EPS:
        n = np.array([0.0, 0.0, -1.0])
    else:
        n = n / _norm
    C = np.asarray(centroid, dtype=np.float64)

    if d_close_vec is not None:
        d = np.asarray(d_close_vec, dtype=np.float64)
        d_ortho = d - np.dot(d, n) * n
        d_len = float(np.linalg.norm(d_ortho))
        if d_len > 1e-4:
            d = d_ortho / d_len
        else:
            d = np.cross(n, np.array([0.0, 0.0, 1.0])) if abs(n[2]) < 0.9 else np.cross(n, np.array([1.0, 0.0, 0.0]))
            d = d / float(np.linalg.norm(d))
    else:
        t = math.radians(theta_deg)
        d_raw = np.array([math.cos(t), math.sin(t), 0.0], dtype=np.float64)
        d_ortho = d_raw - np.dot(d_raw, n) * n
        d_len = float(np.linalg.norm(d_ortho))
        if d_len > 1e-4:
            d = d_ortho / d_len
        else:
            if abs(n[2]) < 0.9:
                d = np.cross(n, np.array([0.0, 0.0, 1.0]))
            else:
                d = np.cross(n, np.array([1.0, 0.0, 0.0]))
            d = d / float(np.linalg.norm(d))

    # Expand width by 2 * finger_offset so the 3D cylinder tubes sit outside the surface.
    w_eff = float(w_3d) + 2.0 * float(finger_offset)

    P1 = C + (w_eff / 2.0) * d
    P2 = C - (w_eff / 2.0) * d
    Q1 = P1 + finger_len * n
    Q2 = P2 + finger_len * n
    M  = C + finger_len * n
    W  = M + wrist_len * n

    return [(P1, Q1), (P2, Q2), (Q1, Q2), (M, W)]


def cast_chord_cylinder_kdtree(kdtree, O1, O2, max_len, tube_radius=None, cfg=None):
    """Single-shot cylindrical raycast along chord O1 -> O2 using KD-tree radius search."""
    if tube_radius is None:
        tube_radius = _cfg(cfg).cloud_ray_radius_m
    O1 = np.asarray(O1, dtype=np.float64)
    O2 = np.asarray(O2, dtype=np.float64)
    L = float(max_len)
    if L <= 1e-6 or kdtree is None:
        return float("inf"), float("inf")

    r2 = float(tube_radius * tube_radius)
    search_rad = math.sqrt(L * L + r2)

    k1, idx1, d1_sq_list = kdtree.search_radius_vector_3d(O1, search_rad)
    if k1 == 0:
        return float("inf"), float("inf")

    k2, idx2, d2_sq_list = kdtree.search_radius_vector_3d(O2, search_rad)
    if k2 == 0:
        return float("inf"), float("inf")

    idx1_arr = np.asarray(idx1, dtype=np.int64)
    idx2_arr = np.asarray(idx2, dtype=np.int64)
    d1_sq = np.asarray(d1_sq_list, dtype=np.float64)
    d2_sq = np.asarray(d2_sq_list, dtype=np.float64)

    common_idx, pos1, pos2 = np.intersect1d(idx1_arr, idx2_arr, assume_unique=True, return_indices=True)
    if len(common_idx) == 0:
        return float("inf"), float("inf")

    d1_c = d1_sq[pos1]
    d2_c = d2_sq[pos2]

    t = (d1_c - d2_c + L * L) / (2.0 * L)
    d_perp_sq = np.maximum(0.0, d1_c - (t * t))

    in_cyl = (d_perp_sq <= r2) & (t >= 0.0) & (t <= L)
    if not np.any(in_cyl):
        return float("inf"), float("inf")

    t_hits = t[in_cyl]
    raw_t1 = float(np.min(t_hits))
    raw_t2 = float(L - np.max(t_hits))
    return raw_t1, raw_t2


def min_segment_distance_kdtree(kdtree, A, B, max_clearance=None, cfg=None):
    """Exact continuous 3D distance from line segment A -> B to the point cloud."""
    if max_clearance is None:
        max_clearance = _cfg(cfg).rule_clearance_search_margin_m
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    L = float(np.linalg.norm(B - A))
    if kdtree is None:
        return float("inf")
    if L <= 1e-6:
        k, _, d2 = kdtree.search_knn_vector_3d(A, 1)
        return math.sqrt(float(d2[0])) if k > 0 else float("inf")

    r_Band = float(max_clearance)
    search_rad = math.sqrt(L * L + r_Band * r_Band)

    k1, idx1, d1_sq_list = kdtree.search_radius_vector_3d(A, search_rad)
    if k1 == 0:
        return float("inf")

    k2, idx2, d2_sq_list = kdtree.search_radius_vector_3d(B, search_rad)
    if k2 == 0:
        return float("inf")

    idx1_arr = np.asarray(idx1, dtype=np.int64)
    idx2_arr = np.asarray(idx2, dtype=np.int64)
    d1_sq = np.asarray(d1_sq_list, dtype=np.float64)
    d2_sq = np.asarray(d2_sq_list, dtype=np.float64)

    common_idx, pos1, pos2 = np.intersect1d(idx1_arr, idx2_arr, assume_unique=True, return_indices=True)
    if len(common_idx) == 0:
        return float("inf")

    d1_c = d1_sq[pos1]
    d2_c = d2_sq[pos2]

    t = (d1_c - d2_c + L * L) / (2.0 * L)

    dist_sq = np.where(
        t <= 0.0,
        d1_c,
        np.where(t >= L, d2_c, np.maximum(0.0, d1_c - (t * t))),
    )
    return math.sqrt(float(np.min(dist_sq)))


def is_valid_grasp_3d(centroid, z_center, w_3d, normal, center_world,
                      wrist_cam=None, segments_world=None, kdtree=None,
                      view_name=None, n_world=None, view_looks=None, max_width=None,
                      min_width=None, d_close=None, cloud_pts=None, trace=None,
                      evaluate_all=False, cfg=None):
    """Validate one 3D grasp proposal against the 9-rule ladder (R01..R09).
    When evaluate_all=True, evaluates every rule independently without early-exiting
    so ablation studies can measure exact rule overlaps and unique kills.
    """
    c = _cfg(cfg)
    disabled = set(getattr(c, "disabled_rules", []) or [])
    if trace is not None:
        trace.setdefault("failed_rules", {})

    try:
        # Basic numerical guard (non-finite / missing pose is a P01 reconstruction failure)
        if centroid is None or z_center is None or normal is None or center_world is None:
            return False
        centroid = np.asarray(centroid, dtype=float)
        normal = np.asarray(normal, dtype=float)
        center_world = np.asarray(center_world, dtype=float)
        n_len = float(np.linalg.norm(normal))
        if (not np.all(np.isfinite(centroid)) or not np.all(np.isfinite(normal))
                or not np.all(np.isfinite(center_world)) or n_len < DEPTH_EPS
                or float(z_center) <= DEPTH_EPS or float(w_3d) <= DEPTH_EPS):
            return False
        n_unit = normal / n_len

        # R01 - GripperStrokeBounds: Keep opening within physical jaw limits
        limit_w = max_width if max_width is not None else c.max_gripper_width
        min_w = min_width if min_width is not None else c.min_grasp_width_3d
        if "R01" not in disabled and (float(w_3d) < min_w or float(w_3d) > limit_w):
            w_mm = float(w_3d) * 1000.0
            side = "below the minimum" if float(w_3d) < min_w else "above the maximum"
            _reject(
                trace, "R01",
                f"opening {w_mm:.1f} mm is {side} of [{min_w * 1000.0:.1f}, {limit_w * 1000.0:.1f}] mm",
                evaluate_all=evaluate_all,
            )
            if not evaluate_all:
                return False

        # R02 - OpticalGrazingAndWristCheck: Reject grazing normals and inverted wrists
        nz_cam = -float(n_unit[2])
        min_optical_cos = math.cos(math.radians(c.max_grazing_deg))
        r02_failed = False
        if "R02" not in disabled and nz_cam < min_optical_cos:
            tilt_deg = float(np.degrees(np.arccos(np.clip(nz_cam, -1.0, 1.0))))
            _reject(
                trace, "R02",
                f"normal {tilt_deg:.0f} deg off optical axis (nz={nz_cam:.3f} < {min_optical_cos:.2f})",
                evaluate_all=evaluate_all,
            )
            r02_failed = True
        elif "R02" not in disabled and wrist_cam is not None:
            w_cam = np.asarray(wrist_cam, dtype=float)
            if w_cam[2] >= centroid[2]:
                _reject(
                    trace, "R02",
                    f"wrist z={w_cam[2]:.4f} m behind centre z={centroid[2]:.4f} m",
                    evaluate_all=evaluate_all,
                )
                r02_failed = True
        if r02_failed and not evaluate_all:
            return False

        # R03 - FrictionConeAlignment: Keep closing axis within Coulomb friction cone
        if d_close is not None:
            d_norm = np.asarray(d_close, dtype=float)
            d_len = float(np.linalg.norm(d_norm))
            if d_len > 1e-5:
                d_unit = d_norm / d_len
                sin_skew = abs(float(np.dot(n_unit, d_unit)))
                max_skew_sin = math.sin(math.atan(c.friction_coeff_mu))
                friction_cone_deg = math.degrees(math.atan(c.friction_coeff_mu))
                if "R03" not in disabled and sin_skew > max_skew_sin:
                    skew_deg = float(np.degrees(np.arcsin(np.clip(sin_skew, 0.0, 1.0))))
                    _reject(
                        trace, "R03",
                        f"|n.d_close|={sin_skew:.3f} > {max_skew_sin:.2f} "
                        f"({skew_deg:.1f} deg skew exceeds {friction_cone_deg:.1f} deg)",
                        evaluate_all=evaluate_all,
                    )
                    if not evaluate_all:
                        return False

        # R04 - OptimalCameraViewSelection: Yield face to a better-aligned camera view
        if "R04" not in disabled and view_name is not None and n_world is not None and view_looks is not None:
            nw_arr = np.asarray(n_world, dtype=float)
            nw_len = float(np.linalg.norm(nw_arr))
            nw_unit = nw_arr / nw_len if nw_len > DEPTH_EPS else nw_arr
            alignments = {
                v_other: -float(np.dot(nw_unit, look_vec))
                for v_other, look_vec in view_looks.items()
            }
            best_view = max(alignments, key=alignments.get)
            curr_align = alignments.get(view_name, nz_cam)
            best_align = alignments[best_view]
            min_align_cos = math.cos(math.radians(c.view_min_alignment_deg))
            if best_align > min_align_cos and curr_align < (best_align - c.view_switch_margin_cos):
                _reject(
                    trace, "R04",
                    f"'{best_view}' sees this face at {best_align:.2f} vs {curr_align:.2f} here",
                    evaluate_all=evaluate_all,
                )
                if not evaluate_all:
                    return False

        # R05 .. R09 - Pure KD-Tree Cylindrical Raycast, Capsule Collision & Contact Normals
        if segments_world is not None and len(segments_world) >= 4 and kdtree is not None:
            P1 = np.asarray(segments_world[0][0], dtype=float)
            Q1 = np.asarray(segments_world[0][1], dtype=float)
            P2 = np.asarray(segments_world[1][0], dtype=float)
            Q2 = np.asarray(segments_world[1][1], dtype=float)
            M  = np.asarray(segments_world[3][0], dtype=float)
            W  = np.asarray(segments_world[3][1], dtype=float)

            chord_v = P2 - P1
            chord_len = float(np.linalg.norm(chord_v))
            if chord_len < 1e-5:
                _reject(trace, "R05", "degenerate chord (zero length)", evaluate_all=evaluate_all)
                if not evaluate_all:
                    return False
            else:
                n_world_unit = np.asarray(n_world, dtype=float) if n_world is not None else np.array([0.0, 0.0, 1.0])
                nw_norm = float(np.linalg.norm(n_world_unit))
                if nw_norm > DEPTH_EPS:
                    n_world_unit = n_world_unit / nw_norm
                bite_offset = -float(c.chord_bite_offset_m) * n_world_unit

                chord_dir = chord_v / chord_len
                pad_m = float(c.chord_pad_m)
                O1 = (P1 + bite_offset) - pad_m * chord_dir
                O2 = (P2 + bite_offset) + pad_m * chord_dir
                max_ray_len = chord_len + 2.0 * pad_m

                raw_t1, raw_t2 = cast_chord_cylinder_kdtree(
                    kdtree, O1, O2, max_ray_len, tube_radius=c.cloud_ray_radius_m
                )

                hit1 = np.isfinite(raw_t1) and (0.0 <= raw_t1 <= max_ray_len)
                hit2 = np.isfinite(raw_t2) and (0.0 <= raw_t2 <= max_ray_len)

                t1 = float(raw_t1 - pad_m) if hit1 else float("inf")
                t2 = float(raw_t2 - pad_m) if hit2 else float("inf")

                # R05 - SolidChordOccupancy
                r05_failed = False
                if "R05" not in disabled:
                    if not (hit1 and hit2):
                        _reject(
                            trace, "R05",
                            f"chord cylinder misses solid material (hit1={hit1}, hit2={hit2})",
                            evaluate_all=evaluate_all,
                        )
                        r05_failed = True
                    else:
                        thick = chord_len - t1 - t2
                        if thick <= float(c.min_chord_thickness_m):
                            _reject(
                                trace, "R05",
                                f"first-hit interval only {thick * 1000.0:.1f} mm",
                                evaluate_all=evaluate_all,
                            )
                            r05_failed = True
                if r05_failed and not evaluate_all:
                    return False

                # R06 - LocalFeatureSymmetry (evaluates when both chord hits exist)
                if hit1 and hit2 and "R06" not in disabled:
                    if chord_len < float(c.narrow_feature_width_m) and abs(t1 - t2) > float(c.max_chord_asymmetry_m):
                        _reject(
                            trace, "R06",
                            f"one-sided fit: chord {chord_len * 1000.0:.1f} mm, |t1-t2|={abs(t1 - t2) * 1000.0:.1f} mm",
                            evaluate_all=evaluate_all,
                        )
                        if not evaluate_all:
                            return False

                # R07 - FingertipSurfaceContact
                if hit1 and hit2 and "R07" not in disabled:
                    tip_gap = float(max(t1, t2))
                    tip_tol = float(c.tip_contact_extra_tol_m) + float(c.finger_radius_m + c.finger_surface_pad_m)
                    if tip_gap > tip_tol:
                        _reject(
                            trace, "R07",
                            f"tip-to-surface gap {tip_gap * 1000.0:.1f} mm > {tip_tol * 1000.0:.1f} mm",
                            evaluate_all=evaluate_all,
                        )
                        if not evaluate_all:
                            return False

                # R08 - GripperBodyCollisionFree (always checks palm/wrist AND finger shafts)
                r08_failed = False
                if "R08" not in disabled:
                    if hit1 and hit2 and min(t1, t2) < 0.0:
                        _reject(
                            trace, "R08",
                            f"fingertip buried inside object along chord (min_t={min(t1, t2) * 1000.0:.2f} mm < 0.0 mm)",
                            evaluate_all=evaluate_all,
                        )
                        r08_failed = True
                    palm_clear = float(c.palm_clearance_mult) * float(c.finger_radius_m)
                    shaft_clear = float(c.shaft_clearance_mult) * float(c.finger_radius_m)
                    d_palm = min_segment_distance_kdtree(kdtree, Q1, Q2, max_clearance=c.rule_clearance_search_margin_m)
                    d_wrist = min_segment_distance_kdtree(kdtree, M, W, max_clearance=c.rule_clearance_search_margin_m)
                    if min(d_palm, d_wrist) < palm_clear:
                        _reject(
                            trace, "R08",
                            f"palm/wrist tube {min(d_palm, d_wrist) * 1000.0:.2f} mm < {palm_clear * 1000.0:.2f} mm",
                            evaluate_all=evaluate_all,
                        )
                        r08_failed = True
                    d_f1 = min_segment_distance_kdtree(kdtree, P1, Q1, max_clearance=c.rule_clearance_search_margin_m)
                    d_f2 = min_segment_distance_kdtree(kdtree, P2, Q2, max_clearance=c.rule_clearance_search_margin_m)
                    if min(d_f1, d_f2) < shaft_clear:
                        _reject(
                            trace, "R08",
                            f"finger tube {min(d_f1, d_f2) * 1000.0:.2f} mm < {shaft_clear * 1000.0:.2f} mm",
                            evaluate_all=evaluate_all,
                        )
                        r08_failed = True
                if r08_failed and not evaluate_all:
                    return False

                # R09 - AntipodalContactNormals
                if hit1 and hit2 and cloud_pts is not None and "R09" not in disabled:
                    H1 = O1 + raw_t1 * chord_dir
                    H2 = O2 - raw_t2 * chord_dir
                    roi_rad_3d = float(c.contact_normal_roi_rad_m)
                    k_h1, idx_h1, _ = kdtree.search_radius_vector_3d(H1, roi_rad_3d)
                    k_h2, idx_h2, _ = kdtree.search_radius_vector_3d(H2, roi_rad_3d)
                    if k_h1 >= int(c.contact_normal_min_neighbors) and k_h2 >= int(c.contact_normal_min_neighbors):
                        n1_w = _svd_plane_normal(cloud_pts[np.asarray(idx_h1, dtype=np.int64)], sigma_factor=c.svd_sigma_factor)
                        n2_w = _svd_plane_normal(cloud_pts[np.asarray(idx_h2, dtype=np.int64)], sigma_factor=c.svd_sigma_factor)
                        if n1_w is not None and float(np.dot(n1_w, -chord_dir)) < 0.0:
                            n1_w = -n1_w
                        if n2_w is not None and float(np.dot(n2_w, chord_dir)) < 0.0:
                            n2_w = -n2_w
                        if n1_w is not None and n2_w is not None:
                            cos_opp = float(np.clip(np.dot(n1_w, n2_w), -1.0, 1.0))
                            opp_deg = float(np.degrees(np.arccos(cos_opp)))
                            if opp_deg < float(c.min_contact_normal_opp_deg):
                                _reject(
                                    trace, "R09",
                                    f"contact normals angle {opp_deg:.1f} deg < {c.min_contact_normal_opp_deg:.0f} deg",
                                    evaluate_all=evaluate_all,
                                )
                                if not evaluate_all:
                                    return False

        if trace is not None and trace.get("failed_rules"):
            return False
        return True
    except Exception as exc:
        return _reject(trace, "R00", f"validator exception: {exc}", evaluate_all=evaluate_all)


# --- 3. Open3D Plotting & Visualization ---
def create_lineset(segments, color=(1.0, 0.0, 1.0)):
    pts, lines = [], []
    for a, b in segments:
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            continue
        if float(np.linalg.norm(b - a)) <= DEPTH_EPS:
            continue
        idx = len(pts)
        pts.extend([a, b])
        lines.append([idx, idx + 1])

    ls = o3d.geometry.LineSet()
    if not lines:
        ls.points = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=float))
        ls.lines = o3d.utility.Vector2iVector(np.zeros((0, 2), dtype=np.int32))
        ls.colors = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=float))
        return ls
    ls.points = o3d.utility.Vector3dVector(np.asarray(pts, float))
    ls.lines = o3d.utility.Vector2iVector(np.asarray(lines, np.int32))
    ls.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(color, float), (len(lines), 1)))
    return ls


def create_tube_mesh(segments, radius=None, color=(1.0, 0.0, 1.0), resolution=12, cfg=None):
    """Build a single merged TriangleMesh of cylinders from grasp segments."""
    c = _cfg(cfg)
    if radius is None:
        radius = c.grasp_tube_radius
    radius = float(radius)
    if not (np.isfinite(radius) and radius > 0):
        radius = float(c.grasp_tube_radius)
    color_arr = np.asarray(color, dtype=float)[:3]
    z_axis = np.array([0.0, 0.0, 1.0])
    meshes = []
    for a, b in segments:
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            continue
        d = b - a
        length = float(np.linalg.norm(d))
        if length <= DEPTH_EPS:
            continue
        cyl = o3d.geometry.TriangleMesh.create_cylinder(
            radius=radius, height=length, resolution=int(resolution), split=1
        )
        cyl.compute_vertex_normals()

        dn = d / length
        v = np.cross(z_axis, dn)
        cdot = float(np.dot(z_axis, dn))
        if float(np.linalg.norm(v)) < 1e-9:
            R = np.eye(3) if cdot > 0 else o3d.geometry.get_rotation_matrix_from_axis_angle(
                np.array([1.0, 0.0, 0.0]) * math.pi
            )
        else:
            axis = v / float(np.linalg.norm(v))
            angle = math.atan2(float(np.linalg.norm(v)), cdot)
            R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)
        cyl.rotate(R, center=(0.0, 0.0, 0.0))
        cyl.translate((a + b) / 2.0)
        cyl.paint_uniform_color(color_arr)
        meshes.append(cyl)

    if not meshes:
        return None
    merged = meshes[0]
    for m in meshes[1:]:
        merged += m
    return merged


def build_grasp_geometry(segments, color=(1.0, 0.0, 1.0), style=None, radius=None, cfg=None):
    """Build one grasp annotation geometry (TriangleMesh or LineSet)."""
    c = _cfg(cfg)
    if style is None:
        style = c.grasp_annotation_style
    if radius is None:
        radius = c.grasp_tube_radius
    if str(style).lower() == "line":
        ls = create_lineset(segments, color=color)
        return ls if len(np.asarray(ls.lines)) > 0 else None
    return create_tube_mesh(segments, radius=radius, color=color, cfg=c)


def render_multi_angle_3d(geometry, gripper_geoms, output_path, title="3D Grasps",
                          width=480, height=360, background=(0.08, 0.08, 0.10)):
    """Renders a 6-view 3D montage of the object with overlaid 3D grippers."""
    try:
        vis = o3d.visualization.Visualizer()
        created = vis.create_window(visible=False, width=width, height=height)
        if not created:
            return None
        vis.add_geometry(geometry)
        for g in gripper_geoms:
            if g is not None:
                vis.add_geometry(g)

        opt = vis.get_render_option()
        opt.background_color = np.asarray(background, dtype=float)
        opt.light_on = True

        bbox = geometry.get_axis_aligned_bounding_box()
        center = bbox.get_center()

        view_angles = [
            ("Perspective 3D", [0.75, -0.65, 0.65], [0.0, 0.0, 1.0], False),
            ("Top View", [0.0, -0.001, 1.0], [0.0, -1.0, 0.0], True),
            ("Behind View", [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], True),
            ("Left View", [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], True),
            ("Front View", [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], True),
            ("Right View", [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], True),
        ]

        rendered_frames = []
        ctr = vis.get_view_control()

        for label, front, up, flip_x in view_angles:
            ctr.set_lookat(center)
            ctr.set_front(front)
            ctr.set_up(up)
            ctr.set_zoom(0.75)
            vis.poll_events()
            vis.update_renderer()
            buf = np.asarray(vis.capture_screen_float_buffer(do_render=True))
            bgr = (buf * 255).astype(np.uint8)[:, :, ::-1]
            bgr = np.ascontiguousarray(bgr)
            if flip_x:
                bgr = cv2.flip(bgr, 1)
            cv2.putText(bgr, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            rendered_frames.append(bgr)

        vis.destroy_window()

        row1 = np.hstack([rendered_frames[0], rendered_frames[1], rendered_frames[2]])
        row2 = np.hstack([rendered_frames[3], rendered_frames[4], rendered_frames[5]])
        montage = np.vstack([row1, row2])

        banner = np.full((50, montage.shape[1], 3), 32, dtype=np.uint8)
        header_text = f"{title} - {len(gripper_geoms)} Validated 3D Grasps"
        cv2.putText(banner, header_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 200), 2, cv2.LINE_AA)
        final_img = np.vstack([banner, montage])

        import os
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, final_img)
        print(f"  -> Saved 6-view 3D grasp visualization: {output_path}")
        return output_path
    except Exception as e:
        print(f"  [Warning] Could not render 3D snapshot: {e}")
        return None
