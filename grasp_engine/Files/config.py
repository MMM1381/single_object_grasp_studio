"""
config.py
---------
Central schema, factory defaults, and runtime loader for the single-object
grasp diagnostic studio.

Every tunable in the grasp engine reads from a ``SimpleNamespace`` returned by
:func:`load_config`. There are no frozen module-level runtime defaults: the
UPPERCASE names below only feed ``FACTORY_DEFAULTS`` (kept for legacy imports),
and every pipeline function resolves its value from ``cfg.<key>`` at call time.

``PARAM_SCHEMA`` is the single source of truth for the GUI tuner. Each entry is:

    key -> {"group", "label", "default", "unit", "min"?, "max"?, "step"?,
            "choices"?, "tooltip"?}
"""

import json
import os
from types import SimpleNamespace

# ---------------------------------------------------------------------------
# Non-tunable data (palettes / registries)
# ---------------------------------------------------------------------------
ALL_VIEWS = (
    "top", "front", "front_left", "left", "behind_left",
    "behind", "behind_right", "right", "front_right",
)

VIEW_COLORS = {
    "top":          (0.90, 0.22, 0.21),
    "front":        (0.24, 0.75, 0.35),
    "front_left":   (0.15, 0.82, 0.78),
    "left":         (0.96, 0.62, 0.14),
    "behind_left":  (0.62, 0.38, 0.92),
    "behind":       (1.00, 0.41, 0.71),
    "behind_right": (0.85, 0.85, 0.20),
    "right":        (1.00, 1.00, 1.00),
    "front_right":  (0.30, 0.58, 1.00),
}

RULE_TITLES = {
    "R01": "GripperStrokeBounds: Keep opening within physical jaw limits",
    "R02": "OpticalGrazingAndWristCheck: Reject grazing normals and inverted wrists",
    "R03": "FrictionConeAlignment: Keep closing axis within Coulomb friction cone",
    "R04": "OptimalCameraViewSelection: Yield face to a better-aligned camera view",
    "R05": "SolidChordOccupancy: Require solid material along the closing chord",
    "R06": "LocalFeatureSymmetry: Reject asymmetric fits on narrow features",
    "R07": "FingertipSurfaceContact: Require both fingertips near object surface",
    "R08": "GripperBodyCollisionFree: Keep palm bar and finger shafts collision-free",
    "R09": "AntipodalContactNormals: Require opposing contact normals (~180 deg)",
}
GRASP_RULE_IDS = tuple(RULE_TITLES.keys())


def _p(group, label, default, unit="", minimum=None, maximum=None, step=None,
       tooltip="", choices=None):
    """Build one schema entry."""
    meta = {"group": group, "label": label, "default": default, "unit": unit}
    if minimum is not None:
        meta["min"] = minimum
    if maximum is not None:
        meta["max"] = maximum
    if step is not None:
        meta["step"] = step
    if choices is not None:
        meta["choices"] = choices
    if tooltip:
        meta["tooltip"] = tooltip
    return meta


_SCHEMA_ITEMS = [
    # =========================================================================
    # 1. Point cloud preprocessing & upsampling
    # =========================================================================
    ("upsample_method", _p(
        "point_cloud", "Upsampling method", "none",
        choices=["none", "knn_midpoint", "local_plane_fill"],
        tooltip="Geometry-preserving densification applied to the TARGET cloud only. "
                "'none' keeps the raw cloud; 'knn_midpoint' inserts edge midpoints "
                "within local neighborhoods; 'local_plane_fill' fits a local plane "
                "and samples it. Neither balloons outward like Poisson.")),
    ("upsample_factor", _p(
        "point_cloud", "Upsampling factor", 2, unit="x",
        minimum=1, maximum=8, step=1,
        tooltip="Target density multiplier. Final count is still capped by upsample_max_points.")),
    ("upsample_k_neighbors", _p(
        "point_cloud", "Upsampling k-neighbors", 8,
        minimum=2, maximum=30, step=1,
        tooltip="Nearest neighbors used for midpoint / local-plane fitting.")),
    ("upsample_max_edge_mm", _p(
        "point_cloud", "Max edge length", 8.0, unit="mm",
        minimum=1.0, maximum=25.0, step=0.5,
        tooltip="Only point pairs closer than this are bridged with a midpoint, "
                "so upsampling never spans holes or jumps across the object.")),
    ("upsample_max_points", _p(
        "point_cloud", "Max upsampled points", 40000,
        minimum=1000, maximum=200000, step=1000,
        tooltip="Hard safety cap on the upsampled target cloud (UI speed).")),
    ("clean_outliers", _p(
        "point_cloud", "Clean outliers before projection", False,
        tooltip="Apply statistical + radial outlier removal inside build_view.")),
    ("outlier_nb_neighbors", _p(
        "point_cloud", "Outlier nb_neighbors", 20,
        minimum=2, maximum=100, step=1,
        tooltip="k-NN window for statistical outlier removal.")),
    ("outlier_std_ratio", _p(
        "point_cloud", "Outlier std_ratio", 3.0,
        minimum=0.5, maximum=6.0, step=0.1,
        tooltip="Standard-deviation multiplier for statistical outlier removal.")),
    ("outlier_radial_mult", _p(
        "point_cloud", "Outlier radial mult", 2.2,
        minimum=1.0, maximum=6.0, step=0.1,
        tooltip="Radial clamp multiplier around the 99th-percentile radius.")),

    # =========================================================================
    # 2. View projection & silhouette
    # =========================================================================
    ("image_size", _p(
        "projection", "Projection image size", 256, unit="px",
        minimum=64, maximum=1024, step=16,
        tooltip="Canonical square projection canvas. fx=fy is derived from this.")),
    ("target_span", _p(
        "projection", "Target object span", 200.0, unit="px",
        minimum=32.0, maximum=256.0, step=8.0,
        tooltip="Object fills ~this many pixels inside image_size.")),
    ("enable_culling", _p(
        "projection", "Hidden-point culling", True,
        tooltip="Enable Open3D hidden point removal for the projection.")),
    ("hpr_radius_mult", _p(
        "projection", "HPR radius multiplier", 100.0,
        minimum=10.0, maximum=500.0, step=10.0,
        tooltip="Hidden-point-removal sphere radius as a multiple of bounding-box diameter.")),
    ("bridge_kernel_size", _p(
        "projection", "Bridge kernel size", 5, unit="px",
        minimum=1, maximum=15, step=2,
        tooltip="Dilation kernel that bridges sparse point-cloud gaps before hole detection.")),
    ("close_kernel_size", _p(
        "projection", "Close kernel size", 3, unit="px",
        minimum=1, maximum=15, step=2,
        tooltip="Morphological close kernel applied after bridging.")),
    ("close_iterations", _p(
        "projection", "Close iterations", 2,
        minimum=0, maximum=6, step=1,
        tooltip="Number of morphological close iterations.")),
    ("min_hole_area", _p(
        "projection", "Structural hole min area", 40, unit="px",
        minimum=0, maximum=500, step=5,
        tooltip="Enclosed background regions smaller than this are treated as pinholes.")),
    ("speck_fraction", _p(
        "projection", "Speck removal fraction", 0.002,
        minimum=0.0, maximum=0.02, step=0.0005,
        tooltip="Components smaller than this fraction of the canvas are dropped as specks.")),
    ("auto_align_xy", _p(
        "projection", "Auto-align XY", True,
        tooltip="Rotate the camera frame to the principal XY axes of the object.")),

    # =========================================================================
    # 3. 2D grasp generation
    # =========================================================================
    ("mask_cleanup", _p(
        "grasp2d", "Mask cleanup mode", "light",
        choices=["none", "light"],
        tooltip="'light' removes tiny specks; 'none' uses the mask unchanged. "
                "(The classic sanitize_mask only supports none/light.)")),
    ("mask_min_component_area", _p(
        "grasp2d", "Mask min component area", 40, unit="px",
        minimum=1, maximum=1000, step=1,
        tooltip="Components smaller than this are dropped during mask cleanup.")),
    ("mask_morph_kernel_size", _p(
        "grasp2d", "Mask morph kernel", 3, unit="px",
        minimum=1, maximum=15, step=2,
        tooltip="Morphological close kernel for mask cleanup.")),
    ("geometry_angle_tolerance", _p(
        "grasp2d", "Geometry angle tolerance", 10.0, unit="deg",
        minimum=0.0, maximum=45.0, step=0.5,
        tooltip="Angular tolerance of geometric keypoint checks.")),
    ("middle_points_dist", _p(
        "grasp2d", "Skeleton search spacing", 35.0, unit="px",
        minimum=5.0, maximum=100.0, step=1.0,
        tooltip="Spacing between search points along skeleton branches (256-space).")),
    ("prune_distance", _p(
        "grasp2d", "Duplicate prune distance", 20.0, unit="px",
        minimum=1.0, maximum=100.0, step=1.0,
        tooltip="Duplicate-grasp distance threshold.")),
    ("prune_angle", _p(
        "grasp2d", "Duplicate prune angle", 30.0, unit="deg",
        minimum=1.0, maximum=90.0, step=1.0,
        tooltip="Duplicate-grasp angle threshold.")),
    ("top_k", _p(
        "grasp2d", "Final survivors per view", 50,
        minimum=1, maximum=500, step=1,
        tooltip="Final per-view survivor quota after 3D validation.")),
    ("candidate_pool_size", _p(
        "grasp2d", "2D candidate pool per view", 50,
        minimum=1, maximum=500, step=1,
        tooltip="Number of 2D candidates generated and 3D-reconstructed per view.")),
    ("min_width", _p(
        "grasp2d", "Min 2D grasp width", 10.0, unit="px",
        minimum=1.0, maximum=100.0, step=0.5,
        tooltip="Minimum 2D grasp width in pixels.")),
    ("best_diversity_dist", _p(
        "grasp2d", "Best-grasp diversity distance", 50.0, unit="px",
        minimum=1.0, maximum=200.0, step=1.0,
        tooltip="Min pixel distance between retained best grasps.")),
    ("best_diversity_angle", _p(
        "grasp2d", "Best-grasp diversity angle", 50.0, unit="deg",
        minimum=1.0, maximum=180.0, step=1.0,
        tooltip="Min angle difference between retained best grasps.")),
    ("centrality_weight", _p(
        "grasp2d", "Centrality weight", 0.05,
        minimum=0.0, maximum=1.0, step=0.01,
        tooltip="Weight of the center-preference penalty in 2D ranking.")),
    ("keypoint_valid_contour_size", _p(
        "grasp2d", "Keypoint valid contour size", 20, unit="px",
        minimum=5, maximum=200, step=1,
        tooltip="KeypointGeneration validContourSizeThresh.")),
    ("keypoint_min_valid_poly_area", _p(
        "grasp2d", "Keypoint min polygon area", 200, unit="px^2",
        minimum=20, maximum=2000, step=10,
        tooltip="KeypointGeneration minvalidPolyArea.")),
    ("keypoint_vertex_density", _p(
        "grasp2d", "Keypoint vertex density", 50,
        minimum=5, maximum=200, step=1,
        tooltip="KeypointGeneration verticesCandidateDensity.")),
    ("keypoint_skeleton_offset", _p(
        "grasp2d", "Keypoint skeleton offset", 5, unit="px",
        minimum=1, maximum=50, step=1,
        tooltip="KeypointGeneration SkeletonOffset.")),
    ("keypoint_polygon_epsilon", _p(
        "grasp2d", "Keypoint polygon epsilon", 0.005,
        minimum=0.0001, maximum=0.05, step=0.001,
        tooltip="KeypointGeneration polygonCreationEpsilon.")),
    ("keypoint_parallel_angle_thresh", _p(
        "grasp2d", "Keypoint parallel angle thresh", 20, unit="deg",
        minimum=1, maximum=90, step=1,
        tooltip="KeypointGeneration parallelAngleThresh.")),

    # =========================================================================
    # 4. 3D pose & gripper geometry
    # =========================================================================
    ("roi_size", _p(
        "grasp3d", "Normal ROI size", 2, unit="px",
        minimum=1, maximum=15, step=1,
        tooltip="Pixel radius around the grasp center for SVD surface-normal fitting.")),
    ("ground_tol", _p(
        "grasp3d", "Ground plane tolerance", 0.003, unit="m",
        minimum=0.0, maximum=0.05, step=0.001,
        tooltip="Depth band below max-depth treated as background ground.")),
    ("morph_kernel_size", _p(
        "grasp3d", "Depth morph kernel", 5, unit="px",
        minimum=1, maximum=15, step=2,
        tooltip="Morphological close kernel for the depth map.")),
    ("bilateral_d", _p(
        "grasp3d", "Bilateral diameter", 9,
        minimum=1, maximum=25, step=2,
        tooltip="cv2.bilateralFilter diameter.")),
    ("bilateral_sigma_color", _p(
        "grasp3d", "Bilateral sigma color", 0.02,
        minimum=0.001, maximum=0.2, step=0.001,
        tooltip="cv2.bilateralFilter sigmaColor (depth-map domain).")),
    ("bilateral_sigma_space", _p(
        "grasp3d", "Bilateral sigma space", 5,
        minimum=1, maximum=20, step=1,
        tooltip="cv2.bilateralFilter sigmaSpace.")),
    ("svd_sigma_factor", _p(
        "grasp3d", "SVD outlier sigma factor", 1.0,
        minimum=0.5, maximum=5.0, step=0.1,
        tooltip="Outlier rejection factor for the local SVD plane fit.")),
    ("contact_depth_search_radius", _p(
        "grasp3d", "Contact depth search radius", 8, unit="px",
        minimum=1, maximum=30, step=1,
        tooltip="Ring search radius when sampling contact depths at the fingertip pixels.")),
    ("finger_len", _p(
        "grasp3d", "Finger length", 0.055, unit="m",
        minimum=0.01, maximum=0.2, step=0.001,
        tooltip="Physical finger length used to build the 3D gripper.")),
    ("wrist_len", _p(
        "grasp3d", "Wrist length", 0.02, unit="m",
        minimum=0.0, maximum=0.1, step=0.001,
        tooltip="Wrist corridor length behind the palm.")),
    ("min_grasp_width_3d", _p(
        "grasp3d", "Min 3D grasp width", 0.008, unit="m",
        minimum=0.001, maximum=0.1, step=0.0005,
        tooltip="Minimum 3D opening (R01 lower bound).")),
    ("max_gripper_width", _p(
        "grasp3d", "Max gripper width", 0.25, unit="m",
        minimum=0.01, maximum=0.5, step=0.001,
        tooltip="Maximum jaw opening (R01 upper bound).")),
    ("finger_radius_m", _p(
        "grasp3d", "Finger tube radius", 0.0015, unit="m",
        minimum=0.0005, maximum=0.02, step=0.0001,
        tooltip="Physical finger cylinder radius used for clearance checks.")),
    ("finger_surface_pad_m", _p(
        "grasp3d", "Finger surface pad", 0.0010, unit="m",
        minimum=0.0, maximum=0.02, step=0.0001,
        tooltip="Air gap added between the finger centerline and the object surface.")),
    ("grasp_tube_radius", _p(
        "grasp3d", "Grasp tube radius", 0.002, unit="m",
        minimum=0.0005, maximum=0.02, step=0.0005,
        tooltip="Visual 3D grasp tube radius (also a clearance lower bound).")),

    # =========================================================================
    # 5. 3D validation rule thresholds
    # =========================================================================
    ("tip_contact_extra_tol_m", _p(
        "rules", "Tip contact extra tolerance", 0.02, unit="m",
        minimum=0.001, maximum=0.1, step=0.001,
        tooltip="R07 allowed tip-to-surface gap beyond the finger offset. "
                "NOTE: code value is 0.02 m though the original comment says 0.01 m.")),
    ("min_chord_thickness_m", _p(
        "rules", "Min chord thickness", 0.0015, unit="m",
        minimum=0.0005, maximum=0.02, step=0.0005,
        tooltip="R05 minimum solid material interval along the closing chord.")),
    ("narrow_feature_width_m", _p(
        "rules", "Narrow feature width", 0.050, unit="m",
        minimum=0.01, maximum=0.2, step=0.005,
        tooltip="R06 chord width below which symmetry is enforced. "
                "NOTE: code value is 0.050 m though the original comment says 30 mm.")),
    ("max_chord_asymmetry_m", _p(
        "rules", "Max chord asymmetry", 0.01, unit="m",
        minimum=0.001, maximum=0.05, step=0.001,
        tooltip="R06 max entry/exit asymmetry on narrow features. "
                "NOTE: code value is 0.01 m though the original comment says 3.5 mm.")),
    ("cloud_ray_radius_m", _p(
        "rules", "Chord ray radius", 0.0088, unit="m",
        minimum=0.001, maximum=0.03, step=0.0005,
        tooltip="R05/R07 cylindrical ray radius for chord raycast. "
                "NOTE: code value is 0.0088 m though the original comment says 1.1 mm.")),
    ("chord_bite_offset_m", _p(
        "rules", "Chord bite offset", 0.0015, unit="m",
        minimum=0.0, maximum=0.02, step=0.0005,
        tooltip="Distance the chord endpoints are pulled back along the normal before raycast.")),
    ("chord_pad_m", _p(
        "rules", "Chord pad", 0.020, unit="m",
        minimum=0.0, maximum=0.1, step=0.001,
        tooltip="Extra chord length added on each side for the occupancy raycast.")),
    ("palm_clearance_mult", _p(
        "rules", "Palm clearance multiplier", 0.5,
        minimum=0.1, maximum=3.0, step=0.1,
        tooltip="R08 palm/wrist clearance = this x finger_radius_m.")),
    ("shaft_clearance_mult", _p(
        "rules", "Shaft clearance multiplier", 0.5,
        minimum=0.1, maximum=3.0, step=0.1,
        tooltip="R08 finger-shaft clearance = this x finger_radius_m.")),
    ("max_grazing_deg", _p(
        "rules", "Max grazing angle", 80.0, unit="deg",
        minimum=30.0, maximum=90.0, step=1.0,
        tooltip="R02 minimum optical alignment cosine = cos(this).")),
    ("friction_coeff_mu", _p(
        "rules", "Friction coefficient mu", 1,
        minimum=0.1, maximum=2.0, step=0.05,
        tooltip="R03 Coulomb friction cone. NOTE: code value is 1 though the comment says 0.30.")),
    ("view_min_alignment_deg", _p(
        "rules", "View min alignment", 65.0, unit="deg",
        minimum=0.0, maximum=90.0, step=1.0,
        tooltip="R04 minimum alignment for a better camera view to win the face.")),
    ("view_switch_margin_cos", _p(
        "rules", "View switch margin (cos)", 0,
        minimum=-1.0, maximum=1.0, step=0.05,
        tooltip="R04 margin the better view must exceed the current view by.")),
    ("min_contact_normal_opp_deg", _p(
        "rules", "Min opposing contact normal", 110.0, unit="deg",
        minimum=90.0, maximum=180.0, step=1.0,
        tooltip="R09 minimum angle between the two contact normals.")),
    ("contact_normal_roi_rad_m", _p(
        "rules", "Contact normal ROI radius", 0.008, unit="m",
        minimum=0.001, maximum=0.03, step=0.0005,
        tooltip="R09 radius used to gather points at each contact for normal fitting.")),
    ("contact_normal_min_neighbors", _p(
        "rules", "Contact normal min neighbors", 5,
        minimum=2, maximum=30, step=1,
        tooltip="R09 minimum neighbor count at each contact to fit a normal.")),
    ("rule_clearance_search_margin_m", _p(
        "rules", "R08 clearance search margin", 0.015, unit="m",
        minimum=0.002, maximum=0.1, step=0.001,
        tooltip="KD-tree search radius used for the R08 palm/wrist/finger capsule checks.")),
    ("disabled_rules", _p(
        "rules", "Disabled rules", [],
        tooltip="List of rule IDs (R01..R09) to skip during validation (diagnostic ablation).")),

    # =========================================================================
    # 6. Clutter collision check
    # =========================================================================
    ("clutter_wrist_len_m", _p(
        "clutter", "Clutter wrist length", 0.35, unit="m",
        minimum=0.0, maximum=0.8, step=0.01,
        tooltip="Extended wrist corridor length checked for approach clearance.")),
    ("pregrasp_open_mm", _p(
        "clutter", "Pre-grasp open", 12.0, unit="mm",
        minimum=0.0, maximum=60.0, step=0.5,
        tooltip="Extra outward jaw opening per finger checked before closing.")),
    ("tip_bite_mm", _p(
        "clutter", "Fingertip bite", 4.0, unit="mm",
        minimum=0.0, maximum=30.0, step=0.5,
        tooltip="How far fingertips extend past the contact center along -normal.")),
    ("clutter_finger_clearance_mm", _p(
        "clutter", "Clutter finger clearance", 2.0, unit="mm",
        minimum=0.5, maximum=30.0, step=0.5,
        tooltip="Minimum finger-tube clearance against the clutter scene.")),
    ("clutter_palm_clearance_mm", _p(
        "clutter", "Clutter palm clearance", 2.0, unit="mm",
        minimum=0.5, maximum=30.0, step=0.5,
        tooltip="Minimum palm/wrist clearance against the clutter scene.")),
    ("check_swept_palm", _p(
        "clutter", "Check swept palm", True,
        tooltip="Also check the swept outer-finger approach rails (Q1->W1, Q2->W2).")),
    ("target_exclusion_dist_m", _p(
        "clutter", "Target exclusion band", 0.006, unit="m",
        minimum=0.0, maximum=0.05, step=0.0005,
        tooltip="Target-surface band along the normal excluded from clutter checks.")),
    ("target_exclusion_half_span_margin_m", _p(
        "clutter", "Target half-span margin", 0.0015, unit="m",
        minimum=0.0, maximum=0.02, step=0.0005,
        tooltip="Shrinks the excluded contact patch inward from the fingertip span.")),
    ("clutter_search_margin_m", _p(
        "clutter", "Clutter search margin", 0.04, unit="m",
        minimum=0.005, maximum=0.2, step=0.005,
        tooltip="Radius margin around each gripper segment for the KD-tree query.")),
    ("clutter_target_separation_m", _p(
        "clutter", "Clutter target separation", 0.008, unit="m",
        minimum=0.001, maximum=0.05, step=0.0005,
        tooltip="Scene points closer than this to the object are treated as target.")),
    ("sample_count", _p(
        "clutter", "Mesh sample count", 100000,
        minimum=5000, maximum=1000000, step=5000,
        tooltip="Uniform sample count when a mesh is converted to a point cloud.")),

    # =========================================================================
    # 7. General / rendering
    # =========================================================================
    ("mask_method", _p(
        "general", "Mask method", "silhouette",
        choices=["silhouette"],
        tooltip="Single-object flow uses the geometric silhouette only (no AI weights).")),
    ("random_seed", _p(
        "general", "Random seed", 42,
        minimum=0, maximum=100000, step=1,
        tooltip="Deterministic seed for all stochastic operations.")),
    ("mode", _p(
        "general", "Pipeline mode", "object",
        choices=["object", "scene", "auto"],
        tooltip="Processing mode (the diagnostic worker always runs object mode).")),
    ("max_scene_objects", _p(
        "general", "Max scene objects", 8,
        minimum=1, maximum=100, step=1,
        tooltip="Maximum objects to isolate in scene mode.")),
    ("auto_mm_scale", _p(
        "general", "Auto mm-scale offline CAD", False,
        tooltip="Only for OFFLINE local CAD files: scale extents >2 m by x0.001. "
                "Robot-base Kinect clouds are never auto-scaled.")),
    ("grasp_annotation_style", _p(
        "general", "Grasp annotation style", "tube",
        choices=["tube", "line"],
        tooltip="3D annotation style in Open3D snapshots.")),
    ("render_point_size", _p(
        "general", "Render point size", 4.0,
        minimum=1.0, maximum=20.0, step=0.5,
        tooltip="Open3D point size for static snapshots.")),
    ("render_line_width", _p(
        "general", "Render line width", 10.0,
        minimum=1.0, maximum=30.0, step=0.5,
        tooltip="Open3D line width for static snapshots.")),
    ("show_3d_plot", _p(
        "general", "Show 3D plot", False,
        tooltip="Open an interactive Open3D window (disable for headless runs).")),
]

PARAM_SCHEMA = dict(_SCHEMA_ITEMS)

FACTORY_DEFAULTS = {key: meta["default"] for key, meta in PARAM_SCHEMA.items()}

# Legacy alias: some callers expect a plain default dict.
DEFAULT_CONFIG = dict(FACTORY_DEFAULTS)


def _clamp(cfg):
    """Clamp numeric/choice values to their schema bounds."""
    for key, meta in PARAM_SCHEMA.items():
        if key not in cfg:
            continue
        value = cfg[key]
        if "choices" in meta and value not in meta["choices"]:
            value = FACTORY_DEFAULTS[key]
        if isinstance(value, bool):
            cfg[key] = value
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "min" in meta and value < meta["min"]:
                value = meta["min"]
            if "max" in meta and value > meta["max"]:
                value = meta["max"]
        cfg[key] = value
    return cfg


def load_config(config_path=None, overrides=None):
    """
    Load pipeline configuration.

    ``config_path``: optional legacy JSON config (same as the old config.py).
    ``overrides``:   a dict, or a path to a persisted override JSON, applied
                     last (highest precedence). Used by the live tuner.
    """
    cfg = {key: (list(value) if isinstance(value, list) else value)
           for key, value in FACTORY_DEFAULTS.items()}

    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as fh:
                cfg.update(json.load(fh))
            print(f"Loaded custom configuration from {config_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: could not read {config_path}: {exc}. Using defaults.")

    if overrides:
        if isinstance(overrides, dict):
            cfg.update(overrides)
        elif os.path.exists(str(overrides)):
            try:
                with open(overrides, "r", encoding="utf-8") as fh:
                    cfg.update(json.load(fh))
                print(f"Applied persisted overrides from {overrides}")
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: could not read overrides {overrides}: {exc}.")

    return SimpleNamespace(**_clamp(cfg))


def get_config():
    """Return the factory-default configuration namespace."""
    return SimpleNamespace(**{
        key: (list(value) if isinstance(value, list) else value)
        for key, value in FACTORY_DEFAULTS.items()
    })

