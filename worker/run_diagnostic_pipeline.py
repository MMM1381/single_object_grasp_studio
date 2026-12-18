"""Step-by-step diagnostic grasp worker (Stages 0-5) for the studio.

Runs inside the ``grasp_gen`` conda environment. Caches the loaded clouds and
writes all intermediate artifacts (PNGs + compact 3D JSON + stage_report.json).
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "grasp_engine"
for _p in (str(ENGINE), str(ENGINE / "Files")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
import open3d as o3d

from config import ALL_VIEWS, GRASP_RULE_IDS, VIEW_COLORS, load_config
from view_plot import build_view, get_view_axes
from grasp2d import create_multiview_montage, draw_2d_grasps
from grasp3d import is_valid_grasp_3d, preprocess_depth
from check_clutter_collisions import evaluate_clutter_collision

import io_cloud
import stage_report
import upsample
import main as entry

VIEW_ORDER = list(ALL_VIEWS)


def kd_tree(points):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64)))
    return o3d.geometry.KDTreeFlann(pcd)


def _json_safe(value):
    """Recursively convert non-finite floats to None for strict JSON."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _depth_colormap(depth):
    d = np.asarray(depth, dtype=np.float64)
    obj = d > 0
    pic = np.full((*d.shape, 3), 255, np.uint8)
    if np.any(obj):
        zmin, zmax = d[obj].min(), d[obj].max()
        norm = np.zeros_like(d)
        if zmax > zmin:
            norm[obj] = (d[obj] - zmin) / (zmax - zmin)
        gray = (norm * 255).astype(np.uint8)
        pic = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        pic[~obj] = (255, 255, 255)
    return pic


def _save_view_artifacts(out, view_name, view):
    base = out / "views"
    base.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(base / f"{view_name}_rgb.png"), view["rgb"])
    cv2.imwrite(str(base / f"{view_name}_depth.png"), _depth_colormap(view["depth"]))
    cv2.imwrite(str(base / f"{view_name}_mask_filled.png"), view["mask_filled"])
    if view.get("has_holes"):
        cv2.imwrite(str(base / f"{view_name}_mask_unfilled.png"), view["mask_unfilled"])
    return {
        "view": view_name,
        "has_holes": bool(view.get("has_holes")),
        "n_structural_holes": int(view.get("n_structural_holes", 0)),
        "structural_hole_area": int(view.get("structural_hole_area", 0)),
        "standoff": round(float(view["standoff"]), 4),
        "fx": round(float(view["fx"]), 4),
        "files": {
            "rgb": f"views/{view_name}_rgb.png",
            "depth": f"views/{view_name}_depth.png",
            "mask_filled": f"views/{view_name}_mask_filled.png",
            **({"mask_unfilled": f"views/{view_name}_mask_unfilled.png"} if view.get("has_holes") else {}),
        },
    }


def _save_2d_artifacts(out, view_name, rgb, proposals):
    annotated = draw_2d_grasps(rgb, proposals, title=f"{view_name} ({len(proposals)} grasps)")
    cv2.imwrite(str(out / "views" / f"{view_name}_2d_grasps.png"), annotated)
    return {"view": view_name, "count": len(proposals),
            "candidates": [
                {"rank": p["rank"], "score": round(float(p["score"]), 3),
                 "grasp": [round(float(v), 2) for v in p["grasp"]]}
                for p in proposals
            ]}


def _evaluate(proposal, view_name, view, clean_depth, cfg, kdtree, cloud_pts, view_looks):
    rid = f"{view_name}:{proposal['rank']}"
    rec = {"id": rid, "view": view_name, "rank": int(proposal["rank"]),
           "score": proposal.get("score"),
           "cx": round(float(proposal["grasp"][0]), 2),
           "cy": round(float(proposal["grasp"][1]), 2),
           "theta": round(float(proposal["grasp"][2]), 2),
           "w": round(float(proposal["grasp"][3]), 2),
           "recon_stage": None, "stage": None, "detail": "", "failed_rules": [],
           "w_3d": None, "center_world": None, "n_world": None,
           "segments_world": None, "outward": None, "closing": None}

    # Stage 3: reconstruction without rule filtering
    verdict = entry.evaluate_candidate_3d(
        proposal, view_name=view_name, view_data=view, clean_depth=clean_depth,
        cfg=cfg, kdtree=kdtree, cloud_pts=cloud_pts, all_view_looks=view_looks,
        evaluate_all=True, build_geom=False, validate=False)
    rec["recon_stage"] = verdict["stage"]
    if verdict["stage"] in ("P01", "P02"):
        rec["stage"] = verdict["stage"]
        rec["detail"] = verdict["detail"]
        return rec

    pose = verdict["pose"]
    segs = verdict["segments_world"]
    rec["w_3d"] = float(pose["w_3d"])
    rec["center_world"] = [float(v) for v in verdict["center_world"]]
    rec["n_world"] = [float(v) for v in verdict["n_world"]]
    rec["segments_world"] = [
        [[round(float(x), 5) for x in a], [round(float(x), 5) for x in b]]
        for a, b in segs
    ]
    n_w = np.asarray(verdict["n_world"], dtype=float)
    n_len = float(np.linalg.norm(n_w))
    outward = n_w / n_len if n_len > 1e-8 else n_w
    P1 = np.asarray(segs[0][0], dtype=float)
    P2 = np.asarray(segs[1][0], dtype=float)
    closing = P1 - P2
    c_len = float(np.linalg.norm(closing))
    closing = closing / c_len if c_len > 1e-8 else np.array([1.0, 0.0, 0.0])
    rec["outward"] = [float(v) for v in outward]
    rec["closing"] = [float(v) for v in closing]

    centroid = pose["centroid"]
    z_center = pose["z_center"]
    w3d = pose["w_3d"]
    normal = pose["normal"]
    d_close = pose.get("d_close")
    center_world = verdict["center_world"]
    wrist_cam = verdict["wrist_cam"]

    # Stage 4 normal pass (first killing rule)
    trace = {}
    ok = is_valid_grasp_3d(
        centroid, z_center, w3d, normal, center_world,
        wrist_cam=wrist_cam, segments_world=segs, kdtree=kdtree, cloud_pts=cloud_pts,
        view_name=view_name, n_world=verdict["n_world"], view_looks=view_looks,
        max_width=cfg.max_gripper_width, min_width=cfg.min_grasp_width_3d,
        d_close=d_close, trace=trace, evaluate_all=False, cfg=cfg)
    if ok:
        rec["stage"] = "FINAL"
        rec["detail"] = ""
    else:
        rec["stage"] = trace.get("rule", "R00")
        rec["detail"] = trace.get("detail", "rejected")

    # Stage 4 ablation pass (all failing rules)
    trace2 = {}
    is_valid_grasp_3d(
        centroid, z_center, w3d, normal, center_world,
        wrist_cam=wrist_cam, segments_world=segs, kdtree=kdtree, cloud_pts=cloud_pts,
        view_name=view_name, n_world=verdict["n_world"], view_looks=view_looks,
        max_width=cfg.max_gripper_width, min_width=cfg.min_grasp_width_3d,
        d_close=d_close, trace=trace2, evaluate_all=True, cfg=cfg)
    rec["failed_rules"] = list((trace2.get("failed_rules") or {}).keys())
    return rec


def run_pipeline(cfg, cloud, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(cfg.random_seed))
    entry.set_random_seeds(int(cfg.random_seed))

    target_pts_raw = np.asarray(cloud["target_points"], dtype=np.float64)
    target_cols_raw = np.asarray(cloud["target_colors"], dtype=np.float64)
    scene_pts = cloud["scene_points"]
    scene_cols = cloud["scene_colors"]
    target_mask = cloud["target_mask"]

    # ---- Stage 0: cloud quality & upsampling ----
    s0_raw = io_cloud.cloud_stats(target_pts_raw, target_cols_raw)
    up_pts = upsample.upsample_cloud(target_pts_raw, cfg, rng)
    up_cols = upsample.transfer_colors(target_pts_raw, target_cols_raw, up_pts)
    if up_cols is None:
        up_cols = io_cloud._synth_colors(up_pts)
    s0_up = io_cloud.cloud_stats(up_pts, up_cols)
    s0 = {
        "raw": s0_raw,
        "upsampled": s0_up,
        "method": cfg.upsample_method,
        "sparsity_warning": bool(
            (s0_raw.get("nn_p90_mm") or 0.0) > float(cfg.upsample_max_edge_mm)
        ),
    }
    stage_report.write_stage_json(out, "s0_clouds.json", {
        "raw": io_cloud.compact_cloud(target_pts_raw, target_cols_raw, 20000, rng),
        "upsampled": io_cloud.compact_cloud(up_pts, up_cols, 20000, rng),
        "stats": s0,
    })

    points = up_pts
    colors = up_cols
    obj_tree = kd_tree(points)
    cloud_pts = np.asarray(points, dtype=np.float64)
    camera_angle_rad = 0.0
    if bool(getattr(cfg, "auto_align_xy", False)):
        try:
            pcd_align = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud_pts))
            camera_angle_rad = float(entry.get_xy_rotation_angle(pcd_align))
        except Exception:
            camera_angle_rad = 0.0
    view_looks = {v: get_view_axes(v, angle_rad=camera_angle_rad)[2] for v in VIEW_ORDER}

    scene_tree = scene_arr = other_tree = other_arr = None
    if scene_pts is not None:
        scene_pts = np.asarray(scene_pts, dtype=np.float64)
        scene_arr = scene_pts
        scene_tree = kd_tree(scene_pts)
        if target_mask is not None and np.any(target_mask):
            other = scene_pts[~target_mask]
        else:
            # Offline object+scene: isolate clutter by distance to the target cloud
            obj_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64)))
            scene_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene_pts))
            dists = np.asarray(scene_pcd.compute_point_cloud_distance(obj_pcd))
            clutter_mask = dists > float(cfg.clutter_target_separation_m)
            other = scene_pts[clutter_mask] if np.any(clutter_mask) else scene_pts
        other_arr = np.asarray(other, dtype=np.float64)
        other_tree = kd_tree(other) if len(other) else None

    records = []
    s1 = {}
    s2 = {}
    print(f"\n[Stages 1-4] Projecting {len(points)} points across {len(VIEW_ORDER)} views...")
    for view_name in VIEW_ORDER:
        view = build_view(points, colors, view=view_name, cfg=cfg, angle_rad=camera_angle_rad,
                          clean_outliers=cfg.clean_outliers)
        s1[view_name] = _save_view_artifacts(out, view_name, view)

        rgb, proposals = entry.generate_dual_mask_grasps_for_view(
            None, view_name=view_name, view_data=view, cfg=cfg,
            points=points, colors=colors, angle_rad=camera_angle_rad,
            candidate_k=cfg.candidate_pool_size)
        s2[view_name] = _save_2d_artifacts(out, view_name, rgb, proposals)
        clean_depth = preprocess_depth(view["depth"], cfg=cfg)

        for proposal in proposals:
            records.append(_evaluate(proposal, view_name, view, clean_depth, cfg,
                                     obj_tree, cloud_pts, view_looks))
        print(f"  {view_name:<12} 2D={len(proposals):>3}  "
              f"recon={sum(1 for r in records if r['view'] == view_name and r['recon_stage'] == 'RECON'):>3}  "
              f"final={sum(1 for r in records if r['view'] == view_name and r['stage'] == 'FINAL'):>3}")

    # ---- Stage 2 montage ----
    annotated_views = {}
    for view_name in VIEW_ORDER:
        img = cv2.imread(str(out / "views" / f"{view_name}_2d_grasps.png"))
        if img is not None:
            annotated_views[view_name] = img
    montage = create_multiview_montage(annotated_views, view_order=VIEW_ORDER, title="Multi-view 2D grasps")
    if montage is not None:
        cv2.imwrite(str(out / "views" / "montage_2d_grasps.png"), montage)

    # ---- Stage 3 summary ----
    p01 = sum(1 for r in records if r["recon_stage"] == "P01")
    p02 = sum(1 for r in records if r["recon_stage"] == "P02")
    reconstructed = sum(1 for r in records if r["recon_stage"] == "RECON")
    s3 = {
        "total_2d": len(records),
        "reconstructed": reconstructed,
        "p01_failures": p01,
        "p02_failures": p02,
        "log": [{"id": r["id"], "stage": r["recon_stage"], "detail": r["detail"]}
                for r in records if r["recon_stage"] in ("P01", "P02")],
    }
    stage_report.write_stage_json(out, "s3_reconstructed.json", s3)

    # ---- Stage 4 funnel ----
    funnel = stage_report.funnel_summary(records, GRASP_RULE_IDS)
    ablation = stage_report.ablation_summary(records, GRASP_RULE_IDS)
    survivors = [r for r in records if r["stage"] == "FINAL"]
    s4 = {"funnel": funnel, "ablation": ablation, "survivor_count": len(survivors)}
    stage_report.write_stage_json(out, "s4_rules_funnel.json", s4)
    stage_report.render_funnel_png(funnel, str(out / "s4_rules_funnel.png"),
                                   title="Grasp validator rule funnel")

    # ---- Stage 5 clutter collision ----
    s5_results = []
    s5_status = "skipped"
    s5_scene_cloud = None
    s5_target_cloud = None
    if scene_tree is None:
        s5_status = "skipped"
        print("\n[Stage 5] Skipped: no separate clutter scene provided.")
    else:
        s5_status = "run"
        s5_target_cloud = io_cloud.compact_cloud(points, colors, 15000, rng)
        if scene_cols is not None:
            s5_scene_cloud = io_cloud.compact_cloud(scene_pts, scene_cols, 15000, rng)
        print(f"\n[Stage 5] Clutter collision check on {len(survivors)} survivors...")
        for r in survivors:
            outward = np.asarray(r["outward"], dtype=float)
            # Keep numpy arrays for the collision math; JSON-safe lists are built afterwards.
            segs = [np.asarray(seg, dtype=float) for seg in r["segments_world"]]
            M = segs[3][0]
            segs[3] = np.stack([M, M + float(cfg.clutter_wrist_len_m) * outward])
            clearance = evaluate_clutter_collision(
                segs, np.asarray(r["center_world"], dtype=float),
                np.asarray(r["closing"], dtype=float), outward,
                scene_tree, scene_arr, other_kdtree=other_tree, other_pts=other_arr, cfg=cfg)
            clearance = _json_safe(clearance)
            r["clearance"] = clearance
            r["clutter_segments_world"] = [
                [[round(float(x), 5) for x in seg[0]], [round(float(x), 5) for x in seg[1]]]
                for seg in segs
            ]
            s5_results.append(_json_safe({
                "id": r["id"], "view": r["view"], "rank": r["rank"],
                "width_mm": round(float(r["w_3d"]) * 1000.0, 2),
                "is_free": clearance["is_free"],
                "colliding_part": clearance["colliding_part"],
                "reason": clearance["reason"],
                "d_f1_mm": clearance["d_f1_mm"], "d_f2_mm": clearance["d_f2_mm"],
                "d_open_mm": clearance["d_open_mm"], "d_palm_mm": clearance["d_palm_mm"],
                "d_wrist_mm": clearance["d_wrist_mm"], "min_clear_mm": clearance["min_clear_mm"],
            }))
    stage_report.write_stage_json(out, "s5_clutter.json", {
        "status": s5_status, "results": s5_results,
        "scene_cloud": s5_scene_cloud, "target_cloud": s5_target_cloud,
    })

    # ---- compact 3D JSON for the browser ----
    def _grasp_geo(r, clutter=False):
        col = VIEW_COLORS.get(r["view"], (1.0, 0.0, 1.0))
        color = [round(float(c) * 255, 0) for c in col]
        segments = (r.get("clutter_segments_world") if clutter else None) or r["segments_world"]
        return {"id": r["id"], "view": r["view"], "rank": r["rank"],
                "stage": r["stage"], "failed_rules": r["failed_rules"],
                "width_mm": round(float(r["w_3d"]) * 1000.0, 2) if r["w_3d"] else None,
                "center_world": r["center_world"], "outward": r["outward"],
                "closing": r["closing"], "segments_world": segments,
                "color": color, "detail": r["detail"],
                "clearance": r.get("clearance")}
    stage_report.write_stage_json(out, "s3_grasps.json",
                                  {"grasps": [_grasp_geo(r) for r in records if r["recon_stage"] == "RECON"]})
    stage_report.write_stage_json(out, "s4_grasps.json",
                                  {"grasps": [_grasp_geo(r) for r in records if r["recon_stage"] == "RECON"]})
    stage_report.write_stage_json(out, "s5_grasps.json",
                                  {"grasps": [_grasp_geo(r, clutter=True) for r in survivors]})

    # ---- final report ----
    active_cfg = {k: getattr(cfg, k) for k in sorted(cfg.__dict__.keys()) if not k.startswith("_")}
    payload = {
        "schema_version": 1,
        "source": cloud.get("metadata", {}),
        "config": active_cfg,
        "stage0": s0,
        "stage1": {"views": s1},
        "stage2": {"views": s2, "total_2d": sum(v["count"] for v in s2.values())},
        "stage3": s3,
        "stage4": s4,
        "stage5": {"status": s5_status, "results": s5_results},
    }
    report_path = stage_report.write_report(out, payload)
    print(f"\nWrote stage report: {report_path}")
    return payload


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", "-o", type=Path, required=True)
    p.add_argument("--config", type=Path, default=None, help="Persisted override JSON")
    p.add_argument("--object", type=Path, default=None, help="Isolated object .ply/.npz")
    p.add_argument("--target", type=Path, default=None, help="target.npz (robot_base)")
    p.add_argument("--scene", type=Path, default=None, help="Full scene .ply/.npz (robot_base)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(None, overrides=str(args.config) if args.config else None)

    if args.target:
        if not args.scene:
            raise SystemExit("--target requires --scene")
        cloud = io_cloud.load_npz_pair(args.target, args.scene)
    elif args.object:
        obj_pts, obj_cols = io_cloud.load_cloud(args.object, auto_scale=bool(cfg.auto_mm_scale))
        scene_pts = scene_cols = target_mask = None
        if args.scene:
            scene_pts, scene_cols = io_cloud.load_cloud(args.scene, auto_scale=bool(cfg.auto_mm_scale))
            target_mask = None
        cloud = io_cloud.build_cloud_dict(obj_pts, obj_cols, scene_pts, scene_cols, target_mask,
                                          {"frame": "object", "units": "m", "object": str(args.object)})
    else:
        raise SystemExit("Provide --object or --target")

    run_pipeline(cfg, cloud, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
