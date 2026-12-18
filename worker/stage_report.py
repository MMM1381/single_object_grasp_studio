"""Funnel aggregation, report writing, and matplotlib 3D overviews."""

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PRE_STAGES = (("P01", "3D pose reconstruction"), ("P02", "Gripper geometry built"))


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return str(path)


def _stage_id(record, rule_ids):
    stage = record.get("stage")
    if stage == "FINAL":
        return "FINAL"
    if stage in ("P01", "P02", "RECON"):
        return stage
    if stage in rule_ids:
        return stage
    return "P02" if stage is None else stage


def funnel_summary(records, rule_ids):
    ordered = ["POOL"] + [sid for sid, _ in PRE_STAGES] + list(rule_ids)
    counts = Counter(_stage_id(r, rule_ids) for r in records)
    final = int(counts.get("FINAL", 0))

    stages = []
    remaining = len(records)
    stages.append({"id": "POOL", "title": "2D candidate pool",
                   "entering": remaining, "eliminated": 0, "remaining": remaining})
    for sid in ordered[1:]:
        entering = remaining
        eliminated = int(counts.get(sid, 0))
        remaining -= eliminated
        stages.append({"id": sid, "title": _title(sid),
                       "entering": entering, "eliminated": eliminated, "remaining": remaining})

    per_view = {}
    for view in sorted({r["view"] for r in records}):
        vrecs = [r for r in records if r["view"] == view]
        vcounts = Counter(_stage_id(r, rule_ids) for r in vrecs)
        per_view[view] = {
            "candidates": len(vrecs),
            "final": int(vcounts.get("FINAL", 0)),
            "eliminations": {sid: int(vcounts.get(sid, 0)) for sid in ordered[1:]},
        }

    return {
        "total_candidates": len(records),
        "final": final,
        "stages": stages,
        "stage_order": ordered,
        "counts": {sid: int(counts.get(sid, 0)) for sid in ordered[1:]},
        "per_view": per_view,
    }


def ablation_summary(records, rule_ids):
    per_rule = {rid: 0 for rid in rule_ids}
    survivors = []
    for r in records:
        if r.get("stage") == "FINAL" and not r.get("failed_rules"):
            survivors.append(r["id"])
        for rid in r.get("failed_rules") or []:
            if rid in per_rule:
                per_rule[rid] += 1
    return {"total_failures_per_rule": per_rule, "survivors": survivors}


def _title(sid):
    titles = {"POOL": "2D candidate pool", "FINAL": "Final 3D grasps"}
    titles.update(dict(PRE_STAGES))
    from config import RULE_TITLES
    titles.update(RULE_TITLES)
    return titles.get(sid, sid)


def write_report(output_dir, payload):
    return _write_json(Path(output_dir) / "stage_report.json", payload)


def write_stage_json(output_dir, name, payload):
    return _write_json(Path(output_dir) / name, payload)


def render_3d_overview(cloud_points, cloud_colors, grasps, output_path, title="",
                       max_points=12000, highlight=None):
    """Static matplotlib 3D overview: cloud + gripper segments."""
    pts = np.asarray(cloud_points, dtype=np.float64)
    cols = np.asarray(cloud_colors, dtype=np.float64) if cloud_colors is not None else None
    n = len(pts)
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
        pts = pts[idx]
        if cols is not None:
            cols = cols[idx]

    fig = plt.figure(figsize=(9, 7), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    if cols is not None and len(cols) == len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cols, s=1.2, alpha=0.6,
                   linewidths=0, depthshade=False)
    else:
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.2, alpha=0.6, c="#8a97a8",
                   linewidths=0, depthshade=False)

    for g in grasps:
        segs = g.get("segments_world") or []
        color = g.get("color")
        for a, b in segs:
            a = np.asarray(a, dtype=float)
            b = np.asarray(b, dtype=float)
            ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
                    color=color if color else (0.1, 0.8, 0.3), lw=1.6)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    if title:
        ax.set_title(title, fontsize=10)
    ax.view_init(elev=24, azim=-58)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(output_path)


def render_funnel_png(summary, output_path, title="Rule funnel"):
    stages = summary["stages"]
    total = stages[0]["entering"]
    labels = [f"{s['id']}" for s in stages]
    remaining = np.array([s["remaining"] for s in stages], dtype=float)
    y = np.arange(len(stages))[::-1]

    fig = plt.figure(figsize=(10, 5), dpi=110)
    ax = fig.add_subplot(111)
    ax.barh(y, remaining, color="#4c9aff", edgecolor="black", linewidth=0.4, height=0.7)
    for yi, s in zip(y, stages):
        ax.text(s["remaining"] + max(total, 1) * 0.01, yi,
                f"{s['remaining']} ({s['id']})", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("candidates alive")
    ax.set_title(f"{title}: {total} candidates -> {summary['final']} final")
    ax.grid(axis="x", alpha=0.3, linestyle=":")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(output_path)
