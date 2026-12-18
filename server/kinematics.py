"""Pure-NumPy Delta gripper kinematics + robot_base -> TCP/wrist solver.

Ported from the verified math in retrieval_orchestrator/delta_stage.py and
delta_gripper/core/geometry.py. Zero import of the delta_gripper package: the
calibration/geometry/limits are read from Delta's GET /v1/capabilities JSON.
"""

import math

import numpy as np

SHAFT_SWAP_THRESHOLD_DEG = 180.0
FINGER_SWAP_ROTATION = np.diag([-1.0, -1.0, 1.0])

DEFAULT_CALIBRATION = {
    "id": "nominal-firmware-unverified",
    "verified": False,
    "tilt_gain": 95.0 / 90.0,
    "tilt_zero_deg": 0.0,
    "mounting_azimuth_deg": 0.0,
    "upper_sign": 1,
    "upper_reference_deg": 180.0,
    "spin_sign": 1,
    "spin_reference_deg": 90.0,
    "tcp_length_mm": None,
}

DEFAULT_GEOMETRY = {
    "id": "designer-2026-11-07",
    "pivot_to_body_mm": 107.3,
    "fingers_length_mm": 53.0,
    "mount_to_pivot_mm": 75.5,
    "cover_width_mm": 274.5,
    "cover_top_mm": 15.0,
    "cover_bottom_mm": 94.9,
    "outer_finger_spacing_mm": 101.0,
    "inner_finger_spacing_mm": 85.0,
}

# Live station workspace bounds (configs/lab_machine.example.json). The Delta
# server validates the downward-reference path against its configured Limits but
# does not expose them in GET /v1/capabilities, so this fallback must match the
# station (x/y +/-300 mm, z -660..-300 mm).
DEFAULT_LIMITS = {
    "minimum_mm": [-300.0, -300.0, -660.0],
    "maximum_mm": [300.0, 300.0, -300.0],
    "max_hand_tilt_deg": 90.0,
}

DEFAULT_LOCAL_ANGLES = {"tilt_deg": 0.0, "spin_deg": 90.0, "base_rotation_deg": 180.0}


def _g(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        value = obj.get(key, default)
    else:
        value = getattr(obj, key, default)
    return default if value is None else value


def _cal(calibration):
    base = dict(DEFAULT_CALIBRATION)
    if calibration:
        base.update(calibration)
    return base


def _geom(geometry):
    base = dict(DEFAULT_GEOMETRY)
    if geometry:
        base.update(geometry)
    return base


def _limits(limits):
    base = dict(DEFAULT_LIMITS)
    if limits:
        base.update(limits)
    return base


def resolve_limits(limits=None):
    """Merged limits used by within_workspace (also reported to the UI)."""
    return _limits(limits)


def _angles(q):
    return {
        "tilt_deg": float(_g(q, "tilt_deg", 0.0)),
        "spin_deg": float(_g(q, "spin_deg", 90.0)),
        "base_rotation_deg": float(_g(q, "base_rotation_deg", 180.0)),
    }


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
        raise ValueError("Expected a finite, nonzero XYZ vector")
    return vector / np.linalg.norm(vector)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def physical_angles(q, calibration=None):
    c = _cal(calibration)
    a = _angles(q)
    return tuple(
        map(
            math.radians,
            (
                c["mounting_azimuth_deg"]
                + c["upper_sign"] * (a["base_rotation_deg"] - c["upper_reference_deg"]),
                c["tilt_gain"] * (a["tilt_deg"] - c["tilt_zero_deg"]),
                c["spin_sign"] * (a["spin_deg"] - c["spin_reference_deg"]),
            ),
        )
    )


def carrier_rotation(q, calibration=None):
    gamma, _, _ = physical_angles(q, calibration)
    return rz(gamma - math.pi / 2)


def rotation(q, calibration=None):
    _, beta, sigma = physical_angles(q, calibration)
    return (
        carrier_rotation(q, calibration)
        @ rx(beta)
        @ np.diag([1.0, -1.0, -1.0])
        @ rz(sigma)
    )


def tool_rotation(outward, closing):
    z_axis = -unit(outward)
    x_axis = unit(closing)
    x_axis = unit(x_axis - z_axis * np.dot(x_axis, z_axis))
    return np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))


def fingers_swapped(orientation, closing_axis):
    return bool(orientation[:, 0] @ unit(closing_axis) < 0.0)


def inverse_wrist(desired, calibration=None, start=None, symmetric_jaws=True, max_tilt_deg=90.0):
    """Solve local wrist angles on the nonnegative physical tilt branch.

    Mirrors delta_stage.inverse_wrist exactly. ``desired`` is the 3x3 tool
    rotation (tool_rotation(outward, closing)).
    """
    c = _cal(calibration)
    start = _angles(start)
    desired = np.asarray(desired, dtype=float)
    tool_z = desired[:, 2]
    beta = math.degrees(math.atan2(np.linalg.norm(tool_z[:2]), -tool_z[2]))
    if beta < 1e-7:
        tilt = c["tilt_zero_deg"]
        upper = start["base_rotation_deg"]
    else:
        tilt = c["tilt_zero_deg"] + beta / c["tilt_gain"]
        heading = math.degrees(math.atan2(tool_z[1], tool_z[0]))
        upper = (
            (heading - c["mounting_azimuth_deg"]) / c["upper_sign"]
            + c["upper_reference_deg"]
        ) % 360.0

    if not -1e-7 <= tilt <= max_tilt_deg + 1e-7:
        return []
    local = {
        "tilt_deg": float(np.clip(tilt, 0.0, max_tilt_deg)),
        "base_rotation_deg": upper,
    }
    reference_spin = float(np.clip(c["spin_reference_deg"], 0.0, SHAFT_SWAP_THRESHOLD_DEG))
    reference = rotation(dict(local, spin_deg=reference_spin), c)
    targets = (desired, desired @ FINGER_SWAP_ROTATION) if symmetric_jaws else (desired,)
    solutions = []
    for target in targets:
        residual = reference.T @ target
        spin = reference_spin + math.degrees(math.atan2(residual[1, 0], residual[0, 0])) / c["spin_sign"]
        spin = (spin + 1e-8) % 360.0 - 1e-8
        if not symmetric_jaws and spin > SHAFT_SWAP_THRESHOLD_DEG + 1e-7:
            spin -= 180.0
            target = target @ FINGER_SWAP_ROTATION
        if not -1e-7 <= spin <= SHAFT_SWAP_THRESHOLD_DEG + 1e-7:
            continue
        angles = {
            "type": "hand_local",
            "tilt_deg": float(np.clip(local["tilt_deg"], 0.0, max_tilt_deg)),
            "spin_deg": float(np.clip(spin, 0.0, SHAFT_SWAP_THRESHOLD_DEG)),
            "base_rotation_deg": float(local["base_rotation_deg"]),
        }
        if np.allclose(rotation(angles, c), target, atol=1e-7):
            solutions.append(angles)

    return sorted(solutions, key=lambda ang: abs(ang["spin_deg"] - start["spin_deg"]))


def solve_grasp_pose(center_world_m, outward, closing, width_m, calibration=None,
                     geometry=None, limits=None, tool_offset_m=(0.0, 0.0, 0.0),
                     standoff_mm=40.0, start_angles=None, symmetric_jaws=True,
                     max_tilt_deg=None):
    """robot_base (meters) grasp -> Delta TCP mm, pre-grasp mm, wrist angles."""
    c = _cal(calibration)
    g = _geom(geometry)
    lim = _limits(limits)
    if max_tilt_deg is None:
        max_tilt_deg = float(lim["max_hand_tilt_deg"])
    start = _angles(start_angles)

    outward_u = unit(outward)
    closing_u = unit(closing)
    desired = tool_rotation(outward_u, closing_u)
    solutions = inverse_wrist(desired, c, start, symmetric_jaws, max_tilt_deg)

    center = np.asarray(center_world_m, dtype=float)
    tool_offset = np.asarray(tool_offset_m, dtype=float)
    base = {
        "robot_base_pose": {
            "center_m": center.tolist(),
            "outward": outward_u.tolist(),
            "closing": closing_u.tolist(),
            "width_m": float(width_m),
        },
        "rotation": desired.tolist(),
        "fingers_swapped": fingers_swapped(desired, closing_u),
        "solutions": solutions,
        "max_tilt_deg": max_tilt_deg,
    }
    if not solutions:
        base["ok"] = False
        base["reason"] = "wrist orientation outside calibrated tilt/shaft limits"
        base["wrist_angles_deg"] = None
        base["tcp_mm"] = None
        base["pregrasp_tcp_mm"] = None
        return base

    angles = solutions[0]
    physical = rotation(angles, c)
    tcp_mm = 1000.0 * (center + physical @ tool_offset)
    pregrasp_mm = tcp_mm + float(standoff_mm) * outward_u
    base.update({
        "ok": True,
        "reason": "",
        "wrist_angles_deg": {
            "tilt_deg": angles["tilt_deg"],
            "spin_deg": angles["spin_deg"],
            "base_rotation_deg": angles["base_rotation_deg"],
        },
        "tcp_mm": [float(v) for v in tcp_mm],
        "pregrasp_tcp_mm": [float(v) for v in pregrasp_mm],
        "geometry_id": g.get("id"),
        "calibration_id": c.get("id"),
        "calibration_verified": bool(c.get("verified", False)),
    })
    return base


def within_workspace(tcp_mm, limits=None, margin_mm=0.0):
    lim = resolve_limits(limits)
    lo = np.asarray(lim["minimum_mm"], dtype=float)
    hi = np.asarray(lim["maximum_mm"], dtype=float)
    p = np.asarray(tcp_mm, dtype=float)
    return bool(np.all(p >= lo + margin_mm) and np.all(p <= hi - margin_mm))
