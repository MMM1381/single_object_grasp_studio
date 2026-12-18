"""FastAPI server for the single-object grasp studio (:8095)."""

import math
import threading
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

import artifacts
import kinematics
from config_service import ConfigService
from delta_bridge import DeltaClient, LiveModeRequired, SideEffectVerificationError
from kinect_bridge import KinectClient, ServiceConnection, ServiceFailure
from pipeline_runner import PipelineRunner

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
REPO_ROOT = Path(__file__).resolve().parent.parent


def _inside(path, folder):
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


# --- strict slow-motion safety limits (apply to EVERY robot move) ---
# Delta's Motion schema (delta_gripper/contracts.py::Motion, extra="forbid") has
# exactly one timing field: ``duration_s``. Both /v1/plans/preview and
# /v1/motions/combined/prepare read it from ``move.duration_s``.
MIN_DURATION_FLOOR_S = 4.0
DEFAULT_MIN_DURATION_S = 8.0
DEFAULT_MAX_SPEED_MM_S = 25.0
MAX_SPEED_CEILING_MM_S = 40.0
DEFAULT_MAX_WRIST_DEG_S = 12.0
PEAK_TCP_SPEED_FACTOR = 2.2
HARD_PEAK_TCP_SPEED_MM_S = 55.0
HARD_PEAK_DOWNWARD_SPEED_MM_S = 55.0
PEAK_SAFETY_MARGIN = 0.95
MAX_DURATION_S = 3600.0
PREVIEW_SAMPLES = 31
WRIST_KEYS = ("tilt_deg", "spin_deg", "base_rotation_deg")


def _motion_body(tcp_mm, angles, duration_s=DEFAULT_MIN_DURATION_S):
    """Combined motion payload matching Delta's Pydantic Motion schema.

    ``duration_s`` is the only duration field Delta accepts/honors; there is no
    ``duration`` or ``speed`` field (the schema uses ``extra="forbid"``).
    """
    return {
        "kind": "combined",
        "position_mm": {"x": float(tcp_mm[0]), "y": float(tcp_mm[1]), "z": float(tcp_mm[2])},
        "orientation": {
            "type": "hand_local",
            "tilt_deg": float(angles["tilt_deg"]),
            "spin_deg": float(angles["spin_deg"]),
            "base_rotation_deg": float(angles["base_rotation_deg"]),
        },
        "duration_s": float(duration_s),
    }


def _float_body(body, key, default):
    raw = (body or {}).get(key)
    if raw is None or raw == "":
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{key} must be a number")
    if not math.isfinite(value):
        raise HTTPException(400, f"{key} must be finite")
    return value


def _motion_safety_params(body):
    """Parse + enforce the hard slow-motion ceilings from a request body.

    Returns ``(min_duration_s, max_speed_mm_s, max_wrist_deg_s)``.
    """
    min_duration_s = _float_body(body, "min_duration_s", DEFAULT_MIN_DURATION_S)
    if min_duration_s < MIN_DURATION_FLOOR_S:
        raise HTTPException(
            400,
            f"min_duration_s={min_duration_s:g} is below the hard safety floor "
            f"of {MIN_DURATION_FLOOR_S:g} s",
        )
    max_speed_mm_s = _float_body(body, "max_speed_mm_s", DEFAULT_MAX_SPEED_MM_S)
    if max_speed_mm_s <= 0.0:
        raise HTTPException(400, "max_speed_mm_s must be > 0")
    if max_speed_mm_s > MAX_SPEED_CEILING_MM_S:
        raise HTTPException(
            400,
            f"max_speed_mm_s={max_speed_mm_s:g} is above the hard safety ceiling "
            f"of {MAX_SPEED_CEILING_MM_S:g} mm/s",
        )
    max_wrist_deg_s = _float_body(body, "max_wrist_deg_s", DEFAULT_MAX_WRIST_DEG_S)
    if max_wrist_deg_s <= 0.0:
        raise HTTPException(400, "max_wrist_deg_s must be > 0")
    return min_duration_s, max_speed_mm_s, max_wrist_deg_s


def _wrist_delta_deg(first, second):
    """Largest absolute local-wrist angle delta (deg) between two angle dicts."""
    if not first or not second:
        return 0.0
    return max(abs(float(first[key]) - float(second[key])) for key in WRIST_KEYS)


def _preview_metrics(samples):
    """Timing + peak-speed metrics measured from read-only preview samples."""
    times = []
    for sample in samples:
        try:
            times.append(float((sample or {}).get("time_s")))
        except (AttributeError, TypeError, ValueError):
            times.append(0.0)
    peak_tcp = peak_down = peak_wrist = downward_path = 0.0
    tcp_first = tcp_last = down_first = down_last = None
    end_orientation = None
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue
        tcp = _point3(sample.get("tcp_mm"))
        down = _point3(sample.get("downward_reference_mm"))
        if index == 0:
            tcp_first, down_first = tcp, down
        if tcp is not None:
            tcp_last = tcp
        if down is not None:
            down_last = down
        if index == len(samples) - 1:
            end_orientation = _angles_dict(sample.get("orientation"))
        if index == 0:
            continue
        prev = samples[index - 1] if isinstance(samples[index - 1], dict) else {}
        dt = times[index] - times[index - 1]
        if dt <= 0.0:
            continue
        prev_tcp = _point3(prev.get("tcp_mm"))
        if tcp is not None and prev_tcp is not None:
            peak_tcp = max(peak_tcp, math.dist(prev_tcp, tcp) / dt)
        prev_down = _point3(prev.get("downward_reference_mm"))
        if down is not None and prev_down is not None:
            step = math.dist(prev_down, down)
            downward_path += step
            peak_down = max(peak_down, step / dt)
        prev_angles = _angles_dict(prev.get("orientation"))
        cur_angles = _angles_dict(sample.get("orientation"))
        if prev_angles is not None and cur_angles is not None:
            peak_wrist = max(peak_wrist, _wrist_delta_deg(prev_angles, cur_angles) / dt)
    return {
        "planned_duration_s": times[-1] if times else 0.0,
        "sample_count": len(samples),
        "peak_tcp_speed_mm_s": peak_tcp,
        "peak_downward_speed_mm_s": peak_down,
        "peak_wrist_deg_s": peak_wrist,
        "downward_path_mm": downward_path,
        "tcp_distance_mm": (math.dist(tcp_first, tcp_last) if (tcp_first and tcp_last) else None),
        "start_tcp_mm": tcp_first,
        "end_tcp_mm": tcp_last,
        "start_downward_reference_mm": down_first,
        "end_downward_reference_mm": down_last,
        "end_orientation": end_orientation,
    }


def _motion_gate_reasons(metrics, safety_params):
    """Hard-reject reasons for a planned motion (HTTP 400 before prepare())."""
    min_duration_s, max_speed_mm_s, _ = safety_params
    reasons = []
    planned = float(metrics["planned_duration_s"])
    if planned < min_duration_s - 0.1:
        reasons.append(
            f"planned duration {planned:.2f} s is below required {min_duration_s:.2f} s")
    tcp_cap = min(max_speed_mm_s * PEAK_TCP_SPEED_FACTOR, HARD_PEAK_TCP_SPEED_MM_S)
    if float(metrics["peak_tcp_speed_mm_s"]) > tcp_cap:
        reasons.append(
            f"peak TCP speed {metrics['peak_tcp_speed_mm_s']:.2f} mm/s exceeds "
            f"{tcp_cap:.2f} mm/s")
    if float(metrics["peak_downward_speed_mm_s"]) > HARD_PEAK_DOWNWARD_SPEED_MM_S:
        reasons.append(
            f"peak downward-reference speed {metrics['peak_downward_speed_mm_s']:.2f} mm/s "
            f"exceeds {HARD_PEAK_DOWNWARD_SPEED_MM_S:.2f} mm/s")
    return reasons


def _plan_slow_motion(state, tcp_mm, angles, start_mm, start_angles, safety_params,
                      requested_duration_s=None, samples=PREVIEW_SAMPLES):
    """Two-layer slow-motion planner using read-only /v1/plans/preview.

    Layer 1 (duration): ``effective_duration_s = max(min_duration_s,
    tcp_dist / max_speed_mm_s, downward_ref_path / max_speed_mm_s,
    wrist_delta / max_wrist_deg_s)``.
    Layer 2 (measured peaks): stretch the duration until the preview's measured
    peak TCP / downward-reference / wrist speeds sit comfortably below the hard
    reject caps. Returns the motion payload + preview + measured metrics.
    """
    min_duration_s, max_speed_mm_s, max_wrist_deg_s = safety_params
    target_angles = _angles_dict(angles) or dict(kinematics.DEFAULT_LOCAL_ANGLES, type="hand_local")
    preview_angles = _angles_dict(start_angles) or dict(target_angles)
    wrist_delta = _wrist_delta_deg(preview_angles, target_angles)
    duration = max(float(min_duration_s), wrist_delta / max_wrist_deg_s)
    if requested_duration_s is not None and math.isfinite(requested_duration_s) \
            and requested_duration_s > 0.0:
        duration = max(duration, float(requested_duration_s))

    motion = preview = metrics = None
    for attempt in range(5):
        duration = min(max(duration, MIN_DURATION_FLOOR_S), MAX_DURATION_S)
        motion = _motion_body(tcp_mm, target_angles, duration_s=duration)
        preview = state.delta.inspect(motion, start_mm, preview_angles, samples=samples)
        if not isinstance(preview, dict):
            raise ValueError("Delta /v1/plans/preview returned no payload")
        sample_list = preview.get("samples")
        if not isinstance(sample_list, list) or not sample_list:
            raise ValueError("Delta /v1/plans/preview returned no samples")
        metrics = _preview_metrics(sample_list)
        if metrics["planned_duration_s"] <= 0.0:
            raise ValueError("Delta /v1/plans/preview returned no time_s")
        tcp_dist = metrics["tcp_distance_mm"] or 0.0
        downward_dist = metrics["downward_path_mm"]
        required = max(
            float(min_duration_s),
            tcp_dist / max_speed_mm_s,
            downward_dist / max_speed_mm_s,
            wrist_delta / max_wrist_deg_s,
        )
        tcp_cap = min(max_speed_mm_s * PEAK_TCP_SPEED_FACTOR,
                      HARD_PEAK_TCP_SPEED_MM_S) * PEAK_SAFETY_MARGIN
        down_cap = HARD_PEAK_DOWNWARD_SPEED_MM_S * PEAK_SAFETY_MARGIN
        wrist_cap = max_wrist_deg_s * PEAK_TCP_SPEED_FACTOR * PEAK_SAFETY_MARGIN
        if metrics["peak_tcp_speed_mm_s"] > tcp_cap:
            required = max(required, duration * metrics["peak_tcp_speed_mm_s"] / tcp_cap)
        if metrics["peak_downward_speed_mm_s"] > down_cap:
            required = max(required, duration * metrics["peak_downward_speed_mm_s"] / down_cap)
        if metrics["peak_wrist_deg_s"] > wrist_cap:
            required = max(required, duration * metrics["peak_wrist_deg_s"] / wrist_cap)
        if required <= duration + 0.05 or attempt == 4:
            break
        duration = required

    return {
        "motion": motion,
        "preview": preview,
        "metrics": metrics,
        "effective_duration_s": float(duration),
        "requested_duration_s": requested_duration_s,
        "start_angles_deg": preview_angles,
        "gate_reasons": _motion_gate_reasons(metrics, safety_params),
    }


def _timing_entry(label, target_tcp_mm, leg):
    """Compact timing/speed report for one leg (solve + execute responses)."""
    metrics = leg["metrics"]
    reasons = list(leg.get("gate_reasons") or [])
    return {
        "label": label,
        "target_tcp_mm": [float(v) for v in target_tcp_mm],
        "effective_duration_s": round(float(leg["effective_duration_s"]), 3),
        "planned_duration_s": round(float(metrics["planned_duration_s"]), 3),
        "peak_tcp_speed_mm_s": round(float(metrics["peak_tcp_speed_mm_s"]), 3),
        "peak_downward_speed_mm_s": round(float(metrics["peak_downward_speed_mm_s"]), 3),
        "peak_wrist_deg_s": round(float(metrics["peak_wrist_deg_s"]), 3),
        "tcp_distance_mm": round(float(metrics["tcp_distance_mm"] or 0.0), 3),
        "downward_path_mm": round(float(metrics["downward_path_mm"]), 3),
        "sample_count": int(metrics["sample_count"]),
        "start_downward_reference_mm": metrics["start_downward_reference_mm"],
        "end_downward_reference_mm": metrics["end_downward_reference_mm"],
        "start_tcp_mm": metrics["start_tcp_mm"],
        "end_tcp_mm": metrics["end_tcp_mm"],
        "slow_enough": not reasons,
        "gate_reasons": reasons,
    }


PREVIEW_TARGET_TOLERANCE_MM = 2.0


def _point3(value):
    """Parse a finite XYZ triple (mm) from [x, y, z] or {x, y, z}; else None."""
    if isinstance(value, dict):
        try:
            value = [value["x"], value["y"], value["z"]]
        except KeyError:
            return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        point = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    return point if all(math.isfinite(v) for v in point) else None


def _angles_dict(value):
    """Normalize hand-local wrist angles; None if no angle keys are present."""
    if not isinstance(value, dict):
        return None
    if not any(k in value for k in ("tilt_deg", "spin_deg", "base_rotation_deg")):
        return None
    defaults = kinematics.DEFAULT_LOCAL_ANGLES
    try:
        angles = {
            "type": "hand_local",
            "tilt_deg": float(value.get("tilt_deg", defaults["tilt_deg"])),
            "spin_deg": float(value.get("spin_deg", defaults["spin_deg"])),
            "base_rotation_deg": float(value.get("base_rotation_deg", defaults["base_rotation_deg"])),
        }
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for k, v in angles.items() if k != "type"):
        return None
    return angles


def _delta_start_pose(state_json):
    """Read the live Delta downward reference (mm) and hand angles from /v1/state.

    /v1/plans/preview's ``start_position_mm`` is the Delta downward-reference
    carriage position (``devices.delta.value`` == ``scene.downward_reference_mm``),
    not ``scene.tcp_mm`` (which depends on the wrist orientation).
    """
    scene = (state_json or {}).get("scene") or {}
    devices = (state_json or {}).get("devices") or {}
    start_mm = _point3(scene.get("downward_reference_mm"))
    if start_mm is None:
        start_mm = _point3((devices.get("delta") or {}).get("value"))
    start_angles = _angles_dict((devices.get("hand") or {}).get("value"))
    if start_angles is None:
        start_angles = _angles_dict(scene.get("orientation"))
    return start_mm, start_angles


def _preview_problems(preview):
    """Explicit rejection signals from a /v1/plans/preview response (if present)."""
    problems = []
    if preview.get("ok") is False or preview.get("valid") is False:
        problems.append("Delta preview reported ok/valid = false")
    outside = preview.get("outside_workspace")
    if outside is True or (isinstance(outside, (list, dict)) and len(outside) > 0):
        problems.append("Delta preview reported samples outside workspace")
    errors = preview.get("errors")
    if isinstance(errors, list) and errors:
        problems.append("Delta preview errors: " + "; ".join(str(e) for e in errors[:3]))
    elif isinstance(errors, str) and errors.strip():
        problems.append(f"Delta preview errors: {errors.strip()}")
    return problems


def _path_bounds(points):
    return {
        "min": [min(p[axis] for p in points) for axis in range(3)],
        "max": [max(p[axis] for p in points) for axis in range(3)],
    }


class AppState:
    def __init__(self, runs_root, kinect, delta, config_service, runner, allow_live):
        self.runs_root = Path(runs_root)
        self.kinect = kinect
        self.delta = delta
        self.config_service = config_service
        self.runner = runner
        self.allow_live = bool(allow_live)
        self.active_source = None
        self.lock = threading.Lock()

    def public_source(self):
        src = self.active_source
        if not src:
            return None
        return {
            "kind": src.get("kind"),
            "workspace": src.get("workspace"),
            "scene": src.get("scene"),
            "object_id": src.get("object_id"),
            "synthetic": bool(src.get("synthetic", src.get("kind") != "kinect")),
            "object_file": Path(src.get("object_path")).name if src.get("object_path") else None,
            "scene_file": Path(src.get("scene_path")).name if src.get("scene_path") else None,
            "auto_mm_scale": bool(src.get("auto_mm_scale", False)),
        }

    def offline_root(self):
        return (REPO_ROOT / "data").resolve()

    def resolve_offline(self, name):
        if not name:
            raise HTTPException(400, "Missing offline file name")
        root = self.offline_root()
        path = (root / name).resolve()
        if not _inside(path, root) or not path.is_file():
            raise HTTPException(400, f"Unknown offline file: {name}")
        return path


def create_app(state):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(LiveModeRequired)
    async def _h_live(_request, exc):
        return JSONResponse({"error": str(exc)}, status_code=403)

    @app.exception_handler(SideEffectVerificationError)
    async def _h_verify(_request, exc):
        return JSONResponse({"error": str(exc)}, status_code=403)

    @app.exception_handler(ServiceConnection)
    async def _h_conn(_request, exc):
        return JSONResponse({"error": str(exc)}, status_code=502)

    @app.exception_handler(ServiceFailure)
    async def _h_fail(_request, exc):
        return JSONResponse({"error": str(exc)}, status_code=exc.status if 400 <= exc.status < 600 else 502)

    @app.exception_handler(ValueError)
    async def _h_val(_request, exc):
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.middleware("http")
    async def _headers(request, call_next):
        result = await call_next(request)
        result.headers["Cache-Control"] = "no-store"
        return result

    # -- static / index --
    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/static/{asset:path}")
    def static_asset(asset: str):
        path = (STATIC_DIR / asset).resolve()
        if not _inside(path, STATIC_DIR) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    # -- health / status --
    @app.get("/api/health")
    def health():
        return {"ok": True, "allow_live": state.allow_live}

    @app.get("/api/status")
    def status():
        kinect_ok, kinect_detail = state.kinect.probe("/api/state")
        delta_ok, delta_detail = state.delta.probe()
        delta_backend = None
        if delta_ok:
            try:
                delta_backend = state.delta.capabilities().get("backend")
            except Exception:  # noqa: BLE001
                pass
        return {
            "allow_live": state.allow_live,
            "kinect": {"url": state.kinect.url, "reachable": kinect_ok, "detail": kinect_detail},
            "delta": {"url": state.delta.url, "reachable": delta_ok, "detail": delta_detail, "backend": delta_backend},
            "active_source": state.public_source(),
        }

    # -- config --
    @app.get("/api/config/schema")
    def config_schema():
        return state.config_service.schema()

    @app.get("/api/config/current")
    def config_current():
        return {"config": state.config_service.current()}

    @app.post("/api/config/save")
    def config_save(body: dict):
        return {"config": state.config_service.save(body.get("overrides") or {})}

    @app.post("/api/config/reset")
    def config_reset():
        return {"config": state.config_service.reset()}

    # -- kinect --
    @app.get("/api/kinect/workspaces")
    def kinect_workspaces():
        return {"workspaces": state.kinect.list_workspaces()}

    @app.get("/api/kinect/scenes")
    def kinect_scenes(workspace: str):
        return {"scenes": state.kinect.list_scenes(workspace)}

    @app.get("/api/kinect/masks")
    def kinect_masks(workspace: str, scene: str, object_id: int = 1):
        revisions = state.kinect.object_mask_revisions(workspace, scene, object_id)
        return {"object_id": object_id, "revision_ids": revisions, "count": len(revisions)}

    # -- offline files --
    @app.get("/api/offline/files")
    def offline_files():
        root = state.offline_root()
        files = []
        if root.is_dir():
            for p in sorted(root.iterdir()):
                if p.is_file() and p.suffix.lower() in {".ply", ".npz", ".npy", ".pcd"}:
                    files.append({"name": p.name, "size": p.stat().st_size})
        return {"files": files}

    # -- pipeline --
    @app.post("/api/pipeline/fetch")
    def pipeline_fetch(body: dict):
        mode = body.get("mode")
        if mode == "kinect":
            workspace = body.get("workspace")
            scene = body.get("scene")
            object_id = int(body.get("object_id", 1))
            if not workspace or not scene:
                raise HTTPException(400, "Choose a workspace and a completed scene")
            cache = artifacts.new_cache_dir(state.runs_root, f"kinect-{workspace}-{scene}-{object_id}")
            fetched = state.kinect.fetch_pair(workspace, scene, object_id, cache)
            reg = fetched["registration"]
            source = {
                "kind": "kinect",
                "target_path": fetched["target_path"],
                "scene_path": fetched["scene_path"],
                "workspace": workspace,
                "scene": scene,
                "object_id": object_id,
                "synthetic": bool(reg.get("synthetic", False)),
                "registration": reg,
            }
        elif mode == "offline":
            obj_name = body.get("object")
            scene_name = body.get("scene")
            obj_path = state.resolve_offline(obj_name)
            scene_path = state.resolve_offline(scene_name) if scene_name else None
            source = {
                "kind": "offline",
                "object_path": str(obj_path),
                "scene_path": str(scene_path) if scene_path else None,
                "object_file": obj_path.name,
                "scene_file": scene_path.name if scene_path else None,
                "synthetic": True,
                "auto_mm_scale": bool(body.get("auto_mm_scale", False)),
            }
        else:
            raise HTTPException(400, "mode must be 'kinect' or 'offline'")
        with state.lock:
            state.active_source = source
        return {"active_source": state.public_source()}

    @app.post("/api/pipeline/run")
    def pipeline_run(body: dict):
        with state.lock:
            source = state.active_source
        if not source:
            raise HTTPException(400, "Load a source first (POST /api/pipeline/fetch)")
        overrides = state.config_service.merged_overrides(body.get("overrides"))
        if source["kind"] == "offline":
            overrides["auto_mm_scale"] = bool(source.get("auto_mm_scale", overrides.get("auto_mm_scale", False)))
        run_id = state.runner.start(source, overrides)
        return {"run_id": run_id}

    @app.get("/api/pipeline/{run_id}/status")
    def pipeline_status(run_id: str):
        info = state.runner.status(run_id)
        if not info:
            raise HTTPException(404, "Unknown run")
        return info

    @app.get("/api/pipeline/{run_id}/report")
    def pipeline_report(run_id: str):
        path = artifacts.safe_artifact_path(state.runs_root, run_id, "stage_report.json")
        if not path:
            raise HTTPException(404, "Report not ready")
        return JSONResponse(artifacts.read_json(path))

    @app.get("/api/artifacts/{run_id}/{rel_path:path}")
    def get_artifact(run_id: str, rel_path: str):
        path = artifacts.safe_artifact_path(state.runs_root, run_id, rel_path)
        if not path:
            raise HTTPException(404, "Artifact not found")
        return FileResponse(path)

    # -- delta --
    @app.get("/api/delta/capabilities")
    def delta_capabilities():
        return state.delta.capabilities()

    @app.get("/api/delta/state")
    def delta_state():
        return state.delta.state()

    @app.post("/api/delta/solve")
    def delta_solve(body: dict):
        grasp = body.get("grasp") or {}
        center = grasp.get("center_world")
        outward = grasp.get("outward")
        closing = grasp.get("closing")
        if center is None or outward is None or closing is None:
            raise HTTPException(400, "grasp needs center_world, outward, closing")
        width_m = float(grasp.get("width_m") or grasp.get("w_3d") or 0.0)
        standoff_mm = float(body.get("standoff_mm", 40.0))
        tool_offset_m = body.get("tool_offset_m", [0.0, 0.0, 0.0])
        symmetric = bool(body.get("symmetric_jaws", True))
        start_angles = body.get("start_angles")
        safety_params = _motion_safety_params(body)
        requested_duration_s = None
        raw_duration = body.get("duration_s")
        if raw_duration not in (None, ""):
            try:
                requested_duration_s = float(raw_duration)
            except (TypeError, ValueError):
                raise HTTPException(400, "duration_s must be a number")
            if not math.isfinite(requested_duration_s) or requested_duration_s <= 0.0:
                requested_duration_s = None

        calibration = geometry = limits = None
        delta_ok = False
        delta_note = ""
        state_json = None
        max_tilt = None
        preview_tolerance_mm = PREVIEW_TARGET_TOLERANCE_MM
        try:
            caps = state.delta.capabilities()
            calibration = caps.get("calibration")
            geometry = caps.get("geometry")
            limits = caps.get("limits")
            max_tilt = (caps.get("hand_local_limits") or {}).get("max_tilt_deg")
            preview_tolerance_mm = float(
                ((caps.get("combined_tracking_limits") or {}).get("delta_start_and_endpoint_mm")
                 or PREVIEW_TARGET_TOLERANCE_MM)
            )
            state_json = state.delta.state()
            if start_angles is None:
                _, start_angles = _delta_start_pose(state_json)
            delta_ok = True
        except Exception as exc:  # noqa: BLE001
            delta_note = str(exc)

        result = kinematics.solve_grasp_pose(
            center, outward, closing, width_m,
            calibration=calibration, geometry=geometry, limits=limits,
            tool_offset_m=tool_offset_m, standoff_mm=standoff_mm,
            start_angles=start_angles, symmetric_jaws=symmetric, max_tilt_deg=max_tilt,
        )

        timing_legs = {}
        timing = {
            "min_duration_s": safety_params[0],
            "max_speed_mm_s": safety_params[1],
            "max_wrist_deg_s": safety_params[2],
            "legs": timing_legs,
        }
        reach = {"ok": None, "reason": "Delta unreachable", "checked": False}
        if result["ok"]:
            if delta_ok:
                reasons = []
                effective_limits = kinematics.resolve_limits(limits)
                limits_source = ("capabilities.limits" if limits
                                 else "kinematics.DEFAULT_LIMITS (live lab)")
                if not kinematics.within_workspace(result["tcp_mm"], effective_limits):
                    reasons.append("TCP outside Delta workspace limits")
                if not kinematics.within_workspace(result["pregrasp_tcp_mm"], effective_limits):
                    reasons.append("pre-grasp TCP outside Delta workspace limits")
                reach = {
                    "ok": None,
                    "reason": "",
                    "checked": False,
                    "limits": effective_limits,
                    "limits_source": limits_source,
                }
                try:
                    start_mm, state_angles = _delta_start_pose(state_json)
                    if start_mm is None:
                        raise ValueError(
                            "Delta /v1/state has no downward_reference_mm/devices.delta.value")
                    preview_angles = (_angles_dict(start_angles) or state_angles
                                      or dict(kinematics.DEFAULT_LOCAL_ANGLES, type="hand_local"))
                    direct_leg = _plan_slow_motion(
                        state, result["tcp_mm"], result["wrist_angles_deg"],
                        start_mm, preview_angles, safety_params,
                        requested_duration_s=requested_duration_s)
                    preview = direct_leg["preview"]
                    samples = preview.get("samples")
                    if not isinstance(samples, list) or not samples:
                        raise ValueError("Delta /v1/plans/preview returned no samples")
                    reasons.extend(_preview_problems(preview))
                    path_down = []
                    path_tcp = []
                    missing = []
                    outside = []
                    for index, sample in enumerate(samples):
                        sample_dict = sample if isinstance(sample, dict) else {}
                        down = _point3(sample_dict.get("downward_reference_mm"))
                        tcp = _point3(sample_dict.get("tcp_mm"))
                        if down is None:
                            missing.append(f"[{index}].downward_reference_mm")
                        else:
                            path_down.append(down)
                            if not kinematics.within_workspace(down, effective_limits):
                                outside.append(index)
                        if tcp is None:
                            missing.append(f"[{index}].tcp_mm")
                        else:
                            path_tcp.append(tcp)
                    if missing:
                        raise ValueError("preview samples missing real position fields: "
                                         + ", ".join(missing[:4]))
                    if outside:
                        reasons.append(
                            f"{len(outside)}/{len(samples)} preview samples "
                            "(downward_reference_mm) outside Delta workspace limits")
                    target_error_mm = math.dist(path_tcp[-1], result["tcp_mm"])
                    if target_error_mm > preview_tolerance_mm:
                        reasons.append(
                            f"preview end TCP is {target_error_mm:.2f} mm from requested target")
                    errors_mm = [abs(float(s.get("error_mm") or 0.0))
                                 for s in samples if isinstance(s, dict)]
                    max_error_mm = max(errors_mm) if errors_mm else 0.0
                    if max_error_mm > preview_tolerance_mm:
                        reasons.append(
                            f"preview compensation error {max_error_mm:.2f} mm exceeds tolerance")
                    end_orientation = (_angles_dict(samples[-1].get("orientation"))
                                       if isinstance(samples[-1], dict) else None)
                    if end_orientation is not None:
                        for key in ("tilt_deg", "spin_deg", "base_rotation_deg"):
                            if abs(end_orientation[key]
                                   - float(result["wrist_angles_deg"][key])) > 0.5:
                                reasons.append(
                                    "preview end orientation does not match solved wrist angles")
                                break
                    warnings = preview.get("warnings")
                    if isinstance(warnings, str):
                        warnings = [warnings] if warnings.strip() else []
                    elif not isinstance(warnings, list):
                        warnings = []
                    direct_metrics = direct_leg["metrics"]
                    timing_legs["grasp_target_from_current"] = _timing_entry(
                        "Current pose -> Grasp Target", result["tcp_mm"], direct_leg)
                    reach.update({
                        "ok": not reasons,
                        "reason": "; ".join(reasons),
                        "checked": True,
                        "sample_count": len(samples),
                        "start_mm": start_mm,
                        "start_angles_deg": preview_angles,
                        "path_downward_reference_mm": _path_bounds(path_down),
                        "path_tcp_mm": _path_bounds(path_tcp),
                        "target_tcp_mm": result["tcp_mm"],
                        "target_error_mm": target_error_mm,
                        "max_compensation_error_mm": max_error_mm,
                        "preview_limitations": preview.get("limitations") or [],
                        "warnings": warnings,
                        "effective_duration_s": round(
                            float(direct_leg["effective_duration_s"]), 3),
                        "planned_duration_s": round(
                            float(direct_metrics["planned_duration_s"]), 3),
                        "peak_tcp_speed_mm_s": round(
                            float(direct_metrics["peak_tcp_speed_mm_s"]), 3),
                        "peak_downward_speed_mm_s": round(
                            float(direct_metrics["peak_downward_speed_mm_s"]), 3),
                        "peak_wrist_deg_s": round(
                            float(direct_metrics["peak_wrist_deg_s"]), 3),
                        "slow_enough": not direct_leg["gate_reasons"],
                        "slow_gate_reasons": direct_leg["gate_reasons"],
                    })
                    # Leg 1: current pose -> pre-grasp (identical slow planner)
                    pre_leg = None
                    try:
                        pre_leg = _plan_slow_motion(
                            state, result["pregrasp_tcp_mm"], result["wrist_angles_deg"],
                            start_mm, preview_angles, safety_params,
                            requested_duration_s=requested_duration_s)
                        timing_legs["pre_grasp"] = _timing_entry(
                            "Current pose -> Pre-grasp", result["pregrasp_tcp_mm"], pre_leg)
                    except Exception as leg_exc:  # noqa: BLE001
                        timing_legs["pre_grasp"] = {
                            "label": "Current pose -> Pre-grasp",
                            "slow_enough": False,
                            "error": str(leg_exc),
                        }
                    # Leg 2: pre-grasp -> grasp target (identical slow planner)
                    try:
                        if pre_leg is None:
                            raise ValueError(
                                timing_legs["pre_grasp"].get("error")
                                or "pre-grasp leg unavailable")
                        pre_metrics = pre_leg["metrics"]
                        pre_start_mm = pre_metrics.get("end_downward_reference_mm")
                        if pre_start_mm is None:
                            raise ValueError("pre-grasp preview has no end downward_reference_mm")
                        pre_angles = (pre_metrics.get("end_orientation")
                                      or result["wrist_angles_deg"])
                        target_leg = _plan_slow_motion(
                            state, result["tcp_mm"], result["wrist_angles_deg"],
                            pre_start_mm, pre_angles, safety_params,
                            requested_duration_s=requested_duration_s)
                        timing_legs["grasp_target_from_pre_grasp"] = _timing_entry(
                            "Pre-grasp -> Grasp Target", result["tcp_mm"], target_leg)
                    except Exception as leg_exc:  # noqa: BLE001
                        timing_legs["grasp_target_from_pre_grasp"] = {
                            "label": "Pre-grasp -> Grasp Target",
                            "slow_enough": False,
                            "error": str(leg_exc),
                        }
                except Exception as exc:  # noqa: BLE001
                    for key, label in (
                        ("grasp_target_from_current", "Current pose -> Grasp Target"),
                        ("pre_grasp", "Current pose -> Pre-grasp"),
                        ("grasp_target_from_pre_grasp", "Pre-grasp -> Grasp Target"),
                    ):
                        timing_legs.setdefault(
                            key, {"label": label, "slow_enough": False, "error": str(exc)})
                    reach = {
                        "ok": False,
                        "reason": "; ".join(reasons + [f"plan preview failed: {exc}"]),
                        "checked": True,
                        "limits": effective_limits,
                        "limits_source": limits_source,
                    }
            else:
                timing["reason"] = f"Delta unreachable ({delta_note})"
                reach = {"ok": None, "reason": f"Delta unreachable ({delta_note}); local kinematics only", "checked": False}
        else:
            timing["reason"] = result.get("reason", "wrist IK failed")
            reach = {"ok": False, "reason": result.get("reason", "wrist IK failed"), "checked": False}

        return {"kinematics": result, "reachability": reach, "timing": timing}

    @app.post("/api/delta/execute")
    def delta_execute(body: dict):
        if not state.allow_live:
            raise HTTPException(403, "Execution disabled in safe mode. Restart run_studio.py with --allow-live.")
        state.delta.verify_live_ready(state.active_source)
        safety_params = _motion_safety_params(body)

        raw_motion = body.get("motion")
        requested_duration_s = None
        if raw_motion is not None:
            if not isinstance(raw_motion, dict):
                raise HTTPException(400, "motion must be a combined motion object")
            tcp_mm = _point3(raw_motion.get("position_mm"))
            angles = (_angles_dict(raw_motion.get("orientation"))
                      or _angles_dict(body.get("wrist_angles_deg")))
            raw_duration = raw_motion.get("duration_s", body.get("duration_s"))
        else:
            tcp_mm = _point3(body.get("tcp_mm"))
            angles = _angles_dict(body.get("wrist_angles_deg"))
            raw_duration = body.get("duration_s")
        if tcp_mm is None or angles is None:
            raise HTTPException(400, "Provide motion or tcp_mm + wrist_angles_deg")
        if raw_duration not in (None, ""):
            try:
                requested_duration_s = float(raw_duration)
            except (TypeError, ValueError):
                raise HTTPException(400, "duration_s must be a number")
            if not math.isfinite(requested_duration_s) or requested_duration_s <= 0.0:
                requested_duration_s = None

        # Fresh /v1/state (read-only) is the mandatory start pose for planning.
        try:
            state_json = state.delta.state()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Cannot read fresh Delta /v1/state before move: {exc}")
        start_mm, state_angles = _delta_start_pose(state_json)
        if start_mm is None:
            raise HTTPException(
                400, "Delta /v1/state has no downward_reference_mm/devices.delta.value")
        preview_angles = (_angles_dict(body.get("start_angles")) or state_angles
                          or dict(kinematics.DEFAULT_LOCAL_ANGLES, type="hand_local"))

        # Two-layer slow calculation + read-only preview BEFORE any prepare().
        try:
            leg = _plan_slow_motion(
                state, tcp_mm, angles, start_mm, preview_angles, safety_params,
                requested_duration_s=requested_duration_s)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Read-only Delta plan preview failed: {exc}")
        motion = leg["motion"]
        metrics = leg["metrics"]
        reasons = _motion_gate_reasons(metrics, safety_params)
        if reasons:
            # HARD REJECT: never call prepare() for a move that is too fast/short.
            raise HTTPException(400, "Refusing unsafe/fast move: " + "; ".join(reasons))

        preview = state.delta.prepare(motion)
        request_id = body.get("request_id") or uuid4().hex
        operation = state.delta.verify(preview["id"], request_id)
        timing = _timing_entry("Execute move", tcp_mm, leg)
        timing.update({
            "min_duration_s": safety_params[0],
            "max_speed_mm_s": safety_params[1],
            "max_wrist_deg_s": safety_params[2],
            "start_downward_reference_mm": start_mm,
            "start_angles_deg": preview_angles,
        })
        return {
            "preview": preview,
            "operation": operation,
            "request_id": request_id,
            "motion": motion,
            "timing": timing,
        }

    @app.post("/api/delta/fingers")
    def delta_fingers(body: dict):
        if not state.allow_live:
            raise HTTPException(403, "Finger commands are disabled in safe mode. Restart with --allow-live.")
        return state.delta.hand(body.get("command"), body.get("request_id"))

    @app.post("/api/delta/stop")
    def delta_stop():
        if not state.allow_live:
            raise HTTPException(403, "STOP is disabled in safe mode (no hardware is being commanded).")
        return state.delta.stop()

    return app
