"""Mock tests for the strict slow-motion gate in single_object_grasp_studio.

These tests never touch a real Delta controller: ``FakeDelta`` implements only
``/v1/state``, ``/v1/plans/preview`` semantics plus a recorder for ``prepare``.
"""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app import AppState, create_app  # noqa: E402


class FakeDelta:
    """Read-only fake Delta server that records prepare()/inspect() calls."""

    def __init__(self, fast_preview=False):
        self.fast_preview = fast_preview
        self.prepared = []
        self.inspects = []

    def verify_live_ready(self, active_source=None):
        return {"backend": "live", "calibration": {"verified": True}}

    def capabilities(self):
        return {"backend": "live", "calibration": {"verified": True, "id": "fake"}}

    def state(self):
        angles = {
            "type": "hand_local", "tilt_deg": 0.0,
            "spin_deg": 90.0, "base_rotation_deg": 180.0,
        }
        return {
            "backend": "live",
            "scene": {
                "downward_reference_mm": [0.0, 0.0, -350.0],
                "tcp_mm": [0.0, 0.0, -350.0],
                "orientation": angles,
            },
            "devices": {
                "delta": {"value": [0.0, 0.0, -350.0]},
                "hand": {"value": dict(angles)},
            },
        }

    def inspect(self, motion, start_mm, start_angles, samples=31):
        self.inspects.append(dict(motion))
        target = motion["position_mm"]
        target_tcp = [target["x"], target["y"], target["z"]]
        start_tcp = list(start_mm)
        if self.fast_preview:
            # Simulate a Delta that ignores duration_s and plans a 1 s fast move.
            duration = 1.0
            target_tcp = [start_tcp[0] + 200.0, start_tcp[1], start_tcp[2]]
        else:
            duration = float(motion["duration_s"])
        rows = []
        for index in range(samples):
            fraction = index / (samples - 1)
            tcp = [s + fraction * (t - s) for s, t in zip(start_tcp, target_tcp)]
            down = [s + fraction * (t - s)
                    for s, t in zip(start_mm, [target["x"], target["y"], target["z"]])]
            rows.append({
                "time_s": fraction * duration,
                "tcp_mm": tcp,
                "downward_reference_mm": down,
                "orientation": dict(motion["orientation"]),
                "error_mm": 0.0,
            })
        return {"samples": rows, "limitations": []}

    def prepare(self, motion):
        self.prepared.append(dict(motion))
        return {"id": "preview-1", "duration_s": motion["duration_s"]}

    def verify(self, preview_id, request_id=None):
        return {"id": "op-1", "request_id": request_id}


def make_client(fake):
    state = AppState(Path("/tmp/studio-test-runs"), None, fake, None, None, True)
    state.active_source = {"kind": "kinect", "synthetic": False}
    return TestClient(create_app(state))


WRIST = {"tilt_deg": 41.04, "spin_deg": 124.48, "base_rotation_deg": 95.61}


def test_execute_rejects_fast_motion_before_prepare():
    fake = FakeDelta(fast_preview=True)
    client = make_client(fake)
    response = client.post("/api/delta/execute", json={
        "tcp_mm": [43.72, 26.0, -606.74],
        "wrist_angles_deg": WRIST,
        "min_duration_s": 8.0,
        "max_speed_mm_s": 25.0,
    })
    assert response.status_code == 400, response.text
    assert "Refusing unsafe/fast move" in response.json()["detail"]
    assert fake.prepared == [], "prepare() must never run for a rejected fast move"
    assert fake.inspects, "execute must call read-only preview before prepare"


def test_execute_ignores_client_short_duration_and_slows_it_down():
    fake = FakeDelta()
    client = make_client(fake)
    response = client.post("/api/delta/execute", json={
        "tcp_mm": [43.72, 26.0, -606.74],
        "wrist_angles_deg": WRIST,
        "duration_s": 4.0,  # legacy fast value from the old UI; must be stretched
        "min_duration_s": 8.0,
        "max_speed_mm_s": 25.0,
    })
    assert response.status_code == 200, response.text
    assert len(fake.prepared) == 1
    motion = fake.prepared[0]
    assert "duration_s" in motion
    assert motion["duration_s"] >= 8.0
    assert "duration" not in motion
    timing = response.json()["timing"]
    assert timing["planned_duration_s"] >= 8.0
    assert timing["peak_tcp_speed_mm_s"] <= 55.0
    assert timing["peak_downward_speed_mm_s"] <= 55.0


def test_execute_rejects_out_of_ceiling_settings():
    fake = FakeDelta()
    client = make_client(fake)
    too_short = client.post("/api/delta/execute", json={
        "tcp_mm": [43.72, 26.0, -606.74], "wrist_angles_deg": WRIST,
        "min_duration_s": 2.0,
    })
    assert too_short.status_code == 400
    too_fast = client.post("/api/delta/execute", json={
        "tcp_mm": [43.72, 26.0, -606.74], "wrist_angles_deg": WRIST,
        "max_speed_mm_s": 60.0,
    })
    assert too_fast.status_code == 400
    assert fake.prepared == [] and fake.inspects == []


def test_solve_reports_slow_timing_for_both_legs():
    fake = FakeDelta()
    client = make_client(fake)
    response = client.post("/api/delta/solve", json={
        "grasp": {
            "center_world": [0.03358, 0.0136, -0.64339],
            "outward": [0.0, 0.0, 1.0],
            "closing": [1.0, 0.0, 0.0],
            "width_m": 0.05,
        },
        "standoff_mm": 40.0,
        "min_duration_s": 8.0,
        "max_speed_mm_s": 25.0,
    })
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["kinematics"]["ok"] is True
    legs = payload["timing"]["legs"]
    for key in ("pre_grasp", "grasp_target_from_pre_grasp", "grasp_target_from_current"):
        leg = legs[key]
        assert leg["slow_enough"] is True, leg
        assert leg["planned_duration_s"] >= 8.0
        assert leg["peak_tcp_speed_mm_s"] <= 55.0
        assert leg["peak_downward_speed_mm_s"] <= 55.0
