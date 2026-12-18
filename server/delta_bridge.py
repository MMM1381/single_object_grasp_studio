"""HTTP bridge to the Delta gripper controller (:8000) with a strict safety gate.

Ported from retrieval_orchestrator/live_clients.py::DeltaClient. When
``allow_live`` is False, mutating calls (prepare / verify / hand / stop) are
refused locally and never reach the controller.
"""

from uuid import uuid4

import httpx

from kinect_bridge import JsonService, ServiceConnection, ServiceFailure


class LiveModeRequired(PermissionError):
    """Raised when a mutating Delta call is attempted without --allow-live."""


class SideEffectVerificationError(RuntimeError):
    """Raised when live execution preconditions are not satisfied."""


class DeltaClient(JsonService):
    def __init__(self, url, transport=None, allow_live=False):
        super().__init__("Delta", url, transport)
        self.allow_live = bool(allow_live)

    # -- read-only calls (always allowed) --
    def capabilities(self):
        return self.get("/v1/capabilities")

    def state(self):
        return self.get("/v1/state")

    def probe(self):
        try:
            with httpx.Client(base_url=self.url, timeout=2.0, trust_env=False) as client:
                r = client.get("/v1/capabilities")
            return r.is_success, ("ok" if r.is_success else f"HTTP {r.status_code}")
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    def inspect(self, motion, start_mm, start_angles, samples=31):
        return self.post(
            "/v1/plans/preview",
            {
                "move": motion,
                "samples": samples,
                "start_position_mm": dict(zip("xyz", start_mm)),
                "start_orientation": start_angles,
                "compensation": True,
            },
        )

    # -- safety gate --
    def _require_live(self, action):
        if not self.allow_live:
            raise LiveModeRequired(
                f"{action} is disabled in safe mode. Restart run_studio.py with "
                f"--allow-live (and a verified live controller) to command hardware."
            )

    def verify_live_ready(self, active_source=None):
        """Confirm backend=live, calibration verified, and non-synthetic source."""
        caps = self.capabilities()
        if caps.get("backend") != "live":
            raise SideEffectVerificationError(
                f"Delta backend is {caps.get('backend')!r}; live execution needs 'live'."
            )
        if not (caps.get("calibration") or {}).get("verified"):
            raise SideEffectVerificationError(
                "Delta hand calibration is not verified; refusing live execution."
            )
        if active_source is None:
            raise SideEffectVerificationError("Load a real Kinect capture before live execution.")
        if active_source.get("synthetic", True):
            raise SideEffectVerificationError(
                "The active source is synthetic/offline; live execution needs a real Kinect capture."
            )
        return caps

    # -- mutating calls (live-gated) --
    def prepare(self, motion):
        self._require_live("prepare")
        return self.post("/v1/motions/combined/prepare", motion)

    def cancel(self, preview_id):
        self._require_live("cancel")
        return self.post(f"/v1/prepared-motions/{preview_id}/cancel", {})

    def verify(self, preview_id, request_id=None):
        self._require_live("execute")
        return self.post(
            f"/v1/prepared-motions/{preview_id}/verify",
            {"request_id": request_id or uuid4().hex},
        )

    def hand(self, command, request_id=None):
        self._require_live("finger command")
        if command not in {"open", "close"}:
            raise ValueError("command must be 'open' or 'close'")
        return self.post(f"/v1/hand/{command}", {"request_id": request_id or uuid4().hex})

    def operation(self, request_id):
        return self.get(f"/v1/requests/{request_id}")

    def stop(self):
        self._require_live("stop")
        return self.post("/v1/stop", {})
