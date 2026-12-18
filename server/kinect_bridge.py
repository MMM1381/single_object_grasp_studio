"""HTTP bridge to the KinectLab service (:8765).

Ported from retrieval_orchestrator/live_clients.py. Uses the local lab token
from the index page's <meta name="lab-token"> for POSTs, retries once on 403,
and downloads artifacts with a 256 MB cap.
"""

import time
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

import httpx

DOWNLOAD_LIMIT = 256 * 1024 * 1024


class ServiceFailure(RuntimeError):
    def __init__(self, service, status, message):
        super().__init__(f"{service}: {message}")
        self.status = status


class ServiceConnection(RuntimeError):
    """The server's outcome is unknown after a failed connection."""


class JsonService:
    def __init__(self, name, url, transport=None, timeout=30):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(f"Set {name} to a service origin such as http://127.0.0.1:8000")
        self.name = name
        self.url = url.rstrip("/")
        self.http = httpx.Client(base_url=self.url, timeout=timeout, trust_env=False, transport=transport)

    def response(self, method, path, body=None, headers=None):
        try:
            return self.http.request(method, path, json=body, headers=headers)
        except httpx.RequestError as error:
            raise ServiceConnection(f"{self.name}: {error}") from error

    def result(self, response):
        if response.is_success:
            return response.json()
        try:
            payload = response.json()
            error = payload.get("error", payload.get("detail", response.reason_phrase))
            if isinstance(error, dict):
                error = error.get("message", error)
        except ValueError:
            error = response.reason_phrase
        raise ServiceFailure(self.name, response.status_code, str(error))

    def get(self, path):
        return self.result(self.response("GET", path))

    def post(self, path, body):
        return self.result(self.response("POST", path, body))

    def probe(self, path="/api/state"):
        """Short-timeout reachability check. Returns (ok, detail)."""
        try:
            with httpx.Client(base_url=self.url, timeout=2.0, trust_env=False) as client:
                r = client.get(path)
            return r.is_success, ("ok" if r.is_success else f"HTTP {r.status_code}")
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    def close(self):
        self.http.close()


class LabToken(HTMLParser):
    value = None

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "meta" and fields.get("name") == "lab-token":
            self.value = fields.get("content")


class KinectClient(JsonService):
    def __init__(self, url, transport=None):
        super().__init__("Kinect", url, transport)
        self.token = None

    def post(self, path, body):
        for _ in range(2):
            if self.token is None:
                page = self.response("GET", "/")
                if not page.is_success:
                    self.result(page)
                token = LabToken()
                token.feed(page.text)
                if not token.value:
                    raise ValueError("Kinect's running browser service did not provide its local token")
                self.token = token.value
            result = self.response("POST", path, body, {"X-Lab-Token": self.token})
            if result.status_code != 403:
                return self.result(result)
            self.token = None
        return self.result(result)

    # -- high-level helpers --
    def list_workspaces(self):
        return self.get("/api/state").get("workspaces", [])

    def workspace(self, workspace_id):
        return self.get("/api/state?workspace=" + quote(str(workspace_id), safe=""))

    def list_scenes(self, workspace_id):
        state = self.workspace(workspace_id)
        return [
            s for s in state.get("scenes", [])
            if s.get("scene_kind") == "raw" and s.get("status") == "complete"
        ]

    def registration(self, workspace_id):
        return self.get(f"/api/workspaces/{workspace_id}/retrieval-registration")

    def overlays(self, workspace_id, scene_id):
        return self.get(f"/api/workspaces/{workspace_id}/overlays/{scene_id}").get("views", [])

    def object_mask_revisions(self, workspace_id, scene_id, object_id):
        views = self.overlays(workspace_id, scene_id)
        revisions = []
        for view in views:
            rev = view.get("saved_masks") or {}
            if any(int(m.get("object_id", -1)) == int(object_id) for m in rev.get("masks", [])):
                if rev.get("id"):
                    revisions.append(rev["id"])
        return revisions

    def submit_retrieval_pair(self, workspace_id, scene_id, object_id, registration_id, mask_revision_ids):
        return self.post(
            f"/api/workspaces/{workspace_id}/jobs",
            {
                "action": "retrieval-pair",
                "scene_id": scene_id,
                "object_id": int(object_id),
                "registration_id": registration_id,
                "mask_revision_ids": list(mask_revision_ids),
            },
        )

    def get_job(self, job_id):
        return self.get(f"/api/jobs/{job_id}")

    def download(self, path, destination):
        if not path.startswith("/api/files/"):
            raise ValueError("Expected a Kinect file artifact")
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(destination.suffix + ".partial")
        try:
            with self.http.stream("GET", path) as response:
                if not response.is_success:
                    response.read()
                    self.result(response)
                size = 0
                with temp.open("wb") as file:
                    for block in response.iter_bytes():
                        size += len(block)
                        if size > DOWNLOAD_LIMIT:
                            raise ValueError("Kinect artifact exceeds the download limit")
                        file.write(block)
            temp.replace(destination)
        except httpx.RequestError as error:
            raise ServiceConnection(f"Kinect: {error}") from error
        finally:
            temp.unlink(missing_ok=True)
        return destination

    @staticmethod
    def artifact(relative):
        path = PurePosixPath(str(relative).replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Expected a relative Kinect artifact path")
        return "/api/files/" + quote(path.as_posix(), safe="/")

    def fetch_pair(self, workspace_id, scene_id, object_id, cache_dir, poll_s=0.5, timeout_s=240.0):
        """Run retrieval-pair and download target.npz + scene.npz into cache_dir."""
        info = self.registration(workspace_id)
        revisions = self.object_mask_revisions(workspace_id, scene_id, object_id)
        if not revisions:
            raise ValueError(
                f"No saved Kinect overlay masks found for object ID {object_id} in this scene"
            )
        job = self.submit_retrieval_pair(
            workspace_id, scene_id, object_id, info["robot_registration_id"], revisions
        )
        job_id = job["id"]
        deadline = time.time() + timeout_s
        result = None
        while time.time() < deadline:
            status = self.get_job(job_id)
            state = status.get("status")
            if state == "complete":
                result = status.get("result")
                break
            if state in ("failed", "error", "cancelled"):
                raise ValueError(status.get("error") or f"Kinect retrieval-pair job {state}")
            time.sleep(poll_s)
        if result is None:
            raise TimeoutError("Kinect retrieval-pair job timed out")

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.download(self.artifact(result["target"]), cache_dir / "target.npz")
        scene_path = self.download(self.artifact(result["scene"]), cache_dir / "scene.npz")
        return {
            "target_path": str(target_path),
            "scene_path": str(scene_path),
            "result": result,
            "registration": info,
            "mask_revision_ids": revisions,
        }
