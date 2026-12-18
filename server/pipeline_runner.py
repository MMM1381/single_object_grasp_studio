"""Run the diagnostic worker in the grasp_gen environment without blocking FastAPI.

Worker stdout/stderr are streamed line-by-line into ``worker.log`` so the
``/api/pipeline/{run_id}/status`` endpoint can expose live progress
(``progress`` / ``log_tail``) and, on failure, the last 20 stderr lines
(``stderr_tail``) plus a short error summary.
"""

import json
import os
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import artifacts

DEFAULT_GRASP_PYTHON = "/home/omniman/anaconda3/envs/grasp_gen/bin/python"
TAIL_LINES = 20
PROGRESS_LINES = 8


def _error_summary(lines):
    """Pick the most informative final line from a stderr tail (traceback last line)."""
    for line in reversed(lines or []):
        text = (line or "").strip()
        if text:
            return text[:400]
    return ""


class PipelineRunner:
    def __init__(self, repo_root, runs_root, grasp_python=None):
        self.repo_root = Path(repo_root)
        self.runs_root = Path(runs_root)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.grasp_python = grasp_python or DEFAULT_GRASP_PYTHON
        self.worker = self.repo_root / "worker" / "run_diagnostic_pipeline.py"
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-worker")
        self._runs = {}
        self._lock = threading.Lock()

    def _python_cmd(self):
        if Path(self.grasp_python).exists():
            return [str(self.grasp_python)]
        return ["conda", "run", "--no-capture-output", "-n", "grasp_gen", "python"]

    def _worker_cmd(self, source, run_dir, overrides_path):
        cmd = self._python_cmd() + [
            "-B", "-u", str(self.worker),
            "--output", str(run_dir),
            "--config", str(overrides_path),
        ]
        if source["kind"] == "kinect":
            cmd += ["--target", source["target_path"], "--scene", source["scene_path"]]
        else:
            cmd += ["--object", source["object_path"]]
            if source.get("scene_path"):
                cmd += ["--scene", source["scene_path"]]
        return cmd

    def _write_status(self, run_dir, state):
        try:
            (Path(run_dir) / "status.json").write_text(
                json.dumps(state, indent=2), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001
            pass

    def start(self, source, overrides, run_id=None):
        run_id = run_id or artifacts.new_run_id()
        run_dir = self.runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        overrides_path = run_dir / "overrides.json"
        overrides_path.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
        cmd = self._worker_cmd(source, run_dir, overrides_path)
        state = {
            "run_id": run_id,
            "state": "queued",
            "returncode": None,
            "error": None,
            "dir": str(run_dir),
            "log_path": str(run_dir / "worker.log"),
            "progress": "queued",
            "log_tail": [],
            "stderr_tail": [],
            "started": time.time(),
            "finished": None,
            "source_kind": source["kind"],
        }
        with self._lock:
            self._runs[run_id] = state
        self._write_status(run_dir, state)
        self.executor.submit(self._run, run_id, run_dir, cmd, state)
        return run_id

    def _run(self, run_id, run_dir, cmd, state):
        log_path = Path(run_dir) / "worker.log"
        with self._lock:
            state["state"] = "running"
            state["progress"] = "launching worker…"
            self._write_status(run_dir, state)
        env = os.environ.copy()
        env.update(
            MPLBACKEND="Agg",
            MPLCONFIGDIR=str(Path(run_dir) / ".matplotlib"),
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
        )
        returncode = -1
        combined_tail = deque(maxlen=TAIL_LINES)
        stderr_tail = deque(maxlen=TAIL_LINES)
        log_lock = threading.Lock()
        state_lock = threading.Lock()
        last_dump = {"t": 0.0}

        def _record(text, is_stderr):
            if not text:
                return
            with state_lock:
                combined_tail.append(text)
                if is_stderr:
                    stderr_tail.append(text)
                state["progress"] = text[:300]
                state["log_tail"] = list(combined_tail)[-PROGRESS_LINES:]
                now = time.time()
                if now - last_dump["t"] >= 0.75:
                    last_dump["t"] = now
                    self._write_status(run_dir, dict(state))

        try:
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    errors="replace",
                )

                def _pump(stream, is_stderr):
                    try:
                        for line in iter(stream.readline, ""):
                            with log_lock:
                                log.write(line)
                                log.flush()
                            _record(line.rstrip(), is_stderr)
                    except Exception:  # noqa: BLE001
                        pass
                    finally:
                        try:
                            stream.close()
                        except Exception:  # noqa: BLE001
                            pass

                readers = [
                    threading.Thread(target=_pump, args=(proc.stdout, False), daemon=True),
                    threading.Thread(target=_pump, args=(proc.stderr, True), daemon=True),
                ]
                for reader in readers:
                    reader.start()
                returncode = proc.wait()
                for reader in readers:
                    reader.join(timeout=5.0)
        except Exception as exc:  # noqa: BLE001
            returncode = -1
            with state_lock:
                state["error"] = f"failed to launch worker: {exc}"
                state["progress"] = state["error"]
        report_exists = (Path(run_dir) / "stage_report.json").is_file()
        with state_lock:
            state["returncode"] = returncode
            state["finished"] = time.time()
            state["log_tail"] = list(combined_tail)[-PROGRESS_LINES:]
            if returncode == 0 and report_exists:
                state["state"] = "complete"
                state["error"] = None
                state["stderr_tail"] = []
                state["progress"] = "pipeline complete"
            else:
                state["state"] = "failed"
                tail = list(stderr_tail) or list(combined_tail)
                state["stderr_tail"] = tail
                summary = _error_summary(tail)
                if not state.get("error"):
                    state["error"] = f"worker exited with code {returncode}"
                    if summary:
                        state["error"] += f": {summary}"
                state["progress"] = state["error"]
            self._write_status(run_dir, dict(state))

    def status(self, run_id):
        with self._lock:
            state = self._runs.get(run_id)
            if state:
                return dict(state)
        persisted = artifacts.read_json(self.runs_root / run_id / "status.json")
        return persisted
