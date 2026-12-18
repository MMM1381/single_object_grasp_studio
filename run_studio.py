"""Launcher for the single-object grasp studio server (:8095)."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE / "server"
for _p in (str(SERVER_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import uvicorn

from app import AppState, create_app
from config_service import ConfigService
from delta_bridge import DeltaClient
from kinect_bridge import KinectClient
from pipeline_runner import PipelineRunner


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--kinect-url", default="http://127.0.0.1:8765")
    parser.add_argument("--delta-url", default="http://192.168.0.104:8000")
    parser.add_argument("--allow-live", action="store_true",
                        help="Allow individually approved live robot commands (default: safe/sim)")
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--grasp-python",
                        default="/home/omniman/anaconda3/envs/grasp_gen/bin/python")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runs_root = args.runs.resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    config_service = ConfigService(runs_root / "config_overrides.json")
    kinect = KinectClient(args.kinect_url)
    delta = DeltaClient(args.delta_url, allow_live=args.allow_live)
    runner = PipelineRunner(HERE, runs_root, grasp_python=args.grasp_python)
    state = AppState(runs_root, kinect, delta, config_service, runner, args.allow_live)
    app = create_app(state)
    print(f"Grasp Studio: http://{args.host}:{args.port}  allow_live={args.allow_live}")
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
