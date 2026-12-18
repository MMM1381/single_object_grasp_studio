"""Config schema + persisted overrides service (reads grasp_engine/Files/config.py)."""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
CONFIG_PY = REPO_ROOT / "grasp_engine" / "Files" / "config.py"


def _load_engine_config():
    spec = importlib.util.spec_from_file_location("studio_engine_config", str(CONFIG_PY))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENGINE_CONFIG = _load_engine_config()
PARAM_SCHEMA = ENGINE_CONFIG.PARAM_SCHEMA
FACTORY_DEFAULTS = ENGINE_CONFIG.FACTORY_DEFAULTS
GRASP_RULE_IDS = ENGINE_CONFIG.GRASP_RULE_IDS
RULE_TITLES = ENGINE_CONFIG.RULE_TITLES
ALL_VIEWS = ENGINE_CONFIG.ALL_VIEWS


def _group_order():
    seen = []
    for meta in PARAM_SCHEMA.values():
        group = meta.get("group")
        if group not in seen:
            seen.append(group)
    return seen


GROUP_ORDER = _group_order()


class ConfigService:
    def __init__(self, overrides_path):
        self.path = Path(overrides_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _clamp(self, overrides):
        clean = {}
        for key, value in (overrides or {}).items():
            if key not in PARAM_SCHEMA:
                continue
            meta = PARAM_SCHEMA[key]
            if "choices" in meta and value not in meta["choices"]:
                value = FACTORY_DEFAULTS[key]
            if key == "disabled_rules":
                value = [r for r in (value or []) if r in GRASP_RULE_IDS]
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if "min" in meta and value < meta["min"]:
                    value = meta["min"]
                if "max" in meta and value > meta["max"]:
                    value = meta["max"]
            clean[key] = value
        return clean

    def persisted(self):
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return {}
        return {}

    def current(self):
        merged = {k: (list(v) if isinstance(v, list) else v) for k, v in FACTORY_DEFAULTS.items()}
        merged.update(self.persisted())
        return merged

    def save(self, overrides):
        merged = dict(self.persisted())
        merged.update(self._clamp(overrides))
        minimal = {k: v for k, v in merged.items() if v != FACTORY_DEFAULTS.get(k)}
        self.path.write_text(json.dumps(minimal, indent=2), encoding="utf-8")
        return self.current()

    def reset(self):
        if self.path.exists():
            self.path.unlink()
        return self.current()

    def merged_overrides(self, extra=None):
        merged = dict(self.current())
        if extra:
            merged.update(self._clamp(extra))
        return merged

    def schema(self):
        return {
            "groups": GROUP_ORDER,
            "params": PARAM_SCHEMA,
            "rule_ids": list(GRASP_RULE_IDS),
            "rule_titles": RULE_TITLES,
            "views": list(ALL_VIEWS),
            "factory_defaults": {k: (list(v) if isinstance(v, list) else v) for k, v in FACTORY_DEFAULTS.items()},
        }
