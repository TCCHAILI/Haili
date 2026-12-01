"""按时间戳归档每次运行；latest.json 仅指向成功完成的运行。"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

RUN_STATE = ("running", "completed", "failed", "interrupted")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RunArchive:
    def __init__(self, base: str, short_id: str | None = None):
        self.base = Path(base)
        self.base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{stamp}_{short_id or uuid.uuid4().hex[:8]}"
        self.dir = self.base / self.run_id
        for sub in ("logs", "models", "optimization", "metrics/evaluation_tables",
                    "figures", "splits", "baselines"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.status = "running"
        self.manifest = {
            "run_id": self.run_id,
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
            "timezone": str(datetime.now().astimezone().tzinfo),
            "status": "running",
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {},
            "seed": None,
            "dataset": None,
            "data_sha256": {},
            "code_sha256": {},
            "features": None,
            "params": None,
        }
        self.log_path = self.dir / "logs" / "training.log"
        self._log_fp = open(self.log_path, "w", encoding="utf-8")
        self.log(f"run started: {self.run_id}")

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        if not self._log_fp.closed:
            self._log_fp.write(line + "\n")
            self._log_fp.flush()

    def update(self, **kwargs) -> None:
        self.manifest.update(kwargs)

    def set_packages(self) -> None:
        mapping = {"scikit-learn": "sklearn"}
        for name in ("numpy", "pandas", "scikit-learn", "scipy", "optuna",
                     "matplotlib", "joblib"):
            try:
                mod = __import__(mapping.get(name, name.replace("-", "_")))
                self.manifest["packages"][name] = getattr(mod, "__version__", "?")
            except Exception:
                self.manifest["packages"][name] = None

    def add_sha256(self, key: str, path) -> None:
        if path is None or not os.path.isfile(path):
            return
        self.manifest["data_sha256" if "dataset" in key or "table" in key
                      else "code_sha256"][key] = sha256_file(path)

    def add_code_tree(self, root, pattern: str = "*.py") -> None:
        """记录一次运行实际使用的全部源码 SHA256。"""
        root = Path(root)
        if not root.exists():
            return
        base = root.parent
        for p in sorted(root.rglob(pattern)):
            if p.is_file():
                key = p.relative_to(base).as_posix()
                self.manifest["code_sha256"][key] = sha256_file(p)

    def write_config(self, cfg: dict) -> None:
        try:
            import yaml
            with open(self.dir / "config.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        except ImportError:
            with open(self.dir / "config.yaml", "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)

    def write_json(self, rel: str, obj) -> None:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)

    def finish(self, status: str = "completed") -> None:
        if status not in RUN_STATE:
            raise ValueError(status)
        self.status = status
        self.manifest["status"] = status
        self.manifest["finished_at"] = datetime.now(timezone.utc).astimezone().isoformat()
        self.write_json("manifest.json", self.manifest)
        self.log(f"run finished: {status}")
        self._log_fp.close()
        if status == "completed":
            latest = {"run_id": self.run_id, "dir": str(self.dir),
                      "completed_at": self.manifest["finished_at"],
                      "status": "completed"}
            tmp = self.base / "latest.json.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(latest, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.base / "latest.json")
