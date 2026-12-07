"""Run headers: what machine, software and settings produced a set of numbers (plan section 7.4)."""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:  # noqa: BLE001 - a missing tool is recorded as empty, not fatal
        return ""


def _commit() -> str:
    """The commit of the running code: from git, or from the .commit file a deploy leaves behind."""
    marker = Path(__file__).resolve().parents[2] / ".commit"
    if marker.exists():
        return marker.read_text(encoding="utf-8").strip()
    return _run(["git", "rev-parse", "HEAD"]) or "unknown"


def collect(node: str, kind: str, extra: dict | None = None) -> dict:
    smi = _run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.gr,clocks.max.graphics,temperature.gpu",
                "--format=csv,noheader,nounits"])
    gpu = [x.strip() for x in smi.split(",")] if smi else []
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "Cached", "SwapTotal"):
                mem[k + "_gb"] = round(int(v.split()[0]) / 1048576, 2)
    except OSError:
        pass
    return {
        "node": node, "kind": kind,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _commit(),
        "kernel": platform.release(), "machine": platform.machine(), "python": platform.python_version(),
        "gpu_name": gpu[0] if gpu else "", "driver": gpu[1] if len(gpu) > 1 else "",
        "clock_mhz": float(gpu[2]) if len(gpu) > 2 else None,
        "clock_max_mhz": float(gpu[3]) if len(gpu) > 3 else None,
        "clock_capped": False, "gpu_temp_c": float(gpu[4]) if len(gpu) > 4 else None,
        "power_source": "nvidia-smi GPU power only (no wall meter)",
        "memory": mem,
        "gpu_processes": _run(["nvidia-smi", "--query-compute-apps=used_memory,name", "--format=csv,noheader"]),
        **(extra or {}),
    }


def write(path: str | Path, header: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
