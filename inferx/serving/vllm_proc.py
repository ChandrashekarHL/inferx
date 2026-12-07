"""Start, stop, sleep and wake one vLLM server in Docker. The seed of the orchestrator.

Everything binds to 127.0.0.1. The sleep and wake endpoints need VLLM_SERVER_DEV_MODE=1 and must
never be exposed beyond the node.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

IMAGE = "vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"  # v0.34.0


@dataclass(frozen=True)
class ServerSpec:
    repo: str                 # Hugging Face repo id, already in the local cache
    port: int
    gpu_fraction: float
    max_model_len: int = 32768
    max_num_seqs: int = 32
    quantization: str | None = None   # vLLM load-time quantization, e.g. "fp8_per_tensor" or "mxfp4"
    hf_home: str = "~/inferx/hf"
    image: str = IMAGE

    @property
    def name(self) -> str:
        return f"inferx-vllm-{self.port}"

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def docker_cmd(self) -> list[str]:
        if not 0 < self.gpu_fraction <= 1:
            raise ValueError("gpu_fraction must be in (0, 1]")
        quant = ["--quantization", self.quantization] if self.quantization else []
        return self._base_cmd() + quant

    def _base_cmd(self) -> list[str]:
        return ["docker", "run", "-d", "--rm", "--name", self.name, "--gpus", "all", "--ipc=host",
                "--oom-score-adj", "500", "-p", f"127.0.0.1:{self.port}:8000",
                "-v", f"{os.path.expanduser(self.hf_home)}:/root/.cache/huggingface",
                "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_SERVER_DEV_MODE=1",
                self.image, self.repo,
                "--reasoning-parser", "qwen3", "--language-model-only",
                "--max-model-len", str(self.max_model_len), "--max-num-seqs", str(self.max_num_seqs),
                "--gpu-memory-utilization", str(self.gpu_fraction),
                "--enable-prefix-caching", "--enable-sleep-mode"]


def _http(method: str, url: str, body: dict | None = None, timeout: float = 900) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001 - "not reachable" is an expected state while starting
        return 0, str(e)


def healthy(spec: ServerSpec) -> bool:
    return _http("GET", spec.url + "/health", timeout=5)[0] == 200


def running(spec: ServerSpec) -> bool:
    out = subprocess.run(["docker", "ps", "-q", "--filter", f"name=^{spec.name}$"], capture_output=True, text=True)
    return bool(out.stdout.strip())


def start(spec: ServerSpec, timeout: float = 1500, poll: float = 1.0) -> float:
    """Start the server and wait until it is healthy. Returns seconds taken. Raises if it dies."""
    t0 = time.perf_counter()
    subprocess.run(spec.docker_cmd(), check=True, capture_output=True, text=True)
    while time.perf_counter() - t0 < timeout:
        if healthy(spec):
            return time.perf_counter() - t0
        if not running(spec):
            raise RuntimeError(f"{spec.name} exited during start-up; see `docker logs` of the last run")
        time.sleep(poll)
    stop(spec)
    raise TimeoutError(f"{spec.name} not healthy after {timeout} s")


def stop(spec: ServerSpec, grace: int = 30) -> float:
    t0 = time.perf_counter()
    subprocess.run(["docker", "stop", "-t", str(grace), spec.name], capture_output=True, text=True)
    while running(spec):
        time.sleep(0.5)
    return time.perf_counter() - t0


def sleep(spec: ServerSpec, level: int) -> float:
    if level not in (1, 2):
        raise ValueError("sleep level must be 1 or 2")
    t0 = time.perf_counter()
    code, text = _http("POST", f"{spec.url}/sleep?level={level}")
    if code != 200:
        raise RuntimeError(f"sleep level {level} failed: HTTP {code} {text[:200]}")
    return time.perf_counter() - t0


def wake(spec: ServerSpec, level: int) -> float:
    """Wake a sleeping server. After a level-2 sleep the weights must be reloaded and the prefix cache reset."""
    t0 = time.perf_counter()
    calls = [("/wake_up", None)]
    if level == 2:
        calls += [("/collective_rpc", {"method": "reload_weights"}), ("/reset_prefix_cache", None)]
    for path, body in calls:
        code, text = _http("POST", spec.url + path, body)
        if code != 200:
            raise RuntimeError(f"wake step {path} failed: HTTP {code} {text[:200]}")
    return time.perf_counter() - t0


def snapshot_files(spec: ServerSpec) -> list[Path]:
    """The real files (blobs) behind the cached snapshot of spec.repo."""
    root = Path(os.path.expanduser(spec.hf_home)) / "hub" / ("models--" + spec.repo.replace("/", "--")) / "snapshots"
    return sorted({p.resolve() for p in root.rglob("*") if p.is_file()})


def evict_file_cache(paths: list[Path]) -> int:
    """Ask the kernel to drop these files from the page cache, so the next start reads them from disk.

    This is the no-sudo, single-model version of `echo 3 > drop_caches`: it leaves every other tenant's
    cache alone. Returns the number of bytes covered. Linux only.
    """
    total = 0
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            total += os.fstat(fd).st_size
        finally:
            os.close(fd)
    return total
