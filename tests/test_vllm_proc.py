import json
import subprocess

import pytest

from inferx.harness import header
from inferx.serving import vllm_proc as vp
from tests.fake_vllm import FakeVLLM


def spec_for(fake) -> vp.ServerSpec:
    return vp.ServerSpec(repo="Qwen/Fake-1B", port=int(fake.url.rsplit(":", 1)[1]), gpu_fraction=0.25)


def test_health_sleep_and_wake_call_the_right_endpoints():
    with FakeVLLM() as fake:
        spec = spec_for(fake)
        assert vp.healthy(spec)
        assert vp.sleep(spec, 2) >= 0
        assert vp.wake(spec, 1) >= 0
        assert vp.wake(spec, 2) >= 0
        paths = fake.server.paths
        assert paths == ["/health", "/sleep?level=2", "/wake_up", "/wake_up", "/collective_rpc",
                         "/reset_prefix_cache"]
        assert {"method": "reload_weights"} in fake.server.requests
        fake.server.unhealthy = True
        assert not vp.healthy(spec)


def test_failed_admin_calls_raise():
    with FakeVLLM() as fake:
        spec = spec_for(fake)
        fake.server.fail_paths = {"/sleep"}
        with pytest.raises(RuntimeError, match="sleep level 1 failed"):
            vp.sleep(spec, 1)
        fake.server.fail_paths = {"/collective_rpc"}
        with pytest.raises(RuntimeError, match="collective_rpc"):
            vp.wake(spec, 2)


def test_unreachable_server_is_not_healthy():
    assert not vp.healthy(vp.ServerSpec(repo="x/y", port=9, gpu_fraction=0.2))


class FakeDocker:
    """Stands in for the docker CLI: `run` marks the container up, `stop` marks it down."""

    def __init__(self, dies=False):
        self.up, self.dies, self.calls = False, dies, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd[:2])
        if cmd[1] == "run":
            self.up = not self.dies
        elif cmd[1] == "stop":
            self.up = False
        out = "abc123\n" if cmd[1] == "ps" and self.up else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


def test_start_waits_for_health_and_stop_waits_for_exit(monkeypatch):
    with FakeVLLM() as fake:
        spec = spec_for(fake)
        docker = FakeDocker()
        monkeypatch.setattr(vp.subprocess, "run", docker)
        assert vp.start(spec, timeout=5, poll=0.01) >= 0
        assert vp.running(spec)
        assert vp.stop(spec) >= 0
        assert not vp.running(spec) and ["docker", "stop"] in docker.calls


def test_start_raises_when_the_container_dies(monkeypatch):
    with FakeVLLM() as fake:
        fake.server.unhealthy = True
        monkeypatch.setattr(vp.subprocess, "run", FakeDocker(dies=True))
        with pytest.raises(RuntimeError, match="exited during start-up"):
            vp.start(spec_for(fake), timeout=5, poll=0.01)


def test_start_times_out_and_cleans_up(monkeypatch):
    with FakeVLLM() as fake:
        fake.server.unhealthy = True
        docker = FakeDocker()
        monkeypatch.setattr(vp.subprocess, "run", docker)
        with pytest.raises(TimeoutError):
            vp.start(spec_for(fake), timeout=0.2, poll=0.01)
        assert not docker.up


def test_snapshot_files_resolves_blobs(tmp_path):
    repo = tmp_path / "hub" / "models--Qwen--Fake-1B"
    (repo / "blobs").mkdir(parents=True)
    (repo / "snapshots" / "abc").mkdir(parents=True)
    (repo / "blobs" / "w").write_bytes(b"x" * 10)
    (repo / "snapshots" / "abc" / "config.json").write_text("{}")
    files = vp.snapshot_files(vp.ServerSpec(repo="Qwen/Fake-1B", port=1, gpu_fraction=0.2, hf_home=str(tmp_path)))
    assert [f.name for f in files] == ["config.json"]


def test_header_collect_and_write(tmp_path, monkeypatch):
    monkeypatch.setattr(header, "_run", lambda cmd: "NVIDIA GB10, 580.1, 2405, 3003, 41" if "nvidia-smi" in cmd[0]
                        and "--query-gpu=name,driver_version,clocks.gr,clocks.max.graphics,temperature.gpu" in cmd
                        else "deadbeef")
    h = header.collect("spark", "p3", {"instance": "a@b"})
    assert h["gpu_name"] == "NVIDIA GB10" and h["clock_mhz"] == 2405.0 and h["clock_max_mhz"] == 3003.0
    assert h["instance"] == "a@b" and h["kind"] == "p3" and h["git_commit"]
    header.write(tmp_path / "sub" / "header.json", h)
    assert json.loads((tmp_path / "sub" / "header.json").read_text())["node"] == "spark"
