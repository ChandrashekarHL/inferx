"""One-per-second node telemetry: GPU power, temperature, clock and available memory.

There is no wall meter on this project (decision D6), so power is nvidia-smi GPU power only.
Every table built from it must say "GPU only".
"""
from __future__ import annotations

import csv
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

FIELDS = ("t", "gpu_w", "temp_c", "clock_mhz", "mem_available_gb")


def read_node() -> tuple[float, float, float, float]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.gr", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True).stdout.strip().splitlines()[0]
    watts, temp, clock = (float(x) for x in out.split(","))
    avail = float("nan")
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1]) / 1048576
            break
    return watts, temp, clock, avail


@dataclass(frozen=True)
class Window:
    seconds: float
    samples: int
    gpu_w_mean: float
    gpu_joules: float       # trapezoid integral of GPU power over the window
    temp_c_max: float
    clock_mhz_mean: float
    mem_available_gb_min: float


class Sampler:
    """Background sampler. `window(t0, t1)` summarises the samples between two time.time() stamps."""

    def __init__(self, interval: float = 1.0, reader: Callable[[], tuple[float, float, float, float]] = read_node,
                 csv_path: str | Path | None = None, clock: Callable[[], float] = time.time):
        self.interval, self.reader, self.clock = interval, reader, clock
        self.rows: list[tuple[float, float, float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._csv_path = Path(csv_path) if csv_path else None
        self._lock = threading.Lock()

    def sample_once(self) -> None:
        row = (self.clock(), *self.reader())
        with self._lock:
            self.rows.append(row)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:  # noqa: BLE001 - a missed sample must not kill a long run
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> Sampler:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)
        if self._csv_path:
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self._csv_path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(FIELDS)
                w.writerows(self.rows)

    def window(self, t0: float, t1: float) -> Window:
        with self._lock:
            rows = [r for r in self.rows if t0 <= r[0] <= t1]
        if not rows:
            # A window shorter than the sampling interval can fall between two samples: use the
            # nearest sample on each side. samples stays 0 so the caller can see it was bridged.
            with self._lock:
                before = [r for r in self.rows if r[0] < t0][-1:]
                after = [r for r in self.rows if r[0] > t1][:1]
            near = before + after
            if not near:
                nan = float("nan")
                return Window(t1 - t0, 0, nan, nan, nan, nan, nan)
            w = sum(r[1] for r in near) / len(near)
            return Window(seconds=t1 - t0, samples=0, gpu_w_mean=w, gpu_joules=w * (t1 - t0),
                          temp_c_max=max(r[2] for r in near), clock_mhz_mean=sum(r[3] for r in near) / len(near),
                          mem_available_gb_min=min(r[4] for r in near))
        ws = [r[1] for r in rows]
        joules = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(rows, rows[1:], strict=False))
        # extend the first and last sample to the window edges
        joules += (rows[0][0] - t0) * rows[0][1] + (t1 - rows[-1][0]) * rows[-1][1]
        return Window(seconds=t1 - t0, samples=len(rows), gpu_w_mean=sum(ws) / len(ws), gpu_joules=joules,
                      temp_c_max=max(r[2] for r in rows), clock_mhz_mean=sum(r[3] for r in rows) / len(rows),
                      mem_available_gb_min=min(r[4] for r in rows))
