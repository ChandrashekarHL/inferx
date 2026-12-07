"""Names for instances, configurations and runs (plan section 16).

instance       qwen3.6-27b@fp8
configuration  qwen3.6-27b@fp8#t2048
run            2026-12-09_p3_spark_a1b2c3   (date, kind, node, commit)
"""
from __future__ import annotations

import re
from datetime import date

_INSTANCE = re.compile(r"^(?P<model>[a-z0-9][a-z0-9.\-]*)@(?P<fmt>[a-z0-9][a-z0-9\-]*)$")
_CONFIG = re.compile(r"^(?P<instance>[^#]+)#t(?P<budget>\d+)$")
_RUN = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<kind>[a-z0-9]+)_(?P<node>[a-z0-9]+)_(?P<commit>[0-9a-f]{6,40})$")


def instance_id(model: str, fmt: str) -> str:
    out = f"{model}@{fmt}"
    parse_instance(out)
    return out


def parse_instance(instance: str) -> tuple[str, str]:
    m = _INSTANCE.match(instance)
    if not m:
        raise ValueError(f"not an instance id: {instance!r}")
    return m["model"], m["fmt"]


def config_id(instance: str, budget: int) -> str:
    parse_instance(instance)
    if budget < 0:
        raise ValueError("thinking budget cannot be negative")
    return f"{instance}#t{budget}"


def parse_config(config: str) -> tuple[str, int]:
    m = _CONFIG.match(config)
    if not m:
        raise ValueError(f"not a configuration id: {config!r}")
    parse_instance(m["instance"])
    return m["instance"], int(m["budget"])


def run_id(day: date, kind: str, node: str, commit: str) -> str:
    out = f"{day.isoformat()}_{kind}_{node}_{commit[:6]}"
    if not _RUN.match(out):
        raise ValueError(f"not a valid run id: {out!r}")
    return out
