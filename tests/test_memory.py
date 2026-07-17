from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest
import torch

from zimage_turbo.memory import (
    DeviceAuditError,
    MemoryBudgetExceeded,
    RAMMonitor,
    SnapshotIncompleteError,
    _audit_hooks,
    audit_pipeline,
)
from zimage_turbo.loader import validate_snapshot


def test_ram_budget_event_and_exception(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "zimage_turbo.memory.psutil.virtual_memory",
        lambda: SimpleNamespace(total=1000, available=100),
    )
    monkeypatch.setattr(
        "zimage_turbo.memory.psutil.Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=123)),
    )
    monitor = RAMMonitor(ceiling_bytes=800, interval=0.25, telemetry_path=tmp_path / "m.jsonl")
    with pytest.raises(MemoryBudgetExceeded, match="RAM budget"):
        monitor.check("test")
    assert monitor.over_budget.is_set()


def test_concurrent_ram_samples_produce_valid_jsonl(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "zimage_turbo.memory.psutil.virtual_memory",
        lambda: SimpleNamespace(total=1000, available=900),
    )
    monkeypatch.setattr(
        "zimage_turbo.memory.psutil.Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=123)),
    )
    path = tmp_path / "samples.jsonl"
    monitor = RAMMonitor(ceiling_bytes=800, interval=0.25, telemetry_path=path)
    threads = [threading.Thread(target=monitor.sample_once) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 20


class _Component(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.hf_device_map = {"": "cuda:0"}


class _Pipe:
    def __init__(self) -> None:
        self.text_encoder = _Component()
        self.transformer = _Component()
        self.vae = _Component()
        self.hf_device_map = {"text_encoder": "cuda:0"}


def test_device_audit_rejects_cpu_model_tensor() -> None:
    with pytest.raises(DeviceAuditError, match="forbidden device cpu"):
        audit_pipeline(_Pipe(), [0], strict_quantization=False)


def test_device_audit_rejects_cpu_mapping() -> None:
    pipe = _Pipe()
    pipe.hf_device_map = {"transformer": "cpu"}
    with pytest.raises(DeviceAuditError, match="forbidden device-map"):
        audit_pipeline(pipe, [0], strict_quantization=False)


def test_offload_audit_rejects_nested_hook() -> None:
    offload = SimpleNamespace(
        offload=True,
        offload_buffers=False,
        weights_map=None,
        execution_device="cuda:0",
    )
    sequential = SimpleNamespace(hooks=[SimpleNamespace(offload=False), offload])
    owner = SimpleNamespace(
        _hf_hook=sequential,
        _all_hooks=[],
        final_offload_hook=None,
        modules=lambda: [SimpleNamespace(_hf_hook=sequential)],
    )
    with pytest.raises(DeviceAuditError, match="offloading hook"):
        _audit_hooks({"owner": owner}, {0})


def test_incomplete_snapshot_is_rejected(tmp_path) -> None:
    snapshot = tmp_path / "46c16987e6b5ede9c1108441f79c2823038b86a1"
    snapshot.mkdir()
    with pytest.raises(SnapshotIncompleteError, match="missing"):
        validate_snapshot(snapshot)
