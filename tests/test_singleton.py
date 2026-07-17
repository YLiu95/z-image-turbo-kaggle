from __future__ import annotations

from pathlib import Path

from zimage_turbo import RuntimeConfig
from zimage_turbo import loader


def test_singleton_reuses_same_config_and_unloads_changed_config(monkeypatch) -> None:
    monkeypatch.setattr(loader, "_ENGINE", None)
    unload_calls: list[Path] = []

    def fake_unload(self):
        unload_calls.append(self.config.log_dir)
        return {}

    monkeypatch.setattr(loader.ZImageEngine, "unload", fake_unload)
    first_config = RuntimeConfig(log_dir=Path("/kaggle/z-image-turbo/logs/one"))
    first = loader.get_engine(first_config)
    assert loader.get_engine(first_config) is first
    second_config = RuntimeConfig(log_dir=Path("/kaggle/z-image-turbo/logs/two"))
    second = loader.get_engine(second_config)
    assert second is not first
    assert unload_calls == [first_config.log_dir]
    monkeypatch.setattr(loader, "_ENGINE", None)
