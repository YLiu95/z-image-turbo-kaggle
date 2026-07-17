from __future__ import annotations

from typing import Any, Iterable

from tqdm.auto import tqdm

from .memory import RAMMonitor, cuda_memory_metrics


def _gib(value: int) -> str:
    return f"{value / (1024**3):.2f}G"


class DiffusersProgress:
    def __init__(
        self,
        *,
        total: int,
        prompt_index: int,
        prompt_count: int,
        image_index: int,
        image_count: int,
        seed: int,
        monitor: RAMMonitor,
        device_indices: Iterable[int],
    ) -> None:
        self.total = total
        self.monitor = monitor
        self.device_indices = tuple(device_indices)
        self._bar = tqdm(
            total=total,
            desc=(
                f"prompt {prompt_index}/{prompt_count} "
                f"image {image_index}/{image_count} seed {seed}"
            ),
            unit="step",
            dynamic_ncols=True,
            leave=True,
        )

    def callback(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        next_stage = "decode" if step_index + 1 >= self.total else "denoise"
        self.monitor.check(next_stage)
        self._bar.update(1)
        ram = self.monitor.snapshot()
        cuda = cuda_memory_metrics(self.device_indices)
        postfix: dict[str, str] = {"RAM": _gib(ram["system_used_bytes"])}
        for index, metrics in cuda.items():
            postfix[f"GPU{index} A/R/P"] = "/".join(
                (
                    _gib(metrics["allocated_bytes"]),
                    _gib(metrics["reserved_bytes"]),
                    _gib(metrics["peak_allocated_bytes"]),
                )
            )
        self._bar.set_postfix(postfix, refresh=True)
        return callback_kwargs

    def close(self) -> None:
        self._bar.close()

    def __enter__(self) -> "DiffusersProgress":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
