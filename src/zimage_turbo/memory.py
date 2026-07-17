from __future__ import annotations

import json
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import psutil
import torch


class MemoryBudgetExceeded(RuntimeError):
    pass


class DeviceAuditError(RuntimeError):
    pass


class QuantizationAuditError(RuntimeError):
    pass


class SnapshotIncompleteError(RuntimeError):
    pass


class RAMMonitor:
    def __init__(self, ceiling_bytes: int, interval: float, telemetry_path: Path) -> None:
        self.ceiling_bytes = ceiling_bytes
        self.interval = interval
        self.telemetry_path = telemetry_path
        self.over_budget = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stage = "created"
        self._latest_system_used = 0
        self._latest_process_rss = 0
        self._peak_system_used = 0
        self._peak_process_rss = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self.sample_once()
        self._thread = threading.Thread(
            target=self._run, name="zimage-ram-monitor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(1.0, self.interval * 4))
        self._thread = None

    def set_stage(self, stage: str) -> None:
        with self._lock:
            self._stage = stage

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample_once()

    def sample_once(self) -> dict[str, Any]:
        virtual = psutil.virtual_memory()
        system_used = int(virtual.total - virtual.available)
        process_rss = int(psutil.Process().memory_info().rss)
        with self._lock:
            self._latest_system_used = system_used
            self._latest_process_rss = process_rss
            self._peak_system_used = max(self._peak_system_used, system_used)
            self._peak_process_rss = max(self._peak_process_rss, process_rss)
            stage = self._stage
        if system_used >= self.ceiling_bytes:
            self.over_budget.set()
        sample = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_seconds": time.monotonic(),
            "stage": stage,
            "system_used_bytes": system_used,
            "system_available_bytes": int(virtual.available),
            "process_rss_bytes": process_rss,
            "ceiling_bytes": self.ceiling_bytes,
            "over_budget": self.over_budget.is_set(),
        }
        serialized = json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._write_lock, self.telemetry_path.open("a", encoding="utf-8") as handle:
            handle.write(serialized)
        return sample

    def check(self, stage: str, required_headroom_bytes: int = 0) -> None:
        self.set_stage(stage)
        sample = self.sample_once()
        projected = sample["system_used_bytes"] + required_headroom_bytes
        if self.over_budget.is_set() or projected >= self.ceiling_bytes:
            self.over_budget.set()
            raise MemoryBudgetExceeded(
                f"RAM budget would be exceeded at {stage}: used "
                f"{sample['system_used_bytes']:,} + headroom {required_headroom_bytes:,} "
                f">= ceiling {self.ceiling_bytes:,} bytes"
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "system_used_bytes": self._latest_system_used,
                "process_rss_bytes": self._latest_process_rss,
                "peak_system_used_bytes": self._peak_system_used,
                "peak_process_rss_bytes": self._peak_process_rss,
                "ceiling_bytes": self.ceiling_bytes,
                "over_budget": self.over_budget.is_set(),
                "telemetry_path": str(self.telemetry_path),
            }


def cuda_memory_metrics(device_indices: Iterable[int] | None = None) -> dict[str, Any]:
    indices = list(device_indices) if device_indices is not None else list(
        range(torch.cuda.device_count())
    )
    metrics: dict[str, Any] = {}
    for index in indices:
        free, total = torch.cuda.mem_get_info(index)
        metrics[str(index)] = {
            "name": torch.cuda.get_device_name(index),
            "allocated_bytes": torch.cuda.memory_allocated(index),
            "reserved_bytes": torch.cuda.memory_reserved(index),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(index),
            "driver_free_bytes": free,
            "total_bytes": total,
        }
    return metrics


def reset_cuda_peaks(device_indices: Iterable[int]) -> None:
    for index in device_indices:
        torch.cuda.reset_peak_memory_stats(index)


def synchronize_cuda(device_indices: Iterable[int]) -> None:
    for index in device_indices:
        torch.cuda.synchronize(index)


def _device_map_value(value: Any, allowed_indices: set[int]) -> str:
    if isinstance(value, torch.device):
        device = value
    elif isinstance(value, int) and not isinstance(value, bool):
        device = torch.device("cuda", value)
    elif isinstance(value, str):
        lowered = value.lower()
        if lowered in {"cpu", "disk", "meta"}:
            raise DeviceAuditError(f"forbidden device-map target: {value!r}")
        try:
            device = torch.device(value)
        except (RuntimeError, ValueError) as error:
            raise DeviceAuditError(f"invalid device-map target: {value!r}") from error
    else:
        raise DeviceAuditError(f"invalid device-map target: {value!r}")
    if device.type != "cuda":
        raise DeviceAuditError(f"model placement must be CUDA-only, got {device}")
    if device.index is not None and device.index not in allowed_indices:
        raise DeviceAuditError(f"CUDA device {device.index} is not allowed")
    return str(device)


def _audit_device_map(
    owner_name: str, device_map: Any, allowed_indices: set[int]
) -> dict[str, str] | None:
    if device_map is None:
        return None
    items = device_map.items() if isinstance(device_map, dict) else [("", device_map)]
    return {
        str(key): _device_map_value(value, allowed_indices) for key, value in items
    }


def _iter_quant_state_tensors(state: Any) -> Iterable[tuple[str, torch.Tensor]]:
    if state is None:
        return
    for name in ("absmax", "code", "offset"):
        value = getattr(state, name, None)
        if torch.is_tensor(value):
            yield name, value
    nested = getattr(state, "state2", None)
    if nested is not None:
        for name in ("absmax", "code", "offset"):
            value = getattr(nested, name, None)
            if torch.is_tensor(value):
                yield f"state2.{name}", value


def _require_cuda_tensor(
    label: str, tensor: torch.Tensor, allowed_indices: set[int]
) -> None:
    if tensor.device.type != "cuda":
        raise DeviceAuditError(f"{label} is on forbidden device {tensor.device}")
    index = tensor.device.index
    if index not in allowed_indices:
        raise DeviceAuditError(f"{label} is on unapproved CUDA device {index}")


def _flatten_hooks(hook: Any) -> Iterable[Any]:
    nested = getattr(hook, "hooks", None)
    if nested is not None and not isinstance(nested, dict):
        for child in nested:
            yield from _flatten_hooks(child)
        return
    yield hook


def _audit_hooks(
    owners: dict[str, Any], allowed_indices: set[int]
) -> list[dict[str, str]]:
    observed: list[dict[str, str]] = []
    visited: set[int] = set()
    for owner_name, owner in owners.items():
        all_hooks = getattr(owner, "_all_hooks", None)
        if all_hooks:
            raise DeviceAuditError(f"{owner_name} has active pipeline offload hooks")
        if getattr(owner, "final_offload_hook", None) is not None:
            raise DeviceAuditError(f"{owner_name} has a final offload hook")
        for folder_attr in ("offload_folder", "_offload_folder"):
            if getattr(owner, folder_attr, None):
                raise DeviceAuditError(f"{owner_name} has an offload folder")

        modules = owner.modules() if hasattr(owner, "modules") else (owner,)
        for module in modules:
            if id(module) in visited:
                continue
            visited.add(id(module))
            accelerate_hook = getattr(module, "_hf_hook", None)
            if accelerate_hook is not None:
                for hook in _flatten_hooks(accelerate_hook):
                    hook_name = type(hook).__name__
                    observed.append({"owner": owner_name, "hook": hook_name})
                    if hook_name == "CpuOffload":
                        raise DeviceAuditError(f"{owner_name} contains CpuOffload")
                    if getattr(hook, "offload", False):
                        raise DeviceAuditError(f"{owner_name} contains an offloading hook")
                    if getattr(hook, "offload_buffers", False):
                        raise DeviceAuditError(
                            f"{owner_name} contains buffer offloading"
                        )
                    if getattr(hook, "weights_map", None) is not None:
                        raise DeviceAuditError(
                            f"{owner_name} hook contains an offloaded weights map"
                        )
                    execution_device = getattr(hook, "execution_device", None)
                    if execution_device is not None:
                        _device_map_value(execution_device, allowed_indices)

            registry = getattr(module, "_diffusers_hook", None)
            registry_hooks = getattr(registry, "hooks", {}) if registry is not None else {}
            for key, hook in registry_hooks.items():
                hook_name = type(hook).__name__
                if "group_offload" in str(key).lower() or "groupoffload" in hook_name.lower():
                    raise DeviceAuditError(f"{owner_name} contains group offloading")
                config = getattr(hook, "config", None)
                offload_device = getattr(config, "offload_device", None)
                if offload_device is not None and torch.device(offload_device).type != "cuda":
                    raise DeviceAuditError(
                        f"{owner_name} Diffusers hook offloads to {offload_device}"
                    )
                if getattr(config, "offload_to_disk_path", None) is not None:
                    raise DeviceAuditError(f"{owner_name} hook offloads to disk")
    return observed


def _configuration_value(configuration: Any, name: str) -> Any:
    if isinstance(configuration, dict):
        return configuration.get(name)
    return getattr(configuration, name, None)


def _dtype_name(value: Any) -> str:
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    return str(value).lower().removeprefix("torch.")


_QUANTIZED_COMPONENTS = {
    "text_encoder": {
        "layers": 225,
        "packed_bytes": 1_590_558_720,
        "dense_bf16_bytes": 8_044_936_192,
    },
    "transformer": {
        "layers": 265,
        "packed_bytes": 3_039_559_680,
        "dense_bf16_bytes": 12_309_817_472,
    },
}

_EXPECTED_SKIP_MODULES = {
    "text_encoder": [
        "lm_head",
        "multi_modal_projector",
        "merger",
        "modality_projection",
        "model.layers.0.mlp",
        "model.layers.4.mlp",
        "model.layers.3.self_attn",
        "model.layers.0.self_attn",
        "model.layers.6.mlp",
        "model.layers.1.self_attn",
        "model.layers.1.mlp",
        "model.layers.2.mlp",
    ],
    "transformer": [
        "all_x_embedder",
        "cap_embedder",
        "t_embedder",
        "all_final_layer",
        "layers.0.adaLN_modulation.0",
        "layers.22.attention.to_v",
        "layers.21.attention.to_v",
        "layers.18.attention.to_v",
        "layers.19.attention.to_v",
    ],
}


def _audit_quantized_component(name: str, component: Any) -> dict[str, Any]:
    try:
        import bitsandbytes as bnb
    except ImportError as error:
        raise QuantizationAuditError("bitsandbytes is required") from error

    expected = _QUANTIZED_COMPONENTS[name]
    if getattr(component, "is_loaded_in_4bit", False) is not True:
        raise QuantizationAuditError(f"{name} is not marked as loaded in 4-bit")
    if getattr(component, "is_loaded_in_8bit", False):
        raise QuantizationAuditError(f"{name} unexpectedly reports 8-bit loading")
    method = str(getattr(component, "quantization_method", "")).lower().replace("_", "")
    if "bitsandbytes" not in method:
        raise QuantizationAuditError(f"{name} is not using bitsandbytes quantization")

    quantizer = getattr(component, "hf_quantizer", None)
    configuration = getattr(quantizer, "quantization_config", None)
    if configuration is None:
        configuration = _configuration_value(component.config, "quantization_config")
    required = {
        "load_in_4bit": True,
        "load_in_8bit": False,
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",
    }
    for field, wanted in required.items():
        actual = _configuration_value(configuration, field)
        if actual != wanted:
            raise QuantizationAuditError(
                f"{name} {field} must be {wanted!r}, got {actual!r}"
            )
    if _dtype_name(_configuration_value(configuration, "bnb_4bit_compute_dtype")) != "bfloat16":
        raise QuantizationAuditError(f"{name} 4-bit compute dtype is not bfloat16")
    if _dtype_name(_configuration_value(configuration, "bnb_4bit_quant_storage")) != "uint8":
        raise QuantizationAuditError(f"{name} quantized storage is not uint8")
    if _configuration_value(configuration, "llm_int8_enable_fp32_cpu_offload") not in {
        None,
        False,
    }:
        raise QuantizationAuditError(f"{name} enables CPU offload")
    skip_modules = _configuration_value(configuration, "llm_int8_skip_modules")
    if list(skip_modules or []) != _EXPECTED_SKIP_MODULES[name]:
        raise QuantizationAuditError(
            f"{name} embedded higher-precision skip-module list changed"
        )

    linear_modules = [
        module for module in component.modules() if isinstance(module, bnb.nn.Linear4bit)
    ]
    packed_parameters = [
        (parameter_name, parameter)
        for parameter_name, parameter in component.named_parameters()
        if isinstance(parameter, bnb.nn.Params4bit)
    ]
    if len(linear_modules) != expected["layers"]:
        raise QuantizationAuditError(
            f"{name} has {len(linear_modules)} Linear4bit layers; "
            f"expected {expected['layers']}"
        )
    if len(packed_parameters) != expected["layers"]:
        raise QuantizationAuditError(
            f"{name} has {len(packed_parameters)} Params4bit weights; "
            f"expected {expected['layers']}"
        )
    linear_weight_ids = {id(module.weight) for module in linear_modules}
    parameter_ids = {id(parameter) for _, parameter in packed_parameters}
    if linear_weight_ids != parameter_ids:
        raise QuantizationAuditError(f"{name} 4-bit module/parameter identities differ")

    resolved_skip_modules: list[str] = []
    for module_path in _EXPECTED_SKIP_MODULES[name]:
        try:
            skipped = component.get_submodule(module_path)
        except (AttributeError, KeyError, ValueError):
            continue
        resolved_skip_modules.append(module_path)
        if any(isinstance(module, bnb.nn.Linear4bit) for module in skipped.modules()):
            raise QuantizationAuditError(
                f"{name}.{module_path} was expected to remain higher precision"
            )
        for parameter in skipped.parameters():
            if parameter.is_floating_point() and parameter.dtype != torch.bfloat16:
                raise QuantizationAuditError(
                    f"{name}.{module_path} contains {parameter.dtype}, expected bfloat16"
                )

    packed_bytes = 0
    original_values = 0
    for parameter_name, parameter in packed_parameters:
        label = f"{name}.{parameter_name}"
        if parameter.dtype != torch.uint8:
            raise QuantizationAuditError(f"{label} is not packed uint8")
        if not getattr(parameter, "bnb_quantized", False):
            raise QuantizationAuditError(f"{label} is not runtime-quantized")
        if getattr(parameter, "quant_type", None) != "nf4":
            raise QuantizationAuditError(f"{label} is not NF4")
        if getattr(parameter, "compress_statistics", None) is not True:
            raise QuantizationAuditError(f"{label} does not use double quantization")
        state = getattr(parameter, "quant_state", None)
        if state is None:
            raise QuantizationAuditError(f"{label} has no quantization state")
        if getattr(state, "quant_type", None) != "nf4":
            raise QuantizationAuditError(f"{label} state is not NF4")
        if getattr(state, "blocksize", None) != 64:
            raise QuantizationAuditError(f"{label} block size is not 64")
        if getattr(state, "dtype", None) != torch.bfloat16:
            raise QuantizationAuditError(f"{label} state dtype is not bfloat16")
        if not getattr(state, "nested", False) or getattr(state, "state2", None) is None:
            raise QuantizationAuditError(f"{label} has no nested quantization state")
        if getattr(state.state2, "blocksize", None) != 256:
            raise QuantizationAuditError(f"{label} nested block size is not 256")
        if getattr(state.state2, "dtype", None) != torch.float32:
            raise QuantizationAuditError(f"{label} nested dtype is not float32")
        shape = tuple(getattr(state, "shape", ()))
        original_numel = 1
        for dimension in shape:
            original_numel *= dimension
        byte_count = parameter.numel() * parameter.element_size()
        if byte_count != (original_numel + 1) // 2:
            raise QuantizationAuditError(f"{label} packed size does not match its shape")
        packed_bytes += byte_count
        original_values += original_numel
        for state_name, state_tensor in _iter_quant_state_tensors(state):
            _require_cuda_tensor(f"{label}.quant_state.{state_name}", state_tensor, {
                parameter.device.index
            })

    for index, module in enumerate(linear_modules):
        if getattr(module, "compute_dtype", None) != torch.bfloat16:
            raise QuantizationAuditError(
                f"{name} Linear4bit #{index} compute dtype is not bfloat16"
            )
    if packed_bytes != expected["packed_bytes"]:
        raise QuantizationAuditError(
            f"{name} has {packed_bytes:,} packed bytes; expected "
            f"{expected['packed_bytes']:,}"
        )
    footprint = int(component.get_memory_footprint())
    if footprint >= int(expected["dense_bf16_bytes"] * 0.65):
        raise QuantizationAuditError(
            f"{name} footprint {footprint:,} is inconsistent with packed weights"
        )
    return {
        "is_loaded_in_4bit": True,
        "linear4bit_layers": len(linear_modules),
        "params4bit_weights": len(packed_parameters),
        "packed_weight_bytes": packed_bytes,
        "original_quantized_values": original_values,
        "registered_footprint_bytes": footprint,
        "compute_dtype": "bfloat16",
        "quant_type": "nf4",
        "double_quantization": True,
        "quant_storage": "uint8",
        "embedded_skip_modules": list(skip_modules),
        "resolved_higher_precision_modules": resolved_skip_modules,
    }


def _unique_storage_bytes(tensors: Iterable[torch.Tensor]) -> int:
    storages: dict[tuple[str, int | None, int, int], int] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (tensor.device.type, tensor.device.index, storage.data_ptr(), storage.nbytes())
        storages[key] = storage.nbytes()
    return sum(storages.values())


def audit_pipeline(
    pipe: Any,
    allowed_device_indices: Iterable[int],
    *,
    strict_quantization: bool = True,
) -> dict[str, Any]:
    allowed = set(allowed_device_indices)
    if not allowed:
        raise DeviceAuditError("at least one CUDA device must be allowed")
    components = {
        name: getattr(pipe, name, None) for name in ("text_encoder", "transformer", "vae")
    }
    if any(component is None for component in components.values()):
        raise DeviceAuditError("pipeline is missing a required model component")
    owners = {"pipeline": pipe, **components}

    device_maps: dict[str, Any] = {}
    for owner_name, owner in owners.items():
        device_maps[owner_name] = _audit_device_map(
            owner_name, getattr(owner, "hf_device_map", None), allowed
        )

    all_tensors: list[torch.Tensor] = []
    device_counts: Counter[str] = Counter()
    visited_components: set[int] = set()
    for component_name, component in components.items():
        if id(component) in visited_components:
            continue
        visited_components.add(id(component))
        for tensor_name, tensor in list(component.named_parameters()) + list(
            component.named_buffers()
        ):
            _require_cuda_tensor(f"{component_name}.{tensor_name}", tensor, allowed)
            all_tensors.append(tensor)
            device_counts[str(tensor.device)] += 1
        for parameter_name, parameter in component.named_parameters():
            state = getattr(parameter, "quant_state", None)
            for state_name, state_tensor in _iter_quant_state_tensors(state):
                _require_cuda_tensor(
                    f"{component_name}.{parameter_name}.quant_state.{state_name}",
                    state_tensor,
                    allowed,
                )
                all_tensors.append(state_tensor)
                device_counts[str(state_tensor.device)] += 1

    hook_summary = _audit_hooks(owners, allowed)
    quantization: dict[str, Any] = {}
    if strict_quantization:
        for component_name in _QUANTIZED_COMPONENTS:
            quantization[component_name] = _audit_quantized_component(
                component_name, components[component_name]
            )
        for component_name, component in components.items():
            for parameter_name, parameter in component.named_parameters():
                if parameter.is_floating_point() and parameter.dtype != torch.bfloat16:
                    raise QuantizationAuditError(
                        f"{component_name}.{parameter_name} is {parameter.dtype}, "
                        "expected bfloat16 for non-quantized model parameters"
                    )

    return {
        "status": "passed",
        "allowed_cuda_devices": sorted(allowed),
        "device_maps": device_maps,
        "tensor_device_counts": dict(device_counts),
        "unique_model_storage_bytes": _unique_storage_bytes(all_tensors),
        "quantization": quantization,
        "non_quantized_parameter_dtype": "bfloat16",
        "benign_accelerate_hooks": hook_summary,
        "cpu_or_disk_offload": False,
    }
