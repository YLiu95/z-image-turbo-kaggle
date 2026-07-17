# Z-Image Turbo on Kaggle T4

This package runs the exact `unsloth/Z-Image-Turbo-unsloth-bnb-4bit` checkpoint at revision `46c16987e6b5ede9c1108441f79c2823038b86a1`. It provides text-to-image and strength-based whole-image img2img through two Diffusers pipeline views that share one set of components.

The implementation is GPU-only. It never moves model weights to CPU, never enables CPU, sequential, group, or disk offload, never creates an offload folder, and never reads from or writes to `/kaggle/working`.

## Kaggle Cells

Use a Kaggle notebook with two T4 accelerators and Internet enabled for the first checkpoint download.

### 1. Clone and setup

```python
from pathlib import Path
import subprocess

repository = "https://github.com/YLiu95/z-image-turbo-kaggle.git"
project_dir = Path("/kaggle/z-image-turbo")

if (project_dir / ".git").is_dir():
    subprocess.run(
        ["git", "-C", str(project_dir), "pull", "--ff-only"],
        check=True,
    )
elif project_dir.exists():
    raise FileExistsError(
        f"{project_dir} already exists but is not a Git clone; remove or rename it first"
    )
else:
    subprocess.run(["git", "clone", repository, str(project_dir)], check=True)

%cd /kaggle/z-image-turbo
%pip install -q -r /kaggle/z-image-turbo/requirements.txt
%pip install -q --no-deps -e /kaggle/z-image-turbo
```

Restart the notebook kernel after the setup cell only if an older Diffusers, Transformers, bitsandbytes, or safetensors module was already imported. The import cell below adds the project's `src` directory explicitly, so a newly installed editable package is available without a restart when those dependencies were not previously imported.

### 2. Configure and load

```python
import sys

PROJECT_SRC = "/kaggle/z-image-turbo/src"
if PROJECT_SRC not in sys.path:
    sys.path.insert(0, PROJECT_SRC)

from zimage_turbo import (
    EditConfig,
    GenerationConfig,
    RuntimeConfig,
    get_engine,
    unload_engine,
)

runtime = RuntimeConfig(
    cache_dir="/kaggle/z-image-turbo/models/huggingface",
    output_dir="/kaggle/z-image-turbo/outputs",
    log_dir="/kaggle/z-image-turbo/logs",
    placement="auto",
    offline=False,
)
engine = get_engine(runtime)
engine.load()
```

`engine.load()` is idempotent. Calling it again returns the same engine and does not download or allocate another model.

### 3. English text-to-image

```python
english = engine.generate(
    "A quiet alpine lake at sunrise, photorealistic reflections and fine detail",
    GenerationConfig(width=1024, height=1024, steps=9, seed=41),
    filename_prefix="english-1024",
)[0]

display(english.image)
print(english.output_path)
print(english.metadata_path)
```

### 4. Chinese text-to-image and Unicode filename

```python
chinese = engine.generate(
    "雨后的苏州园林，青石路面倒映灯笼；电影感构图☆细腻写实。",
    GenerationConfig(width=1024, height=1024, steps=9, seed=42),
    filename_prefix="中文☆作品",
)[0]

display(chinese.image)
print(chinese.output_path)
```

### 5. Whole-image img2img edit

```python
edited = engine.edit(
    "/kaggle/test.jpeg",
    "Transform the whole scene into a warm cinematic sunset while preserving composition",
    EditConfig(
        width=1024,
        height=1024,
        steps=9,
        seed=43,
        strength=0.6,
        resize_mode="cover",
    ),
    filename_prefix="编辑☆结果",
)[0]

display(edited.image)
print(edited.output_path)
```

This is the official `ZImageImg2ImgPipeline` flow: source image plus prompt plus strength. It changes the whole image. It is not masked editing, instruction-model editing, inpainting, or region-precise editing. The Turbo checkpoint is generation-oriented; precise edit behavior belongs to a suitable edit checkpoint.

### 6. Explicit cleanup

```python
post_unload_vram = unload_engine()
post_unload_vram
```

Cleanup deletes both pipeline views and all shared component references, runs garbage collection, and empties the CUDA allocator caches. It does not move model weights to CPU.

## Runtime Configuration

| Field | Type | Default | Allowed values or range | Output effect | Constraints |
|---|---|---:|---|---|---|
| `model_id` | `str` | `unsloth/Z-Image-Turbo-unsloth-bnb-4bit` | Exact default only | Selects checkpoint | Any other repository is rejected |
| `revision` | `str` | `46c169...b86a1` | Exact 40-character pinned commit only | Makes downloads reproducible | Branches, tags, and other commits are rejected |
| `cache_dir` | `str` or `Path` | `/kaggle/z-image-turbo/models/huggingface` | Absolute path under `/kaggle` | Stores persistent Hugging Face cache files | `/kaggle/working` and paths outside `/kaggle` are rejected |
| `output_dir` | `str` or `Path` | `/kaggle/z-image-turbo/outputs` | Absolute path under `/kaggle` | Parent for timestamped result directories | `/kaggle/working` and paths outside `/kaggle` are rejected |
| `log_dir` | `str` or `Path` | `/kaggle/z-image-turbo/logs` | Absolute path under `/kaggle` | Stores RAM JSONL telemetry and smoke summaries | `/kaggle/working` and paths outside `/kaggle` are rejected |
| `primary_device` | `int` | `0` | Available non-negative CUDA index | Selects the first single-GPU load target | CPU and unavailable CUDA devices are rejected |
| `placement` | `str` | `auto` | `single`, `balanced`, `auto` | Controls model component placement | `auto` tries one T4, then retries once with two T4s only after a genuine CUDA OOM |
| `ram_ceiling_bytes` | `int` | `27000000000` | Greater than 0 and at most `27000000000` | Sets the controlled RAM abort threshold | A value above 27 GB is rejected; sampled usage must stay strictly below it |
| `ram_poll_interval` | `float` | `0.25` | `(0, 0.25]` seconds | Controls background RAM telemetry frequency | Slower polling is rejected |
| `offline` | `bool` | `False` | `True` or `False` | Disables Hub network access when true | Offline loading succeeds only from a fully verified pinned snapshot |

`single` never falls back. `balanced` starts directly with Diffusers component balancing and a GPU-only `max_memory` map for T4 devices 0 and 1. `auto` normally leaves GPU 1 idle because the resident quantized model fits GPU 0; it uses `balanced` only after clearing a failed single-GPU CUDA OOM. Any resulting CPU, disk, meta, or non-CUDA mapping is fatal.

Hugging Face cache blobs and snapshot symlinks are ordinary persistent model storage. They are not model disk offload. The loader verifies the exact 15-file manifest, file sizes, Git blob or SHA-256 hashes, and safetensors structure before loading. An interrupted or partial snapshot is never accepted as complete.

## Generation Configuration

| Field | Type | Default | Allowed values or range | Output effect | Constraints |
|---|---|---:|---|---|---|
| `width` | `int` | `1024` | `256..1536` | Output width in pixels | Multiple of 16; width times height must be at most `1048576` |
| `height` | `int` | `1024` | `256..1536` | Output height in pixels | Multiple of 16; width times height must be at most `1048576` |
| `steps` | `int` | `9` | `1..50` | Number of Turbo denoising steps | 8 to 9 is recommended; more steps are allowed but are not assumed to improve a distilled checkpoint |
| `seed` | `int` | `42` | `0..9223372036854775807` | Initializes a CUDA generator | Each later prompt/image increments the seed with wraparound; identical inputs, software, and hardware target deterministic output |
| `num_images` | `int` | `1` | `1..64` | Number of images for each prompt | Images are always generated one at a time, never as a denoiser batch |
| `guidance` | `float` | `0.0` | Exactly `0.0` | Disables classifier-free guidance | Other values are rejected; negative prompting is intentionally not exposed |
| `max_prompt_tokens` | `int` | `512` | `1..512` | Tokenizer truncation limit after the Qwen chat template | Text beyond the limit is truncated; reducing it can lower prompt-encoding memory |

The tested pixel budget is one 1024-square image. A non-square shape is valid when each side is a multiple of 16, both sides are in the documented range, and total pixels do not exceed that budget.

Guidance is fixed at zero because this is the recommended distilled Turbo path. Enabling CFG would be unsupported here and would duplicate denoiser inputs, increasing memory significantly. The API therefore has no negative-prompt argument.

## Edit Configuration

`EditConfig` contains every `GenerationConfig` field plus these fields:

| Field | Type | Default | Allowed values or range | Output effect | Constraints |
|---|---|---:|---|---|---|
| `strength` | `float` | `0.6` | `(0, 1]` | Controls source preservation versus denoising change | Effective steps follow Diffusers: `steps - int(steps - steps * strength)`; zero effective steps are rejected |
| `resize_mode` | `str` | `cover` | `cover`, `contain`, `stretch` | Resizes the source before VAE encoding | `cover` center-crops, `contain` letterboxes in black, `stretch` changes aspect ratio |
| `effective_steps` | read-only `int` | Computed | `1..steps` | Exact img2img denoising/progress total | For 9 steps and strength 0.6, the value is 6 |

The wrapper resizes before calling Diffusers. The official pipeline does not resize a supplied image to explicit output dimensions, and mismatched image/noise shapes would fail.

## Public Methods

| Call | Argument | Type | Default | Allowed values or range | Effect and constraints |
|---|---|---|---|---|---|
| `get_engine` | `config` | `RuntimeConfig` or `None` | `None` | Valid runtime config | Returns the process-global lock-protected engine; a changed config unloads the old engine first |
| `unload_engine` | none | n/a | n/a | n/a | Unloads the global engine and returns post-cleanup per-GPU memory metrics |
| `engine.load` | none | n/a | n/a | n/a | Downloads/verifies and loads once; repeated calls return the same engine |
| `engine.generate` | `prompts` | `str`, `Path`, or sequence | Required | One or more non-empty values | NFC-normalizes and processes prompts sequentially |
| `engine.generate` | `config` | `GenerationConfig` or `None` | `None` | Valid generation config | Uses defaults when omitted |
| `engine.generate` | `filename_prefix` | `str` or `Path` | `image` | Unicode text | Removes only control characters and path separators, blocks traversal, preserves Chinese and symbols |
| `engine.edit` | `source_image` | `str` or `Path` | Required | Existing absolute image path outside `/kaggle/working` | Opens with prompt file-handle closure, EXIF normalization, and RGB conversion |
| `engine.edit` | `prompts` | `str`, `Path`, or sequence | Required | One or more non-empty values | NFC-normalizes and processes prompts sequentially against the same source |
| `engine.edit` | `config` | `EditConfig` or `None` | `None` | Valid edit config | Uses defaults when omitted |
| `engine.edit` | `filename_prefix` | `str` or `Path` | `edit` | Unicode text | Uses the same safe Unicode filename rules as generation |
| `engine.unload` | none | n/a | n/a | n/a | Unloads this engine and returns post-cleanup per-GPU memory metrics |

Both generation methods return `list[GenerationResult]`, one entry per sequentially generated image.

| Result field | Type | Meaning |
|---|---|---|
| `image` | `PIL.Image.Image` | In-memory RGB result |
| `output_path` | `Path` | Atomically written PNG path |
| `metadata_path` | `Path` | Adjacent atomically written UTF-8 JSON manifest |
| `seed` | `int` | Effective per-image seed |
| `elapsed_seconds` | `float` | Synchronized inference duration |
| `memory_metrics` | `dict` | RAM and per-GPU allocated, reserved, peak, free, and total bytes |

Each API invocation creates a UTC timestamped directory with a collision suffix when needed. Manifests use `ensure_ascii=False` and record prompts, source details, effective config, pinned model revision, dependencies, duration, dimensions, seeds, memory peaks, all device maps, the quantization audit, and proof that no CPU/disk offload is active.

## Shared Model and 4-bit Behavior

The engine loads `ZImagePipeline` once, then creates `ZImageImg2ImgPipeline.from_pipe(base, torch_dtype=None)`. Text encoder, tokenizer, transformer, VAE, and scheduler object identities must match across both views. Generation is lock-serialized because the shared scheduler and model state are not safe for concurrent calls.

The transformer and Qwen text encoder stay in their serialized NF4 4-bit form. There is no `dequantize()` call and no permanent dense BF16 model copy. Bitsandbytes transiently dequantizes packed weight tiles during matrix multiplication. Activations and intentionally unquantized sensitive layers use the checkpoint's embedded BF16 compute dtype. The loader does not replace the checkpoint's NF4, double-quantization, uint8 storage, BF16 compute, or skip-module configuration.

T4 is a Turing GPU with compute capability 7.5 and no native BF16 tensor-core acceleration. BF16 is used for checkpoint compatibility and numerical behavior, not presented as a T4 speed optimization. PyTorch SDPA is used; the implementation does not compile the model.

The BNB checkpoint's advantage here is capacity and integration: it quantizes both large components, reduces download/load size, fits on one T4 in the validated path, and is directly supported by both official Diffusers flows. It is not a claim that BNB matches or exceeds dense BF16 speed. Dense BF16 needs more than one T4. GGUF speed depends on the backend and dequantization kernels, often covers only the transformer, and still requires companion components. Dense and GGUF comparisons are outside this package.

## Measured T4 Results

Measured on 2026-07-17 with two Tesla T4 15 GB GPUs, although the validated model and every inference ran entirely on GPU 0. The stack was PyTorch `2.10.0+cu128`, Diffusers `0.38.0`, Transformers `5.8.0`, Accelerate `1.13.0`, bitsandbytes `0.49.2`, and safetensors `0.8.0`. The values come from the passing `tests/kaggle_gpu_smoke.py` run after fast checks, real model loading, all requested outputs, cache reuse, audits, and cleanup.

| Measurement | Result |
|---|---:|
| First restricted download, full checksum verification, and load | 68.23 s |
| Cached full verification and load | 28.53 s |
| Resident model storage / CUDA allocated after load | 6,779,525,422 / 6,782,382,080 bytes (6.31 / 6.32 GiB) |
| 512x512, 9 steps, guidance 0 | 54.91 s first run; 67.23 s after cached reload |
| 1024x1024, 9 steps, guidance 0 | 278.53 to 279.89 s (4 min 38.5 s to 4 min 39.9 s) |
| 1024x1024 img2img, 9 configured / 6 effective steps | 190.98 s (3 min 11.0 s) |
| Peak system RAM / process RSS | 5,220,683,776 / 5,600,464,896 bytes (4.86 / 5.22 GiB) |
| Peak GPU 0 allocated / reserved | 13,104,396,800 / 15,422,455,808 bytes (12.20 / 14.36 GiB) |
| GPU 1 allocation | 0 bytes throughout |
| Post-unload PyTorch allocation | 9,569,280 bytes on GPU 0; 0 on GPU 1 |
| After smoke process exit | 0 MiB on both GPUs in `nvidia-smi` |

The passing machine-readable report is `/kaggle/z-image-turbo/logs/gpu-smoke-summary.json`. The two telemetry files referenced by that report contained 3,948 valid samples, never crossed the 27 GB ceiling, and peaked at the values above. Per-sample RAM telemetry is in `/kaggle/z-image-turbo/logs/memory-*.jsonl`; each output manifest contains its own final device/offload and memory proof.

## Verification

Fast validation:

```python
%cd /kaggle/z-image-turbo
!python -m pytest -q
```

Explicit real-GPU smoke run:

```python
%cd /kaggle/z-image-turbo
!python /kaggle/z-image-turbo/tests/kaggle_gpu_smoke.py
```

The smoke run verifies idempotent load and component identity, no second allocation, exact 225/265 `Linear4bit` and `Params4bit` counts, packed-byte totals, nested NF4 metadata, CUDA-only parameters/buffers/quantization state, no offload hooks or folders, English and Chinese 1024 outputs, a Chinese/symbol filename, `/kaggle/test.jpeg` img2img, nontrivial output variance, source/result difference, collision-free cache reuse, strict RAM compliance, and post-unload CUDA release.

## Troubleshooting

**CUDA OOM:** Use `placement="auto"` for a one-time balanced retry, or `placement="balanced"` to start on both T4s. Reduce dimensions while staying on multiples of 16 and within the pixel budget. A CPU or disk fallback is intentionally rejected.

**Allocator fragmentation:** Call `unload_engine()`, delete notebook references to returned images if no longer needed, and reload. The loader empties each CUDA allocator cache after a failed OOM before balanced retry. Do not add an offload API.

**Interrupted download:** Rerun `engine.load()` with Internet enabled. Hugging Face resumes atomic blob downloads. The loader accepts the snapshot only after all pinned paths, sizes, hashes, and safetensors structures pass. Set `offline=True` only after a complete download.

**Stale notebook imports:** Restart the kernel after setup when package versions changed, then rerun the import/config/load cells. Python cannot safely replace already imported native and model classes in place.

**Explicit reload:** Run `unload_engine()`, create the desired `RuntimeConfig`, call `get_engine(config)`, and call `load()`. Never use a CPU move as an unload step.

**Low edit strength:** Small positive strengths execute few denoising steps and may barely change the source. With 9 configured steps, 0.6 runs 6 effective steps. Increase strength toward 1.0 for a larger whole-image change.

**Prompt truncation:** The Qwen chat template consumes part of `max_prompt_tokens`. Shorten the prompt or keep the default 512. Negative prompting and CFG are not supported in this Turbo API.

**Unicode or path failure:** Prompts and filename prefixes are NFC-normalized. Filename controls and `/` or `\` separators are removed; Chinese and symbols remain. Use absolute source paths and keep all cache/output/log paths under `/kaggle` but outside `/kaggle/working`.

**Audit proof:** Inspect `device_and_offload_audit` in the adjacent JSON manifest. It lists accepted CUDA maps, tensor device counts, exact NF4 facts, storage footprint, benign non-offloading Accelerate hooks, and `cpu_or_disk_offload: false`. Inspect the referenced JSONL file for every RAM sample and threshold state.
