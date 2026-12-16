# RunModel —— local LLM engine for AMD machines

Put GGUF files in `E:\本地模型`, then start a chat or an OpenAI-compatible API
with one command. The engine handles model discovery, presets, device choice and
process lifecycle. Inference runs in llama.cpp; AMD device info comes from
PyAMDC. Neither underlying library is modified.

## What it does

- Scans the model directory and reads architecture, quantization, layer count
  and context length straight from the GGUF header.
- Gives every GGUF a fixed name in `models.json`; that name is used as the
  server alias, in `/v1/models`, and as the `model` field in requests.
- Suggests conservative defaults (threads, context); every model skips the
  thought block by default so the first visible token arrives right away.
- Shows whether each loaded model runs on CPU or GPU; pick one with
  `--device auto|cpu|gpu`.
- Interactive CLI: pick a model, multi-turn chat, streaming output, switch models.
- HTTP API: `/v1/models` and `/v1/chat/completions` with SSE streaming.
- Read-only AMD GPU queries through PyAMDC.

## Quick start

```
python main.py list
python main.py gpu
python main.py chat -m Qwen3_4B
python main.py chat -m MiniMind2_R1 --device gpu
python main.py chat -m MiniMind2_R1 --device cpu
python main.py serve --port 8080 --model Qwen35_9B
python main.py serve --port 8081 --model MiniCPM5_1B
python main.py serve --port 8082 --model Phi_4_mini
```

A model can be selected by its registered name, file name, index or a unique
substring. When a model loads, the engine prints the active device, for example
`Loaded Qwen35_9B (Qwen3.5-9B-Q4_K_M.gguf). Running on CPU.` or
`Running on GPU (Vulkan).`. The API `/health` endpoint also reports `device`,
`backend`, `device_label` and the active `model`. `--device` defaults to `auto`,
which prefers a GPU build when one is present.

Point any OpenAI client at `http://127.0.0.1:8080/v1`; no API key needed. The
`model` field takes the name from `models.json` (or the file name / stem).

## Model names

`models.json` maps each GGUF file to a fixed name used by `list`, `chat -m`,
`serve --model`, `/v1/models` and request payloads:

| Name | File |
|---|---|
| MiniMind2_R1 | MiniMind2-R1.gguf |
| Qwen3_4B | Qwen3-4B-Q4_K_M.gguf |
| Qwen35_9B | Qwen3.5-9B-Q4_K_M.gguf |
| MiniCPM5_1B | MiniCPM5-1B-F16.gguf |
| MiniCPM5_2B | MiniCPM5-2B-Q4_K_M.gguf |
| Phi_4_mini | Phi-4-mini-instruct-Q4_K_M.gguf |
| DeepSeek_R1_7B | DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf |
| GLM_4_9B | glm-4-9b-chat.Q4_K.gguf |
| F5_TTS_Base | f5-tts-v1-base-f16.gguf |
| Qwen3_TTS_1.7B | qwen3-tts-12hz-1.7b-base-q4_k.gguf |
| VoxCPM2 | VoxCPM2.BF16.gguf |
| Ovis_Image | ovis_image-Q4_0.gguf |
| KimiK3_MMProj | mmproj-BF16.gguf |

For ClenWT: `Qwen35_9B` on port 8080, `MiniCPM5_1B` on 8081, `Phi_4_mini` on
8082. Unregistered files fall back to their file stem.

## Inference kernel and device choice

The engine uses the llama.cpp binaries bundled in the project's `runtime/`
folder, and falls back to PATH or `RUNMODEL_SERVER` if needed:

- `runtime/vulkan/llama-server.exe` — Vulkan build for AMD integrated graphics
- `runtime/cpu/llama-server.exe` — CPU-only build

`--device` accepts:

- `auto` (default): use a GPU build when found, otherwise CPU
- `gpu`: require a GPU-capable build with backend DLLs such as `ggml-vulkan.dll`
- `cpu`: prompt CPU; the CPU-only build is preferred, and a GPU build receives
  `-ngl 0` so no layers are offloaded

The backend is detected from DLLs next to the executable. CPU-only builds never
receive `-ngl`, which avoids a startup hang. `RUNMODEL_SERVER` can override the
binary path.

On this machine the AMD integrated GPU (gfx1035, 6 CU, shared memory) speeds up
prompt processing noticeably with Vulkan; generation is memory-bandwidth bound,
so the gain is smaller. A 9B Q4_K_M model does not fit in 6 GB of VRAM and will
offload fewer layers.

## Relation to PyAMDC

PyAMDC is a pure-Python FP32 OpenCL layer with basic kernels only. It has no
GGUF parser, quant dequantizer, KV cache, RoPE or tokenizer, so building a
9B quantized engine on it from scratch is impractical. Inference therefore
uses llama.cpp, while PyAMDC stays in its lane: read-only device queries via
`GpuContext.list_devices()` and `GpuContext().info()`.

## Tests

```
python -m unittest discover -s tests
```
