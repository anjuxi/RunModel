# RunModel —— local LLM engine for AMD machines

Put GGUF files in `E:\本地模型`, then start a chat or an OpenAI-compatible API
with one command. The engine handles model discovery, presets, device choice and
process lifecycle. Inference runs in llama.cpp; AMD device info is queried
from the system OpenCL runtime directly. RunModel has no dependency on PyAMDC
— only PyAMDAI depends on PyAMDC.

## What it does

- Scans the model directory and reads architecture, quantization, layer count
  and context length straight from the GGUF header.
- Gives every GGUF a fixed name in `models.json`; that name is used as the
  server alias, in `/v1/models`, and as the `model` field in requests.
- Suggests conservative defaults (threads, context); every model skips the
  thought block by default so the first visible token arrives right away. In
  interactive `chat`, answering `1` to the "enable thinking?" prompt turns it
  on with no reasoning-budget cap (`0` or Enter keeps it off).
- Picks each model's best mode automatically (widest context, highest KV
  precision, GPU first) and walks a cheaper ladder when VRAM is short. Users
  only choose `chat` or `serve`; `--device` / `--context` / `--kv` are gone.
- Interactive CLI: pick a model, multi-turn chat, streaming output, switch models.
  Slash commands: `/help`, `/stats` (tokens/speed/context with a 30-cell colored progress bar, auto-shown after each reply; `/stats on|off`), `/system`
  (system prompt), `/save` (export chat), `/load` (resume a saved chat),
  `/box` (open Notepad to compose a long prompt; send the saved text after
  you close Notepad), `/file` (send a whole UTF-8 file as one message),
  `/clip` (send the Windows clipboard), `/clear`, `/model`, `/quit`. A saved
  transcript can be loaded at startup with `chat --load FILE`; long prompts
  bypass the console line-length limit with `--prompt-file FILE`.
- `config` saves chat defaults (model, max_tokens) to
  `runmodel/settings.json`; command-line flags still override the saved values.
  Only `chat` reads them, so the API server stays stateless.
- On out-of-memory startup, retries with a quantized KV cache (`q8_0`, then
  `q4_0`). Every model offers the full KV ladder regardless of its own
  quantization width — the precision loss is the user's conscious trade for
  a longer context, decided by the budget ladder rather than the weights.
- Runtime self-healing: on a failed request, `serve` retunes and restarts the
  backend (restart -> KV quantization -> [partial GPU offload on discrete GPUs
  only] -> CPU fallback -> smaller context) and replays the same request on
  the new instance. Unified-memory APUs skip the partial-offload rungs: measured
  here they are slower than pure CPU while still using VRAM. If llama-server
  itself reports a context-size error (the pre-flight estimate can be off by a
  few tokens), a growth rung widens the window with the cheapest legal KV type
  and never shrinks below the known requirement again. The HTTP port never
  changes, so callers see no connection
  error. Runtime recovery is always on; the old opt-out flags are gone.
- Shutdown asks llama-server to run its own `cleaning up before exit` path
  first (about 0.4 s here); a hard kill is only the fallback. The child shares
  the parent console so the control signal reaches it and no driver-side
  shared-memory pages are left behind. Idle unloading happens outside the
  request lock, so `/health` never stalls on a shutdown.
- HTTP API: `/v1/models`, `/v1/chat/completions` with SSE streaming, and
  `/health` with device, KV type, context usage, token counts and memory estimate.
  Streaming responses carry `usage` in the final frame; `serve` unloads the
  model after 300 idle seconds by default (override with `--idle-timeout N`,
  `0` keeps it loaded) and reloads it on the next request. `/health` reports the
  active recovery rung, attempts and recent history under `recovery`.
- Thinking is off by default for a fast first token. `serve` asks the same
  on/off question as `chat` at startup (`--think` / `--no-think` to skip the
  prompt); when enabled, the chat CLI streams the thought text dimmed (kept
  out of replies and saved transcripts), while the API returns thoughts in
  `reasoning_content` and keeps `content` clean.
- `list` checks GGUF headers, in-progress writes and alias conflicts up front;
  bad files are shown in red instead of failing at load time.
- Read-only AMD GPU queries through the system OpenCL runtime (no PyAMDC dependency).
- `estimate` predicts weight + KV + buffer memory and recommends a fitting
  context/KV pair; `doctor` checks the local setup without killing processes.
- `bench` runs fixed questions through the engine and writes a Markdown report.
- `evaluate` scores every model out of 100 across six dimensions (17 objectively
  checked questions, code answers actually executed, plus measured timings) and
  writes one report per model plus a global ranking report to `reports/<date>/`.

## Quick start

```
python main.py list
python main.py list --context 4096
python main.py gpu
python main.py estimate Qwen3.5-9B-Q3_K_M
python main.py doctor
python main.py bench Qwen3-4B-Q4_K_M
python main.py config --model Qwen3-4B-Q4_K_M --max-tokens 2048
python main.py chat -m Qwen3-4B-Q4_K_M
python main.py chat -m Qwen3-4B-Q4_K_M --max-tokens 1024
python main.py chat --load chat-20261224-185814.txt  # resume a saved conversation
python main.py chat --prompt-file long.txt           # send a long prompt from a file
python main.py serve --port 8080                 # default Qwen3.5-4B-abliterated.Q4_K_M, fully adaptive
python main.py serve --port 8080 --idle-timeout 0  # keep model resident
```

`serve` picks the best runtime mode automatically and downgrades on VRAM
pressure (KV precision -> context -> both). Each attempted, downgraded and
skipped rung is printed at startup with its estimated footprint and limit.
If two consecutive replies of at least 4 tokens decode below 3 tok/s on the
GPU, the engine restarts the model on the CPU binary (with a printed notice);
this works around the shared-VRAM reclaim slowdown without rebooting the
machine. A pre-flight check adds the prompt estimate to `max_tokens` and
compares it with the window chosen by the startup ladder; if it does not fit,
`serve` returns a clear 400 with the required/current/native token counts and
the largest usable `max_tokens`. It never widens the window or switches models
at request time: the startup ladder already picked the widest window the
current free RAM can hold, so widening would only replay the same OOM.

A model can be selected by its registered name, file name, index or a unique
substring. As a last resort, punctuation-free stems are compared both ways, so
a renamed GGUF (new prefix, dots vs hyphens, case changes) still resolves by
its old name; an ambiguous rename asks for the relative path. All GGUFs are
listed regardless of parameter count (`MIN_PARAMS_B = 0`). When a model loads,
the engine prints the active device, for example
`已加载 Qwen3.5-9B-Q3_K_M；运行于 CPU` or `运行于 GPU (Vulkan)`; the GPU
part of `自动最优模式：GPU，上下文 …，KV …` is printed in red. It then prints the
full ladder (every GPU/CPU × context × KV rung; context rungs step down by
1/2^n each time — n defaults to 6 (1/64) and can be entered at startup, where
n=1 is halving) with `[选用]` / `[候选]` /
`[跳过]` verdicts and the estimated vs. available GiB, so skipped rungs are
visible instead of hidden. Every rung that fits the current budget stays in the
startup chain (GPU first, then CPU; no sampling, no fixed cap); when free RAM
is so low that even the cheapest rung exceeds the budget, the engine still
tries the cheapest CPU rung as a measured fallback (`[选用·实测]` /
`[候选·实测]`) instead of refusing to start; a real OOM
tightens the ceiling to 90% of the failed rung's estimate and skips larger
ones, so the longer chain does not multiply backend restarts. The API
`/health` endpoint also reports `device`, `backend`, `device_label`, the active
`model`, `kv_type`, `context` usage, `tokens` counts, a `memory_estimate` and
`idle` status.

Point any OpenAI client at `http://127.0.0.1:8080/v1`; no API key needed. The
`model` field takes the name from `models.json` (or the file name / stem).
The API is stateless: each request must carry the full `messages` history.
Only the interactive `chat` command keeps a local history and sends it every
turn; the server never stores conversation state. Standard OpenAI options
(`stop`, `response_format`, `seed`, penalties, `top_k`, `min_p`,
`repeat_penalty`, `typical_p`) are validated and forwarded; malformed values
and malformed `messages` elements return 400 instead of triggering a retry.

## Model names

`models.json` can map GGUF files to fixed names used by `list`, `chat -m`,
`serve --model`, `/v1/models` and request payloads. It is currently empty (`{}`),
so every GGUF under the model directory (including subfolders) uses its file
stem as the model name. `list` shows the path relative to the model directory
(`Qwen3/Qwen3-4B-Q5_K_M.gguf`), and that relative path resolves duplicate
stems. `doctor` and `list` warn about registered aliases whose file is missing.

For ClenWT, run a single instance (for example `python main.py serve --port 8081`).
ClenWT sends requests serially, so extra instances only waste VRAM and can
trigger `ErrorOutOfDeviceMemory` on a shared-memory GPU.

## Diagnostics

`estimate` prints a per-model footprint table. KV size comes from the GGUF
layer/head metadata; llama.cpp's KV buffers measured ~25% larger than that
formula, so the estimate scales KV by 1.25 and uses 1.25 GiB of fixed runtime
buffers (the old 0.16 GiB figure understated real usage by ~1 GiB and let auto
mode pick configs that exceeded free RAM). The `estimate` memory budget is derived
from currently free physical memory (or the smaller of that and the reported GPU
limit on a discrete card) with a 10% safety margin, so it tracks RAM in real time.
The auto-mode budget is recomputed on every load with a dynamic headroom of 30% of
free RAM (at least 1.5 GiB); no fixed VRAM ceiling is used, and the OpenCL window
is informational only. The headroom matters: filling RAM to the edge
makes Windows compress pages; once weight pages are compressed Vulkan decode
falls from ~15 tok/s to 1-2 tok/s and stays there until reboot.

```
python main.py estimate
python main.py estimate Qwen3.5-9B-Q3_K_M --context 4096 --kv q8_0
python main.py estimate Qwen3-4B-Q4_K_M --device cpu
```

`doctor` checks binaries, GPU detection, GGUF headers, temporary files, ports,
and orphaned `llama-server` processes. It never changes files or kills
processes. `WARN` does not change the exit code; `FAIL` returns 1.

```
python main.py doctor
python main.py doctor --port 8080 --port 9000
```

`bench` loads each model once, asks the same seven questions, measures load,
answer speed, streaming time to first token, and writes a Markdown report.
Keyword checks are a first pass only; review the answer previews for
hallucination and code quality.

```
python main.py bench
python main.py bench Qwen3-4B-Q4_K_M --repeat 2 --show
python main.py bench Qwen3.5-9B-Q3_K_M --output reports/qwen35.md
```

`config` saves chat defaults in `runmodel/settings.json` so a plain
`python main.py chat` needs no flags. Only `model` and `max_tokens` are saved;
runtime mode cannot be specified. `--reset` restores built-in defaults.
Command-line flags override the file for that run without writing back to it.

```
python main.py config
python main.py config --model Qwen3-4B-Q4_K_M --max-tokens 2048
python main.py config --reset
```

## Inference kernel and device choice

The engine uses the llama.cpp binaries bundled in the project's `runtime/`
folder, and falls back to PATH or `RUNMODEL_SERVER` if needed:

- `runtime/vulkan/llama-server.exe` — Vulkan build for AMD integrated graphics
- `runtime/cpu/llama-server.exe` — CPU-only build

`optimal.py` decides the device; there is no `--device` flag. It starts from the
currently free physical memory with a headroom that scales with it (30%, at least
1.5 GiB), so closing other apps raises the budget automatically; the fixed
OpenCL window no longer caps it. It picks the widest context and highest legal
KV precision, then steps down the
ladder on a real startup OOM. When the budget is known but too small even for
the cheapest config, the chain starts at the smallest rung (1024/q4_0) on CPU
first (no Vulkan buffers) with a minimal GPU rung as fallback instead of probing
wide windows, because shared Vulkan memory does not OOM — it pushes Windows into
memory compression and collapses decode speed.
GPU builds need backend DLLs such as `ggml-vulkan.dll`; CPU-only builds are
used when the CPU rung wins.

The backend is detected from DLLs next to the executable. CPU-only builds never
receive `-ngl`, which avoids a startup hang. `RUNMODEL_SERVER` can override the
binary path.

On this machine the AMD integrated GPU (gfx1035, 6 CU, shared memory) speeds up
prompt processing noticeably with Vulkan; generation is memory-bandwidth bound,
so the gain is smaller. A 9B Q4_K_M model does not fit in the shared GPU budget
and falls back to a smaller GPU rung or CPU; partial offload rungs are skipped
on unified APUs because they measured slower than pure CPU.

## Relation to PyAMDC and PyAMDAI

RunModel is self-contained: inference runs in llama.cpp, and GPU detection
calls the system OpenCL runtime directly with ctypes (`runmodel/opencl.py`),
reading only the device name, compute units, shared memory size and the
unified-memory flag. It never imports PyAMDC or PyAMDAI, so it can run
without the sibling packages. PyAMDAI is the only package in this workspace
that depends on PyAMDC.

## Tests

```
python -m unittest discover -s tests
```
