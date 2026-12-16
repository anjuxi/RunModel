# RunModel 使用教程

这份教程假设你在这台机器上：Windows、Python 3.11、模型放在 `E:\本地模型`。
所有命令都在本目录（`RunModel/`）下执行。

## 一、先看有什么

```bash
python main.py list
```

输出每行是一个 GGUF 模型，最左边是 `models.json` 里定义的模型名，后面是文件名、架构、量化和大小：

```bash
  #  name                 file                                       arch     quant       size
------------------------------------------------------------------------------------------------
  1  MiniMind2_R1         MiniMind2-R1.gguf                          llama    F16        0.19 GB
  ...
```

模型名、文件名、序号都能给 `chat` 和 `serve` 用。模型是按文件大小排序的，改模型后编号会变，脚本里最好用模型名。名字定义在项目根目录的 `models.json`：

```json
{
  "Qwen35_9B": {
    "file": "Qwen3.5-9B-Q4_K_M.gguf",
    "note": "Qwen3.5 9B, general chat; used by ClenWT (port 8080)"
  }
}
```

没登记的文件回退用文件名主干当模型名。

```bash
python main.py gpu
```

通过 PyAMDC 读到显卡信息，比如 `gfx1035, 6 CU, 6.2 GB (unified)`。

## 二、命令行聊天

最简单的方式：

```bash
python main.py chat
```

会列出模型让你选。也可以直接指定：

```bash
python main.py chat -m Qwen3_4B
python main.py chat -m 8
python main.py chat -m Qwen3_4B --max-tokens 1024
python main.py chat -m MiniMind2_R1 --device gpu
python main.py chat -m MiniMind2_R1 --device cpu
```

`--device` 默认 `auto`（有 GPU 构建就用 GPU，否则 CPU），也可以明确选 `gpu` 或 `cpu`。加载完成后会打印类似：

```bash
Loaded Qwen3_4B (Qwen3-4B-Q4_K_M.gguf). Running on GPU (Vulkan).
```

或 `Running on CPU.`，切换模型时也会重新显示当前设备。

进去以后：

- 直接输入文字开始对话，回复是逐字打印的
- `/clear` 清空当前对话历史
- `/model` 换模型（会重新加载并清空历史）
- `/quit` 或 `/exit` 退出

模型第一次加载约半秒到几秒，取决于文件大小。所有模型默认关闭思考（`-rea off`），字出来得快；如果任务需要推理过程，可以在代码里打开：

```python
from runmodel import Engine, suggest

engine = Engine(device="gpu")
model = engine.find_model("Qwen3_4B")
preset = suggest(model)
preset.reason_off = False
preset.reason_budget = 256     # 也可以设成 -1 不限制
engine.load(model, preset)
```

## 三、OpenAI 兼容 API

启动服务：

```bash
python main.py serve --port 8080
python main.py serve --port 8080 --model Qwen35_9B
python main.py serve --port 8081 --model MiniCPM5_1B
python main.py serve --port 8082 --model Phi_4_mini
python main.py serve --port 8080 --model MiniMind2_R1 --device gpu
```

不带 `--model` 时，第一个请求需要带 `model` 字段，引擎按这个名字找模型（模型名、文件名、序号都行）；带了就预先加载，首请求更快。请求的 `model` 与当前已加载模型不同时会自动切换。`--device` 和聊天命令一样支持 `auto|cpu|gpu`，加载模型时终端会打印当前运行设备。

`ClenWT` 的三组配置直接用上面的命令即可对上：`Qwen35_9B` 端口 8080、`MiniCPM5_1B` 端口 8081、`Phi_4_mini` 端口 8082；`RunModel\launchers\服务-*.bat` 就是这三条命令，`ClenWT\本地模型` 里的快捷方式指向这些脚本（脚本只负责启动，二进制都在项目 `runtime/` 里）。`launchers` 下还有两个 `对话-*.bat`，双击即可打开对应模型的聊天。

端点：

- `GET /health` — 健康检查，返回 `ready`、当前 `model` 和设备信息（`device`、`backend`、`device_label`）
- `GET /v1/models` — 模型列表，`id` 是 `models.json` 里的模型名
- `POST /v1/chat/completions` — 对话，支持 `stream: true`

用 curl 试：

```bash
curl http://127.0.0.1:8080/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}],\"max_tokens\":128}"
```

用 Python 的 openai 库：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
response = client.chat.completions.create(
    model="Qwen35_9B",
    messages=[{"role": "user", "content": "解释一下 KV 缓存"}],
    max_tokens=256,
)
print(response.choices[0].message.content)
```

流式：

```python
stream = client.chat.completions.create(
    model="Qwen35_9B",
    messages=[{"role": "user", "content": "写一首短诗"}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

引擎把底层 SSE 帧原样转发，只补上 `id` 和 `created`，所以兼容常见的客户端。

## 四、在代码里用引擎

`Engine` 是给上层程序用的门面：

```python
from runmodel import Engine, ChatMessage

with Engine(threads=8, device="gpu") as engine:
    engine.load("Qwen3_4B")
    print(engine.running_on)          # GPU (Vulkan) 或 CPU
    reply = engine.chat(
        [ChatMessage("user", "用一句话讲清 Transformer")],
        max_tokens=128,
    )
    print(engine.extract_text(reply))
```

`device` 可以是 `auto`、`cpu`、`gpu`，也可以在 `engine.load(model, device="cpu")` 时临时指定；`engine.device_status` 返回当前设备详情。`load()` 接受模型名、文件名、序号或唯一子串。`chat()` 返回完整响应字典，`stream=True` 时返回 SSE 事件迭代器。上下文管理器退出时会关掉 llama-server 进程。

预设可以覆盖：

```python
from runmodel import suggest, Preset

model = engine.find_model("Qwen3_4B")
preset = suggest(model)
preset.context = 16384
preset.reason_off = False       # 打开思考
preset.reason_budget = None     # 不限制思考 token 数
engine.load(model, preset)
```

## 五、后端与设备选择

引擎把推理内核当成外部进程，本身不做任何矩阵运算。它会扫描这些位置的二进制：

1. 环境变量 `RUNMODEL_SERVER` / `RUNMODEL_CLI`
2. 本目录 `runtime/vulkan/llama-server.exe`（Vulkan 构建，AMD 核显加速）
3. 本目录 `runtime/hip/`、`runtime/cuda/`（如自行放入对应构建）
4. 本目录 `runtime/cpu/llama-server.exe`（CPU-only 构建）
5. 本目录 `runtime/llama-server.exe` 与 PATH

`--device` 决定用哪一个、怎么传参：

- `auto`：优先选带 GPU 后端的构建，没有就用 CPU-only
- `gpu`：必须有 Vulkan/HIP/CUDA 后端构建，找不到会报错；自动传 `-ngl 999` 把全部层卸载到显卡
- `cpu`：优先用 CPU-only 构建；如果只有 GPU 构建，会传 `-ngl 0` 强制不卸载

引擎通过检查 `ggml-vulkan.dll`、`ggml-hip.dll` 这类后端文件判断构建能力；CPU-only 构建收不到 `-ngl`，否则会启动挂起。当前这台机器的 AMD 核显（gfx1035）共享 6.2 GB 内存，7B/9B 的 Q4_K_M 放不进去，会少卸载或退回 CPU；1B/4B 模型能明显受益，尤其是提示词预填。

想调底层参数，通过 `extra_args` 传：

```python
engine = Engine(extra_args=["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
```

或在命令行 `serve` 后面加。这些参数原样追加到 llama-server 命令。

## 六、参数说明

### 1. Engine 与命令行参数

| 参数 | 命令行 | 默认 | 作用 |
|---|---|---|---|
| `device` | `--device` / `-d` | `auto` | 运行设备：`auto` 有 GPU 构建就用 GPU，`gpu` 强制显卡（找不到 GPU 构建会报错），`cpu` 强制 CPU。也可在 `engine.load(model, device="cpu")` 时单独指定 |
| `model_dir` | — | `E:/本地模型` | GGUF 所在目录 |
| `threads` | `--threads` | 物理核数，最多 8 | 覆盖预设里的线程数 |
| `server_binary` | — | 自动查找 | 指定 llama-server.exe 路径，等价于环境变量 `RUNMODEL_SERVER` |
| `port` / `host` | `--port` / `--host` | 随机空闲端口 / `127.0.0.1` | API 监听地址；`chat` 模式自动选空闲端口，不会冲突 |
| `log_dir` | — | 不写日志 | 把 llama-server 的输出写到该目录下的 `llama-server.log`，排查启动问题用 |
| `extra_args` | `serve` 后加 `-- ...` | 空 | 原样追加给 llama-server，见本节第 4 小节的常用底层参数 |
| `max_tokens` | `--max-tokens`（仅 `chat`） | 512 | 单次回复最多生成多少 token，聊天时也会作为 `chat()` 的默认值 |

### 2. Preset 启动预设（对应 llama-server 参数）

`preset = suggest(model)` 会按模型大小和机器配置填好默认值，需要时改字段再 `engine.load(model, preset)`。

| 字段 | 传给 llama-server | 默认 | 作用 |
|---|---|---|---|
| `threads` | `-t` | `min(物理核数, 8)` | CPU 线程数。只影响 CPU 参与的那部分计算，模型全部卸载到显卡后影响很小。开超线程往往更慢，所以默认按物理核算 |
| `context` | `-c` | 按模型大小 4k/8k/16k/32k，不超过模型原生上限 | 上下文窗口（token）。对话历史、系统提示、回复共用这个额度。调大能记住更长的对话，但 KV 缓存更占内存、提示词处理更慢；日常聊天没必要开太大 |
| `flash_attn` | `-fa on/off` | `True`（`on`） | Flash Attention，省显存/内存并加速长上下文。个别老架构不支持时要设 `False` |
| `n_gpu_layers` | `-ngl` | `-1`（全部层卸载，实际传 `999`） | 卸载到显卡的层数。`0` 表示纯 CPU，正数表示前 N 层放显卡，`-1` 全部放。`--device cpu` 会强制为 0，`--device gpu` 强制为 -1；显存/共享内存吃紧时可以设小一点做部分卸载 |
| `reason_off` | `-rea off` | `True`（所有模型） | 关闭思考块。推理模型先生成一段思考再给答案，终端不显示思考内容，首字要等很久还占 `max_tokens`，所以默认对所有模型都关掉（对没有思考模式的模型也无害）；需要推理过程时设为 `False` |
| `reason_budget` | `--reasoning-budget` | `None`（不传） | 限制思考 token 数。设了它就优先按它来，不再传 `-rea off`：`256` 表示最多想 256 个 token（这台机器上大约多等 10 秒），`-1` 不限制 |

### 3. 对话请求参数

`engine.chat()` 和 `POST /v1/chat/completions` 接受这几个字段，其余字段目前不会透传：

| 字段 | 默认 | 作用 |
|---|---|---|
| `messages` | 必填 | 对话历史，`[{"role": "user", "content": "..."}]`，角色可以是 `system` / `user` / `assistant`。每轮把完整历史带上，模型才有上下文 |
| `temperature` | 0.7（API）、0.7（`chat()`） | 采样随机性，越低越稳定保守，越高越发散。问答/写代码可降到 0.2 左右 |
| `top_p` | 0.9 | 核采样阈值，和 `temperature` 一起控制采样范围，一般不用动 |
| `max_tokens` | 512 | 回复上限（含思考 token）。被截断时 `finish_reason` 是 `length`，调大即可 |
| `stream` | `False` | 设为 `True` 用 SSE 逐字返回；命令行聊天默认用流式 |

### 4. 底层常用参数与实测结论

用 `extra_args`（或 `serve` 后的 `--`）可以直接传 llama-server 的原生参数，下面这几个实测过，收益都在噪声范围内，平时不建议改：

| 参数 | 作用 | 实测结果 |
|---|---|---|
| `-ub 1024`（`--ubatch-size`） | 提示词批处理大小，默认 512 | Qwen3-4B 的 2048 token 预填，改前改后差 1% 左右 |
| `-ctk q8_0 -ctv q8_0`（`--cache-type-k/v`） | KV 缓存用 8 位量化，省内存 | 省一些共享内存，生成速度变化 1–5%，长上下文想省内存时再用 |
| `-t 4` / `-t 6` / `-t 8` | 线程数 | 显卡全卸载时差别很小，CPU 模式才明显 |

```python
engine = Engine(extra_args=["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
```

命令行里则写成：

```bash
python main.py chat -m Qwen3_4B -- --cache-type-k q8_0 --cache-type-v q8_0
```

这些参数原样追加到 llama-server 命令，写错名字 llama-server 会直接启动失败并报出未知参数。生成速度的真正上限是硬件：这台机器的核显共享内存，Qwen3-4B 约 22 t/s、Qwen3.5-9B 约 12 t/s，换参数改不动这个量级，只能换更小的模型。

## 七、PyAMDC 的位置

PyAMDC 是算力底层，只有 FP32 基础算子，没有 GGUF、量化、注意力或分词器。引擎通过相对路径找到它，只调用 `GpuContext.list_devices()` 和 `GpuContext().info()` 做显卡探测，不碰它的源码，也不在引擎里重写硬件访问。

这也意味着：显卡加速实际由 llama.cpp 的 Vulkan 后端提供，PyAMDC 负责把设备信息告诉引擎。两者分工不同，但都遵循「底层已有的直接用、不在高层重写」的约定。

## 八、常见问题

**启动卡住不动。** 多半是内核构建和参数不匹配。CPU 构建传了 `-ngl` 会挂，引擎已经自动规避；如果换了内核还卡，看 llama-server 的日志（用 `Engine(log_dir=...)` 开启）。

**找不到模型。** `E:\本地模型` 不在那儿，或者文件不是 `.gguf`。模型目录可通过 `Engine(model_dir=...)` 覆盖。

**回答乱七八糟。** 小模型（如 MiniMind2）能力有限，正常现象。换 Qwen3-4B 或更大的模型试试。

**端口被占用。** `serve --port` 换个号。`chat` 模式用随机空闲端口，不会冲突。

**想跑语音/图像模型。** 引擎目前只做文本对话。目录里的 TTS、mmproj、视觉投影模型能被列出，但 `chat` 用它们不会有正常结果。
