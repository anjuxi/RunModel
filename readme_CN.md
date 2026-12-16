# RunModel —— AMD 本地大模型运行引擎

在 `E:\本地模型` 里放好 GGUF 文件，一条命令就能聊天，或者起一个 OpenAI 兼容的 API 服务。引擎负责找模型、配参数、管进程和选择运行设备；真正的推理交给 llama.cpp，AMD 显卡信息通过 PyAMDC 读取。引擎本身不改这两个底层库的源码。

## 它做什么

- 扫描模型目录，从 GGUF 头部读出架构、量化、层数、上下文长度
- 按 `models.json` 给每个 GGUF 定义固定模型名，服务端别名、`/v1/models` 和请求里的 `model` 字段统一用这个名字
- 按模型大小和机器配置给出默认参数（线程、上下文），所有模型默认关闭思考以加快首字输出
- 每次加载模型都会显示当前运行在 CPU 还是 GPU，可用 `--device auto|cpu|gpu` 选择
- 交互式命令行：选模型、多轮对话、流式打印、随时切换
- OpenAI 兼容 HTTP 服务：`/v1/models`、`/v1/chat/completions`（支持流式）
- 通过 PyAMDC 只读查询 AMD 显卡（名字、计算单元、显存）

## 快速开始

模型默认在 `E:\本地模型`。列出模型：

```
python main.py list
```

看显卡：

```
python main.py gpu
```

命令行聊天（不带 `-m` 会让你选）：

```
python main.py chat -m Qwen3_4B
python main.py chat -m 1          # 用序号，1 是 list 里的第一行
python main.py chat -m MiniMind2_R1 --device gpu   # 强制 GPU
python main.py chat -m MiniMind2_R1 --device cpu   # 强制 CPU
```

模型名、文件名、序号、唯一子串都能用来指定模型。

启动 API 服务：

```
python main.py serve --port 8080 --model Qwen35_9B
python main.py serve --port 8081 --model MiniCPM5_1B
python main.py serve --port 8082 --model Phi_4_mini
python main.py serve --port 8080 --model MiniMind2_R1 --device gpu
```

启动后加载模型时会打印当前设备，例如 `Loaded Qwen35_9B (Qwen3.5-9B-Q4_K_M.gguf). Running on CPU.` 或 `Running on GPU (Vulkan).`；API 的 `/health` 会返回 `device`、`backend`、`device_label` 和当前 `model`。`--device` 默认 `auto`，有 GPU 构建就优先用 GPU。

客户端把 base URL 填 `http://127.0.0.1:8080/v1` 即可，无需 API key；请求里的 `model` 填 `models.json` 中定义的名字（或文件名、文件名主干）。

## 模型名称表

`models.json` 在项目根目录，把每个 GGUF 文件映射为一个固定名称，`list`、`chat -m`、`serve --model`、`/v1/models` 返回的 `id` 以及 OpenAI 请求里的 `model` 字段都用它：

| 模型名 | 文件 |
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

`ClenWT` 里三个服务的对应关系：

| ClenWT 模型名 | RunModel 启动命令 | 端口 |
|---|---|---|
| Qwen35_9B | `python main.py serve --port 8080 --model Qwen35_9B` | 8080 |
| MiniCPM5_1B | `python main.py serve --port 8081 --model MiniCPM5_1B` | 8081 |
| Phi_4_mini | `python main.py serve --port 8082 --model Phi_4_mini` | 8082 |

`RunModel\launchers\服务-*.bat` 就是这几条命令的启动脚本，`ClenWT` 里的桌面快捷方式指向它们（脚本只是启动器，二进制都在项目 `runtime/` 里）。新增模型时在 `models.json` 加一条 `"名称": {"file": "文件名.gguf", "note": "说明"}`，未登记的文件回退用文件名主干作模型名。

## 推理内核与设备选择（重要）

引擎优先使用项目自带 `runtime/` 里已有的 llama.cpp 预编译二进制，也扫描 PATH 和 `RUNMODEL_SERVER` 指定的路径：

- `runtime/vulkan/llama-server.exe` — Vulkan 构建（AMD 核显加速）
- `runtime/cpu/llama-server.exe` — CPU-only 构建

`--device` 有三种取值：

- `auto`（默认）：找到 GPU 构建就用 GPU，否则用 CPU
- `gpu`：强制 GPU，需要带 `ggml-vulkan.dll` 这类后端 DLL 的构建，找不到会直接报错
- `cpu`：强制 CPU。优先用 CPU-only 构建；只有 GPU 构建时会传 `-ngl 0`，让 llama.cpp 不卸载任何层

后端由可执行文件同目录的 DLL 判断（`ggml-vulkan.dll`、`ggml-hip.dll` 等）；CPU-only 构建不会收到 `-ngl`，避免启动挂起。也可以用环境变量直接指定二进制：

```
set RUNMODEL_SERVER=%CD%\runtime\vulkan\llama-server.exe
```

这台机器的 AMD 核显（gfx1035，6 CU，共享内存）走 Vulkan 时提示词预填提速明显，生成速度受内存带宽限制提升有限；9B 的 Q4_K_M 模型放不进 6 GB 显存，会自动少卸载或不卸载部分层。

## 与 PyAMDC 的关系

PyAMDC 是纯 Python 的 FP32 OpenCL 底层库，只带 gemm、softmax 这类基础算子，没有 GGUF 解析、Q4_K_M 反量化、KV 缓存、RoPE 或分词器。用它在 Python 里从头搭一个能跑 9B 量化模型的引擎并不现实，所以推理内核选了成熟的 llama.cpp。

PyAMDC 在这里的用途是只读查询 AMD 设备：`GpuContext.list_devices()` 和 `GpuContext().info()`。引擎通过相对路径找到同级目录的 PyAMDC，不改它的任何源码。这是「底层能力直接用，不在高层重写」的落法。

## 目录结构

```
RunModel/
├── main.py               统一入口（list / gpu / chat / serve）
├── models.json           模型名称表（模型名 → GGUF 文件）
├── runtime/              llama.cpp 预编译二进制（cpu/、vulkan/）
├── runmodel/
│   ├── bootstrap.py      定位工作区与同级包
│   ├── discovery.py      GGUF 快速解析与模型发现
│   ├── presets.py        架构相关的默认参数
│   ├── gpu.py            PyAMDC 显卡探测 + 后端识别
│   ├── backend.py        llama-server 进程封装
│   ├── engine.py         引擎门面
│   ├── cli.py            交互式命令行
│   └── api.py            OpenAI 兼容服务
├── tests/                离线测试
└── tutorial.md           详细教程
```

## 测试

```
python -m unittest discover -s tests
```

测试不加载模型、不占显卡，只验证模型发现、参数预设和后端判断。
