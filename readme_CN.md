# RunModel —— AMD 本地大模型运行引擎

在 `E:\本地模型` 里放好 GGUF 文件，一条命令就能聊天，或者起一个 OpenAI 兼容的 API 服务。引擎负责找模型、配参数、管进程和选择运行设备；真正的推理交给 llama.cpp，AMD 显卡信息直接通过系统 OpenCL 只读查询。RunModel 不依赖 PyAMDC，工作区里只有 PyAMDAI 依赖 PyAMDC。

## 它做什么

- 扫描模型目录，从 GGUF 头部读出架构、量化、层数、上下文长度
- 扫描模型目录下全部 GGUF（含子目录）；`runmodel/models.json` 当前为空，因此模型名默认取文件名主干，服务端别名、`/v1/models` 和请求里的 `model` 字段统一用这个名字
- 加载每个模型时自动选择该模型的**最优模式**：按原生上下文、KV 层数/头数/头维度与当前 GPU/CPU 预算，挑"上下文尽量大、KV 精度尽量高、优先 GPU"的组合；真启动时显存不足就按档位自动降级（KV 精度 → 上下文 → 转 CPU），不需要也不能手动指定 `--device` / `--context` / `--kv`
- 用户只需要说明模式：`python main.py chat` 还是 `python main.py serve`
- 默认关闭思考以加快首字输出；`chat` 交互选模型或 `/model` 切换模型后都可输入 `1` 开启思考（不设预算上限），`0` 或回车关闭；思考之后还会询问上下文档位细粒度 n（每档折 1/2^n，回车默认 6 即 1/64）；`serve` 启动时同样询问（`--think` / `--no-think` 可跳过）。开启思考后，`chat` 会把思考内容以暗色实时打印（不计入回复与聊天记录），`serve` 把思考放进响应的 `reasoning_content` 字段（`content` 始终是干净正文）
- 交互式命令行：选模型、多轮对话、流式打印、随时切换；**每轮回复后自动输出统计**（token/速度/上下文占用，并画出 30 格彩色进度条），`/stats on|off` 可开关；聊天内指令 `/help`、`/stats`、`/system`（系统提示词）、`/save`（导出对话）、`/load`（载入记录继续聊）、`/box`（打开记事本编辑提示词）、`/file`（从文件发消息）、`/clip`（从剪贴板发消息）、`/clear`、`/model`、`/quit`
- `config` 只保存聊天默认值（模型、max_tokens）到 `runmodel/settings.json`；运行模式不存、不可指定；只有 `chat` 读取，服务保持无状态
- OpenAI 兼容 HTTP 服务：`/v1/models`、`/v1/chat/completions`（支持流式，末帧带 token 统计）、`/health`（设备、KV 类型、上下文占用、token 数、显存估算）
- 请求里的 `stop`、`response_format`、`seed`、`frequency_penalty`、`presence_penalty`、`top_k`、`min_p`、`repeat_penalty`、`typical_p` 会校验后透传给 llama-server；非法值和畸形 `messages` 元素直接返回 400，不触发重试或重启
- `serve` 默认空闲 300 秒自动卸载模型释放显存，下次请求自动重载，不影响无状态设计；`--idle-timeout 0` 可常驻
- `optimal.py` 负责最优模式与降级链；`estimate.suggest_fit` 复用同一套上下文/KV 网格，两者口径一致
- 运行时自愈：请求报错时自动关掉模型、调参、重开新实例并重试原请求；显存不够就降档（重启 → KV 量化 → 转 CPU → 缩小上下文；独立显卡另保留部分层卸载档），上下文不够且 llama-server 已报溢出就**反向升档**（放大窗口 + 最省 KV，必要时转 CPU，且不再缩回已知需求以下；正常超窗请求在预检阶段就返回 400，不会走到这里）；统一内存的 APU 会跳过部分卸载档——本机实测它比纯 CPU 还慢且仍占显存。HTTP 端口不变，调用方无感；运行时自愈始终开启。`--no-auto-recover` 与 `--no-cpu-fallback` 已取消，避免绕过自动降级。`/health` 的 `recovery` 字段可查看当前档位、`partial_offload`、`required_context` 和历史
- 关闭模型时先让 llama-server 走自带的 `cleaning up before exit` 优雅退出（实测约 0.4 秒），只有超时才强杀；子进程与父进程共用控制台，控制信号才能送达，避免驱动侧残留共享显存页。空闲卸载在锁外执行，`/health` 不会被关闭过程卡住
- `list` 扫描时就检查 GGUF 头、是否正在写入和别名冲突，坏文件标红并说明原因
- 直接通过系统 OpenCL 只读查询 AMD 显卡（名字、计算单元、显存），不依赖 PyAMDC
- `estimate` 估算模型权重、KV 缓存和计算缓冲，给出合适的上下文与 KV 精度建议
- `doctor` 只读检查运行时、模型、端口和残留进程，不会自动清理
- `bench` 跑固定题目并生成 Markdown 检测报告
- `evaluate` 百分制综合评测：六维度 17 道客观题（代码题实际执行断言）+ 实测性能，为每个模型出一份报告，并生成全局排名报告到 `reports/<日期>/`

## 快速开始

模型默认在 `E:\本地模型`。列出模型：

```
python main.py list
python main.py list --context 4096   # 按指定上下文与最低 KV 档 q4_0 估算 KV 占用
```

列表会显示原生上下文长度、KV 头数、是否多模态、按当前 `-c` 估算的 KV 占用，以及健康检查状态（`ok` / `BAD`）。

看显卡：

```
python main.py gpu
```

估算模型占用、检查环境、跑综合检测：

```
python main.py estimate Qwen3.5-9B-Q3_K_M
python main.py doctor
python main.py bench Qwen3-4B-Q4_K_M
```

命令行聊天（不带 `-m` 会让你选）：

```
python main.py chat -m Qwen3-4B-Q4_K_M
python main.py chat -m 1          # 用序号，1 是 list 里的第一行
python main.py chat -m Qwen3-4B-Q4_K_M --max-tokens 1024  # 只限生成长度；运行模式自动选
python main.py chat --load chat-20261224-185814.txt        # 载入 /save 的记录继续聊（自动沿用记录里的模型）
```

`/save` 把整段对话导出成 UTF-8 文本；`/load <文件>`（或启动时 `--load <文件>`）会读回历史、系统提示词并**替换**当前内存中的对话，之后输入的新消息就接着这段历史走。`/load` 不带参数会列出当前目录最近的 `chat-*.txt`，可用 `/load 1` 按序号载入；文件里记录的模型与当前不同时只提示、不自动切模型（`/model` 会清空历史）。

**大段内容不会被命令行截断**：传统 Windows 控制台单行输入有长度上限，粘贴多行又会被 `input()` 逐行当成多条消息。三种方式绕开它——`I> /box` 自动打开记事本（可自由粘贴、换行、滚动查看，按 `Ctrl+S` 保存并关闭记事本后，内容自动作为一条消息发出；未保存直接关闭则取消）；`I> /clip` 直接读 Windows 剪贴板（复制后一条命令即可，最省事）；`I> /file 路径` 把整个 UTF-8 文件作为一条消息发出（适合代码、日志、超长提示词）。启动时也可以 `python main.py chat --prompt-file 路径` 直接发一份文件再进入交互。

用 `config` 存好默认值后，直接 `python main.py chat` 就不用带参数了：

```
python main.py config                                   # 查看当前默认值
python main.py config --model Qwen3-4B-Q4_K_M --max-tokens 2048  # 设置（可只改一项）
python main.py config --reset                           # 恢复默认
```

模型名、文件名、序号、唯一子串、相对路径都能用来指定模型；`E://本地模型` 全目录递归扫描，根目录优先、其余按大小排。精确/子串都没命中时，还会用「去标点、忽略大小写」的紧凑名做一次兜底匹配，因此文件改名（加前缀、`.` 改 `-`、大小写变化）后旧名字仍能解析；命中多个候选时会报 `Ambiguous renamed model` 并要求用相对路径指定。不按参数量过滤模型（`MIN_PARAMS_B = 0`），小模型同样能加载。

启动 API 服务：

```
python main.py serve --port 8080                   # 默认 Qwen3.5-4B-abliterated.Q4_K_M，全自动适配
python main.py serve --port 8080 --idle-timeout 0   # 模型常驻不卸载
```

只需一条命令即可开服务：默认预加载 `Qwen3.5-4B-abliterated.Q4_K_M` 的最优形态（在给系统留足余量的前提下，上下文尽量大、KV 精度尽量高、GPU 优先）。之后全自动适配：

- **显存不足**：先降 KV 精度（f16→q8_0→q4_0，每个模型都提供完整 KV 梯子，不受权重量化位宽约束）→ 再降上下文 → 仍不足则精度与上下文同时降 → CPU 兜底；
- **系统内存紧张**：预算按实测占用（权重 + KV×1.25 + 1.25 GiB 计算缓冲）计算，并按当前空闲内存比例留动态余量，宁可小一档上下文也不把 Windows 压进内存压缩——权重页一旦被回收压缩，GPU 解码会从十几 tok/s 掉到 1~2 tok/s，重启前无法恢复；
- **提示词超出当前上下文**：预检按「提示词估算 + `max_tokens`」与当前窗口比较，超出就直接返回 **400**，错误信息给出所需/当前/原生 token 数与可设的 `max_tokens` 上限。启动档位已是当前空闲内存下逐级降级选出的最宽窗口，运行时再扩窗只会拿同一份资源重演 OOM、还可能把系统压进内存压缩，所以不扩窗、不换模型、不重启后端；由调用方缩短提示词、调小 `max_tokens` 或换模型。

启动后会打印"自动最优模式：GPU，上下文 …，KV …"（其中 `GPU` 以红色标出，显卡型号同样红色）与"当前预算（按空闲内存实时计算）：可用 … GiB，动态余量 … GiB，GPU … / CPU … GiB"，随后以「逐档评估（共 N 档，含被跳过的级别）」逐行列出全部 GPU/CPU × 上下文 × KV 档位（上下文档位从 262144 起每档折 1/2^n，默认 n=6 即 1/64，启动时可输入数字调整，n=1 是折半），分别标记为 `[选用]`、`[候选]`（预算内档位**全部**纳入尝试链，GPU 优先、CPU 兜底，不抽样也不按固定数量截断）或 `[跳过]`（附预计占用与上限）；内存紧张到连最省档都放不下时不拒绝启动，改为实测兜底（标签 `[选用·实测]` / `[候选·实测]`，CPU 优先、不占 Vulkan 缓冲）；显存不足时还会逐行打印上限收紧（一次实测 OOM 后把上限收紧到该档预计占用的 90%，据此跳过明显放不下的档，所以长链不会变成几十次重启）、每一档降级与因超出上限被跳过的档位；API 的 `/health` 会返回 `device`、`backend`、`device_label`、`model`、`kv_type`、`context`（上下文占用）、`tokens`（最近一轮与累计生成数）、`memory_estimate` 和 `idle`。运行模式不再有 `--device` 选项。

客户端把 base URL 填 `http://127.0.0.1:8080/v1` 即可，无需 API key；请求里的 `model` 填 `models.json` 中定义的名字（或文件名、文件名主干）。旧调用端（如 ClenWT V3.0）若仍发送旧版下划线短名，服务端会在请求入口把它归一化成默认模型 `Qwen3.5-4B-abliterated.Q4_K_M`；但 `/v1/models` 和命令行列表一律显示全称。

## 模型名称表

`runmodel/models.json` 可把 GGUF 映射为固定名称（`list`、`chat -m`、`serve --model`、`/v1/models` 返回的 `id` 和请求里的 `model` 字段都用它），当前为 `{}`，未登记的文件直接用文件名主干作模型名。**模型名一律用全称**（含量化后缀），不写短名。清单扫描模型目录下全部 GGUF（含子目录），`list` 显示相对路径以解决同名文件；`list` 和 `doctor` 会提示"注册了但找不到文件"的失效别名。下表与 `python main.py chat` 打印的「可用模型」逐行一致（以当前本机目录为准）：

| # | 模型名（全称） | 架构/量化 | 体积 | 参数量估算 |
|---|---|---|---|---|
| 1 | Qwen3.5-2B-Q6_K | qwen35/Q6_K | 1.47 GB | ~1.2B |
| 2 | Huihui-Qwen3.5-2B-abliterated-Q8_0 | qwen35/Q5_1 | 1.87 GB | ~1.2B |
| 3 | MiniCPM5-1B-F16 | llama/F16 | 2.02 GB | ~0.7B |
| 4 | Nanbeige4.3-Abliterated-Q4_K_M | nanbeige/Q4_K_M | 2.40 GB | ~2.5B |
| 5 | MiniCPM5-2B-Q8_0 | llama/Q5_1 | 2.50 GB | ~2.1B |
| 6 | Huihui-MiniCPM5-2B-abliterated-Q8_0 | llama/Q5_1 | 2.50 GB | ~2.1B |
| 7 | Huihui-Qwen3.5-4B-abliterated-Q4_K_M | qwen35/Q4_K_M | 2.52 GB | ~2.5B |
| 8 | Qwen3-4B-Q5_K_M | qwen3/Q5_K_M | 2.69 GB | ~2.8B |
| 9 | Qwen3.5-4B-Q5_K_M | qwen35/Q5_K_M | 2.93 GB | ~2.5B |
| 10 | Qwen3.5-9B-Q3_K_M | qwen35/Q3_K_M | 4.35 GB | ~6.4B |
| 11 | Qwen3.5-9B-Q4_K_M | qwen35/Q4_K_M | 5.24 GB | ~6.4B |

`ClenWT` 只用**一个**服务实例（`LOCAL_MODEL` 指向 8081）：

```
python main.py serve --port 8081 --model Qwen3-8B-Q4_K_S
```

ClenWT 串行发请求，多开实例只会浪费显存、在共享内存的核显上触发 `ErrorOutOfDeviceMemory`。`RunModel\launchers\服务-*.bat` 是启动脚本（脚本只是启动器，二进制都在项目 `runtime/` 里）。新增模型直接放进模型目录即可自动识别；只有需要固定别名时才在 `models.json` 登记 `"名称": {"file": "文件名.gguf", "note": "说明"}`。

## 自检与检测

`estimate` 按模型权重、KV 缓存和计算缓冲估算占用。KV 缓存用 GGUF 头部里的层数、KV 头数和头维度计算，实测 llama.cpp 的 KV 缓冲比公式大约 25%，因此估算统一乘 1.25；固定计算缓冲按实测取 1.25 GiB（旧值 0.16 GiB 低估约 1 GiB，会让自动选档挑出超出可用内存的配置）。`estimate` 的预算按当前可用物理内存乘 0.9 实时计算（核显是统一内存；独立显卡取显存容量与可用物理内存较小值），没有写死的上限。自动最优模式的预算每次加载重算：按当前空闲内存的 30%（不小于 1.5 GiB）留动态余量，OpenCL 报告的固定显存窗口只作信息展示、不再卡上限。放不下时会提示可用的上下文、KV 精度或 CPU 方案。

```
python main.py estimate
python main.py estimate Qwen3.5-9B-Q3_K_M --context 4096 --kv q8_0
python main.py estimate Qwen3-4B-Q4_K_M --device cpu
```

`doctor` 只读检查服务器二进制、CPU 回退、GPU 与物理内存、GGUF 头、`.tmp` 残留、端口占用和孤儿 `llama-server` 进程；不会改文件，也不会杀进程。`WARN` 不影响退出码，`FAIL` 返回 1。

```
python main.py doctor
python main.py doctor --port 8080 --port 9000
```

`bench` 每个模型只加载一次，依次跑多轮记忆、算术、常识、JSON 抽取、代码、抗幻觉和年龄推理 7 题，再测流式首字时间，最后写 Markdown 报告。关键词判定只是初筛，抗幻觉和代码要看报告里的答案预览。

```
python main.py bench
python main.py bench Qwen3-4B-Q4_K_M --repeat 2 --show
python main.py bench Qwen3.5-9B-Q3_K_M --output reports/qwen35.md
```

`config` 把聊天默认值存进 `runmodel/settings.json`，这样直接 `python main.py chat` 就不用带参数。只有模型和 max_tokens 可改，`--reset` 恢复默认；运行模式由系统自动决定，不写入也不接受指定。命令行参数只对当次生效，不会写回文件；只有 `chat` 读这个文件，`serve` 不受影响。

```
python main.py config
python main.py config --model Qwen3-4B-Q4_K_M --max-tokens 2048
python main.py config --reset
```

## 推理内核与设备选择（重要）

引擎优先使用项目自带 `runtime/` 里已有的 llama.cpp 预编译二进制，也扫描 PATH 和 `RUNMODEL_SERVER` 指定的路径：

- `runtime/vulkan/llama-server.exe` — Vulkan 构建（AMD 核显加速）
- `runtime/cpu/llama-server.exe` — CPU-only 构建

运行设备由 `optimal.py` 自动决定，没有 `--device` 选项：

- 每次加载都按**当前**可用物理内存重算预算（动态余量 = 空闲内存的 30%，不小于 1.5 GiB），挑最宽的上下文 + 最高的 KV 精度；没有写死的显存上限，关掉其他软件后上限自动变大；之所以留动态余量，是为了避免把 Windows 压进内存压缩（一旦权重页被压缩，GPU 解码会从十几 tok/s 掉到 1~2 tok/s 且重启前都恢复不了）
- GPU 预算都不够就选 CPU 档；启动实测仍失败则沿降级链继续往下降，降级链包含**全部**预算内档位（GPU 在前、CPU 兜底，不抽样、不按固定数量截断）；每次实测 OOM 会把上限收紧到该档预计占用的 90%，据此跳过明显放不下的档，所以长链不会变成几十次重启；预算已知但连最省档都放不下时，先从最省的 CPU 档（1024/q4_0）起试，再留最小 GPU 档兜底，绝不再从大档探测
- 有 GPU 构建（`ggml-vulkan.dll` 等）优先 GPU，CPU-only 构建不会收到 `-ngl`，避免启动挂起
- 连续两次回复的 GPU 生成速度低于 3 tok/s 时，自动重启到 CPU 模式并提示「无需关机重启」；这用于绕开共享显存被系统回收导致的算力退化

后端由可执行文件同目录的 DLL 判断（`ggml-vulkan.dll`、`ggml-hip.dll` 等）；CPU-only 构建不会收到 `-ngl`，避免启动挂起。也可以用环境变量直接指定二进制：

```
set RUNMODEL_SERVER=%CD%\runtime\vulkan\llama-server.exe
```

这台机器的 AMD 核显（gfx1035，6 CU，共享内存）走 Vulkan 时提示词预填提速明显，生成速度受内存带宽限制提升有限；9B 的 Q4_K_M 模型放不进 6 GB 显存，会自动少卸载或不卸载部分层。

## 与 PyAMDC、PyAMDAI 的关系

RunModel 是自包含的：推理内核用 llama.cpp，显卡探测用 `runmodel/opencl.py` 通过 ctypes 直接调用系统 OpenCL 运行时，只读取设备名、计算单元数、共享内存大小和是否统一内存。它不 import PyAMDC，也不 import PyAMDAI，删掉同级目录也能独立运行。

工作区里只有 PyAMDAI 依赖 PyAMDC：PyAMDAI 的算力支撑由 PyAMDC 提供；RunModel 不参与这条依赖链。

## 目录结构

```
RunModel/
├── main.py               统一入口（list / gpu / estimate / doctor / bench / config / chat / serve）
├── runtime/              llama.cpp 预编译二进制（cpu/、vulkan/）
├── runmodel/
│   ├── bootstrap.py      默认模型目录
│   ├── discovery.py      GGUF 快速解析与模型发现
│   ├── models.json       模型名称表（模型名 → GGUF 文件）
│   ├── settings.json     聊天默认值（config 命令写入）
│   ├── presets.py        架构相关的默认参数
│   ├── optimal.py        最优模式选择与自动降级链
│   ├── gpu.py            OpenCL 显卡探测 + 后端识别
│   ├── opencl.py         系统 OpenCL 只读查询（ctypes，无 PyAMDC 依赖）
│   ├── backend.py        llama-server 进程封装
│   ├── engine.py         引擎门面
│   ├── estimate.py       显存预估
│   ├── doctor.py         环境自检
│   ├── bench.py          综合检测与报告
│   ├── settings.py       聊天默认值读写
│   ├── cli.py            交互式命令行
│   └── api.py            OpenAI 兼容服务
├── tests/                离线测试
└── tutorial.md           详细教程
```

## 测试

```
python -m unittest discover -s tests
```

测试不加载模型、不占显卡，只验证模型发现、参数预设、显存估算、自检、检测报告和后端判断。
