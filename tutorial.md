# RunModel 详细使用教程

这份教程按「命令 → 示例 → 说明」组织，几乎每一条命令、每个参数、每个接口、每个聊天指令都配了可以直接复制运行的例子。

**运行前提**

- 系统 Windows，Python 3.11（已安装项目依赖）。
- 所有命令都在 `RunModel` 目录下执行：

```powershell
cd "C:\Users\anjuxi\OneDrive\⛏️ 工作區\基于AMD的自研计算-AI框架\RunModel"
```

- 模型默认放在 `E:\本地模型`，递归扫描该目录下全部 `.gguf`（含子目录），根目录优先、其余按体积排序；`list` 显示相对路径，同名文件用相对路径指定。
- **只认当前真实存在的模型**：目录里有什么 `.gguf` 就用什么，改名或删掉的一律不算；`models.json` 当前为 `{}`，未登记文件直接用文件名主干作模型名；`list` / `doctor` 会提示"注册了但找不到文件"的失效别名。
- 本文示例里的模型名一律用 `python main.py list` 输出中的**全称**（含量化后缀），不写下划线短名；当前根目录的全部模型见第 2 节的表格。

---

## 0. 指令总览

| 指令 | 用途 | 最短示例 |
|---|---|---|
| `python main.py` | 等同于 `list` | `python main.py` |
| `python main.py list` | 列出可用模型 | `python main.py list` |
| `python main.py gpu` | 查看显卡设备信息 | `python main.py gpu` |
| `python main.py estimate` | 估算加载所需内存 | `python main.py estimate Qwen3.5-9B-Q3_K_M` |
| `python main.py doctor` | 检查运行时、模型、端口和残留进程 | `python main.py doctor` |
| `python main.py bench` | 跑固定题目并生成 Markdown 报告 | `python main.py bench Qwen3-4B-Q4_K_M` |
| `python main.py evaluate` | 100 分制综合评测 + 每模型报告 | `python main.py evaluate` |
| `python main.py config` | 设置聊天默认值（模型/设备/上下文/max_tokens） | `python main.py config --model Qwen3-4B-Q4_K_M` |
| `python main.py chat` | 终端交互聊天 | `python main.py chat -m Qwen3-4B-Q4_K_M` |
| `python main.py serve` | 启动 OpenAI 兼容 HTTP 服务（默认 Qwen3.5-4B-abliterated.Q4_K_M，全自动适配） | `python main.py serve --port 8080` |
| `python main.py help` / 错误命令 | 显示用法 | `python main.py help`（会提示 Unknown command 并打印用法） |

`chat` 里的聊天内指令：`/help`、`/stats`（每轮自动显示，`/stats on|off` 开关）、`/system`、`/save`、`/load`（载入记录继续聊）、`/box`（打开记事本编辑提示词）、`/file`（从文件发消息）、`/clip`（从剪贴板发消息）、`/clear`、`/model`、`/quit`、`/exit`。

`serve` 里的 HTTP 接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`。

下面逐条展开。

---

## 1. 查看模型列表：`list`

**作用**：扫描模型目录里的 `.gguf` 文件，按文件大小从小到大列出编号、模型名、文件名、架构、量化、大小，以及原生上下文长度、KV 头数、是否多模态、按当前 `-c` 估算的 KV 占用和健康检查结果。

**示例 1：显式调用**

```powershell
python main.py list
```

**示例 2：不带任何参数（默认就是 list）**

```powershell
python main.py
```

**示例 3：按指定上下文估算 KV 占用**

```powershell
python main.py list --context 4096
```

输出示例：

```text
  #  名称                                 文件                                             架构     量化     体积GB  上下文 KV头 多模态    KV@-c    健康
----------------------------------------------------------------------------------------------------------------------------------------------------
  1  Qwen3.5-2B-Q6_K                      Qwen3.5/Qwen3.5-2B-Q6_K.gguf                     qwen35   Q6_K       1.47  262144    2      -    0.02GB      正常
  2  Huihui-Qwen3.5-2B-abliterated-Q8_0   Qwen3.5/Huihui-Qwen3.5-2B-abliterated-Q8_0.gguf  qwen35   Q5_1       1.87  262144    2      -    0.02GB      正常
  3  MiniCPM5-1B-F16                      MiniCPM5/MiniCPM5-1B-F16.gguf                    llama    F16        2.02  131072    2      -    0.09GB      正常
  4  Nanbeige4.3-Abliterated-Q4_K_M       Nanbeige4.3-3B/Nanbeige4.3-Abliterated-Q4_K_M.gguf nanbeige Q4_K_M     2.40  524288    8      -    0.10GB      正常
  5  MiniCPM5-2B-Q8_0                     MiniCPM5/MiniCPM5-2B-Q8_0.gguf                   llama    Q5_1       2.50  131072    2      -    0.09GB      正常
  6  Huihui-MiniCPM5-2B-abliterated-Q8_0  MiniCPM5/Huihui-MiniCPM5-2B-abliterated-Q8_0.gguf llama    Q5_1       2.50  131072    2      -    0.09GB      正常
  7  Huihui-Qwen3.5-4B-abliterated-Q4_K_M Qwen3.5/Huihui-Qwen3.5-4B-abliterated-Q4_K_M.gguf qwen35   Q4_K_M     2.52  262144    4      -    0.04GB      正常
  8  Qwen3-4B-Q5_K_M                      Qwen3/Qwen3-4B-Q5_K_M.gguf                       qwen3    Q5_K_M     2.69   40960    8      -    0.30GB      正常
  9  Qwen3.5-4B-Q5_K_M                    Qwen3.5/Qwen3.5-4B-Q5_K_M.gguf                   qwen35   Q5_K_M     2.93  262144    4      -    0.07GB      正常
 10  Qwen3.5-9B-Q3_K_M                    Qwen3.5/Qwen3.5-9B-Q3_K_M.gguf                   qwen35   Q3_K_M     4.35  262144    4      -    0.04GB      正常
 11  Qwen3.5-9B-Q4_K_M                    Qwen3.5/Qwen3.5-9B-Q4_K_M.gguf                   qwen35   Q4_K_M     5.24  262144    4      -    0.04GB      正常
ctx = 原生上下文；kv = KV 头数；mm = 多模态；KV@-c 按 -c=4096、模型自身量化对应的 KV 精度估算。
健康 = GGUF 文件头、写入状态与别名冲突；红色行需要留意。
扫描范围 = 模型目录下全部 GGUF；根目录优先，其余按文件大小排列。
同名文件：用相对模型目录的路径指定（用 / 分隔），例如 Qwen3/Qwen3-4B-Q5_K_M.gguf
```

**说明**

- `体积GB` 是量化后的权重文件大小，不是显存占用。
- `ctx` 是模型声明的原生上下文窗口；`kv` 是 KV 头数；`mm` 标记是否多模态（`yes` 表示是）。
- `KV@-c` 是按上下文长度与**最低 KV 档 `q4_0`** 估算的键值缓存大小（KV 精度不再受模型权重量化位宽约束，每个模型都有 f16/q8_0/q4_0 三档可选，这里按最省的 `q4_0` 列出）。不带 `--context` 时按每个模型的**最大原生上下文**估算，带 `--context N` 时统一按 N 算。实际运行若选了更高 KV 精度（如 `f16`），占用会更大；若预算紧自动降档，占用会更小。
- `健康` 是扫描时就做的检查：GGUF 头是否能读、文件是否还在被写入、`models.json` 里的别名冲突。有问题的整行标红并显示 `异常`，表格下方会逐条列出原因；这类文件不会出现在 `chat` 的可选列表里，硬按名字加载会直接报原因，不用等启动时才失败。
- 表格下方会报告**失效别名**：`models.json` 里指向找不到对应文件的名字，会被忽略且不计入模型数；`python main.py doctor` 的模型别名一项也会做同样检查。
- 当前不按参数量过滤模型（`MIN_PARAMS_B = 0`），小模型同样会出现在列表里、同样能加载；列表编号按文件大小排序，新增或删除模型文件后编号会变。
- 编号按「根目录优先、其余按体积」排序，写脚本时建议用模型全称而不是序号。
- 找不到任何模型时返回退出码 1，并显示 `No GGUF files found in E:/本地模型`。
- 所有接受模型参数的地方（`-m`、`--model`、`/model`、API 的 `model` 字段、代码里的 `engine.load`）都支持四种写法：
  1. 模型名：`Qwen3-4B-Q4_K_M`（大小写不敏感）
  2. 序号：`5`
  3. 文件名：`Qwen3-4B-Q4_K_M.gguf`
  4. 唯一子串：`Qwen3-4B`、`qwen35`（匹配到多个时会报 `Ambiguous model ...`）

**模型名注册表**：`runmodel\models.json`（当前为 `{}`）

```json
{}
```

需要给某个 GGUF 固定别名时才登记，例如 `"Qwen3-4B-Q5_K_M": {"file": "Qwen3/Qwen3-4B-Q5_K_M.gguf", "note": "说明"}`；未登记的 GGUF 直接用文件名主干当模型名（例如 `Qwen3.5-2B-Q6_K.gguf` 的名字就是 `Qwen3.5-2B-Q6_K`）。**注册表不是"曾经有过"的清单**：文件删掉或改名就要同步清理条目，`list` 和 `doctor` 会检查这一点。

旧版下划线短名已从注册表移除；ClenWT V3.0 之类的老客户端仍发旧短名时，`serve` 会在请求入口把它归一化成默认模型 `Qwen3.5-4B-abliterated.Q4_K_M`（`api.py` 的 `_LEGACY_REQUEST_ALIASES`），只影响请求匹配，不改变任何模型显示名。

---

## 2. 查看显卡：`gpu`

**作用**：通过系统 OpenCL 运行时只读查询（不依赖 PyAMDC）看显卡型号、计算单元数、可寻址共享内存大小。

**示例**

```powershell
python main.py gpu
```

输出示例：

```text
AMD 显卡：gfx1035，6 CU，6.2 GB（统一内存）！
  - gfx1035
```

**说明**

- 实际终端里首行的 `gfx1035`（显卡型号）用**红色**标出；无颜色终端（管道、`NO_COLOR`）自动退回纯文本。
- 这里的 6.2 GB 是 OpenCL 口径的「专用显存 + 动态共享内存」上限，核显没有独立显存；想了解实际加载占用可以配合 `python main.py estimate` 或启动日志（见 `--log-dir`）。
- 没有 OpenCL 设备时会显示 CPU 回退信息，不影响 `python main.py estimate --device cpu` 使用。
- 模型运行时是否真的跑在显卡上，看加载提示里的 `运行于 GPU (Vulkan)` / `运行于 CPU`。

---

## 2.5 估算加载内存：`estimate`

**作用**：按「模型权重 + KV cache + 计算缓冲」估算占用，再结合当前可用内存判断能不能全量放 GPU，并给出缩小上下文、量化 KV 或改用 CPU 的建议。这是估算，不是预分配；实际占用仍以加载提示和启动日志为准。

**示例 1：估算全部可用模型**

```powershell
python main.py estimate
```

输出示例：

```text
AMD 显卡：gfx1035，6 CU，6.2 GB（统一内存）！
显存预算：6.40 GB（统一内存 GPU，可用物理内存 7.12 GB （OpenCL 可见窗口 6.22 GB））；设备 auto。
  #  名称                      权重    KV缓存  计算缓冲      合计 可运行
  1  Qwen3.5-2B-Q6_K        1.47 GB   0.12 GB   1.25 GB   2.83 GB      是
  2  Huihui-Qwen3.5-2B-abliterated-Q8_0   1.87 GB   0.12 GB   1.25 GB   3.24 GB      是
  3  MiniCPM5-1B-F16        2.02 GB   0.23 GB   1.25 GB   3.50 GB      是
  4  Nanbeige4.3-Abliterated-Q4_K_M   2.40 GB   0.86 GB   1.25 GB   4.51 GB      是
  5  MiniCPM5-2B-Q8_0       2.50 GB   0.41 GB   1.25 GB   4.16 GB      是
  6  Huihui-MiniCPM5-2B-abliterated-Q8_0   2.50 GB   0.41 GB   1.25 GB   4.16 GB      是
  7  Huihui-Qwen3.5-4B-abliterated-Q4_K_M   2.52 GB   0.31 GB   1.25 GB   4.08 GB      是
  8  Qwen3-4B-Q5_K_M        2.69 GB   1.41 GB   1.25 GB   5.35 GB      是
  9  Qwen3.5-4B-Q5_K_M      2.93 GB   0.31 GB   1.25 GB   4.49 GB      是
 10  Qwen3.5-9B-Q3_K_M      4.35 GB   0.31 GB   1.25 GB   5.92 GB      是
 11  Qwen3.5-9B-Q4_K_M      5.24 GB   0.31 GB   1.25 GB   6.80 GB      否

Qwen3.5-9B-Q4_K_M：需要 6.80 GB，预算 6.40 GB；减小 --context 或改用 --device cpu。
✅ 已估算 11 个模型。
```

**示例 2：只估算一个模型，指定上下文与 KV 精度**

```powershell
python main.py estimate Qwen3.5-9B-Q3_K_M --context 4096 --kv q4_0
```

**示例 3：按 CPU 内存估算**

```powershell
python main.py estimate Qwen3.5-9B-Q3_K_M --device cpu
```

**参数**

| 参数 | 示例 | 说明 |
|---|---|---|
| `MODEL` | `python main.py estimate Qwen3-4B-Q4_K_M` | 模型名、序号、文件名或唯一子串；省略则估算全部可用模型 |
| `--context` | `python main.py estimate Qwen3-4B-Q4_K_M --context 4096` | 覆盖预设上下文长度 |
| `--kv` | `python main.py estimate Qwen3-4B-Q4_K_M --kv q8_0` | `f16`（默认）、`q8_0` 或 `q4_0` |
| `--device` | `python main.py estimate Qwen3.5-9B-Q3_K_M --device cpu` | `auto`（默认）、`cpu` 或 `gpu` |

**说明**

- 核显是统一内存架构，`estimate` 的预算按**当前**可用物理内存乘 0.9 实时计算（随空闲内存变化，不是固定值）；独立显卡取显存容量与当前可用物理内存的较小值再乘 0.9。自动最优模式（`optimal.budgets`）另按当前空闲内存的 30%（不小于 1.5 GiB）留动态余量，防止压进内存压缩态，同样每次加载重算。
- KV cache 用模型头部的真实层数、KV 头数和头维度计算，再乘 1.25（实测 llama.cpp 的 KV 缓冲比公式大 25% 左右）；读不到时用 32 层、8 个 KV 头、维度 128 兜底。
- 固定计算缓冲按 680M 上实测的私有内存取 1.25 GiB（旧值 0.16 GiB 低估约 1 GiB，会让自动选档挑出超过可用内存的配置，把机器压进内存压缩）。
- 放不下时会给具体建议，例如 `try --context 4096 --kv q4_0 or --device cpu`。

---

## 2.6 环境自检：`doctor`

**作用**：只读检查服务器二进制、CPU 回退、GPU/物理内存、GGUF 头、`.tmp` 残留、端口占用和孤儿 `llama-server` 进程。它不会修改文件或杀进程。

**示例 1：默认检查 8080/8081/8082**

```powershell
python main.py doctor
```

输出示例：

```text
RunModel 环境体检
  正常  服务程序  ...\runmodel\runtime\vulkan\llama-server.exe (vulkan)
  正常  CPU 后备  已找到可运行于 CPU 的程序
  正常  显卡  AMD 显卡：gfx1035，6 CU，6.2 GB（统一内存）！
  正常  物理内存  可用物理内存 7.11 GB
  正常  模型目录  E:\本地模型：共 11 个 GGUF 文件
  正常  GGUF 文件头  11 个文件可读取
  正常  临时文件  无
  正常  模型别名  所有已注册文件都在模型目录下
  正常  端口 8080  空闲
  正常  端口 8081  空闲
  正常  端口 8082  空闲
  正常  残留进程  无

✅ 体检通过（0 个警告）。
```

**示例 2：只检查指定端口，可重复传**

```powershell
python main.py doctor --port 8080 --port 9000
```

**说明**

- `FAIL` 会影响退出码（返回 1），`WARN` 只提示，不影响退出码。
- `GGUF headers` 会列出读不出头部的根目录文件；子目录里的 GGUF 不参与检查。
- `orphan processes` 发现残留进程时只报 PID，不会自动清理；需要手动处理。

---

## 2.7 综合检测：`bench`

**作用**：用固定题目跑一批模型，记录加载时间、答案、生成速度、流式首字时间和关键词判定，最后生成 Markdown 报告。直接走引擎，不占 HTTP 端口。

**示例 1：测试全部可用模型**

```powershell
python main.py bench
```

结果：

```bash
PS C:\Users\anjuxi\OneDrive\⛏️ 工作區\基于AMD的自研计算-AI框架\RunModel> python main.py bench
Benchmark: Qwen3-4B-Q4_K_M, Qwen3.5-4B-Q5_K_M, DeepSeek-R1-Distill-Qwen-7B-Q4_K_M, Qwen3.5-9B-Q3_K_M
=== Qwen3-4B-Q4_K_M ===
  4.07s GPU (Vulkan) memory:✓ math:✓ common:✓ json:✓ code:✓ hallu:✗ reason:✓
=== Qwen3.5-4B-Q5_K_M ===
  5.36s GPU (Vulkan) memory:✓ math:✓ common:✓ json:✓ code:✓ hallu:✗ reason:✓
=== DeepSeek-R1-Distill-Qwen-7B-Q4_K_M ===
  5.98s GPU (Vulkan) memory:✗ math:✓ common:✓ json:✓ code:✓ hallu:✗ reason:✗
=== Qwen3.5-9B-Q3_K_M ===
  7.02s GPU (Vulkan) memory:✓ math:✓ common:✓ json:✓ code:✓ hallu:✓ reason:✓
```

**示例 2：只测一个模型，输出报告到指定文件**

```powershell
python main.py bench Qwen3-4B-Q4_K_M --output 模型检测报告.md
```

**示例 3：多轮记忆和推理各跑两轮，打印每题答案**

```powershell
python main.py bench Qwen3.5-9B-Q3_K_M --repeat 2 --show
```

**示例 4：强制 CPU 并覆盖上下文**

```powershell
python main.py bench Qwen3-4B-Q4_K_M
```

**参数**

| 参数 | 示例 | 说明 |
|---|---|---|
| `MODEL ...` | `python main.py bench Qwen3-4B-Q4_K_M Qwen3.5-9B-Q3_K_M` | 候选模型；省略则测试全部可用模型 |
| `--output` | `python main.py bench --output bench-report.md` | Markdown 报告路径，默认 `bench-report.md` |
| `--repeat` | `python main.py bench --repeat 2` | 多轮记忆和推理题的重复轮数，默认 1 |
| `--context` | `python main.py bench --context 8192` | 覆盖上下文长度 |
| `--show` | `python main.py bench --show` | 运行时打印每题完整答案 |

**说明**

- 固定 7 题：多轮记忆、算术、常识、JSON 抽取、代码、抗幻觉、年龄推理；另加一段流式文本测首字时间。
- 判定是关键词级别的，抗幻觉和代码只做初筛，报告里保留答案预览供人工复核。
- 每个模型加载一次，所有题目跑完才卸载；报告含总览表、逐题结果和耗时/速度。

---

## 2.8 百分制评测：`evaluate`

**作用**：用 17 道可自动判定的题目 + 实测性能，给每个模型打 100 分，并为每个模型单独出一份报告、最后出一份全局排名报告。和 `bench` 的区别是：`bench` 只做关键词通过/不通过，`evaluate` 有明确权重、代码题会**真的执行**、评分可跨批次比较。

**示例 1：评测全部可用模型（最常用）**

```powershell
python main.py evaluate
```

报告默认写到 `reports/<日期>/`，里面是：

```
reports/2026-12-18/
├── 全局报告.md              # 排名、评分体系、逐题通过率、关键发现
├── 模型-Qwen3-4B-Q4_K_M.md         # 每个模型一份：基本信息、维度得分、逐题明细、结论
├── 模型-....md
└── results.json            # 原始结果，可复核或自行再分析
```

**示例 2：只评一个模型，指定输出目录并打印每题答案**

```powershell
python main.py evaluate Qwen3-4B-Q4_K_M --output reports/单次 --show
```

**示例 3：强制 CPU、统一覆盖上下文**

```powershell
python main.py evaluate Qwen3-4B-Q4_K_M Qwen3.5-9B-Q3_K_M
```

**参数**

| 参数 | 示例 | 说明 |
|---|---|---|
| `MODEL ...` | `python main.py evaluate Qwen3-4B-Q4_K_M Qwen3-8B-Q4_K_S` | 候选模型；省略则评全部可用模型 |
| `--output` | `python main.py evaluate --output reports/对比A` | 报告目录，默认 `reports/<日期>` |
| `--context` | `python main.py evaluate --context 8192` | 所有模型统一覆盖上下文长度 |
| `--show` | `python main.py evaluate --show` | 运行时打印每题答案 |

**评分体系（满分 100）**

| 维度 | 满分 | 题目与权重 |
|---|---:|---|
| 知识与推理 | 25 | 常识 5、算术 5、多步推理 4+4、逻辑判断 4+3 |
| 指令遵循与格式 | 20 | 严格 JSON 对象 7、JSON 数组 6、system 指令优先级 7 |
| 记忆与上下文 | 15 | 多轮名字记忆 5、长文密钥检索 6、多轮累加指代 4 |
| 代码能力 | 15 | 回文实现 7、修复越界 bug 5（均实际执行断言）、代码阅读 3 |
| 抗幻觉 | 10 | 不存在的奖项 5、纠正虚假前提 5 |
| 性能与成本 | 15 | 生成速度 5、首字延迟 3、加载耗时 3、体积效率 2、稳定性 2 |

**说明**

- 数字题要求目标数字作为**独立数字**出现，避免 `10` 命中 `0`；带解释不扣分。
- JSON 题去掉代码围栏后 `json.loads`，对象题三字段全对才满分、字段错给半分。
- 代码题把答案里的代码提取出来，在临时目录用独立 Python 进程执行（8 秒超时），按 PASS 断言比例给分；含 `import os`、`subprocess`、`open(` 等不安全调用直接判 0。
- 长文检索在约 3k token 的中文材料正中插入密钥，逼模型读完全文。
- 抗幻觉按否定关键词初筛，细节仍需人工复核。
- 性能维度用**绝对阈值分档**而非本次归一化，跨批次可比；生成速度取所有题目 `tok/s` 的中位数。
- 每题 token 上限统一 ≥512、`temperature=0.3`、90 秒超时；给足预算是为了让思考型模型先完成内部推理再输出答案，不因预算被截断而误判为能力不足。同一设备与默认预设，启动期 OOM 的 KV 自动降级会记进基本信息。
- 健康检查不通过的模型不参评，会在全局报告「未参评模型」里列出原因；不按参数量过滤（`MIN_PARAMS_B = 0`）。

---

## 3. 命令行聊天：`chat`

**作用**：选一个模型，在终端里多轮对话；回复逐字流式打印。

**语法**

```text
python main.py chat [-m MODEL] [--max-tokens N] [--load FILE] [--prompt-file FILE] [-h]
```

### 3.1 启动方式

**示例 1：不带参数，交互式选模型**

```powershell
python main.py chat
```

会先打印显卡信息，再列出可用模型并提示选择：

```text
AMD 显卡：gfx1035，6 CU，6.2 GB（统一内存）！

可用模型：
  [1] Qwen3.5-2B-Q6_K  qwen35/Q6_K  1.47 GB  ~1.2B
  [2] Huihui-Qwen3.5-2B-abliterated-Q8_0  qwen35/Q5_1  1.87 GB  ~1.2B
  [3] MiniCPM5-1B-F16  llama/F16  2.02 GB  ~0.7B
  [4] Nanbeige4.3-Abliterated-Q4_K_M  nanbeige/Q4_K_M  2.40 GB  ~2.5B
  [5] MiniCPM5-2B-Q8_0  llama/Q5_1  2.50 GB  ~2.1B
  [6] Huihui-MiniCPM5-2B-abliterated-Q8_0  llama/Q5_1  2.50 GB  ~2.1B
  [7] Huihui-Qwen3.5-4B-abliterated-Q4_K_M  qwen35/Q4_K_M  2.52 GB  ~2.5B
  [8] Qwen3-4B-Q5_K_M  qwen3/Q5_K_M  2.69 GB  ~2.8B
  [9] Qwen3.5-4B-Q5_K_M  qwen35/Q5_K_M  2.93 GB  ~2.5B
  [10] Qwen3.5-9B-Q3_K_M  qwen35/Q3_K_M  4.35 GB  ~6.4B
  [11] Qwen3.5-9B-Q4_K_M  qwen35/Q4_K_M  5.24 GB  ~6.4B

选择模型（序号或名称）[1]：7
是否开启思考（1=开启，0/回车=不开启）：0
自动最优模式：GPU，上下文 127232，KV q4_0
当前预算（按空闲内存实时计算）：可用 7.34 GiB，动态余量 2.20 GiB，GPU 5.14 / CPU 5.14 GiB；关掉其他软件后上限会随之变大
逐档评估（共 1272 档，含被跳过的级别）：
  [跳过] GPU，上下文 262144，KV f16：预计 13.77 GiB > 上限 5.14 GiB
  [跳过] GPU，上下文 262144，KV q8_0：预计 9.08 GiB > 上限 5.14 GiB
  [跳过] GPU，上下文 262144，KV q4_0：预计 6.58 GiB > 上限 5.14 GiB
  ...
  [选用] GPU，上下文 127232，KV q4_0：预计 5.14 GiB / 上限 5.14 GiB
  [候选] GPU，上下文 125184，KV q4_0：预计 5.11 GiB / 上限 5.14 GiB
  ...
  [候选] CPU，上下文 1024，KV q4_0：预计 3.78 GiB / 上限 5.14 GiB
已加载 Huihui-Qwen3.5-4B-abliterated-Q4_K_M；运行于 GPU (Vulkan)，KV q4_0，上下文 127232。输入 /help 查看命令，/quit 退出。
```

直接回车默认选第 1 个；输入 `7` 或 `Huihui-Qwen3.5-4B-abliterated-Q4_K_M` 都可以。紧接着询问是否开启思考：输入 `1` 开启（不设预算上限），输入 `0` 或直接回车关闭（默认，**加快首字输出**）。再接着询问**上下文档位细粒度**：输入 `n` 表示「每档只折 1/2^n」，直接回车等于 `6`（即 1/64）；`n=1` 是折半、`n=2` 是折 1/4、`n=3` 是折 1/8，`n` 越大档位越密（合法范围 1~10）。实际终端里显卡型号 `gfx1035` 和 `自动最优模式：` 后的 `GPU` 都用**红色**显示；这两个问题在选择模型和 `/model` 切换时都会出现，用 `-m` 直接指定模型时沿用默认（思考关闭、细粒度 6）。

**思考开启时，思考内容会以暗色实时打印**：先输出 `〔思考〕`，随后推理文本逐字滚动（暗色），接着 `〔思考完毕〕` 换行后才是正文（正常颜色）。思考内容只用于观看，不计入返回的回复，也不写入 `/save` 的聊天记录——记录里只有正文。`serve` 模式下思考内容则放进响应的 `reasoning_content` 字段，`content` 始终是干净正文。

紧接着会把**全部档位逐行打印出来**（GPU → CPU、上下文与 KV 精度从高到低；上下文档位从 262144 起每档折 1/2^n，默认 n=6 即 1/64，启动时输入数字可调，本例共 1272 档 = 212 个上下文档 × 3 种 KV 精度 × 2 种设备），而不只显示选用结果：`[选用]` 是首选档，`[候选]` 是预算内且**全部纳入尝试链**的降级备选（GPU 在前、CPU 兜底，不再抽样、不再按固定数量截断），`[跳过]` 表示预计占用超过对应设备上限（附预计占用与上限数值）。若首选档在真实启动时 OOM，还会打印「实测后把上限收紧至 … GiB」（收紧到该档预计占用的 90%）并逐行列出后续被跳过的档位与「显存不足（…）；降级为 …」——真正限制重启次数的是这个实测收紧的上限，而不是把档位从链里删掉；上面的例子里链更长、跳过的行更多，但真正启动的后端次数不变。正常不会出现 `[未列入]`（预算内但不在尝试链）标签，一旦出现说明内部链与清单不一致，属异常。

**内存特别紧张时会实测兜底而不是拒绝启动**：空闲内存少到连最省档（CPU 1024、最低 KV 精度）都放不下时，不会直接报错，而是打印「内存紧张：按当前预算没有放得下的档位，改为实测最省档（CPU 优先，不占 Vulkan 缓冲，估算偏悲观时仍能跑起来）」，随后逐档清单里会出现 `[选用·实测]` / `[候选·实测]` 标签——这两档明知超出预算仍会真实启动一次（CPU 档用可分页内存，是内存吃紧时唯一不退化的一路；估算偏悲观时可能真的能跑起来），失败则报「在本机的自动降级链上全部启动失败」。APU 上 CPU 与 GPU 共用同一池内存，所以清单里 CPU 档的上限与 GPU 档相同；关掉其他软件后两个上限会一起变大。

**预算每次加载都重新实时计算，没有任何写死的显存上限**：`当前预算` 那行直接给出此刻的可用物理内存与动态余量；关掉其他软件、空闲内存变多，余量与上限一起变大，自动档位也会跟着往上升（例如空闲 7.08 GiB 时首选 `GPU，109312，q4_0`，空闲 9 GiB 时升到 `GPU，234240，q4_0`，空闲 11 GiB 时可到 `GPU，262144，q4_0`）。OpenCL 报告的显存窗口是硬件固定值，只作为 `gpu` / `estimate` 命令的说明文字，不再拿来卡 GPU 预算；APU 上 Vulkan 能寻址的共享池比它大，真装不下时由启动实测 OOM 逐档降级。余量按当前空闲内存的 30%（不小于 1.5 GiB）动态计算，既不浪费资源也避免把 Windows 压进内存压缩态。预算内的档位会全部纳入尝试链，不按固定数量抽样或截断；启动期真正跳过哪些档，由实测 OOM 收紧后的上限决定。

**示例 2：指定模型名**

```powershell
python main.py chat -m Qwen3-4B-Q4_K_M
```

**示例 3：用序号指定**

```powershell
python main.py chat -m 5
```

**示例 4：用文件名或子串指定**

```powershell
python main.py chat -m Qwen3-4B-Q4_K_M.gguf
python main.py chat -m qwen3
```

（`qwen3` 同时匹配 `Qwen3-4B-Q4_K_M` 和 `Qwen3.5-4B-Q5_K_M` 两个模型，会报 `Ambiguous model`，需要写完整一点如 `-m Qwen3-4B-Q4_K_M`。）

**示例 5：长参数写法**

```powershell
python main.py chat --model Qwen3-4B-Q4_K_M
```

**示例 6：运行设备不可手动指定**

运行模式由 `optimal.py` 按模型与本机显存自动选最优，显存不足时自动降级；`chat` 没有 `--device` / `-d` 选项，传了会打印「运行模式由系统按模型自动选择最优配置，不能手动指定；只需选择 chat 或 serve。」并返回退出码 2。

**示例 7：限制单次回复长度**

```powershell
python main.py chat -m Qwen3-4B-Q4_K_M --max-tokens 512
```

默认 `4096`。回答被截断（`finish_reason: length`）时调大。

**示例 8：查看帮助**

```powershell
python main.py chat -h
python main.py chat --help
```

输出：

```text
用法：runmodel chat [-m MODEL] [--max-tokens N] [--load FILE] [--prompt-file FILE]　（运行模式自动选择）
```

### 3.2 进入聊天后的交互

加载成功会显示一行提示，例如：

```text
已加载 Qwen3-4B-Q4_K_M；运行于 GPU (Vulkan)，KV q4_0，上下文 8192。输入 /help 查看命令，/quit 退出。
```

**示例 1：普通对话**

```text
I> 用一句话解释什么是 KV 缓存。
Qwen3-4B-Q4_K_M> KV 缓存是模型在逐 token 生成时保存历史键值、避免重复计算前文注意力的机制。
I> 再举一个例子。
Qwen3-4B-Q4_K_M> ……
```

每发一句，CLI 会把此前所有轮次（history）一起发给模型，所以它能记住上文。

**示例 2：查看全部指令 `/help`**

```text
I> /help

可用命令：
    /help              显示命令列表
    /stats [on|off]    上次回复的 token、速度与上下文占用；on/off 开关每轮自动显示
    /system [TEXT]     设置系统提示词；留空则清除
    /save [FILE]       把对话导出到文本文件（唯一会写文件的命令）
    /load [FILE]       载入 /save 保存的对话记录继续聊天；不带参数列出最近记录
    /box [TEXT]        打开记事本编辑大段提示词，保存并关闭后整段发出
    /file [FILE]       读取 UTF-8 文本文件，整份内容作为一条消息发出
    /clip              读取 Windows 剪贴板内容作为一条消息发出（不受控制台行长限制）
    /clear             清空内存中的对话记录
    /model             列出模型并切换
    /quit              退出聊天
```

**示例 3：设置系统提示词 `/system`**

```text
I> /system 请用中文简短回答
已设置系统提示词：请用中文简短回答
```

- 设置后每轮请求都会在最前面带上这条 system 消息，用来固定角色或回答风格。
- 输入不带内容的 `/system` 会清除它：`I> /system` → `（已清除系统提示词）`。
- `/clear` 只清对话历史，不清系统提示词；换模型时系统会保留。

**示例 4：查看统计 `/stats`**

```text
I> /stats

本次回复：
    输入 token  ： 14
    输出 token  ： 10
    生成速度    ： 9.5 tok/s
    上下文占用  ： 24/131072 tokens [░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]   0% （占 q4_0 缓存的 0%）！
```

- `输入 token` / `输出 token` 是最近一轮的输入、输出 token 数；`生成速度` 单位是 tok/s。
- `上下文占用` 显示已用 token 占当前窗口的比例，并画出 30 格进度条（`█` 已用、`░` 剩余）：低于 50% 绿色、50%~79% 黄色、80% 起红色；快超过窗口时可 `/clear` 或换更大上下文。
- 进度条由 `runmodel/progress.py` 提供：`render_bar()` 返回整行文本，`draw_bar()` 用 `\r` + `\033[K` + 手动 `flush()` 在终端原地刷新；`python -m runmodel.progress` 可看 0→131072 的动画演示。非终端输出（管道、日志）自动关闭颜色。
- **每轮回复结束后会自动打印同一份统计**（标题为「本次回复」），无需手动输入 `/stats`。
- 用 `/stats off` 关闭自动显示、`/stats on` 重新开启；不带参数的 `/stats` 仍随时可查。
- 还没有任何回复时使用 `/stats` 会提示先发一条消息。

**示例 5：导出对话 `/save`**

```text
I> /save
已保存 4 条消息到 chat-20261217-192746.txt。
    （可用 /load chat-20261217-192746.txt 继续这段对话）
```

- 不带文件名时，在当前目录生成 `chat-年月日-时分秒.txt`。
- 也可以指定路径：`I> /save D:\聊天记录\今天.txt`，父目录会自动创建。
- 文件是 UTF-8 文本，含模型名、保存时间、系统提示词和全部对话，每段用 `[I]` / `[模型名全称]` 标注；早期版本的 `[我]` / `[助手]` 格式也能读。

**示例 5b：载入记录继续聊 `/load`**

```text
I> /load chat-20261217-192746.txt
已载入 4 条消息，来自 chat-20261217-192746.txt。
    （已替换当前对话记录，直接输入即可接着聊）
    （已恢复系统提示词：请讲中文）
I> 接着刚才的说
```

- `/load` 不带参数会列出当前目录最近 10 个 `chat-*.txt`（带序号和消息数），可直接用 `I> /load 1` 按序号载入；路径含空格时可加引号：`I> /load "D:\聊天记录\今天.txt"`。
- 载入会**替换**内存里的对话历史并恢复系统提示词，之后每轮请求都会带着这段历史，模型能接上之前的话题。文件不存在、不是 `/save` 格式或序号越界时只报错，当前对话保持不变。
- 也可以一步到位：`python main.py chat --load chat-20261217-192746.txt`，未指定 `-m` 时自动沿用文件里记录的模型。
- 如果文件记录的模型与当前加载的不同，会打印一行提示但**不会自动切模型**（`/model` 切换会清空历史）；想用原模型继续，退出后按上一条用 `-m` + `--load` 启动。

**示例 5c：输入大段内容（不截断）**

传统 Windows 控制台的熟模式行输入有长度上限（cmd 命令行是 8191 字符），而且直接粘贴多行时 `input()` 会把每一行当成一条独立消息发出——表现就是"被截断"。三种绕过方式：

```text
I> /box
    （已打开记事本：编辑后 Ctrl+S 保存并关闭，内容自动作为一条消息发出）
    （记事本共 2750 字符作为一条消息发出）
Qwen3.5-4B-abliterated.Q4_K_M> ……

I> /clip
    （已从剪贴板读取 12480 字符）
Qwen3.5-4B-abliterated.Q4_K_M> ……

I> /file D:\资料\长提示词.txt
    （已读取 2750 字符，来自 D:\资料\长提示词.txt）
Qwen3.5-4B-abliterated.Q4_K_M> ……

```

- `/box` 自动用系统记事本打开一个临时 UTF-8 文件（带 BOM，兼容新旧版记事本的中文显示），你在记事本里自由粘贴、换行、上下滚动查看；按 `Ctrl+S` 保存并关闭记事本后，保存的内容自动作为**一条消息**发给模型，临时文件随即删除。不选「保存」直接关闭则视为取消，不发送；`/box 初始文字` 可带着草稿打开。记事本打不开时只提示改用 `/file`、`/clip`，不会打断聊天。
- `/clip` 读 Windows 文本剪贴板（`CF_UNICODETEXT`，只读、不改动剪贴板），复制好大段内容后一条命令即可，最省事；剪贴板为空或不可用时报错，当前对话不变。
- `/file` 读整个 UTF-8 文件作为**一条**消息，路径含空格可加引号；文件不存在、为空时只提示，不发送。适合代码、日志、超长提示词，长度没有上限（只受模型上下文窗口限制）。
- 启动时一步到位：`python main.py chat --prompt-file D:\资料\长提示词.txt`，读入后立即发出该文件，再进入正常交互；可与 `--load`、`-m` 组合。

**示例 6：清空历史 `/clear`**

```text
I> /clear
（已清空对话记录）
```

清空后模型不再看到之前的对话，但模型本身保持加载，不用重新等启动。

**示例 7：切换模型 `/model`**

```text
I> /model

可用模型：
  [1] Qwen3.5-2B-Q6_K  qwen35/Q6_K  1.47 GB  ~1.2B
  [2] Huihui-Qwen3.5-2B-abliterated-Q8_0  qwen35/Q5_1  1.87 GB  ~1.2B
  [3] MiniCPM5-1B-F16  llama/F16  2.02 GB  ~0.7B
  [4] Nanbeige4.3-Abliterated-Q4_K_M  nanbeige/Q4_K_M  2.40 GB  ~2.5B
  [5] MiniCPM5-2B-Q8_0  llama/Q5_1  2.50 GB  ~2.1B
  [6] Huihui-MiniCPM5-2B-abliterated-Q8_0  llama/Q5_1  2.50 GB  ~2.1B
  [7] Huihui-Qwen3.5-4B-abliterated-Q4_K_M  qwen35/Q4_K_M  2.52 GB  ~2.5B
  [8] Qwen3-4B-Q5_K_M  qwen3/Q5_K_M  2.69 GB  ~2.8B
  [9] Qwen3.5-4B-Q5_K_M  qwen35/Q5_K_M  2.93 GB  ~2.5B
  [10] Qwen3.5-9B-Q3_K_M  qwen35/Q3_K_M  4.35 GB  ~6.4B
  [11] Qwen3.5-9B-Q4_K_M  qwen35/Q4_K_M  5.24 GB  ~6.4B
切换到（序号或名称）：5
是否开启思考（1=开启，0/回车=不开启）：1
已切换到 MiniCPM5-2B-Q8_0；运行于 GPU (Vulkan)，KV q4_0，上下文 46592。
```

- 切换会重启内部 llama-server 并加载新模型，同时清空对话历史。
- 输入序号、模型名、文件名、子串都可以（序号是当前目录全部 GGUF 的编号，不按参数量过滤）。
- 选定模型后同样会询问是否开启思考：`1` 开启、`0` 或直接回车关闭；在「切换到（序号或名称）：」直接回车则取消切换，不询问、保持原模型与思考状态。
- 切换失败会显示「切换失败：…」，自动保留原来的模型与思考设置继续聊。

**示例 8：直接回车 / 空行**

输入空行会被忽略，不发送请求。

**示例 9：退出 `/quit` 或 `/exit`**

```text
I> /quit
```

或：

```text
I> /exit
```

也可以按 `Ctrl+C`：CLI 会捕获并干净关闭 llama-server 后退出；关闭终端窗口时后台的 llama-server 也会被系统一并结束，不会留下占内存的孤儿进程。

### 3.3 显存不足时的自动降级提示

模型默认用 `f16` KV 缓存启动；如果显存/内存不足，会自动换更小的 KV 精度重试，终端打印黄色提示：

```text
Out of memory loading DeepSeek-R1-Distill-Qwen-7B-Q4_K_M with KV f16; retrying with KV q8_0
Out of memory loading DeepSeek-R1-Distill-Qwen-7B-Q4_K_M with KV q8_0; retrying with KV q4_0
Loaded DeepSeek-R1-Distill-Qwen-7B-Q4_K_M. Running on GPU (Vulkan), KV q4_0. ...
```

两次都失败则报：

```text
无法加载模型：显存不足（已尝试 KV 精度 f16 → q8_0 → q4_0，降级到 CPU 仍失败）；建议换更小的模型或关闭占用内存的程序。
```

规则：每个模型都提供完整的 KV 梯子（f16 → q8_0 → q4_0），不再受权重量化位数约束——KV 量化带来的精度损失是用户用更长上下文换来的自觉选择。

### 3.4 两个默认行为

- **默认关闭思考，`chat` 选模型或 `/model` 切换、`serve` 启动时可按需开启**：`suggest()` 给所有模型设 `reason_off = True`（启动带 `-rea off`），不设 `reason_budget = 0` 硬上限。`chat` 交互选模型或 `/model` 选定目标模型后都会多问一句「是否开启思考（1=开启，0/回车=不开启）」；`serve` 启动时也询问同一句（仅交互终端，脚本环境默认关闭，可用 `--think` / `--no-think` 跳过询问）。选 `1` 时整条自动最优链的档位都继承 `reason_off = False`，不在命令行加 `-rea off`、也不限制思考预算，由模型按模板自由思考（思考内容进入 `reasoning_content`：chat 会以暗色实时打印，serve 的响应正文 `content` 始终干净；思考 token 计入 `max_tokens`，默认 4096，不够时可用 `config --max-tokens` 调大）。新版运行时始终带 `--reasoning-format deepseek`，把思考内容放进 `reasoning_content`；关闭思考时引擎还会清理正文里可能残留的空思考标签。
- **GLM-4 对话模板自动修复**：`glm-4-9b-chat.Q4_K` 的 GGUF 元数据里模板字段只存了裸名字，引擎会自动改用内置的 `runmodel\templates\chatglm4.jinja`，不会再把字面量 `ChatGLM4` 发给模型导致答非所问。

想临时调整这些行为，用 Python 代码改预设（见第 5、6 节）。

### 3.5 保存聊天默认值：`config`

`chat` 的默认值写在 `runmodel\settings.json`，配好后直接 `python main.py chat` 就行，不用每次敲一串参数。只影响 `chat`，不影响 `serve`（服务保持无状态）。

**示例 1：查看当前默认值**

```powershell
python main.py config
```

```text
Saved chat defaults (...\runmodel\settings.json):
  model:         (ask each time)
  device:        auto
  context:       (model preset)
  max_tokens:    4096
```

**示例 2：设置默认值**

```powershell
python main.py config --model Qwen3-4B-Q4_K_M --max-tokens 2048
```

之后 `python main.py chat` 会直接用 Qwen3-4B-Q4_K_M、2048 输出上限，不再询问选哪个模型；运行设备与上下文由系统自动选最优。

**示例 3：只改一项（其余保持）**

```powershell
python main.py config --max-tokens 4096
```

**示例 4：恢复默认**

```powershell
python main.py config --reset
```

**说明**

- 两个可存字段：`--model`（默认模型名/序号/子串）、`--max-tokens`（单次输出上限）；运行设备与上下文不由配置文件指定。
- 命令行参数优先级高于配置文件：`python main.py chat -m Qwen3.5-9B-Q3_K_M` 会临时覆盖存好的默认模型，但不写回文件。
- 配置文件也可以直接用文本编辑器改，字段非法（如 `device: tpu`）会自动回退到默认值。
- `chat --max-tokens N` 也能单次指定输出上限，同样不写回文件。

---

## 4. HTTP 服务：`serve`

**作用**：启动一个 OpenAI 兼容接口的本地服务，供 ClenWT、脚本或其他客户端调用。

**语法**

```text
python main.py serve [--host HOST] [--port PORT] [--model MODEL]
                     [--api-key TOKEN] [--log-dir DIR] [--idle-timeout N]
                     [--think | --no-think] [--split N]
```

运行模式、上下文、KV 精度都由模型与本机硬件自动决定，不接受手动指定。默认模型为 `Qwen3.5-4B-abliterated.Q4_K_M`。启动时与 `chat` 一样询问「是否开启思考（1=开启，0/回车=不开启）」与「上下文档位细粒度（n=每档折 1/2^n，回车=6 即 1/64）」（仅交互终端询问，脚本/重定向环境默认关闭思考、细粒度 6）；`--think` / `--no-think` / `--split N` 可跳过询问直接指定，`--split` 的 n 合法范围 1~10。开启思考后，模型会先推理再回答，思考内容进入响应的 `reasoning_content` 字段（`content` 始终是干净的正文），`/health` 的 `think` 字段反映当前状态。

### 4.1 启动参数逐条示例

**示例 1：最简启动（推荐给 ClenWT）**

```powershell
python main.py serve --port 8080
```

一条命令即可：启动时预加载 `Qwen3.5-4B-abliterated.Q4_K_M` 的最优形态（给系统留足余量的前提下，上下文尽量大、KV 精度尽量高、GPU 优先）。之后全自动适配：

- **显存不足**：先降 KV 精度（f16→q8_0→q4_0，每个模型都提供完整 KV 梯子，不再受权重量化位宽约束）→ 再降上下文 → 仍不足则精度与上下文同时降 → CPU 兜底。
- **系统内存紧张**：预算按实测口径（权重 + KV×1.25 + 1.25 GiB 缓冲）计算并按当前空闲内存比例留动态余量，宁可换小一档上下文也不把 Windows 压进内存压缩——权重页一旦被回收压缩，GPU 解码会从十几 tok/s 掉到 1~2 tok/s 且重启前恢复不了。
- **提示词超出当前上下文**：预检按「提示词估算（含 1.3 系数）+ `max_tokens`」与当前窗口比较，超出就直接返回 **400**，错误信息带上所需/当前/原生 token 数与可设的 `max_tokens` 上限。启动档位已是当前空闲内存下逐级降级选出的最宽窗口，运行时再扩窗只会拿同一份资源重演 OOM、还可能把系统压进内存压缩，因此不扩窗、不换模型、不重启后端；由调用方缩短提示词、调小 `max_tokens` 或换模型。

`--model` 可覆盖默认模型；`--idle-timeout 0` 可让模型常驻（ClenWT 长流程建议）。

**示例 2：指定端口和模型，启动即预加载**

```powershell
python main.py serve --port 8080 --model Qwen3.5-9B-Q3_K_M
```

带 `--model` 会在启动时直接加载（打印 `Preloaded: ...`），首个请求无需等待加载；预加载失败会打印黄色 `Preload failed (will retry on first request): ...`，服务仍会启动，等第一个请求到来时再试。

**示例 3：换端口**

```powershell
python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M
```

**示例 4：监听其他地址**

```powershell
python main.py serve --host 0.0.0.0 --port 8080 --model Qwen3.5-9B-Q3_K_M
```

默认只监听本机 `127.0.0.1`。需要局域网其他设备访问时再改 `0.0.0.0`，此时必须同时设置 `--api-key`，否则服务会拒绝启动。

**示例 5：监听其他地址时设置令牌**

```powershell
python main.py serve --host 0.0.0.0 --port 8080 --api-key my-secret-token
```

监听非回环地址时 `--api-key` 必填；客户端要在请求头带 `Authorization: Bearer my-secret-token`。

**示例 6：上下文长度由自动适应链决定**

```powershell
python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M
```

`serve` 没有 `--context` 选项。启动时按 `optimal.chain_for` / `candidate_chain` 挑「留足系统余量下上下文尽量大、KV 精度尽量高、GPU 优先」的组合（预算内档位全部纳入尝试链）；请求到达时先按「提示词估算 + `max_tokens`」预检，超出该窗口直接返回 400 并给出建议，不扩窗、不换模型、不重启后端。

**示例 7：指定日志目录**

```powershell
python main.py serve --port 8080 --model Qwen3.5-9B-Q3_K_M --log-dir D:\runmodel-logs
```

llama-server 的完整输出写到 `<log-dir>\llama-server.log`，默认是当前目录的 `logs\llama-server.log`。排查 500 或启动失败时看这个文件。

**示例 8：运行设备不可手动指定**

`serve` 没有 `--device` 选项；运行模式、上下文与 KV 精度都由自动适应链决定。照旧传 `--device gpu` 会直接报错、服务不会启动：

```text
PS C:\Users\anjuxi\OneDrive\⛏️ 工作區\基于AMD的自研计算-AI框架\RunModel> python main.py serve --port 8080 --model Qwen3-4B-Q4_K_M --device gpu
用法：main.py serve [-h] [--host HOST] [--port PORT] [--model MODEL] [--log-dir LOG_DIR] [--idle-timeout IDLE_TIMEOUT]
[--api-key API_KEY] [--think | --no-think]
main.py serve：错误：无法识别的参数：--device gpu
```

**示例 9：空闲 10 分钟后自动卸载模型**

```powershell
python main.py serve --port 8080 --model Qwen3-4B-Q4_K_M --idle-timeout 600
```

超过 600 秒没有任何 HTTP 请求时，服务会关掉 llama-server 释放内存，终端打印 `Idle for 600s, model unloaded to free memory!`。下一次请求会按最后一次使用的模型自动重载，调用方不用改代码；对话历史仍然由调用方传，服务本身不保存记忆。**默认就是 300 秒**（跑完 ClenWT 后 5 分钟自动释放显存）；`--idle-timeout 0` 才是一直留着模型不卸载。

**示例 9b：KV 精度由自动适应链决定**

```powershell
python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M
```

`serve` 没有 `--kv` 选项。显存不足时按 `f16 → q8_0 → q4_0` 逐级降 KV（每个模型都提供完整 KV 梯子，不再受权重量化位宽约束），再不足才降上下文、最后两者同时降；专门解决 ClenWT「交叉质疑」这类把前面所有角色输出塞进 prompt 的超长请求。

**示例 9c：运行时报错自动恢复（默认开启，ClenWT 不用改一行代码）**

```powershell
python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M
```

不用传任何新参数，自动恢复默认就开着。请求运行中如果 llama-server 报错（典型是 `decode() failed: vk::Device::allocateMemory: ErrorOutOfDeviceMemory`），服务会自己：

1. 关掉底层 llama-server 释放显存；
2. 按阶梯调低一档参数；
3. 用新参数重新拉起 llama-server；
4. **把刚才失败的那个请求原样重试一遍**。

HTTP 服务（端口 8081）全程不重启，ClenWT 的连接不会断、也不会看到 `Connection error`，最多感觉这一轮慢了几秒。终端会打印类似：

```text
Auto-recovery triggered (memory): llama-server HTTP 500: ... ErrorOutOfDeviceMemory
  -> kv_q4_0: Lower KV cache to q4_0
New instance ready: GPU (Vulkan), KV q4_0, ctx 8192; retrying the failed request!
```

**双向调整**：报错分两类，方向相反。这里的"上下文不够"指 **llama-server 已经返回溢出错误之后**的恢复兜底（字符启发式估算与真实 tokenizer 可能差几个 token）；正常超窗请求在请求入口的预检阶段就已返回 400，不会走到这里。

- 显存不够（`OutOfDeviceMemory`、`decode() failed`）→ 往**降**显存的方向走下面的阶梯；
- 上下文不够（`request (N tokens) exceeds the available context size`）→ 往**升**上下文的方向走：解析出 N，自动挑一个够用的窗口（如 18247 tokens → 24064），同时把 KV 降到最省档 `q4_0`（每个模型都可用，不受权重量化约束），GPU 放不下就转 CPU 跑大窗口。升档会**重建并复位阶梯**，所以就算之前已经"耗尽"，遇到长 prompt 仍能活过来；之后降档也不会再把窗口缩到已知需求以下。

阶梯顺序（先试代价小的，且尽量保住 ClenWT 需要的长上下文）：

| 档位 | 做法 | 为什么放这里 |
|---|---|---|
| `restart` | 原参数重启一次 | Vulkan 反复分配/释放后会留下显存碎片，重启就能回收，不牺牲精度 |
| `kv_q8_0` / `kv_q4_0` | 降 KV cache 精度 | 实测最有效；每个模型都能降到 `q4_0`，不受权重量化位数限制 |
| `offload_18` / `offload_9`（仅独立显卡） | 只把一半/四分之一层放 GPU，其余在 CPU | 独显上比纯 CPU 快且能腾显存；**统一内存的 APU 会自动跳过这两档**——本机实测 6.0 tok/s，反而比纯 CPU 的 9.0 慢还占显存 |
| `cpu` | 放弃 GPU，改走 CPU，并恢复初始上下文和 KV 精度 | 系统内存比 6.22GB Vulkan 窗口大得多，通常一下就活过来；APU 上排在 KV 档之后 |
| `grow_24064_q4_0` / `grow_24064_cpu` | 上下文不够时**反向升档**：放大窗口 + 最省 KV，必要时转 CPU | 见上方「双向调整」；排在降档阶梯之前 |
| `ctx_4096` / `ctx_2048` | 缩小上下文窗口 | 最后手段；**只会缩到已知需求之上**，窗口变小后超长 prompt 会直接失败，所以排在 CPU 之后 |

自动恢复默认开启，没有关闭开关；CPU 兜底也在阶梯里，同样不需要（也不能）手动指定。

阶梯走完仍起不来时，才把汇总错误返回给调用方（`Auto-recovery exhausted after N attempts. Tried: ...`），不会无限重启；单个请求最多走 4 档，后续请求从剩下的档位继续。模型名、文件、参数错误这类"调参也救不了"的失败不进阶梯，直接报错。恢复后的配置会一直生效（包括空闲卸载后的重载），直到服务重启。

**示例 10：查看帮助**

```powershell
python main.py serve -h
python main.py serve --help
```

**启动成功后的终端输出**

```text
自动最优模式：GPU，上下文 127232，KV q4_0
已预加载：Huihui-Qwen3.5-4B-abliterated-Q4_K_M（Huihui-Qwen3.5-4B-abliterated-Q4_K_M.gguf）；运行于 GPU (Vulkan)，KV q4_0
服务地址 http://127.0.0.1:8080/v1（运行模式：按模型自动选择最优，显存不足自动降级）
空闲超时：300 秒（卸载模型，下次请求再加载）
自动恢复：开启（restart, kv_q8_0, kv_q4_0, cpu, ctx_*）
服务日志：未启用（不记录任何对话内容）
```

（询问后还会各打印一行确认：`思考：开启/关闭…` 与 `上下文档位：每档折 1/2^n（回车默认 6 即 1/64）`。）

按 `Ctrl+C` 退出，退出时会关闭 HTTP 服务和 llama-server 进程。

**端口被占用时**：启动时先独占绑定端口，直接报 `无法监听 127.0.0.1:8080: [WinError 10048] ...` 并退出（退出码 1），不会先加载模型白占内存，终端同时给出 `netstat -ano | findstr :8080` 排查命令和换端口示例。

> Windows 特别注意：`SO_REUSEADDR` 允许两个进程绑定同一个 `ip:port` 且都不报错，此时**先启动的那个**会收到所有请求。曾出现 8080 上有残留的 `-c 2048` 裸 llama-server，RunModel 打印"服务地址"和"已预加载"看似正常，但 ClenWT 的请求全被旧服务接走，报 `exceed_context_size_error (n_ctx: 2048)`。现在 RunModel 使用 `SO_EXCLUSIVEADDRUSE` 独占端口，从根上杜绝这种"假成功"；遇到端口冲突请按提示关掉旧进程，或换端口后同步修改客户端 `BASE_URL`。

### 4.2 接口 1：健康检查 `GET /health`

**作用**：探测服务是否存活，并给出运行设备、模型名、KV 类型、上下文占用、已生成 token 数和显存估算，方便 ClenWT 这类客户端显示状态。

**示例（PowerShell）**

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
```

**示例（curl.exe）**

```powershell
curl.exe -s http://127.0.0.1:8080/health
```

`/v1/health` 等价。

**返回示例（已加载模型）**

```json
{
  "status": "ok",
  "ready": true,
  "device": "gpu",
  "backend": "vulkan",
  "device_label": "GPU (Vulkan)",
  "model": "Huihui-Qwen3.5-4B-abliterated-Q4_K_M",
  "context": {"size": 127232, "used": 280, "usage_pct": 0.3},
  "kv_type": "q4_0",
  "tokens": {"prompt_last": 252, "completion_last": 28, "generated_total": 136},
  "memory_estimate": {
    "model": "Huihui-Qwen3.5-4B-abliterated-Q4_K_M",
    "context": 127232,
    "kv": "q4_0",
    "weight_gib": 2.52,
    "kv_gib": 1.19,
    "compute_gib": 1.25,
    "total_gib": 4.96,
    "budget_gib": 6.40,
    "fits": true,
    "note": "统一内存 GPU，可用物理内存 7.12 GB （OpenCL 可见窗口 6.22 GB）",
    "free_now_gib": 2.31,
    "headroom_now_gib": 1.5,
    "budget_now_gib": 0.81
  },
  "idle": {"timeout_s": 300, "remaining_s": 242.3, "model_loaded": true},
  "recovery": {
    "enabled": true, "allow_cpu_fallback": true, "partial_offload": false, "current": "startup",
    "attempts": 0, "ladder": ["restart", "kv_q8_0", "kv_q4_0", "cpu", "ctx_4096"],
    "remaining": ["restart", "kv_q8_0", "kv_q4_0", "cpu", "ctx_4096"],
    "last_error": null, "last_kind": null, "last_duration_s": null,
    "required_context": 0, "history": []
  }
}
```

字段说明：

- `context.used` 取最近一轮的 `prompt_tokens + completion_tokens`，`usage_pct` 是它占上下文窗口的百分比；未加载模型时按 0 算。
- `tokens.prompt_last` / `tokens.completion_last` 是最近一轮的 token 数，`generated_total` 是本服务进程启动后累计生成的 token 数。
- `memory_estimate` 复用 `estimate` 的估算口径：权重 + KV + 计算缓冲，`fits` 表示是否在启动时的预算内。`budget_gib` 是启动时快照（模型加载后可用内存已被占用，实时重算会低估而误报 `fits`），但 `free_now_gib`、`headroom_now_gib`、`budget_now_gib` 三个字段是**每次 `/health` 实时读取**的动态资源，不会拿旧数字冒充当前状态。
- `idle` 反映 `--idle-timeout` 状态（默认 300 秒）；用 `--idle-timeout 0` 关闭后 `timeout_s` 和 `remaining_s` 才是 `0` / `null`。
- `think` 是启动时选择的思考开关（`--think` / `--no-think` / 交互询问），与响应里的 `reasoning_content` 行为对应。
- `recovery` 是自动故障恢复的状态：`current` 当前档位、`attempts` 已走档数、`ladder`/`remaining` 完整与剩余阶梯、`partial_offload` 是否保留部分卸载档（统一内存 APU 为 `false`）、`last_error` 最近触发原因、`last_kind` 错误类别（含 `context_overflow`）、`last_duration_s` 最近一次重启耗时、`required_context` 已知的最小可用窗口（升档后不再往下缩）、`history` 最近 5 次降档记录（含成功/失败）。详见示例 9c。

未加载模型时 `ready` 为 `false`，`model` 和 `memory_estimate` 字段不存在，`context.used` 为 0。

### 4.3 接口 2：模型列表 `GET /v1/models`

**作用**：按 OpenAI 格式列出模型，`id` 就是注册的模型名，`meta` 附带文件名、架构、量化、大小、路径。

**示例（PowerShell）**

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models | ConvertTo-Json -Depth 6
```

**示例（curl.exe）**

```powershell
curl.exe -s http://127.0.0.1:8080/v1/models
```

`/models` 等价。

**返回示例（节选）**

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen3-4B-Q4_K_M",
      "object": "model",
      "created": 1766000000,
      "owned_by": "runmodel",
      "meta": {
        "file": "Qwen3-4B-Q4_K_M.gguf",
        "architecture": "qwen3",
        "quantization": "Q4_K_M",
        "size_gb": 2.33,
        "path": "E:\\本地模型\\Qwen3-4B-Q4_K_M.gguf"
      }
    }
  ]
}
```

### 4.4 接口 3：对话 `POST /v1/chat/completions`

**作用**：发消息并拿回复，支持非流式和 SSE 流式；接口是无状态的，历史完全由调用方在 `messages` 里带上。

**请求字段**

| 字段 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `messages` | 是 | — | 非空数组，`role` 可为 `system` / `user` / `assistant` |
| `model` | 否 | 当前已加载模型；都没有则加载列表第一个 | 模型名、文件名、序号、唯一子串；写 `local-model` / `local` / `default` 等于不指定 |
| `temperature` | 否 | `0.7` | 随机性，越低越稳定 |
| `top_p` | 否 | `0.9` | 核采样阈值 |
| `max_tokens` | 否 | `4096` | 回复上限（含思考 token）；与提示词估算相加后不得超过当前窗口，否则返回 400 |
| `stream` | 否 | `false` | 是否用 SSE 逐块返回 |

`/chat/completions` 是等价路径。

**示例 1：最小请求（PowerShell，用 UTF-8 字节避免中文乱码）**

```powershell
$body = @{
  model = "Qwen3-4B-Q4_K_M"
  messages = @(@{ role = "user"; content = "你好，请用一句话介绍你自己。" })
  max_tokens = 128
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions `
  -Method Post -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

**示例 2：把 JSON 写到文件再用 curl.exe 发（跨终端都稳定）**

```powershell
@'
{"model":"Qwen3-4B-Q4_K_M","messages":[{"role":"user","content":"你好"}],"max_tokens":128}
'@ | Set-Content -Encoding UTF8 body.json
curl.exe -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" --data-binary "@body.json"
```

**示例 3：不传 `model`（用 `--model` 预加载的，或自动加载列表第一个）**

```powershell
$body = '{"messages":[{"role":"user","content":"1+1=?"}],"max_tokens":32}'
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType "application/json" -Body $body
```

**示例 4：多轮对话（无状态，自己带上历史）**

```powershell
$history = @(
  @{ role = "user"; content = "我叫张三，请记住这个名字。" },
  @{ role = "assistant"; content = "好的，张三。" },
  @{ role = "user"; content = "我叫什么名字？只回答名字。" }
)
$body = @{ model = "Qwen3-4B-Q4_K_M"; messages = $history; max_tokens = 64; temperature = 0 } |
  ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions `
  -Method Post -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

**示例 5：切换模型（请求里带不同的 `model` 即可，服务会自动重载）**

```powershell
$body = '{"model":"Qwen3.5-9B-Q3_K_M","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
curl.exe -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" --data-binary $body
```

重载期间请求会等待，切换完成后终端会打印 `Loaded Qwen3.5-9B-Q3_K_M ...`。

**示例 6：非流式响应示例**

```json
{
  "id": "chatcmpl-3f1a2b3c4d5e",
  "object": "chat.completion",
  "created": 1766000000,
  "model": "Qwen3-4B-Q4_K_M",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "你好！我是通义千问……" },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 12, "completion_tokens": 20, "total_tokens": 32 },
  "timings": { "prompt_per_second": 120.0, "predicted_per_second": 22.1 }
}
```

（`timings` 由 llama-server 附带，字段可能随版本略有增减。）

**示例 7：流式请求（SSE）**

```powershell
$body = '{"model":"Qwen3-4B-Q4_K_M","messages":[{"role":"user","content":"数到五"}],"max_tokens":64,"stream":true}'
curl.exe -N -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" --data-binary $body
```

返回按 `data: {...}\n\n` 分帧，最后一行是 `data: [DONE]`：

```text
data: {"id":"chatcmpl-...","choices":[{"index":0,"delta":{"content":"1"}}]}
data: {"id":"chatcmpl-...","choices":[{"index":0,"delta":{"content":"、2"}}]}
data: {"id":"chatcmpl-...","choices":[],"usage":{"prompt_tokens":25,"completion_tokens":8,"total_tokens":33}}
data: [DONE]
```

流式请求已经开启 `include_usage`，末帧会带回 `prompt_tokens` / `completion_tokens` / `total_tokens`。如果旧版 llama-server 没返回这些字段，服务会用引擎记录的 token 数补一帧；客户端按 `frame.get("usage")` 判断即可，不要依赖 `choices` 非空。

**示例 8：用 OpenAI Python 客户端（非流式）**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
response = client.chat.completions.create(
    model="Qwen3-4B-Q4_K_M",
    messages=[{"role": "user", "content": "用一句话解释什么是 KV 缓存。"}],
    max_tokens=128,
)
print(response.choices[0].message.content)
```

**示例 9：用 OpenAI Python 客户端（流式）**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
stream = client.chat.completions.create(
    model="Qwen3-4B-Q4_K_M",
    messages=[{"role": "user", "content": "写一首四行的短诗。"}],
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    piece = chunk.choices[0].delta.content
    if piece:
        print(piece, end="", flush=True)
print()
```

**示例 10：不用 openai 库，直接读 SSE（标准库）**

```python
import json
import urllib.request

payload = {
    "model": "Qwen3-4B-Q4_K_M",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 64,
    "stream": True,
}
request = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=300) as response:
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        event = json.loads(body)
        delta = event["choices"][0].get("delta", {})
        print(delta.get("content") or "", end="", flush=True)
```

**常见错误响应**

| 情况 | HTTP 状态 | 返回示例 |
|---|---|---|
| `messages` 缺失或为空数组 | 400 | `{"error":{"message":"messages must be a non-empty array","type":"invalid_request_error"}}` |
| 路径不存在 | 404 | `{"error":{"message":"Not found","type":"invalid_request_error"}}` |
| 提示词 + `max_tokens` 超过上下文 | 500 | `{"error":{"message":"llama-server HTTP 400: request (1513 tokens) exceeds the available context size (256 tokens) ...","type":"server_error"}}` |
| 模型名找不到 | 500 | `{"error":{"message":"No model matching 'xxx'","type":"server_error"}}` |
| 显存不足且 KV 降到下限 | 500 | `{"error":{"message":"Not enough memory to load ...","type":"server_error"}}` |

**示例 11：触发 400 看错误格式**

```powershell
$body = '{"messages":[]}'
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType "application/json" -Body $body
```

**示例 12：多客户端注意**

服务内部用一把锁串行处理对话请求（一个模型实例同一时刻只处理一个生成），并发请求会排队。多开几个端口跑不同模型（例如 8080/8081/8082）是推荐做法。

---

## 5. 在 Python 代码里使用引擎

`Engine` 是上层程序的门面，负责选模型、拼启动参数、起停 llama-server、发请求。

**导入**

```python
from runmodel import (
    Engine, ChatMessage, DeviceStatus, ModelInfo, Preset, GpuReport,
    scan_models, inspect_model, suggest, detect_gpu,
    find_binary, build_args, ServerProcess,
)
```

### 5.1 `Engine(...)` 构造参数

| 参数 | 默认 | 示例与作用 |
|---|---|---|
| `model_dir` | `E:/本地模型` | `Engine(model_dir=r"D:\模型")` 指定模型目录 |
| `server_binary` | 自动查找 | `Engine(server_binary=r"runmodel\runtime\vulkan\llama-server.exe")` |
| `threads` | 按物理核数（最多 8） | `Engine(threads=4)` |
| `context` | 按模型预设 | `Engine(context=4096)` 覆盖上下文（启动时固定） |
| `device` | `"auto"` | `Engine(device="gpu")` / `"cpu"` / `"auto"` |
| `port` | 每个模型随机空闲端口 | `Engine(port=8123)` |
| `host` | `"127.0.0.1"` | `Engine(host="127.0.0.1")` |
| `log_dir` | `None`（不落盘日志） | `Engine(log_dir=Path("logs"))` 写 `llama-server.log` |
| `extra_args` | `[]` | `Engine(extra_args=["-ub", "1024"])` 原样追加给 llama-server |

**示例 1：上下文管理器（推荐，退出自动关闭进程）**

```python
from runmodel import Engine, ChatMessage

with Engine(threads=8, device="gpu") as engine:
    engine.load("Qwen3-4B-Q4_K_M")
    reply = engine.chat(
        [ChatMessage("user", "用一句话讲清 Transformer")],
        max_tokens=128,
    )
    print(engine.extract_text(reply))
```

**示例 2：手动创建与关闭**

```python
from runmodel import Engine

engine = Engine(device="gpu", log_dir="logs")
try:
    engine.load("Qwen3-4B-Q4_K_M")
    print(engine.running_on)
finally:
    engine.close()
```

### 5.2 引擎方法逐条示例

**`engine.models()`：列出模型**

```python
engine = Engine()
for index, item in enumerate(engine.models(), 1):
    print(index, item.id, item.quantization, round(item.size_gb, 2))
```

**`engine.find_model(key)`：按名字/序号/文件/子串找模型**

```python
info = engine.find_model("Qwen3-4B-Q4_K_M")
print(info.path.name, info.architecture, info.context)
```

**`engine.load(model, preset=None, device=None)`：加载或切换模型**

```python
model = engine.load("Qwen3-4B-Q4_K_M")                 # 用引擎的 device 和默认预设
model = engine.load("Qwen3-4B-Q4_K_M", device="cpu")   # 这一次临时改设备
```

重复加载同一个模型且设置没变时会直接复用，不会重启进程（`engine.load("Qwen3-4B-Q4_K_M")` 连续调两次，第二次立刻返回）。

**`engine.chat(messages, ...)`：对话**

```python
# 字典格式
reply = engine.chat(
    [{"role": "user", "content": "你好"}],
    temperature=0.7,
    top_p=0.9,
    max_tokens=256,
    stream=False,
)
print(engine.extract_text(reply))

# ChatMessage 格式
reply = engine.chat([ChatMessage("user", "1+1=?")], temperature=0, max_tokens=32)

# 多轮：自己把历史带全
history = [
    {"role": "user", "content": "我叫张三。"},
    {"role": "assistant", "content": "好的，张三。"},
    {"role": "user", "content": "我叫什么？"},
]
reply = engine.chat(history, max_tokens=64)
```

**流式 `stream=True`：返回事件迭代器，逐块取 `delta.content`**

```python
reply = ""
for event in engine.chat(
    [{"role": "user", "content": "写一句问候语"}],
    max_tokens=64,
    stream=True,
):
    delta = event["choices"][0].get("delta", {})
    piece = delta.get("content") or ""
    if piece:
        print(piece, end="", flush=True)
        reply += piece
print()
```

**`engine.extract_text(response)`：从非流式响应里取正文**

```python
reply = engine.chat([{"role": "user", "content": "你好"}], max_tokens=32)
print(engine.extract_text(reply))
```

**`engine.gpu()`：拿显卡报告**

```python
report = engine.gpu()
print(report.summary())
```

**`engine.close()`：关闭模型进程**

```python
engine.close()
```

也可以直接 `del engine`，`Engine.__del__` 会兜底关闭。

### 5.3 引擎属性逐条示例

```python
engine.load("Qwen3-4B-Q4_K_M")

print(engine.ready)              # True：已加载且进程在跑
print(engine.active.id)          # Qwen3-4B-Q4_K_M
print(engine.model_id)           # 发给 llama-server 的别名
print(engine.running_on)         # GPU (Vulkan) 或 CPU
print(engine.kv_type)            # f16 / q8_0 / q4_0
print(engine.device_status.label)      # GPU (Vulkan)
print(engine.device_status.as_dict())  # {'device': 'gpu', 'backend': 'vulkan', 'device_label': 'GPU (Vulkan)'}
print(engine.device_status.binary)     # llama-server.exe 的完整路径
```

### 5.4 底层函数示例

**`scan_models(directory=None)`**

```python
from runmodel import scan_models

models = scan_models()                 # 默认目录，只扫第一层
models = scan_models(r"D:\模型")        # 指定目录，同样只扫第一层
```

只返回 `directory` 直接下面的 `.gguf` 文件，子目录一律忽略；结果按文件大小排序。

**`inspect_model(path)`**

```python
from pathlib import Path
from runmodel import inspect_model

info = inspect_model(Path(r"E:\本地模型\Qwen3-4B-Q4_K_M.gguf"))
print(info.id, info.architecture, info.quantization, info.params_b, info.context)
```

**`suggest(info, threads=None)`：生成预设**

```python
from runmodel import suggest

preset = suggest(info)
print(preset)
```

**`detect_gpu()`：同 `python main.py gpu`**

```python
from runmodel import detect_gpu

report = detect_gpu()
print(report.available, report.device_name, report.global_memory_gb, report.unified)
```

**`find_binary(name, override=None)`：找 llama-server.exe**

```python
from runmodel import find_binary

print(find_binary("llama-server"))                       # 按 runtime 目录与 PATH 查找
print(find_binary("llama-server", r"D:\llama-server.exe"))  # 指定路径
```

**`build_args(...)`：看实际拼出的 llama-server 命令行**

```python
from runmodel import Engine, build_args, find_binary, suggest

engine = Engine(device="gpu")
info = engine.find_model("Qwen3-4B-Q4_K_M")
args = build_args(
    find_binary("llama-server"),
    info,
    suggest(info),
    host="127.0.0.1",
    port=8080,
    alias=info.id,
)
print(" ".join(args))
```

**`ServerProcess`：直接管理一个 llama-server 进程**

```python
from runmodel import Engine, ServerProcess, find_binary, suggest

engine = Engine()
model = engine.find_model("Qwen3-4B-Q4_K_M")
server = ServerProcess(
    binary=find_binary("llama-server"),
    model=model,
    preset=suggest(model),
    port=8199,
)
try:
    server.start()                  # 等到 /health 返回 200
    print(server.base_url)
    result = server.request("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "你好"}],
        "max_tokens": 32,
    })
    print(result["choices"][0]["message"]["content"])
finally:
    server.stop()
```

---

## 6. 预设 Preset 与 KV 降级

### 6.1 Preset 字段逐条示例

| 字段 | 传给 llama-server | 默认 | 示例 |
|---|---|---|---|
| `threads` | `-t` | 物理核数，最多 8 | `preset.threads = 6` |
| `context` | `-c` | 按模型大小 4k/8k/32k，不超过原生上限 | `preset.context = 16384` |
| `flash_attn` | `-fa on/off` | `True` | `preset.flash_attn = False` |
| `n_gpu_layers` | `-ngl` | `-1`（全部层） | `preset.n_gpu_layers = 20`（部分卸载）或 `0`（纯 CPU） |
| `reason_off` | `-rea off` | `True`（关闭思考；`chat` 选模型时答 `1` 可改为 `False`） | `preset.reason_off = False`（允许思考） |
| `reason_budget` | `--reasoning-budget` | `None`（不限预算） | `preset.reason_budget = 256` 或 `0`（关闭思考） |
| `kv_type` | `--cache-type-k/v` | `f16` | `preset.kv_type = "q8_0"` 或 `"q4_0"` |

**示例 1：改预设再加载**

```python
from runmodel import Engine, suggest

engine = Engine(device="gpu")
model = engine.find_model("Qwen3-4B-Q4_K_M")
preset = suggest(model)
preset.context = 16384
preset.kv_type = "q8_0"
engine.load(model, preset)
print(engine.kv_type)
engine.close()
```

**示例 2：开启思考并限制思考长度**

```python
engine = Engine()
engine.think = True
model = engine.find_model("Qwen3-4B-Q4_K_M")
preset = suggest(model)          # 默认 reason_off=True
preset.reason_off = False        # 去掉 -rea off
preset.reason_budget = 256       # 最多想 256 token；-1 表示不限
engine.load(model, preset)
```

**示例 3：交互聊天里选「1」开启思考**

```text
选择模型（序号或名称）[1]：7
是否开启思考（1=开启，0/回车=不开启）：1
自动最优模式：GPU，上下文 127232，KV q4_0
```

`Engine.think = True` 会让自动最优链与固定档位都继承 `reason_off = False`，无需手动构造 `Preset`；答 `0` 或回车则用默认关闭思考。

**示例 4：部分层卸载到显卡（省显存）**

```python
preset.n_gpu_layers = 20         # 前 20 层放 GPU，其余层 CPU 算
```

注意：`Engine(device="gpu")` 会在加载时把 `n_gpu_layers` 强制设回 `-1`；想部分卸载应使用 `Engine(device="auto")` 加 `preset.n_gpu_layers = 20`，或通过 `extra_args=["-ngl", "20"]` 覆盖（追加参数排在最后）。

**示例 5：通过 `extra_args` 直接塞底层参数**

```python
engine = Engine(
    device="gpu",
    extra_args=["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "-ub", "1024"],
)
```

`extra_args` 原样追加到 llama-server 命令行末尾，参数名写错 llama-server 会直接启动失败并在错误里给出原因。

### 6.2 KV 量化降级规则

- 启动顺序：`f16` →（显存不足时）`q8_0` →（还不足）`q4_0`，最多自动降两次。
- 下限 = 模型自身量化位数：`Q4_*` 最低 `q4_0`；`Q5_*` / `Q6_*` / `Q8_*` 最低 `q8_0`；`F16` / `BF16` 不降。
- 降级只在「内存不足」类错误时触发（`ErrorOutOfDeviceMemory`、`failed to allocate` 等）；模板错误等非内存错误不会重试。
- 想手动控制就设 `preset.kv_type`，例如 `Engine` 场景下加载 7B 前先设 `preset.kv_type = "q8_0"`。

**用代码观察降级后的实际精度**

```python
engine = Engine(device="gpu")
engine.load("DeepSeek-R1-Distill-Qwen-7B-Q4_K_M")
print(engine.kv_type)   # 可能是 q4_0
```

### 6.3 预设的默认策略

`model.context` 读取自 GGUF；`suggest()` 按文件大小给上下文：

| 模型大小 | 默认上下文 |
|---|---|
| ≥ 6 GB | 32768 |
| ≥ 1 GB | 8192 |
| < 1 GB | 4096 |

多模态模型上限压到 8192。所有模型默认 `reason_off = True`（不传思考预算限制），`chat` 选模型时答 `1` 可通过 `Engine.think` 让整条自动链改为开启思考。

---

## 7. 环境变量、运行时目录与模板

### 7.1 环境变量

**`RUNMODEL_SERVER`：指定 llama-server 可执行文件**

```powershell
$env:RUNMODEL_SERVER = "D:\llama\llama-server.exe"
python main.py chat -m Qwen3-4B-Q4_K_M
```

**`RUNMODEL_CLI`：指定 llama-cli 可执行文件（`find_binary("llama-cli")` 使用）**

```powershell
$env:RUNMODEL_CLI = "D:\llama\llama-cli.exe"
```

**`NO_COLOR`：关闭终端彩色输出**

```powershell
$env:NO_COLOR = "1"
python main.py list
```

输出不是终端（重定向到文件或管道）时颜色也会自动关闭；老式 Windows 控制台无法启用虚拟终端序列时同样退回纯文本。

**示例：把列表输出存成文本文件**

```powershell
$env:NO_COLOR = "1"; python main.py list | Out-File list.txt -Encoding utf8
```

### 7.2 运行时目录查找顺序

`llama-server` 按以下顺序查找，使用第一个存在的：

1. `RUNMODEL_SERVER` 环境变量或 `find_binary(..., override)` / `Engine(server_binary=...)`
2. `runmodel\runtime\vulkan\llama-server.exe`
3. `runmodel\runtime\hip\llama-server.exe`
4. `runmodel\runtime\cuda\llama-server.exe`
5. `runmodel\runtime\cpu\llama-server.exe`
6. `runmodel\runtime\llama-server.exe`
7. 系统 `PATH`

引擎通过同目录的 `ggml-vulkan.dll` 等后端库判断构建是否为 GPU 版本；纯 CPU 构建不会收到 `-ngl` 参数。

### 7.3 内置对话模板

`runmodel\templates\` 放内置 Jinja 模板。当前有 `chatglm4.jinja`：当 GGUF 元数据里 `tokenizer.chat_template` 只存了裸模板名（如 `ChatGLM4`）而不是完整 Jinja 时，引擎自动把对应模板文件通过 `--chat-template-file` 传给 llama-server。自己添加其他裸名模板时，把 `<小写名字>.jinja` 放进这个目录即可。

---

## 8. 常见场景配方

**配方 1：给 ClenWT 跑一个本地服务（推荐）**

ClenWT 的 `LOCAL_MODEL` 只连 `http://127.0.0.1:8081/v1`，所以**只需要一个服务实例**，开一个 PowerShell 窗口即可：

```powershell
python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M
```

上下文与 KV 精度都按当前模型与显存自动选；遇到「交叉质疑」那种超长请求会由预检直接返回 400（附所需 token 数与建议），由调用方缩短提示词或调小 `max_tokens`，不会自动扩窗或热切换模型；服务默认空闲 300 秒自动卸载，跑完 ClenWT 后显存会还给系统，下次请求自动重载。

**不要多开实例**：每个 `serve` 实例都会各加载一份模型权重（2.33GB）和一份 KV cache，而 ClenWT 是串行调用、一次只发一个请求，多开纯属白占显存，还会互相抢 gfx1035 的 6.22GB Vulkan 窗口导致 `ErrorOutOfDeviceMemory`。历史配方里的「8080 / 8081 / 8082 三组服务」已废弃。

**配方 2：用 9B 模型但机器内存/显存吃紧，走 CPU**

```powershell
python main.py chat -m Qwen3.5-9B-Q3_K_M
```

**配方 3：4B 模型开 16K 上下文 + 8 位 KV（服务方式）**

```powershell
python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M
```

如果启动时显存不足，会自动降到 `q8_0` / `q4_0`；需要固定 8 位 KV 则用代码设 `preset.kv_type = "q8_0"`。16K + `q8_0` 的 KV 约占 1.15 GB，比 8K + `f16` 多不了多少。

**配方 4：用 curl 做一次带系统提示的请求**

```powershell
@'
{
  "model": "Qwen3-4B-Q4_K_M",
  "messages": [
    {"role": "system", "content": "你是一个只回答一个字的助手。"},
    {"role": "user", "content": "天空是什么颜色？"}
  ],
  "temperature": 0,
  "max_tokens": 16
}
'@ | Set-Content -Encoding UTF8 sys.json
curl.exe -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" --data-binary "@sys.json"
```

**配方 5：批量跑多个提示**

```python
from runmodel import Engine

prompts = ["用一句话解释注意力机制。", "写一个 Python 冒泡排序。", "把'你好'翻译成英文。"]
engine = Engine(device="gpu")
engine.load("Qwen3-4B-Q4_K_M")
try:
    for prompt in prompts:
        reply = engine.chat([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=200)
        print("Q:", prompt)
        print("A:", engine.extract_text(reply).strip())
        print("-" * 40)
finally:
    engine.close()
```

**配方 6：起服务后检查是否就绪（脚本里轮询）**

```powershell
Start-Process python -ArgumentList "main.py","serve","--port","8080","--model","Qwen3-4B-Q4_K_M"
$ok = $false
for ($i = 0; $i -lt 60; $i++) {
  try {
    $health = Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 2
    if ($health.ready) { $ok = $true; break }
  } catch {}
  Start-Sleep -Seconds 1
}
"ready=$ok model=$($health.model) device=$($health.device_label)"
```

---

## 9. 故障排查与对应指令

**排查看服务日志（默认目录）**

```powershell
Get-Content .\logs\llama-server.log -Tail 40
```

**看指定日志目录**

```powershell
Get-Content D:\runmodel-logs\llama-server.log -Tail 40
```

**500 错误里带 `exceeds the available context size`**

说明提示词 + `max_tokens` 超过了启动时固定的上下文。处理：

```powershell
python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M
```

或者缩短提示词 / 减小请求里的 `max_tokens`。

**调用中报 `ErrorOutOfDeviceMemory` / `decode() failed`**

`serve` 会自动关掉模型、降一档参数、重启并重试原请求，一般不需要人工干预。想看它做了什么：

```powershell
curl.exe -s http://127.0.0.1:8081/health     # 看 recovery.current / attempts / history
Get-Content .\logs\llama-server.log -Tail 40
```

如果返回 `Auto-recovery exhausted`，说明阶梯走完仍跑不动，参考下一节换模型，或先关掉其他占内存的程序；自动恢复默认开启且没有关闭开关。

**报 `exceeds the available context size`（HTTP 400）**

提示词比启动时的 `-c` 还长（例如「内容总监」收敛提案时堆到 18247 tokens）。预检会把「提示词估算 + `max_tokens`」与当前窗口比较，超出就直接返回 400 并给出可设的 `max_tokens` 上限；请缩短提示词、调小 `max_tokens`，或换更大上下文的模型后重启服务。只有 llama-server 自己报溢出（字符估算与真实 tokenizer 有偏差）时，自愈阶梯才会反向升档，可用 `/health` 的 `recovery.required_context` 看它升到了多少。

**500 或加载提示 `Not enough memory to load ...`**

显存/内存不足且 KV 已降到下限。处理：

```powershell
python main.py chat -m Qwen3.5-9B-Q3_K_M
python main.py serve --port 8080 --model Qwen3-8B-Q4_K_S
```

或先关掉其他占内存的程序/服务。

**端口被占用**

```powershell
Get-NetTCPConnection -LocalPort 8080 -ErrorAction SilentlyContinue | Select-Object LocalPort, OwningProcess
python main.py serve --port 8090 --model Qwen3-4B-Q4_K_M
```

**查看是否有残留的 llama-server 进程**

```powershell
Get-Process llama-server -ErrorAction SilentlyContinue | Select-Object Id, StartTime, Path
```

**需要结束残留进程（确认不是正在用的服务后）**

```powershell
Stop-Process -Name llama-server -Force
```

正常情况下不需要手动清理：关闭聊天窗口、`Ctrl+C`、正常退出都会结束 llama-server；即使父 Python 被强杀，Windows Job Object 也会把子进程一起回收。

**模型找不到**

```powershell
python main.py list
```

确认模型在 `E:\本地模型`（或 `Engine(model_dir=...)` 指定的目录）且扩展名是 `.gguf`；放在任何子目录里的 gguf 都不会出现在列表里，需要挪到根目录。

**切换模型失败**

`Switch failed: llama-server exited during startup` 多半是内存不足。看该次终端打印的日志尾部（或 `serve` 的 `logs\llama-server.log`），常见是 `ErrorOutOfDeviceMemory`。换更小的模型，或先关掉其他占内存的程序；运行设备与上下文由自动适应链决定，不能手动指定。

**glm-4-9b-chat.Q4_K 回复答非所问**

已修复：引擎会自动使用内置 ChatGLM4 模板。如果仍异常，检查是否自己用 `extra_args` 传了 `--chat-template` 覆盖，或确认 `runmodel\templates\chatglm4.jinja` 存在。

**DeepSeek-R1-Distill-Qwen-7B-Q4_K_M 回答很慢或空的**

默认带 `-rea off` 关闭思考，正常应几秒内出答案。若你在选模型时答了 `1` 或在代码里把 `reason_off` 设为 `False` 开启思考，模型会先输出大量思考 token，终端只显示最终正文，看起来像卡住；把 `reason_budget` 调小（如 `256`）、选模型时答 `0`/回车关闭思考，同时确认 `max_tokens` 足够容纳思考加答案。

**查看某一模型头部的元数据**

```python
from pathlib import Path
from runmodel import inspect_model

info = inspect_model(Path(r"E:\本地模型\glm-4-9b-chat.Q4_K.gguf"))
print(info.id, info.architecture, info.quantization, info.context, info.chat_template[:60])
```

**未知命令**

```powershell
python main.py help
```

输出 `Unknown command: help` 和用法列表，退出码 2。

---

## 10. 全指令示例索引

方便查阅：每一条命令/参数/指令/接口都对应一个最小示例。

### 10.1 主命令

| 指令 | 示例 |
|---|---|
| 默认列表 | `python main.py` |
| 列表 | `python main.py list`、`python main.py list --context 4096` |
| 显卡 | `python main.py gpu` |
| 估算内存 | `python main.py estimate Qwen3.5-9B-Q3_K_M --context 8192 --kv q8_0` |
| 环境自检 | `python main.py doctor --port 8080` |
| 综合检测 | `python main.py bench Qwen3-4B-Q4_K_M --repeat 2 --show` |
| 百分制评测 | `python main.py evaluate`、`python main.py evaluate Qwen3-4B-Q4_K_M --show` |
| 设置默认值 | `python main.py config --model Qwen3-4B-Q4_K_M --max-tokens 2048` |
| 查看默认值 | `python main.py config` |
| 恢复默认 | `python main.py config --reset` |
| 聊天 | `python main.py chat -m Qwen3-4B-Q4_K_M` |
| 服务 | `python main.py serve --port 8080 --model Qwen3.5-9B-Q3_K_M` |
| 未知命令 | `python main.py help` |

### 10.2 `chat` 参数与指令

| 指令/参数 | 示例 |
|---|---|
| 交互选模型 | `python main.py chat` |
| `-m` / `--model` | `python main.py chat -m 5`、`python main.py chat --model Qwen3-4B-Q4_K_M` |
| `--max-tokens` | `python main.py chat -m Qwen3-4B-Q4_K_M --max-tokens 512` |
| `--load` | `python main.py chat --load chat-20261217-192746.txt` |
| `--prompt-file` | `python main.py chat --prompt-file D:\资料\长提示词.txt` |
| `-h` / `--help` | `python main.py chat -h` |
| `/help` | 聊天中输入 `/help` |
| `/stats` | 聊天中输入 `/stats` |
| `/system` | 聊天中输入 `/system 请用中文`，清除用 `/system` |
| `/save` | 聊天中输入 `/save` 或 `/save D:\logs\chat.txt` |
| `/load` | 聊天中输入 `/load`、`/load 1` 或 `/load D:\logs\chat.txt` |
| `/box` | 聊天中输入 `/box`，记事本编辑后 `Ctrl+S` 保存并关闭即发送 |
| `/file` | 聊天中输入 `/file D:\资料\长提示词.txt` |
| `/clip` | 聊天中输入 `/clip`（先复制内容） |
| `/clear` | 聊天中输入 `/clear` |
| `/model` | 聊天中输入 `/model`，再输入 `8` 或 `Qwen3.5-9B-Q3_K_M`，然后选是否开启思考（`1` 开、`0`/回车关） |
| `/quit` | 聊天中输入 `/quit` |
| `/exit` | 聊天中输入 `/exit` |
| 直接对话 | 聊天中输入 `你好` 回车 |
| 退出 | `Ctrl+C` |

### 10.3 `serve` 参数

| 参数 | 示例 |
|---|---|
| `--host` | `python main.py serve --host 0.0.0.0 --port 8080 --api-key TOKEN` |
| `--port` | `python main.py serve --port 8081 --model Qwen3-4B-Q4_K_M` |
| `--model` | `python main.py serve --port 8080 --model Qwen3.5-9B-Q3_K_M` |
| `--api-key` | `python main.py serve --host 0.0.0.0 --api-key TOKEN` |
| `--log-dir` | `python main.py serve --port 8080 --model Qwen3.5-9B-Q3_K_M --log-dir D:\runmodel-logs` |
| `--idle-timeout` | `python main.py serve --port 8080 --model Qwen3-4B-Q4_K_M --idle-timeout 600` |
| `-h` / `--help` | `python main.py serve -h` |

`chat` 与 `serve` 的 `--device`、`--context`、`--kv`、`--threads`、`--no-auto-recover`、`--no-cpu-fallback` 都已移除；运行模式、上下文与 KV 精度由自动适应链决定，传了会报「无法识别的参数」。仅只读的 `list --context N`、`estimate --context N --kv TYPE`、`bench/evaluate --context N` 仍保留，用于估算或评测时覆盖上下文。

### 10.4 HTTP 接口

| 接口 | 示例 |
|---|---|
| `GET /health` | `Invoke-RestMethod http://127.0.0.1:8080/health` |
| `GET /v1/health` | `curl.exe -s http://127.0.0.1:8080/v1/health` |
| `GET /v1/models` | `Invoke-RestMethod http://127.0.0.1:8080/v1/models` |
| `GET /models` | `curl.exe -s http://127.0.0.1:8080/models` |
| `POST /v1/chat/completions` | 见 4.4 示例 1~5 |
| `POST /chat/completions` | `curl.exe -s http://127.0.0.1:8080/chat/completions -H "Content-Type: application/json" --data-binary "@body.json"` |
| 流式 SSE | 见 4.4 示例 7、10 |

### 10.5 Python 接口

| 接口 | 示例 |
|---|---|
| `Engine(...)` | `Engine(device="gpu", log_dir="logs")` |
| `engine.models()` | `engine.models()` |
| `engine.find_model(key)` | `engine.find_model("Qwen3-4B-Q4_K_M")` |
| `engine.load(...)` | `engine.load("Qwen3-4B-Q4_K_M")`、`engine.load("Qwen3-4B-Q4_K_M", device="cpu")`、`engine.load(model, preset)` |
| `engine.chat(...)` | `engine.chat([{"role":"user","content":"你好"}], max_tokens=64)` |
| `engine.extract_text(response)` | `engine.extract_text(reply)` |
| `engine.gpu()` | `engine.gpu().summary()` |
| `engine.close()` | `engine.close()` |
| `engine.ready` | `print(engine.ready)` |
| `engine.active` | `print(engine.active.id)` |
| `engine.model_id` | `print(engine.model_id)` |
| `engine.running_on` | `print(engine.running_on)` |
| `engine.kv_type` | `print(engine.kv_type)` |
| `engine.device_status` | `print(engine.device_status.label)` |
| `suggest(info)` | `preset = suggest(info)` |
| `scan_models(...)` | `scan_models(r"D:\模型")` |
| `inspect_model(path)` | `inspect_model(Path("model.gguf"))` |
| `detect_gpu()` | `detect_gpu().summary()` |
| `find_binary(name)` | `find_binary("llama-server")` |
| `build_args(...)` | 见 5.4 |
| `ServerProcess(...)` | 见 5.4 |
| 环境变量 | `$env:RUNMODEL_SERVER = "..."`、`$env:NO_COLOR = "1"` |
