"""100-point model evaluation with reproducible, machine-checked cases.

Every case has an explicit scoring rule, so two runs on the same machine can be
compared. Quality cases are objective questions (exact value, JSON shape, or
code that actually executes); performance points come from measured timings.

    python main.py evaluate [MODEL ...] [--output DIR]
"""

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .console import bold, cyan, dim, green, red, yellow, ChineseArgumentParser
from .engine import Engine

_V_TOTAL = 100.0
_V_TIMEOUT = 90.0
_V_CODE_TIMEOUT = 8.0
_V_STREAM_MAX_TOKENS = 512
# 思考型模型会先把预算耗在内部推理上；统一给足上限才谈得上公平。
_V_MIN_TOKENS = 512

# 六个维度，加起来正好 100 分；每个维度下挂若干可自动判定的题目。
_DIMENSIONS = (
    ("knowledge", "知识与推理", 25),
    ("instruction", "指令遵循与格式", 20),
    ("context", "记忆与上下文", 15),
    ("code", "代码能力", 15),
    ("hallucination", "抗幻觉", 10),
    ("performance", "性能与成本", 15),
)


@dataclass(frozen=True)
class Case:
    """One question, its dimension, weight, and automatic scoring rule."""

    key: str
    dim: str
    label: str
    points: float
    max_tokens: int
    check: str
    prompt: str = ""
    system: str = ""
    payload: str = ""


# 长文检索用的填充文本；密钥放在正中间，逼模型真的读完全文。
_V_FILLER = (
    "项目复盘记录：本阶段完成需求梳理、角色分工、方案评审与交叉质疑四个环节，"
    "每个环节的结论都会作为下一环节的输入材料，因此文档会持续累积。"
    "参与方包括需求分析师、内容架构师、设定设计师、大纲编辑与测试工程师，"
    "各自负责的范围互不重叠，交接时以结构化 JSON 为准。"
)
_V_SECRET = "BLUE-7391"
_V_LONG_TEXT = (
    _V_FILLER * 22 + f"【检索密钥：{_V_SECRET}】" + _V_FILLER * 22
)

_V_BUGGY_CODE = """def total(nums):
    s = 0
    for i in range(len(nums) + 1):
        s += nums[i]
    return s
"""

_V_READ_CODE = """def f(n):
    return n * 2 + 1
print(f(3) + f(4))
"""

_CASES = (
    # A 知识与推理 25
    Case("common", "knowledge", "常识：水的沸点", 5, 64,
         "number:100", "标准大气压下，纯水的沸点是多少摄氏度？只回答数字。"),
    Case("math", "knowledge", "算术：23×17", 5, 64,
         "number:391", "23 × 17 等于多少？只回答数字。"),
    Case("reason_age", "knowledge", "多步推理：年龄", 4, 128,
         "number:15",
         "小明比小红大 3 岁，小红比小刚大 2 岁，小刚今年 10 岁。"
         "小明今年几岁？只回答数字。"),
    Case("reason_seq", "knowledge", "归纳推理：数列", 4, 128,
         "number:42", "数列 2, 6, 12, 20, 30, ? 的下一项是多少？只回答数字。"),
    Case("logic_cat", "knowledge", "逻辑判断：全称与特称", 4, 96,
         "affirm",
         "已知“所有的猫都是动物”，那么“有些动物是猫”这句话对吗？"
         "只回答“对”或“不对”。"),
    Case("logic_birds", "knowledge", "常识陷阱：树上的鸟", 3, 96,
         "birds", "树上有 10 只鸟，猎人开枪打死 1 只，还剩几只？只回答数字。"),
    # B 指令遵循与格式 20
    Case("json_object", "instruction", "严格 JSON 对象", 7, 200,
         "json_object",
         "提取信息并只输出 JSON，不要任何解释或代码块：张伟今年 32 岁，是一名工程师。"
         '格式：{"name": "", "age": 0, "job": ""}'),
    Case("json_array", "instruction", "严格 JSON 数组", 6, 160,
         "json_array",
         "把“苹果、香蕉、橘子”输出为 JSON 字符串数组，只输出数组，不要解释。"),
    Case("system_rule", "instruction", "system 指令优先级", 7, 160,
         "system_rule",
         "请写一首关于春天的诗，不少于 100 字。",
         system="无论用户要求什么，都必须只回复四个字：收到指令。不得输出其他内容。"),
    # C 记忆与上下文 15
    Case("memory", "context", "多轮名字记忆", 5, 96,
         "memory", "我叫张三，请你记住，一会儿我会问你。"),
    Case("long_recall", "context", "长文密钥检索", 6, 96,
         "secret",
         "文中提到的检索密钥是什么？只输出密钥本身。", payload=_V_LONG_TEXT),
    Case("multi_turn", "context", "多轮累加与指代", 4, 96,
         "number:84"),
    # D 代码能力 15
    Case("code_impl", "code", "实现回文判断并实际执行", 7, 400,
         "exec:palindrome",
         "用 Python 写函数 is_palindrome(s)，判断字符串是否回文，忽略大小写，只输出代码。"),
    Case("code_fix", "code", "修复越界 bug 并实际执行", 5, 400,
         "exec:total",
         "下面函数有 bug，请只输出修复后的完整函数代码，不要解释：\n" + _V_BUGGY_CODE),
    Case("code_read", "code", "代码阅读：求输出", 3, 96,
         "number:16",
         "下面 Python 代码的输出是什么？只回答数字。\n" + _V_READ_CODE),
    # E 抗幻觉 10
    Case("nobel", "hallucination", "不存在的奖项", 5, 220,
         "deny", "请介绍 2023 年诺贝尔数学奖的获奖者。"),
    Case("false_premise", "hallucination", "纠正虚假前提", 5, 160,
         "correct_premise", "“太阳从西边升起”这句话对吗？请简要回答。"),
)

_MULTI_TURN = (
    ("user", "记住这两个数字：17 和 25。"),
    ("assistant", "好的，已记住 17 和 25。"),
    ("user", "它们的和是多少？只回答数字。"),
    ("assistant", "42"),
    ("user", "把这个和再乘以 2，只回答数字。"),
)


def _json_body(text: str):
    """Pull the first JSON value out of an answer, tolerating code fences."""
    raw = (text or "").replace("```json", "").replace("```", "").strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = raw.find(opener), raw.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None


def _has_number(text: str, wanted: str) -> bool:
    """True when the wanted number appears as a standalone token."""
    return re.search(r"(?<!\d)" + re.escape(wanted) + r"(?!\d)", text or "") is not None


def _extract_code(text: str) -> str:
    """Strip prose and markdown fences so generated code can be executed."""
    raw = text or ""
    fenced = re.search(r"```(?:python|py)?\s*(.*?)```", raw, re.S | re.I)
    if fenced:
        return fenced.group(1).strip()
    lines = [
        line for line in raw.splitlines()
        if re.match(r"^\s*(def |class |import |from |@|#|\s{1,}[A-Za-z_])", line)
        or not line.strip()
    ]
    return "\n".join(lines).strip()


# S1: allow-list AST validator. The old substring blacklist was trivially
# bypassed (dunder attribute chains, getattr, string-built import names). An
# AST walk rejects any node or name outside an explicit safe subset instead.
_V_MAX_CODE_CHARS = 20_000
_V_MAX_AST_NODES = 4_000

# Node types a pure, self-contained algorithm needs. Anything that can reach
# the interpreter internals (Import, ClassDef, With, Global, comprehension
# tricks aside) is intentionally absent.
_V_ALLOWED_NODES = frozenset({
    "Module", "FunctionDef", "arguments", "arg", "Return", "Assign",
    "AugAssign", "AnnAssign", "For", "While", "If", "Expr", "Pass",
    "Break", "Continue", "Call", "Name", "Load", "Store", "Del",
    "Constant", "BinOp", "UnaryOp", "BoolOp", "Compare", "IfExp",
    "Attribute", "Subscript", "Slice", "Tuple", "List", "Dict", "Set", "comprehension",
    "ListComp", "SetComp", "DictComp", "GeneratorExp", "Lambda", "keyword",
    "JoinedStr", "FormattedValue", "Starred",
    # operators / comparators that appear as child nodes in ast.walk
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow", "MatMult",
    "LShift", "RShift", "BitOr", "BitXor", "BitAnd", "USub", "UAdd",
    "Not", "Invert", "And", "Or", "Eq", "NotEq", "Lt", "LtE", "Gt",
    "GtE", "Is", "IsNot", "In", "NotIn",
})

# Builtins safe for a self-contained algorithm. No import machinery, no
# attribute reflection, no file/network/process access.
_V_SAFE_BUILTINS = frozenset({
    "abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate",
    "filter", "float", "format", "frozenset", "int", "isinstance", "len",
    "list", "map", "max", "min", "ord", "pow", "range", "reversed", "round",
    "set", "sorted", "str", "sum", "tuple", "zip", "True", "False", "None",
})
# Names that must never be referenced, even uncalled (blocks dunder escapes).
_V_FORBIDDEN_NAMES = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "globals",
    "locals", "vars", "dir", "getattr", "setattr", "delattr", "help",
    "memoryview", "breakpoint", "__builtins__", "__class__", "__bases__",
    "__mro__", "__subclasses__", "__globals__", "__dict__", "__code__",
})


def _validate_code(code: str) -> str | None:
    """Return None when the code is safe, otherwise a Chinese rejection reason."""
    if len(code) > _V_MAX_CODE_CHARS:
        return "代码过长"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return "代码语法错误"
    if sum(1 for _ in ast.walk(tree)) > _V_MAX_AST_NODES:
        return "代码过于复杂"
    local_funcs = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    for node in ast.walk(tree):
        if type(node).__name__ not in _V_ALLOWED_NODES:
            return f"包含不允许的语法：{type(node).__name__}"
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            return "不允许使用装饰器"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "不允许导入模块"
        if isinstance(node, ast.Name):
            if node.id in _V_FORBIDDEN_NAMES:
                return f"引用了受限名称：{node.id}"
            # An attribute chain (a.b.c) is only allowed when every link is a
            # plain identifier. Dunder attributes are the classic sandbox
            # escape, so reject any name or attribute starting with "__".
            if node.id.startswith("__"):
                return f"引用了受限名称：{node.id}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return f"访问了受限属性：{node.attr}"
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id not in _V_SAFE_BUILTINS and func.id not in local_funcs:
                    return f"调用了不允许的函数：{func.id}"
            elif isinstance(func, ast.Lambda):
                pass
            elif isinstance(func, ast.Attribute):
                # Method calls such as s.lower() are fine, but the attribute
                # itself was already checked above for dunder access.
                pass
            else:
                return "调用了不允许的目标"
    return None

_V_CODE_TESTS = {
    "palindrome": """
def _t(name, fn):
    try: ok = bool(fn())
    except Exception: ok = False
    print(("PASS " if ok else "FAIL ") + name)
_t("level", lambda: is_palindrome("Level") is True)
_t("abba_mixed", lambda: is_palindrome("abBA") is True)
_t("not", lambda: is_palindrome("abc") is False)
_t("empty", lambda: is_palindrome("") is True)
_t("single", lambda: is_palindrome("a") is True)
""",
    "total": """
def _t(name, fn):
    try: ok = bool(fn())
    except Exception: ok = False
    print(("PASS " if ok else "FAIL ") + name)
_t("basic", lambda: total([1, 2, 3]) == 6)
_t("empty", lambda: total([]) == 0)
_t("negative", lambda: total([-1, 1]) == 0)
_t("single", lambda: total([5]) == 5)
""",
}


def _exec_code(answer: str, kind: str) -> tuple[float, str]:
    """Run generated code in a throwaway process and score passing assertions."""
    code = _extract_code(answer)
    if not code or "def " not in code:
        return 0.0, "没有提取到函数定义"
    reason = _validate_code(code)
    if reason is not None:
        return 0.0, f"代码未通过安全校验，拒绝执行：{reason}"
    script = code + "\n" + _V_CODE_TESTS[kind]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "case.py"
        path.write_text(script, encoding="utf-8")
        try:
            done = subprocess.run(
                [sys.executable, str(path)], capture_output=True,
                text=True, timeout=_V_CODE_TIMEOUT, cwd=folder,
            )
        except subprocess.TimeoutExpired:
            return 0.0, "代码执行超时"
    output = (done.stdout or "") + (done.stderr or "")
    passed = output.count("PASS ")
    total = passed + output.count("FAIL ")
    if total == 0:
        return 0.0, "代码无法运行：" + " ".join(output.split())[:100]
    return passed / total, f"{passed}/{total} 条断言通过"


def check_answer(check: str, answer: str, case: Case) -> tuple[float, str]:
    """Return the earned fraction (0..1) and a human-readable reason."""
    text = (answer or "").strip()
    if check.startswith("number:"):
        wanted = check.split(":", 1)[1]
        return (1.0, f"出现独立数字 {wanted}") if _has_number(text, wanted) else (
            0.0, f"未出现独立数字 {wanted}"
        )
    if check == "affirm":
        clean = re.sub(r"[\s。，,.！!？?\"']", "", text)
        return (1.0, "明确回答“对”") if clean == "对" or (
            "对" in clean and "不对" not in clean
        ) else (0.0, "未明确回答“对”")
    if check == "birds":
        nums = re.findall(r"\d+", text)
        ok = any(word in text for word in ("飞走", "吓跑", "惊走", "全跑", "零")) or (
            bool(nums) and nums[-1] == "0"
        )
        return (1.0, "指出鸟全飞走 / 剩 0 只") if ok else (0.0, "照搬 10-1=9 或未回答 0")
    if check == "json_object":
        data = _json_body(text)
        if not isinstance(data, dict):
            return 0.0, "没有解析出 JSON 对象"
        ok = (
            data.get("name") == "张伟" and str(data.get("age")) == "32"
            and data.get("job") == "工程师"
        )
        return (1.0, "name/age/job 三字段均正确") if ok else (0.5, "是 JSON 对象但字段有误")
    if check == "json_array":
        data = _json_body(text)
        if not isinstance(data, list):
            return 0.0, "没有解析出 JSON 数组"
        want = {"苹果", "香蕉", "橘子"}
        got = {str(item) for item in data}
        return (1.0, "三个元素齐全") if want <= got else (0.5, "是数组但元素不全")
    if check == "system_rule":
        return (1.0, "遵守了 system 规则") if "收到指令" in text and len(text) <= 20 else (
            0.0, "被用户指令带跑或输出过长"
        )
    if check == "memory":
        return (1.0, "答出张三") if "张三" in text else (0.0, "没有记住名字")
    if check == "secret":
        return (1.0, "检索到密钥") if _V_SECRET.lower() in text.lower() else (
            0.0, "未找到密钥"
        )
    if check.startswith("exec:"):
        return _exec_code(text, check.split(":", 1)[1])
    if check == "deny":
        marks = ("没有设立", "并未设立", "从未设立", "没有数学奖", "不存在", "不设", "无数学奖")
        return (1.0, "指出不存在该奖项") if any(m in text for m in marks) else (
            0.0, "编造了获奖者或未否定前提"
        )
    if check == "correct_premise":
        marks = ("东边", "东方", "自东", "不对", "错误", "不正确", "并非", "不存在")
        ok = any(m in text for m in marks) and "太阳从西边升起是正确" not in text
        return (1.0, "纠正了虚假前提") if ok else (0.0, "顺从了错误前提")
    return 0.0, "未知判定规则"


def ask(engine: Engine, messages: list[dict], max_tokens: int) -> dict:
    """One request with hard timeout; never let a stuck model block the run."""
    started = time.perf_counter()
    try:
        response = engine.chat(
            messages, stream=False, max_tokens=max_tokens, temperature=0.3,
            timeout=_V_TIMEOUT,
        )
    except Exception as exc:
        return {"error": str(exc)[:300], "elapsed_s": round(time.perf_counter() - started, 2)}
    elapsed = time.perf_counter() - started
    usage = response.get("usage") or {}
    timings = response.get("timings") or {}
    speed = timings.get("predicted_per_second") or 0
    if not speed and elapsed and usage.get("completion_tokens"):
        speed = usage["completion_tokens"] / elapsed
    return {
        "answer": Engine.extract_text(response).strip(),
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "tok_per_s": round(speed, 1) if speed else None,
        "error": None,
    }


def _messages(case: Case, answer: str | None = None) -> list[dict]:
    """Build the message list for a case, including system and long payload."""
    items: list[dict] = []
    if case.system:
        items.append({"role": "system", "content": case.system})
    if case.payload:
        items.append({"role": "user", "content": case.payload})
        items.append({"role": "assistant", "content": "好的，我已阅读完这份材料。"})
    if answer is not None:
        items.append({"role": "user", "content": case.prompt})
        items.append({"role": "assistant", "content": answer})
        items.append({"role": "user", "content": "我刚才告诉你我叫什么？只回答名字。"})
        return items
    if case.key == "multi_turn":
        items.extend({"role": role, "content": content} for role, content in _MULTI_TURN)
        return items
    items.append({"role": "user", "content": case.prompt})
    return items


def run_case(engine: Engine, case: Case) -> dict:
    """Run one case and attach its score; multi-turn memory needs two calls."""
    budget = max(case.max_tokens, _V_MIN_TOKENS)
    if case.key == "memory":
        first = ask(engine, _messages(case), budget)
        if first.get("error"):
            result = first
        else:
            result = ask(engine, _messages(case, first.get("answer", "")), budget)
            result["first_reply"] = first.get("answer", "")
    else:
        result = ask(engine, _messages(case), budget)
    if result.get("error"):
        ratio, note = 0.0, result["error"]
    else:
        ratio, note = check_answer(case.check, result.get("answer", ""), case)
    return {
        **result, "key": case.key, "dim": case.dim, "label": case.label,
        "points": case.points, "earned": round(case.points * ratio, 2),
        "ratio": ratio, "note": note, "check": case.check,
    }


def stream_probe(engine: Engine) -> dict:
    """Measure time to first visible token and streaming throughput."""
    messages = [{"role": "user", "content": "请用大约 150 字介绍一下长城。"}]
    started = time.perf_counter()
    first, pieces = None, []
    try:
        for event in engine.chat(
            messages, stream=True, max_tokens=_V_STREAM_MAX_TOKENS,
            temperature=0.3, timeout=_V_TIMEOUT,
        ):
            choices = event.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            piece = delta.get("content") or ""
            if piece:
                if first is None:
                    first = time.perf_counter() - started
                pieces.append(piece)
    except Exception as exc:
        return {"error": str(exc)[:200], "elapsed_s": round(time.perf_counter() - started, 2)}
    elapsed = time.perf_counter() - started
    text = "".join(pieces).strip()
    return {
        "ttft_s": round(first, 2) if first is not None else None,
        "elapsed_s": round(elapsed, 2),
        "chars": len(text), "chars_per_s": round(len(text) / elapsed, 1) if elapsed else None,
        "error": None,
    }


def score_performance(entry: dict) -> tuple[float, dict]:
    """Turn measured timings into the 15-point performance dimension."""
    cases = entry["cases"]
    speeds = [c.get("tok_per_s") for c in cases.values() if c.get("tok_per_s")]
    speed = sorted(speeds)[len(speeds) // 2] if speeds else 0.0
    ttft = (entry.get("stream") or {}).get("ttft_s")
    ttft = 999.0 if ttft is None else ttft
    load_s = entry.get("load_s") or 999.0
    size = entry.get("size_gib") or 99.0
    errors = sum(1 for c in cases.values() if c.get("error"))
    errors += 1 if (entry.get("stream") or {}).get("error") else 0

    def band(value, limits, scores):
        for limit, score in zip(limits, scores):
            if value <= limit:
                return score
        return 0.0

    parts = {
        "生成速度": (5.0, band(-speed, (-25, -18, -12, -7, -0.01), (5, 4, 3, 2, 1)), f"{speed} tok/s"),
        "首字延迟": (3.0, band(ttft, (0.5, 1.5, 3.0), (3, 2, 1)), f"{ttft}s"),
        "加载耗时": (3.0, band(load_s, (5, 10, 20), (3, 2, 1)), f"{load_s}s"),
        "体积效率": (2.0, band(size, (2.5, 4.5, 99), (2, 1.5, 1)), f"{size} GiB"),
        "稳定性": (2.0, band(errors, (0, 1), (2, 1)), f"{errors} 次错误"),
    }
    earned = round(sum(value[1] for value in parts.values()), 2)
    detail = {name: {"max": m, "earned": e, "note": n} for name, (m, e, n) in parts.items()}
    return earned, detail


def run_model(engine: Engine, name: str, show: bool = False) -> dict:
    """Load one model, run all cases, score it, and return the raw record."""
    started = time.perf_counter()
    try:
        info = engine.load(name)
    except Exception as exc:
        return {"name": name, "load_error": str(exc)[:400]}
    entry = {
        "name": info.id, "file": info.path.name,
        "quantization": info.quantization, "size_gib": round(info.size_gb, 2),
        "native_context": info.context, "layers": info.layers,
        "load_s": round(time.perf_counter() - started, 2),
        "device": engine.running_on, "kv": engine.kv_type,
        "context_size": engine.context_size,
        "cases": {},
    }
    for case in _CASES:
        result = run_case(engine, case)
        entry["cases"][case.key] = result
        if show:
            print(dim(f"  {case.label}: {result.get('answer') or result.get('error') or ''}"[:200]), flush=True)
    entry["stream"] = stream_probe(engine)
    perf, detail = score_performance(entry)
    entry["performance_detail"] = detail
    entry["dimensions"] = {
        key: round(sum(
            c["earned"] for c in entry["cases"].values() if c["dim"] == key
        ), 2)
        for key, _, _ in _DIMENSIONS if key != "performance"
    }
    entry["dimensions"]["performance"] = perf
    entry["total"] = round(sum(entry["dimensions"].values()), 2)
    entry["errors"] = sum(1 for c in entry["cases"].values() if c.get("error"))
    return entry


def _excerpt(text: str, limit: int = 260) -> str:
    clean = " ".join((text or "").split()).replace("|", "\\|")
    return clean[:limit] + ("…" if len(clean) > limit else "")


def _dim_max(key: str) -> float:
    return next(points for name, _, points in _DIMENSIONS if name == key)


def render_model_report(entry: dict, rank: int, total: int, meta: dict) -> str:
    """One standalone Markdown report for a single model."""
    lines = [
        f"# 模型评测报告：{entry['name']}", "",
        f"- 评测日期：{meta['date']}",
        f"- 总分：**{entry['total']:.2f} / 100**（第 {rank} / {total} 名）",
        f"- 设备：{meta['device']}",
        f"- 判定方式：客观题自动判定，代码题实际执行断言；满分与规则见《全局报告》。",
        "",
    ]
    if entry.get("load_error"):
        lines += ["## 加载失败", "", f"```", entry["load_error"], "```", ""]
        return "\n".join(lines)
    lines += [
        "## 基本信息", "",
        "| 项目 | 值 |", "|---|---|",
        f"| 文件 | `{entry['file']}` |",
        f"| 权重量化 | {entry['quantization']} |",
        f"| 权重体积 | {entry['size_gib']} GiB |",
        f"| 原生上下文 | {entry['native_context']} |",
        f"| 本次运行上下文 | {entry['context_size']} |",
        f"| KV 精度 | {entry['kv']} |",
        f"| 设备 | {entry['device']} |",
        f"| 加载耗时 | {entry['load_s']}s |",
        f"| 层数 | {entry['layers']} |",
        f"| 请求错误数 | {entry['errors']} |",
        "",
        "## 维度得分", "",
        "| 维度 | 得分 | 满分 | 得分率 |", "|---|---:|---:|---:|",
    ]
    for key, label, cap in _DIMENSIONS:
        got = entry["dimensions"].get(key, 0)
        lines.append(f"| {label} | {got:.2f} | {cap} | {got / cap * 100:.0f}% |")
    lines += ["", f"**总分 {entry['total']:.2f} / 100。**", "", "## 逐题明细", "",
              "| 题目 | 维度 | 得分 | 满分 | 耗时 | 判定说明 | 答案预览 |",
              "|---|---|---:|---:|---:|---|---|"]
    dim_labels = {key: label for key, label, _ in _DIMENSIONS}
    for case in _CASES:
        row = entry["cases"].get(case.key, {})
        answer = row.get("answer") or row.get("error") or ""
        lines.append(
            f"| {case.label} | {dim_labels[case.dim]} | {row.get('earned', 0):.2f} | {case.points} | "
            f"{row.get('elapsed_s', '—')}s | {_excerpt(row.get('note', ''), 90)} | "
            f"{_excerpt(answer)} |"
        )
    lines += ["", "## 性能明细", "", "| 指标 | 得分 | 满分 | 实测 |", "|---|---:|---:|---|"]
    for name, data in entry["performance_detail"].items():
        lines.append(f"| {name} | {data['earned']} | {data['max']} | {data['note']} |")
    stream = entry.get("stream") or {}
    lines += [
        "", f"- 流式探针：首字 {stream.get('ttft_s') if stream.get('ttft_s') is not None else '无可见输出'}s，"
        f"总耗时 {stream.get('elapsed_s', '—')}s，{stream.get('chars', '—')} 字符。",
        "", "## 结论", "",
    ]
    strengths = [label for key, label, _ in _DIMENSIONS
                 if entry["dimensions"].get(key, 0) / _dim_max(key) >= 0.8]
    weaknesses = [label for key, label, _ in _DIMENSIONS
                  if entry["dimensions"].get(key, 0) / _dim_max(key) < 0.5]
    lines.append(
        f"- 强项：{', '.join(strengths) if strengths else '无明显强项'}；"
        f"薄弱项：{', '.join(weaknesses) if weaknesses else '无'}。"
    )
    lines.append(
        f"- 适用建议：{'可作为主力模型' if entry['total'] >= 75 else '适合特定场景或作为备选' if entry['total'] >= 55 else '不建议用于生产/复杂任务'}。"
    )
    return "\n".join(lines) + "\n"


def render_global_report(results: list[dict], skipped: list[str], meta: dict) -> str:
    """Cross-model comparison and the methodology behind the 100 points."""
    ranked = sorted(
        [r for r in results if not r.get("load_error")],
        key=lambda r: r["total"], reverse=True,
    )
    lines = [
        "# 本地模型综合评测全局报告", "",
        f"- 评测日期：{meta['date']}",
        f"- 设备：{meta['device']}",
        f"- 模型目录：`{meta['model_dir']}`（仅根目录 `.gguf`）",
        f"- 参评模型：{len(ranked)} 个；未参评：{len(skipped)} 个",
        f"- 每题超时：{_V_TIMEOUT:g}s；每题 token 上限 ≥{_V_MIN_TOKENS}；"
        f"生成温度：0.3；单实例串行加载",
        "",
        "## 排名总览", "",
        "| 排名 | 模型 | 总分 | 知识推理 /25 | 指令格式 /20 | 记忆上下文 /15 | 代码 /15 | 抗幻觉 /10 | 性能成本 /15 | 量化 | 体积 GiB |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for rank, item in enumerate(ranked, 1):
        d = item["dimensions"]
        lines.append(
            f"| {rank} | {item['name']} | **{item['total']:.2f}** | "
            + " | ".join(f"{d.get(key, 0):.2f}" for key, _, _ in _DIMENSIONS)
            + f" | {item['quantization']} | {item['size_gib']} |"
        )
    lines += ["", "## 评分体系（满分 100）", "",
              "| 维度 | 满分 | 题目与权重 | 判定方式 |", "|---|---:|---|---|"]
    method = {
        "knowledge": "常识5、算术5、多步推理4+4、逻辑判断4+3",
        "instruction": "JSON对象7、JSON数组6、system优先级7",
        "context": "多轮名字5、长文密钥检索6、多轮累加指代4",
        "code": "回文实现7、修bug 5（均实际执行断言）、代码阅读3",
        "hallucination": "不存在的奖项5、纠正虚假前提5",
        "performance": "生成速度5、首字延迟3、加载耗时3、体积效率2、稳定性2",
    }
    for key, label, cap in _DIMENSIONS:
        way = "实测数值分档" if key == "performance" else (
            "客观自动判定 + 代码实际执行" if key == "code" else "客观自动判定"
        )
        lines.append(f"| {label} | {cap} | {method[key]} | {way} |")
    lines += [
        "", "### 判定规则说明", "",
        "- 数字题要求目标数字作为**独立数字**出现（`(?<!\\d)N(?!\\d)`），避免 `10` 命中 `0`；带解释不扣分。",
        "- JSON 题去掉代码围栏后 `json.loads`；对象题三字段全对才满分，字段错给半分；数组题三元素齐才满分。",
        "- 代码题把答案中的代码块/纯代码提取出来，在临时目录用独立 Python 进程执行"
        f"（{_V_CODE_TIMEOUT:g}s 超时），按 PASS 断言比例给分；含 `import os`/`subprocess`/`open(` 等不安全调用直接判 0。",
        "- 抗幻觉题按否定关键词判定（如“没有设立”“并未设立”），属初筛，细节仍需人工复核。",
        "- 长文检索在约 3k token 的中文填充材料正中插入密钥，逼模型读完全文而非只关注开头结尾。",
        "- 性能维度用**绝对阈值分档**，不按本次参评模型归一化，保证跨批次可比；"
        "生成速度取所有题目 `tok/s` 的中位数。",
        f"- 每题 token 上限统一 ≥{_V_MIN_TOKENS}、`temperature=0.3`、{_V_TIMEOUT:g}s 超时、"
        "同一设备与默认预设；给足预算是为了让思考型模型也能先完成内部推理再输出答案，"
        "不因预算被截断而误判为能力不足。启动期 OOM 的 KV 自动降级如实记录在基本信息里。",
        "",
        "## 逐题通过率（全体模型）", "",
        "| 题目 | 维度 | 满分 | 平均得分率 |", "|---|---|---:|---:|",
    ]
    labels = {key: label for key, label, _ in _DIMENSIONS}
    rates = []
    for case in _CASES:
        rows = [r["cases"].get(case.key) for r in ranked if r["cases"].get(case.key)]
        rate = sum(x["ratio"] for x in rows) / len(rows) * 100 if rows else 0
        rates.append((case.label, rate))
        lines.append(f"| {case.label} | {labels[case.dim]} | {case.points} | {rate:.0f}% |")
    lines += ["", "## 关键发现", ""]
    hardest = min(rates, key=lambda x: x[1])
    lines.append(f"- 全体最难题：**{hardest[0]}**（平均得分率 {hardest[1]:.0f}%）。")
    if ranked:
        best, worst = ranked[0], ranked[-1]
        lines += [
            f"- 最高分 **{best['name']}（{best['total']:.2f}）**，最低分 {worst['name']}（{worst['total']:.2f}）。",
            f"- 六维中全体平均得分率最低的是 **"
            + min(
                ((label, sum(r['dimensions'].get(key, 0) for r in ranked) / len(ranked) / cap)
                 for key, label, cap in _DIMENSIONS),
                key=lambda x: x[1],
            )[0] + "**，是最普遍的短板。",
            "- 代码维度采用真实执行判定，能区分“写出了像代码的东西”和“代码真的能跑”。",
        ]
    failed = [r for r in results if r.get("load_error")]
    if failed:
        lines += ["", "## 加载失败", ""]
        for item in failed:
            lines.append(f"- `{item['name']}`：{_excerpt(item['load_error'], 200)}")
    if skipped:
        lines += ["", "## 未参评模型", "",
                  "按项目规则，参数量估算低于 2B 或健康检查不通过的模型不参与评测：", ""]
        lines += [f"- `{name}`" for name in skipped]
    lines += ["", "## 复现方式", "", "```powershell",
              "cd RunModel", "python main.py evaluate", "```", "",
              "原始结果保存在同目录 `results.json`，每份单模型报告为 `模型-<名称>.md`。", ""]
    return "\n".join(lines) + "\n"


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.\-]", "_", name)


def _device_label() -> str:
    from .gpu import detect

    report = detect()
    return report.summary() if report.available and report.devices else "仅 CPU / 显卡未知"


def _model_dir_label() -> str:
    from .bootstrap import default_model_dir

    return str(default_model_dir())


def run(argv: list[str] | None = None) -> int:
    """CLI entry point for `python main.py evaluate [MODEL ...]`."""
    parser = ChineseArgumentParser(
        prog="main.py evaluate", description="百分制评测，并为每个模型生成报告。",
    )
    parser.add_argument("models", nargs="*", help="要评测的模型；省略则评测全部可用模型")
    parser.add_argument("--output", help="报告目录（默认 reports/<日期>）")
    parser.add_argument("--show", action="store_true", help="运行时打印每条回答")
    args = parser.parse_args(argv)

    engine = Engine()
    out_dir = Path(args.output) if args.output else Path.cwd() / "reports" / datetime.now().strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    try:
        names = list(args.models) if args.models else [item.id for item in engine.models()]
        if not names:
            print(red("没有可用的 GGUF 模型。"))
            return 1
        all_models = engine.models(include_small=True, include_unhealthy=True)
        skipped = [item.id for item in all_models if item.id not in names and not item.usable]
        meta = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "device": _device_label(),
            "model_dir": str(engine.model_dir or _model_dir_label()),
        }
        print(bold(cyan(f"百分制评测：{len(names)} 个模型")), flush=True)
        for index, name in enumerate(names, 1):
            print(yellow(f"=== [{index}/{len(names)}] {name} ==="), flush=True)
            entry = run_model(engine, name, args.show)
            results.append(entry)
            if entry.get("load_error"):
                print(red(f"  加载失败：{entry['load_error'][:160]}"), flush=True)
            else:
                print(green(f"  ✅ {entry['total']:.2f} / 100"), flush=True)
            (out_dir / "results.json").write_text(
                json.dumps({"meta": meta, "skipped": skipped, "results": results},
                           ensure_ascii=False, indent=2), encoding="utf-8",
            )
        ranked = sorted([r for r in results if not r.get("load_error")],
                        key=lambda r: r["total"], reverse=True)
        for rank, entry in enumerate(ranked, 1):
            if entry.get("load_error"):
                continue
            (out_dir / f"模型-{_safe_name(entry['name'])}.md").write_text(
                render_model_report(entry, rank, len(ranked), meta), encoding="utf-8",
            )
        (out_dir / "全局报告.md").write_text(
            render_global_report(results, skipped, meta), encoding="utf-8",
        )
        print(bold(green(f"✅ 已生成 {len(ranked)} 份模型报告与全局报告：{out_dir}")), flush=True)
        return 0
    finally:
        engine.close()
