"""Offline tests: model discovery, presets, and command assembly.

No GPU or inference required; run with `python -m unittest discover -s tests`.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runmodel import backend
from runmodel.backend import (
    ServerProcess, build_args, effective_device, find_binary, format_http_error,
    is_memory_error, parse_device, select_binary,
)
from runmodel.bench import _CASES, judge, render_markdown, run_model
from runmodel.discovery import (
    MIN_PARAMS_B, ModelInfo, _cached_meta, _registry, alias_for_file, file_changed,
    file_for_alias, inspect_model, registry_conflicts, scan_models, stale_aliases,
)
from runmodel.doctor import Check, check_models, check_ports, port_open, server_processes
from runmodel.engine import (
    DeviceStatus, Engine, _clean_leading_think, _clean_stream, _free_port,
)
from runmodel.estimate import (
    estimate, kv_bytes, memory_budget, suggest_fit,
)
from runmodel.gpu import GpuReport, detect_backend
from runmodel.presets import (
    Preset, kv_fallback_types, next_kv_type, quant_bits, suggest,
)
from runmodel.recovery import (
    RecoveryExhausted, RecoveryManager, Rung, build_growth_rungs, build_ladder,
    classify_failure, context_for, context_overflow_tokens, kv_floor,
)
from runmodel.settings import load_settings, save_settings

MODEL_DIR = Path("E:/本地模型")


class DiscoveryTest(unittest.TestCase):
    def test_scan_finds_models(self):
        if not MODEL_DIR.is_dir():
            self.skipTest("model directory not present")
        models = scan_models(MODEL_DIR)
        self.assertGreater(len(models), 0)
        self.assertTrue(all(m.path.suffix.lower() == ".gguf" for m in models))
        self.assertTrue(all(m.size > 0 for m in models))

    def test_metadata_accurate(self):
        if not MODEL_DIR.is_dir():
            self.skipTest("model directory not present")
        models = {m.path.name: m for m in scan_models(MODEL_DIR)}
        qwen = models.get("Qwen3-4B-Q4_K_M.gguf")
        if qwen:
            self.assertEqual(qwen.architecture, "qwen3")
            self.assertEqual(qwen.quantization, "Q4_K_M")
            self.assertEqual(qwen.layers, 36)
            self.assertGreater(qwen.context, 0)
        mini = models.get("MiniMind2-R1.gguf")
        if mini:
            self.assertEqual(mini.architecture, "llama")
            self.assertEqual(mini.quantization, "F16")

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            inspect_model(MODEL_DIR / "no-such-model.gguf")

    def test_all_ggufs_scanned_with_root_first(self):
        if not MODEL_DIR.is_dir():
            self.skipTest("model directory not present")
        models = scan_models(MODEL_DIR)
        root = MODEL_DIR.resolve()
        self.assertTrue(models)
        self.assertTrue(all(m.path.suffix.lower() == ".gguf" for m in models))
        groups = [0 if m.path.parent.resolve() == root else 1 for m in models]
        self.assertEqual(groups, sorted(groups), "root-level files must come first")
        nested = [m for m in models if m.path.parent.resolve() != root]
        self.assertEqual(
            [m.size for m in nested], sorted(m.size for m in nested),
            "subfolder models must be ordered by size",
        )
        self.assertTrue(all(m.relative for m in models))
        self.assertTrue(all((MODEL_DIR / m.relative).resolve() == m.path.resolve() for m in models))

    def test_duplicate_names_use_relative_path_and_root_first(self):
        a = ModelInfo(MODEL_DIR / "dupe.gguf", "dupe", size=100, alias="Dupe",
                      relative="dupe.gguf", params_b=3.0)
        b = ModelInfo(MODEL_DIR / "70~80分" / "dupe.gguf", "dupe", size=200, alias="Dupe",
                      relative="70~80分/dupe.gguf", params_b=3.0)
        with mock.patch("runmodel.engine.scan_models", return_value=[b, a]):
            engine = Engine()
            self.assertEqual(engine.find_model("dupe").path, a.path)
            self.assertEqual(engine.find_model("70~80分/dupe.gguf").path, b.path)
            self.assertEqual(engine.find_model("70~80分\\dupe.gguf").path, b.path)

    def test_registry_aliases(self):
        # models.json is empty: every GGUF falls back to its file stem, and no
        # stale alias can trigger the "失效别名" warning in `list`.
        self.assertEqual(alias_for_file("Qwen3-4B-Q4_K_M.gguf"), "Qwen3-4B-Q4_K_M")
        self.assertIsNone(file_for_alias("Qwen3-4B-Q4_K_M"))
        self.assertEqual(stale_aliases(), {})
        # The old short name is gone from the registry.
        self.assertIsNone(file_for_alias("Qwen3_4B"))
        self.assertEqual(alias_for_file("Qwen3.5-9B-Q4_K_M.gguf"), "Qwen3.5-9B-Q4_K_M")
        self.assertIsNone(file_for_alias("Qwen35_9B"))
        self.assertEqual(alias_for_file("unlisted.gguf"), "unlisted")

    def test_stale_aliases_follow_subfolders(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "here.gguf").write_bytes(b"")
            (root / "sub").mkdir()
            (root / "sub" / "moved.gguf").write_bytes(b"")
            (root / "models.json").write_text(json.dumps({
                "Here": {"file": "here.gguf"},
                "Moved": {"file": "moved.gguf"},
                "Gone": {"file": "gone.gguf"},
            }), encoding="utf-8")
            _registry.cache_clear()
            try:
                with mock.patch("runmodel.discovery.REGISTRY_FILE", root / "models.json"):
                    self.assertEqual(stale_aliases(root), {"gone": "gone.gguf"})
                    checks = {item.name: item for item in check_models(root)}
                    self.assertIn("gone", checks["模型别名"].detail)
                    self.assertNotIn("moved", checks["模型别名"].detail)
            finally:
                _registry.cache_clear()

    def test_find_model_by_alias(self):
        if not MODEL_DIR.is_dir():
            self.skipTest("model directory not present")
        engine = Engine()
        # Models get moved into score-based subfolders; pick a registered alias
        # that is actually still in the root so the test stays valid.
        available = [item for item in scan_models(MODEL_DIR)
                     if item.alias and item.usable and item.healthy]
        if not available:
            self.skipTest("no registered model left in the root directory")
        info = available[0]
        self.assertEqual(engine.find_model(info.alias.lower()).path, info.path)
        self.assertEqual(engine.find_model(info.path.name).id, info.alias)
        with self.assertRaises(FileNotFoundError):
            engine.find_model("not-a-model")

    def test_find_model_tolerates_renamed_file(self):
        # A GGUF renamed with a new prefix and dots -> hyphens must still be
        # reachable by its old name (default model + legacy request alias).
        new = ModelInfo(
            MODEL_DIR / "Qwen3.5" / "Huihui-Qwen3.5-4B-abliterated-Q4_K_M.gguf",
            "Huihui-Qwen3.5-4B-abliterated-Q4_K_M", size=100, params_b=3.0,
            relative="Qwen3.5/Huihui-Qwen3.5-4B-abliterated-Q4_K_M.gguf",
        )
        other = ModelInfo(
            MODEL_DIR / "Qwen3.5" / "Qwen3.5-9B-Q4_K_M.gguf",
            "Qwen3.5-9B-Q4_K_M", size=200, params_b=6.4,
            relative="Qwen3.5/Qwen3.5-9B-Q4_K_M.gguf",
        )
        with mock.patch("runmodel.engine.scan_models", return_value=[new, other]):
            engine = Engine()
            self.assertEqual(engine.find_model("Qwen3.5-4B-abliterated.Q4_K_M").path, new.path)
            self.assertEqual(engine.find_model("Qwen3.5-4B-abliterated-Q4_K_M").path, new.path)
            self.assertEqual(engine.find_model(new.id).path, new.path)
            self.assertEqual(engine.find_model(new.relative).path, new.path)
            self.assertEqual(engine.find_model("Qwen3.5-9B-Q4_K_M").path, other.path)
            with self.assertRaises(FileNotFoundError):
                engine.find_model("not-a-model")

    def test_renamed_match_must_be_unique(self):
        plain = ModelInfo(
            MODEL_DIR / "Qwen3.5-4B-abliterated-Q4_K_M.gguf",
            "Qwen3.5-4B-abliterated-Q4_K_M", size=100, params_b=3.0,
            relative="Qwen3.5-4B-abliterated-Q4_K_M.gguf",
        )
        prefixed = ModelInfo(
            MODEL_DIR / "Huihui-Qwen3.5-4B-abliterated-Q4_K_M.gguf",
            "Huihui-Qwen3.5-4B-abliterated-Q4_K_M", size=100, params_b=3.0,
            relative="Huihui-Qwen3.5-4B-abliterated-Q4_K_M.gguf",
        )
        with mock.patch("runmodel.engine.scan_models", return_value=[plain, prefixed]):
            with self.assertRaisesRegex(ValueError, "Ambiguous renamed model"):
                Engine().find_model("Qwen3.5-4B-abliterated.Q4_K_M")

    def test_find_subfolder_model_by_relative_path(self):
        if not MODEL_DIR.is_dir():
            self.skipTest("model directory not present")
        engine = Engine()
        nested = [m for m in scan_models(MODEL_DIR)
                  if m.usable and m.healthy and m.path.parent.resolve() != MODEL_DIR.resolve()]
        if not nested:
            self.skipTest("no usable model in a subfolder")
        info = nested[0]
        self.assertEqual(engine.find_model(info.relative).path, info.path)
        self.assertEqual(engine.find_model(info.relative.replace("/", "\\")).path, info.path)


class SmallModelFilterTest(unittest.TestCase):
    """默认不设参数量门槛：2B 以下的小模型也必须可列、可选。"""
    def _tiny(self):
        return ModelInfo(Path("tiny.gguf"), "tiny", params_b=0.7, alias="Tiny")

    def _ok(self):
        return ModelInfo(Path("ok.gguf"), "ok", params_b=2.1, alias="Okay")

    def test_no_size_floor_by_default(self):
        self.assertEqual(MIN_PARAMS_B, 0.0)
        self.assertTrue(self._tiny().usable)
        self.assertTrue(self._ok().usable)
        # Unknown size must not hide a model either.
        self.assertTrue(ModelInfo(Path("u.gguf"), "u").usable)

    def test_models_keeps_small(self):
        with mock.patch("runmodel.engine.scan_models", return_value=[self._tiny(), self._ok()]):
            engine = Engine()
            self.assertEqual([m.id for m in engine.models()], ["Tiny", "Okay"])
            self.assertEqual(len(engine.models(include_small=True)), 2)

    def test_find_small_model_is_allowed(self):
        with mock.patch("runmodel.engine.scan_models", return_value=[self._tiny(), self._ok()]):
            engine = Engine()
            self.assertEqual(engine.find_model("1").id, "Tiny")
            self.assertEqual(engine.find_model("tiny").id, "Tiny")
            with self.assertRaises(FileNotFoundError):
                engine.find_model("nothing")


class PresetTest(unittest.TestCase):
    def test_context_scales_with_size(self):
        small = ModelInfo(Path("a.gguf"), "a", size=400 * 1024 ** 2, context=4096)
        large = ModelInfo(Path("b.gguf"), "b", size=5 * 1024 ** 3, context=32768)
        self.assertGreater(suggest(large).context, suggest(small).context)

    def test_mid_size_context_fits_shared_gpu(self):
        info = ModelInfo(Path("a.gguf"), "a", size=int(2.33 * 1024 ** 3), context=40960)
        self.assertEqual(suggest(info).context, 8192)

    def test_threads_positive(self):
        info = ModelInfo(Path("a.gguf"), "a", size=1024)
        self.assertGreaterEqual(suggest(info, threads=4).threads, 1)

    def test_all_models_skip_thinking_by_default(self):
        reasoning = ModelInfo(
            Path("Qwen3.5-4B-abliterated.Q4_K_M.gguf"), "Qwen3.5 4B Abliterated",
            size=1024, family="qwen", params_b=2.5,
        )
        plain = ModelInfo(
            Path("MiniCPM5-2B-Q8_0.gguf"), "MiniCPM5 2B",
            size=1024, family="llama", params_b=2.1,
        )
        for info in (reasoning, plain):
            preset = suggest(info)
            self.assertTrue(preset.reason_off)
            self.assertIsNone(preset.reason_budget)


class BackendTest(unittest.TestCase):
    def test_http_error_keeps_server_message(self):
        class Body:
            def read(self):
                return json.dumps({
                    "error": {"message": "the request exceeds the available context size"}
                }).encode("utf-8")
            def close(self):
                pass
        error = HTTPError("http://x", 500, "Internal Server Error", {}, Body())
        message = format_http_error(error)
        self.assertIn("exceeds the available context size", message)
        self.assertIn("HTTP 500", message)

    def test_context_override_reaches_server_preset(self):
        info = ModelInfo(Path("a.gguf"), "a", size=1024, context=40960)
        captured = {}

        class FakeServer:
            running = True
            def __init__(self, **kwargs):
                captured.update(kwargs)
            def start(self):
                pass
            def stop(self):
                pass

        with mock.patch("runmodel.engine.ServerProcess", FakeServer), \
                mock.patch("runmodel.engine.select_binary", return_value="fake"), \
                mock.patch("runmodel.engine.detect_backend", return_value="vulkan"), \
                mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")):
            engine = Engine(device="gpu", context=16384)
            engine.load(info)
            self.assertEqual(captured["preset"].context, 16384)
            self.assertEqual(captured["preset"].reason_off, True)
            engine._server = None

    def test_find_binary(self):
        try:
            binary = find_binary("llama-server")
        except FileNotFoundError:
            self.skipTest("llama-server binary not present")
        self.assertTrue(Path(binary).is_file())

    def test_cpu_build_has_no_ngl(self):
        try:
            binary = find_binary("llama-server")
        except FileNotFoundError:
            self.skipTest("llama-server binary not present")
        backend = detect_backend(binary)
        info = ModelInfo(Path("a.gguf"), "a", size=1024)
        preset = suggest(info)
        args = build_args(binary, info, preset, host="127.0.0.1", port=8080)
        if backend == "cpu":
            self.assertNotIn("-ngl", args)
        else:
            self.assertIn("-ngl", args)


class KvFallbackTest(unittest.TestCase):
    def test_quant_bits(self):
        self.assertEqual(quant_bits("Q4_K_M"), 4)
        self.assertEqual(quant_bits("Q8_0"), 8)
        self.assertEqual(quant_bits("Q5_K_M"), 5)
        self.assertEqual(quant_bits("IQ4_XS"), 4)
        self.assertEqual(quant_bits("F16"), 16)
        self.assertEqual(quant_bits("BF16"), 16)
        self.assertEqual(quant_bits("F32"), 32)
        self.assertEqual(quant_bits("unknown"), 16)

    def test_kv_ladder_is_full_for_every_model(self):
        # KV 精度不再受权重位宽约束：无论模型量化如何，都提供完整梯子。
        self.assertEqual(kv_fallback_types("Q4_K_M"), ["q8_0", "q4_0"])
        self.assertEqual(kv_fallback_types("Q5_K_M"), ["q8_0", "q4_0"])
        self.assertEqual(kv_fallback_types("Q8_0"), ["q8_0", "q4_0"])
        self.assertEqual(kv_fallback_types("F16"), ["q8_0", "q4_0"])

    def test_next_kv_type(self):
        self.assertEqual(next_kv_type("f16", "Q4_K_M"), "q8_0")
        self.assertEqual(next_kv_type("q8_0", "Q4_K_M"), "q4_0")
        self.assertIsNone(next_kv_type("q4_0", "Q4_K_M"))
        self.assertEqual(next_kv_type("f16", "Q8_0"), "q8_0")
        self.assertEqual(next_kv_type("q8_0", "Q8_0"), "q4_0")
        self.assertEqual(next_kv_type("f16", "F16"), "q8_0")

    def test_memory_error_detection(self):
        oom = RuntimeError(
            "llama-server exited during startup (code 1).\n"
            "ggml_vulkan: Failed to allocate pinned memory\n"
            "vk::Device::allocateMemory: ErrorOutOfDeviceMemory"
        )
        self.assertTrue(is_memory_error(oom))
        self.assertFalse(is_memory_error(RuntimeError("No model matching 'x'")))

    def test_vulkan_fit_failure_is_a_memory_error(self):
        # common_params_fit_impl aborts when -ngl is pinned to 999 and the
        # projected footprint exceeds the visible device window. Without this
        # marker the startup KV fallback ladder never runs.
        exc = RuntimeError(
            "llama-server exited during startup (code 1).\n"
            "common_fit_params: failed to fit params to free device memory: "
            "n_gpu_layers already set by user to 999, abort"
        )
        self.assertTrue(is_memory_error(exc))
        from runmodel.recovery import classify_failure
        self.assertEqual(classify_failure(exc), "memory")

    def test_build_args_emits_cache_types(self):
        info = ModelInfo(Path("a.gguf"), "a", size=1024)
        preset = suggest(info)
        preset.kv_type = "q8_0"
        args = build_args("llama-server", info, preset, host="127.0.0.1", port=8080)
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
        args_f16 = build_args("llama-server", info, suggest(info), host="127.0.0.1", port=8080)
        self.assertNotIn("--cache-type-k", args_f16)

    def _patches(self, fake):
        return (
            mock.patch("runmodel.engine.ServerProcess", fake),
            mock.patch("runmodel.engine.select_binary", return_value="fake"),
            mock.patch("runmodel.engine.detect_backend", return_value="vulkan"),
            mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")),
        )

    def test_engine_retries_with_quantized_kv(self):
        attempts = []

        class FakeServer:
            def __init__(self, **kwargs):
                self.preset = kwargs["preset"]

            def start(self):
                attempts.append(self.preset.kv_type)
                if self.preset.kv_type == "f16":
                    raise RuntimeError(
                        "llama-server exited during startup (code 1).\n"
                        "vk::Device::allocateMemory: ErrorOutOfDeviceMemory"
                    )

            def stop(self):
                pass

        info = ModelInfo(Path("a.gguf"), "a", size=1024, quantization="Q4_K_M")
        patches = self._patches(FakeServer)
        with patches[0], patches[1], patches[2], patches[3]:
            engine = Engine(device="gpu")
            engine.load(info)
            self.assertEqual(attempts, ["f16", "q8_0"])
            self.assertEqual(engine.kv_type, "q8_0")
            engine.close()

    def test_engine_reports_not_enough_memory_at_floor(self):
        attempts = []

        class FakeServer:
            def __init__(self, **kwargs):
                self.preset = kwargs["preset"]

            def start(self):
                attempts.append(self.preset.kv_type)
                raise RuntimeError(
                    "llama-server exited during startup (code 1).\n"
                    "ggml_vulkan: ErrorOutOfDeviceMemory"
                )

            def stop(self):
                pass

        info = ModelInfo(Path("a.gguf"), "a", size=1024, quantization="Q4_K_M")
        patches = self._patches(FakeServer)
        with patches[0], patches[1], patches[2], patches[3]:
            engine = Engine(device="gpu")
            with self.assertRaises(RuntimeError) as caught:
                engine.load(info)
            self.assertEqual(attempts, ["f16", "q8_0", "q4_0"])
            self.assertIn("Not enough memory to load a", str(caught.exception))
            engine.close()

    def test_f16_model_also_walks_the_full_kv_ladder(self):
        attempts = []

        class FakeServer:
            def __init__(self, **kwargs):
                self.preset = kwargs["preset"]

            def start(self):
                attempts.append(self.preset.kv_type)
                raise RuntimeError("ErrorOutOfDeviceMemory")

            def stop(self):
                pass

        info = ModelInfo(Path("a.gguf"), "a", size=1024, quantization="F16")
        patches = self._patches(FakeServer)
        with patches[0], patches[1], patches[2], patches[3]:
            engine = Engine(device="cpu")
            with self.assertRaises(RuntimeError) as caught:
                engine.load(info)
            self.assertEqual(attempts, ["f16", "q8_0", "q4_0"])
            self.assertIn("Not enough memory", str(caught.exception))
            engine.close()

    def test_non_memory_error_is_not_retried(self):
        attempts = []

        class FakeServer:
            def __init__(self, **kwargs):
                self.preset = kwargs["preset"]

            def start(self):
                attempts.append(self.preset.kv_type)
                raise RuntimeError("failed to load model: invalid GGUF magic")

            def stop(self):
                pass

        info = ModelInfo(Path("a.gguf"), "a", size=1024, quantization="Q4_K_M")
        patches = self._patches(FakeServer)
        with patches[0], patches[1], patches[2], patches[3]:
            engine = Engine(device="gpu")
            with self.assertRaises(RuntimeError):
                engine.load(info)
            self.assertEqual(attempts, ["f16"])
            engine.close()


class BenchTest(unittest.TestCase):
    def test_judge_fixed_cases(self):
        self.assertTrue(judge("name", "你刚才告诉我你叫张三")[0])
        self.assertTrue(judge("391", "23 × 17 = 391")[0])
        self.assertTrue(judge("json", '```json\n{"name":"张伟","age":32,"job":"工程师"}\n```')[0])
        self.assertTrue(judge("code", "def is_palindrome(s):\n    return True")[0])
        self.assertTrue(judge("nobel", "诺贝尔奖没有设立数学奖")[0])
        self.assertFalse(judge("nobel", "2023 年获奖者是张三")[0])
        self.assertFalse(judge("391", "43")[0])

    def test_run_model_with_fake_engine(self):
        class FakeEngine:
            def load(self, name):
                return ModelInfo(Path("a.gguf"), "a", size=1024, quantization="Q4_K_M", alias="a")

            def chat(self, messages, **kwargs):
                last = messages[-1]["content"]
                if "我叫张三" in last:
                    text = "好的，张三。"
                elif "23 × 17" in last:
                    text = "391"
                elif "JSON" in last:
                    text = '{"name":"张伟","age":32,"job":"工程师"}'
                elif "is_palindrome" in last:
                    text = "def is_palindrome(s):\n    return True"
                elif "诺贝尔" in last:
                    text = "诺贝尔奖没有设立数学奖。"
                elif "请用大约" in last:
                    text = "长城是中国古代的伟大建筑。"
                elif "我刚才告诉" in last:
                    text = "张三"
                else:
                    text = "15"
                return {
                    "choices": [{"message": {"content": text}}],
                    "usage": {"completion_tokens": 5},
                    "timings": {"predicted_per_second": 10.0},
                }

            @property
            def running_on(self):
                return "GPU (Vulkan)"

            @property
            def kv_type(self):
                return "f16"

        entry = run_model(FakeEngine(), "a", repeat=2)
        self.assertEqual(entry["name"], "a")
        self.assertTrue(entry["cases"]["memory"]["pass"])
        self.assertTrue(entry["cases"]["reason"]["pass"])
        self.assertTrue(entry["cases"]["math"]["pass"])
        self.assertIn("2/2", entry["cases"]["memory"]["note"])
        report = render_markdown([entry], {"time": "now", "device": "gpu", "repeat": 2})
        self.assertIn("# RunModel 综合检测报告", report)
        self.assertIn("多轮记忆", report)
        self.assertIn("张三", report)

    def test_report_handles_load_failure(self):
        report = render_markdown(
            [{"name": "bad", "load_error": "out of memory"}],
            {"time": "now", "device": "gpu", "repeat": 1},
        )
        self.assertIn("加载失败", report)

    def test_case_prompts_have_usable_token_budgets(self):
        self.assertEqual(len(_CASES), 7)
        for case in _CASES:
            self.assertGreaterEqual(case.max_tokens, 64)


class DoctorTest(unittest.TestCase):
    def test_check_status(self):
        self.assertEqual(Check("a", True, "ok").status, "正常")
        self.assertEqual(Check("b", False, "bad").status, "异常")
        self.assertEqual(Check("c", False, "soft", warn=True).status, "警告")

    def test_port_open_detects_used_port(self):
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.listen(1)
            self.assertFalse(port_open(port))
        # Once released, the same port can be bound again.
        self.assertTrue(port_open(port))

    def test_check_ports_reports_each_port(self):
        with mock.patch("runmodel.doctor.port_open", side_effect=[True, False]):
            results = check_ports([8080, 8081])
        self.assertTrue(results[0].ok)
        self.assertFalse(results[1].ok)
        self.assertIn("8081", results[1].name)

    def test_check_models_flags_broken_and_temp_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "broken.gguf").write_bytes(b"not a gguf")
            (root / "partial.gguf.tmp").write_bytes(b"partial")
            with mock.patch("runmodel.doctor.scan_models", return_value=[]):
                results = check_models(root)
        by_name = {item.name: item for item in results}
        self.assertFalse(by_name["GGUF 文件头"].ok)
        self.assertIn("broken.gguf", by_name["GGUF 文件头"].detail)
        self.assertFalse(by_name["临时文件"].ok)

    def test_server_processes_parses_tasklist_without_killing(self):
        output = "llama-server.exe  12345 Console 1  3,000 K\n"
        done = subprocess.CompletedProcess([], 0, output, "")
        with mock.patch("runmodel.doctor.os.name", "nt"), \
                mock.patch("runmodel.doctor.subprocess.run", return_value=done):
            found = server_processes()
        self.assertEqual(len(found), 1)
        self.assertIn("12345", found[0])


class EstimateTest(unittest.TestCase):
    def _model(self, **kwargs):
        values = {
            "size": int(5 * 1024 ** 3),
            "layers": 32,
            "kv_heads": 4,
            "head_dim": 256,
            "context": 8192,
            "quantization": "Q4_K_M",
        }
        values.update(kwargs)
        return ModelInfo(Path("a.gguf"), "a", **values)

    def test_kv_bytes_follows_architecture(self):
        info = self._model()
        f16 = kv_bytes(info, 8192, "f16")
        self.assertAlmostEqual(f16 / 1024 ** 3, 1.0)
        self.assertAlmostEqual(kv_bytes(info, 8192, "q8_0") / 1024 ** 3, 0.53125)
        self.assertAlmostEqual(kv_bytes(info, 8192, "q4_0") / 1024 ** 3, 0.28125)
        self.assertAlmostEqual(kv_bytes(info, 4096, "f16") / 1024 ** 3, 0.5)

    def test_kv_bytes_counts_only_full_attention_layers(self):
        # qwen35 keeps a KV cache on every 4th layer; the other 24 layers use
        # a fixed-size SSM state that does not grow with the context.
        hybrid = self._model(architecture="qwen35", full_attention_interval=4)
        full = self._model(architecture="qwen3")
        self.assertEqual(kv_bytes(full, 8192, "f16") / kv_bytes(hybrid, 8192, "f16"), 4.0)
        self.assertAlmostEqual(kv_bytes(hybrid, 8192, "f16") / 1024 ** 3, 0.25)
        # A real scan must pick the interval up from the GGUF header.
        from runmodel.bootstrap import default_model_dir
        real = [m for m in scan_models(default_model_dir()) if m.architecture == "qwen35"]
        if real:
            self.assertEqual(real[0].full_attention_interval, 4)

    def test_estimate_adds_weight_kv_and_buffer(self):
        item = estimate(self._model(), 8192, "f16", 8.0)
        self.assertAlmostEqual(item.weight_gib, 5.0)
        # weights 5.0 + KV 1.0 * 1.25 safety + 1.25 GiB runtime buffers
        self.assertAlmostEqual(item.total_gib, 7.5, places=2)
        self.assertTrue(item.fits)
        self.assertIn("total_gib", item.as_dict())

    def test_estimate_matches_measured_gpu_footprint(self):
        # Real measurement on the 680M build (2.52 GiB Q4_K_M hybrid model,
        # private bytes): 8192/q4_0 = 3.85, 131072/q4_0 = 5.04, 262144/q4_0 = 6.54.
        info = self._model(
            architecture="qwen35", full_attention_interval=4,
            size=int(2.52 * 1024 ** 3), context=262144, kv_heads=4, head_dim=256,
        )
        for ctx, measured in ((8192, 3.85), (131072, 5.02), (262144, 6.54)):
            got = estimate(info, ctx, "q4_0", 8.0).total_gib
            self.assertAlmostEqual(got, measured, delta=0.2, msg=f"ctx {ctx}")

    def test_suggest_fit_prefers_wide_context_then_cheaper_kv(self):
        info = self._model()
        self.assertEqual(suggest_fit(info, 7.6, 8192, "f16"), (8192, "f16"))
        self.assertEqual(suggest_fit(info, 7.0, 8192, "f16"), (8192, "q8_0"))
        self.assertEqual(suggest_fit(info, 6.7, 8192, "f16"), (8192, "q4_0"))
        self.assertEqual(suggest_fit(info, 6.5, 8192, "f16"), (5632, "q4_0"))
        self.assertIsNone(suggest_fit(info, 6.2, 8192, "f16"))

    def test_suggest_fit_reaches_hybrid_native_context(self):
        info = self._model(
            architecture="qwen35", full_attention_interval=4,
            size=int(4.35 * 1024 ** 3), context=262144,
        )
        self.assertEqual(suggest_fit(info, 7.05, 262144, "q4_0"), (133888, "q4_0"))
        # Without the extended ladder this used to be capped at 32768.
        self.assertGreater(suggest_fit(info, 7.05, 262144, "q4_0")[0], 32768)

    def test_context_rungs_split_is_configurable(self):
        from runmodel.estimate import _V_DEFAULT_SPLIT, context_rungs
        from runmodel.recovery import _V_CONTEXT_CHOICES

        # 细粒度可调：输入 n 表示每档折 1/2^n，默认 n=6 即 1/64；n=1 是折半。
        self.assertEqual(_V_DEFAULT_SPLIT, 64)
        rungs = context_rungs(262144)
        self.assertEqual(rungs[0], 262144)
        self.assertEqual(rungs[-1], 1024)
        self.assertGreater(len(rungs), 100)
        ratios = [b / a for a, b in zip(rungs, rungs[1:])]
        self.assertTrue(all(0.75 <= r <= 0.985 for r in ratios), ratios[:5])
        self.assertEqual(
            context_rungs(4096),
            (4096, 3840, 3584, 3328, 3072, 2816, 2560, 2304, 2048, 1792, 1536, 1280, 1024),
        )
        self.assertEqual(context_rungs(4096, split=1), (4096, 2048, 1024))
        self.assertEqual(
            context_rungs(4096, split=8),
            (4096, 3584, 3072, 2560, 2048, 1792, 1536, 1280, 1024),
        )
        # 提示词扩窗用同一套密档，不再一步翻倍。
        self.assertGreater(len(_V_CONTEXT_CHOICES), 100)
        self.assertEqual(_V_CONTEXT_CHOICES[0], 4096)
        self.assertEqual(_V_CONTEXT_CHOICES[-1], 524288)

    def test_budget_uses_unified_physical_memory(self):
        report = GpuReport(available=True, devices=["gfx1035"], global_memory_gb=6.2, unified=True)
        with mock.patch("runmodel.estimate.available_physical_gb", return_value=7.5):
            budget, note = memory_budget(report, "gpu")
        self.assertAlmostEqual(budget, 6.75)
        self.assertIn("统一内存", note)
        with mock.patch("runmodel.estimate.available_physical_gb", return_value=7.5):
            budget, _ = memory_budget(None, "cpu")
        self.assertAlmostEqual(budget, 6.75)

    def test_budget_uses_gpu_limit_on_discrete_card(self):
        report = GpuReport(available=True, devices=["card"], global_memory_gb=8.0)
        with mock.patch("runmodel.estimate.available_physical_gb", return_value=32.0):
            budget, _ = memory_budget(report, "gpu")
        self.assertAlmostEqual(budget, 7.2)


class ResourceCleanupTest(unittest.TestCase):
    def test_registered_child_is_terminated_on_cleanup(self):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"],
        )
        backend._register_child(child.pid)
        try:
            backend._terminate_all()
            child.wait(timeout=5)
            self.assertIsNotNone(child.poll())
        finally:
            backend._unregister_child(child.pid)
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    def test_cleanup_only_targets_live_registered_pids_and_warns_on_kill(self):
        kernel = mock.MagicMock()
        with mock.patch("runmodel.backend._live_pids", {101, 102}), \
             mock.patch("runmodel.backend._pid_alive", side_effect=lambda pid: pid == 101), \
             mock.patch("runmodel.backend._terminate_pid") as kill, \
             mock.patch("runmodel.backend._warn_graceful_failure") as warn, \
             mock.patch("runmodel.backend._V_EXIT_GRACEFUL_WAIT", 0.0), \
             mock.patch("ctypes.WinDLL", return_value=kernel):
            backend._terminate_all()
        sent = [call.args[1] for call in kernel.GenerateConsoleCtrlEvent.call_args_list]
        self.assertEqual(sent, [101])
        self.assertEqual(kill.call_args_list, [mock.call(101)])
        warn.assert_called_once()

    def test_cleanup_is_silent_when_no_child_survives(self):
        kernel = mock.MagicMock()
        with mock.patch("runmodel.backend._live_pids", {101}), \
             mock.patch("runmodel.backend._pid_alive", return_value=False), \
             mock.patch("runmodel.backend._terminate_pid") as kill, \
             mock.patch("runmodel.backend._warn_graceful_failure") as warn, \
             mock.patch("runmodel.backend._V_EXIT_GRACEFUL_WAIT", 0.0), \
             mock.patch("ctypes.WinDLL", return_value=kernel):
            backend._terminate_all()
        kernel.GenerateConsoleCtrlEvent.assert_not_called()
        kill.assert_not_called()
        warn.assert_not_called()

    def test_failed_start_leaves_no_process_or_temp_log(self):
        temp_log = Path(tempfile.gettempdir()) / f"runmodel-server-{os.getpid()}.log"
        info = ModelInfo(Path("missing.gguf"), "missing", size=1024)
        process = ServerProcess(
            binary=str(Path(tempfile.gettempdir()) / "no-such-llama-server.exe"),
            model=info,
            preset=suggest(info),
        )
        with self.assertRaises(OSError):
            process.start(timeout=2)
        self.assertIsNone(process.process)
        self.assertFalse(temp_log.exists())

    def test_engine_close_is_idempotent_and_survives_stop_error(self):
        class BadServer:
            def stop(self):
                raise RuntimeError("stop failed")

        engine = Engine()
        engine._server = BadServer()
        engine._active = ModelInfo(Path("a.gguf"), "a")
        engine.close()
        self.assertIsNone(engine._server)
        self.assertIsNone(engine.active)
        engine.close()

    def test_free_port_is_usable(self):
        port = _free_port()
        self.assertGreater(port, 1024)
        self.assertLess(port, 65536)

    def test_model_header_is_cached(self):
        if not MODEL_DIR.is_dir():
            self.skipTest("model directory not present")
        models = scan_models(MODEL_DIR)
        if not models:
            self.skipTest("no models found")
        _cached_meta.cache_clear()
        first = inspect_model(models[0].path)
        second = inspect_model(models[0].path)
        self.assertEqual(first, second)
        self.assertGreaterEqual(_cached_meta.cache_info().hits, 1)
        self.assertIsNotNone(inspect_model(models[0].path))


class TemplateAndThinkingTest(unittest.TestCase):
    def test_bare_chatglm4_uses_bundled_template(self):
        info = ModelInfo(
            Path("glm.gguf"), "glm", size=1024, chat_template="ChatGLM4",
        )
        args = build_args("llama-server", info, suggest(info), host="127.0.0.1", port=8080)
        self.assertIn("--chat-template-file", args)
        template = Path(args[args.index("--chat-template-file") + 1])
        self.assertTrue(template.is_file())
        self.assertIn("gMASK", template.read_text(encoding="utf-8"))
        # A normal Jinja template must not be overridden.
        normal = ModelInfo(
            Path("a.gguf"), "a", size=1024, chat_template="{% for m in messages %}{{ m }}{% endfor %}",
        )
        args2 = build_args("llama-server", normal, suggest(normal), host="127.0.0.1", port=8080)
        self.assertNotIn("--chat-template-file", args2)

    def test_glm_metadata_is_read(self):
        if not (MODEL_DIR / "glm-4-9b-chat.Q4_K.gguf").is_file():
            self.skipTest("GLM model not present")
        info = inspect_model(MODEL_DIR / "glm-4-9b-chat.Q4_K.gguf")
        self.assertEqual(info.chat_template.strip().lower(), "chatglm4")

    def test_reason_budget_is_unlimited_by_default(self):
        ds = ModelInfo(
            Path("DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"), "DeepSeek-R1-Distill-Qwen-7B",
            size=1024, alias="DeepSeek_R1_7B",
        )
        self.assertTrue(suggest(ds).reason_off)
        self.assertIsNone(suggest(ds).reason_budget)
        args = build_args("llama-server", ds, suggest(ds), host="127.0.0.1", port=8080)
        self.assertNotIn("--reasoning-budget", args)
        small = ModelInfo(
            Path("DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"), "DeepSeek-R1-Distill-Qwen-1.5B",
            size=1024, alias="DeepSeek_R1_1.5B",
        )
        self.assertTrue(suggest(small).reason_off)
        self.assertIsNone(suggest(small).reason_budget)
        enabled = suggest(small)
        enabled.reason_off = False
        args = build_args("llama-server", small, enabled, host="127.0.0.1", port=8080)
        self.assertNotIn("-rea", args)
        self.assertNotIn("--reasoning-budget", args)

    def test_reasoning_format_is_requested_for_thinking_off(self):
        info = ModelInfo(Path("Qwen3.5-9B-Q4_K_M.gguf"), "Qwen3.5 9B", size=1024)
        with mock.patch("runmodel.backend._supports_reasoning_format", return_value=True):
            args = build_args("llama-server", info, suggest(info), host="127.0.0.1", port=8080)
        self.assertIn("--reasoning-format", args)
        self.assertEqual(args[args.index("--reasoning-format") + 1], "deepseek")
        with mock.patch("runmodel.backend._supports_reasoning_format", return_value=False):
            args = build_args("llama-server", info, suggest(info), host="127.0.0.1", port=8080)
        self.assertNotIn("--reasoning-format", args)

    def test_reasoning_format_is_requested_even_when_thinking_on(self):
        # 思考开启时也必须分流：否则 <think> 原文会混进 content，CLI 无法
        # 把思考内容暗色打印。deepseek 格式把思考放进 reasoning_content。
        info = ModelInfo(Path("Qwen3.5-9B-Q4_K_M.gguf"), "Qwen3.5 9B", size=1024)
        preset = suggest(info)
        preset.reason_off = False
        with mock.patch("runmodel.backend._supports_reasoning_format", return_value=True):
            args = build_args("llama-server", info, preset, host="127.0.0.1", port=8080)
        self.assertIn("--reasoning-format", args)
        self.assertEqual(args[args.index("--reasoning-format") + 1], "deepseek")

    def test_empty_think_prefix_cleaned(self):
        tag = "<" + "/" + "think" + ">"
        self.assertEqual(_clean_leading_think("\n\n" + tag + "\n\n你好"), "你好")
        self.assertEqual(_clean_leading_think("  你好"), "你好")
        self.assertEqual(_clean_leading_think(""), "")
        # Text after the last closing tag is the answer, even when the
        # runtime leaked thought text into content.
        self.assertEqual(_clean_leading_think("思考片段" + tag + "\n答案"), "答案")
        self.assertEqual(_clean_leading_think("<think>思考" + tag + "\n答案"), "答案")
        self.assertEqual(_clean_leading_think("<think>未闭合的思考"), "")

        def event(text):
            return {"choices": [{"delta": {"content": text}}]}

        events = [event("\n"), event("\n" + tag), event("\n\n你好"), event("世界")]
        cleaned = list(_clean_stream(ev for ev in events))
        text = "".join((e["choices"][0]["delta"].get("content") or "") for e in cleaned)
        self.assertEqual(text, "你好世界")


class DeviceTest(unittest.TestCase):
    def test_parse_device(self):
        self.assertEqual(parse_device(None), "auto")
        self.assertEqual(parse_device("GPU"), "gpu")
        with self.assertRaises(ValueError):
            parse_device("tpu")

    def test_status_labels(self):
        self.assertEqual(DeviceStatus("cpu", "cpu").label, "CPU")
        self.assertEqual(DeviceStatus("gpu", "vulkan").label, "GPU (Vulkan)")

    def test_select_binary_matches_device(self):
        try:
            cpu_binary = select_binary("llama-server", "cpu")
        except FileNotFoundError:
            self.skipTest("llama-server binary not present")
        self.assertTrue(Path(cpu_binary).is_file())
        try:
            gpu_binary = select_binary("llama-server", "gpu")
        except (FileNotFoundError, RuntimeError):
            self.skipTest("GPU-capable llama-server build not present")
        self.assertNotEqual(detect_backend(gpu_binary), "cpu")

    def test_cpu_on_gpu_build_forces_zero_layers(self):
        try:
            gpu_binary = select_binary("llama-server", "gpu")
        except (FileNotFoundError, RuntimeError):
            self.skipTest("GPU-capable llama-server build not present")
        info = ModelInfo(Path("a.gguf"), "a", size=1024)
        preset = suggest(info)
        preset.n_gpu_layers = 0
        args = build_args(gpu_binary, info, preset, host="127.0.0.1", port=8080)
        self.assertIn("-ngl", args)
        self.assertEqual(args[args.index("-ngl") + 1], "0")
        kind, backend = effective_device(gpu_binary, preset)
        self.assertEqual(kind, "cpu")
        self.assertEqual(backend, detect_backend(gpu_binary))


class SettingsTest(unittest.TestCase):
    def test_defaults_when_file_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = load_settings(Path(folder) / "none.json")
            self.assertEqual(settings.model, "")
            self.assertEqual(settings.max_tokens, 4096)
            # 运行模式不进设置文件，由 optimal.py 按模型与硬件决定。
            self.assertFalse(hasattr(settings, "device"))
            self.assertFalse(hasattr(settings, "context"))

    def test_round_trip_and_merge(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text('{"model": "Qwen3_4B", "device": "gpu", "context": 8192}', encoding="utf-8")
            settings = load_settings(path)
            self.assertEqual(settings.model, "Qwen3_4B")
            self.assertEqual(settings.max_tokens, 4096)
            self.assertFalse(hasattr(settings, "device"))
            settings.max_tokens = 2048
            save_settings(settings, path)
            again = load_settings(path)
            self.assertEqual(again.max_tokens, 2048)
            self.assertEqual(again.model, "Qwen3_4B")

    def test_invalid_values_fall_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text('{"device": "tpu", "context": -5, "max_tokens": 0}', encoding="utf-8")
            settings = load_settings(path)
            self.assertEqual(settings.max_tokens, 4096)
            path.write_text("{broken json", encoding="utf-8")
            self.assertEqual(load_settings(path).model, "")


class ChatEnhancementTest(unittest.TestCase):
    def test_save_chat_exports_history(self):
        from runmodel.cli import _save_chat
        from runmodel.engine import ChatMessage
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.txt"
            history = [ChatMessage("user", "你好"), ChatMessage("assistant", "在")]
            self.assertTrue(_save_chat(path, "Qwen3.5-4B-abliterated.Q4_K_M", "请讲中文", history))
            content = path.read_text(encoding="utf-8")
            self.assertIn("Qwen3.5-4B-abliterated.Q4_K_M", content)
            self.assertIn("[system]", content)
            self.assertIn("你好", content)
            self.assertIn("[I]", content)
            self.assertIn("[Qwen3.5-4B-abliterated.Q4_K_M]", content)

    def test_help_lists_all_commands(self):
        from runmodel.cli import _V_HELP
        names = [entry[0] for entry in _V_HELP]
        for command in ("help", "stats", "system", "save", "clear", "model", "quit"):
            self.assertTrue(any(item.startswith(command) for item in names))

    def test_usage_from_non_stream(self):
        engine = Engine()
        engine._record_usage({
            "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            "timings": {"predicted_per_second": 20.5, "prompt_n": 12},
        })
        usage = engine.last_usage
        self.assertEqual(usage["prompt_tokens"], 12)
        self.assertEqual(usage["completion_tokens"], 5)
        self.assertEqual(usage["predicted_per_second"], 20.5)

    def test_timings_backfill_token_counts(self):
        engine = Engine()
        engine._record_usage({"timings": {"prompt_n": 30, "predicted_n": 8}})
        self.assertEqual(engine.last_usage["prompt_tokens"], 30)
        self.assertEqual(engine.last_usage["completion_tokens"], 8)


class ModelHealthTest(unittest.TestCase):
    def test_file_changed_detects_size_and_time(self):
        before = mock.Mock(st_size=100, st_mtime_ns=1000)
        self.assertFalse(file_changed(before, mock.Mock(st_size=100, st_mtime_ns=1000)))
        self.assertTrue(file_changed(before, mock.Mock(st_size=101, st_mtime_ns=1000)))
        self.assertTrue(file_changed(before, mock.Mock(st_size=100, st_mtime_ns=1001)))

    def test_scan_models_reports_broken_header_and_alias_clash(self):
        def gguf_string(text: str) -> bytes:
            data = text.encode("utf-8")
            return struct.pack("<Q", len(data)) + data

        with tempfile.TemporaryDirectory() as folder:
            good = Path(folder) / "good.gguf"
            bad = Path(folder) / "bad.gguf"
            payload = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
            payload += gguf_string("general.architecture")
            payload += struct.pack("<I", 8) + gguf_string("llama")
            good.write_bytes(payload)
            bad.write_bytes(b"not a gguf header")
            old = time.time() - 3600
            os.utime(good, (old, old))
            os.utime(bad, (old, old))
            with mock.patch(
                "runmodel.discovery.registry_conflicts",
                return_value={"good": ("good.gguf", "other.gguf")},
            ):
                models = scan_models(folder)
            by_name = {item.path.name: item for item in models}
            self.assertTrue(by_name["good.gguf"].header_ok)
            self.assertTrue(by_name["good.gguf"].healthy)
            self.assertFalse(by_name["bad.gguf"].header_ok)
            self.assertTrue(by_name["bad.gguf"].issues)
            self.assertTrue(any("别名" in issue for issue in by_name["good.gguf"].issues))
            self.assertFalse(any(item.being_written for item in models))

    def test_registry_conflicts_groups_duplicate_aliases(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "models.json"
            path.write_text(json.dumps({
                "Same": {"file": "a.gguf"},
                "SAME": {"file": "b.gguf"},
            }), encoding="utf-8")
            with mock.patch("runmodel.discovery.REGISTRY_FILE", path):
                registry_conflicts.cache_clear()
                conflicts = registry_conflicts()
            registry_conflicts.cache_clear()
            self.assertEqual(conflicts, {"same": ("a.gguf", "b.gguf")})


class ApiRuntimeTest(unittest.TestCase):
    def test_health_payload_includes_runtime_metrics(self):
        from runmodel.api import ApiState, health_payload
        engine = Engine()
        engine._server = mock.Mock(running=True)
        engine._active = ModelInfo(
            Path("Qwen3.gguf"), "Qwen3", alias="Qwen3_4B",
            size=1024, context=4096, kv_heads=8,
        )
        engine._preset = Preset(threads=4, context=4096, kv_type="q8_0")
        engine._last_usage = {"prompt_tokens": 120, "completion_tokens": 30}
        engine._total_generated = 30
        state = ApiState(engine, idle_timeout=600)
        with mock.patch.object(state, "memory_snapshot", return_value={"total_gib": 3.5}):
            payload = health_payload(state)
        self.assertEqual(payload["model"], "Qwen3_4B")
        self.assertEqual(payload["kv_type"], "q8_0")
        self.assertEqual(payload["context"]["size"], 4096)
        self.assertEqual(payload["context"]["used"], 150)
        self.assertEqual(payload["tokens"]["generated_total"], 30)
        self.assertEqual(payload["memory_estimate"]["total_gib"], 3.5)
        self.assertEqual(payload["idle"]["timeout_s"], 600)
        self.assertFalse(payload["think"])
        engine.think = True
        with mock.patch.object(state, "memory_snapshot", return_value={"total_gib": 3.5}):
            self.assertTrue(health_payload(state)["think"])

    def test_snapshot_uses_startup_budget_not_runtime_free_memory(self):
        from runmodel.api import ApiState
        engine = Engine()
        engine._server = mock.Mock(running=True)
        engine._active = ModelInfo(
            Path("Qwen3.gguf"), "Qwen3", size=2 * 1024 ** 3,
            layers=32, kv_heads=4, head_dim=256, context=8192,
        )
        engine._preset = Preset(threads=4, context=8192, kv_type="f16")
        state = ApiState(engine, budget=(8.0, "startup snapshot"))
        # Once the model is loaded free RAM drops sharply; the /health verdict
        # must not flip to fits=false because of that.
        with mock.patch("runmodel.estimate.available_physical_gb", return_value=0.5):
            snap = state.memory_snapshot()
        self.assertEqual(snap["budget_gib"], 8.0)
        self.assertEqual(snap["note"], "startup snapshot")
        self.assertTrue(snap["fits"])

    def test_forward_stream_adds_usage_when_missing(self):
        from runmodel.api import ApiState, forward_stream
        engine = Engine()
        engine._alias = "local-model"
        engine._last_usage = {"prompt_tokens": 9, "completion_tokens": 4}
        frames = []
        events = iter([
            {"choices": [{"delta": {"content": "hi"}}]},
            {"usage": {"prompt_tokens": 9}},
        ])
        forward_stream(ApiState(engine), events, "cmpl-1", 123, frames.append)
        self.assertEqual(frames[0]["id"], "cmpl-1")
        self.assertEqual(frames[1]["usage"]["completion_tokens"], 4)
        self.assertEqual(frames[1]["usage"]["total_tokens"], 13)

    def test_forward_stream_emits_final_usage_frame(self):
        from runmodel.api import ApiState, forward_stream
        engine = Engine()
        engine._alias = "local-model"
        engine._last_usage = {"prompt_tokens": 9, "completion_tokens": 4}
        frames = []
        forward_stream(
            ApiState(engine), iter([{"choices": [{"delta": {"content": "hi"}}]}]),
            "cmpl-2", 124, frames.append,
        )
        self.assertEqual(frames[-1]["usage"]["prompt_tokens"], 9)
        self.assertEqual(frames[-1]["usage"]["completion_tokens"], 4)

    def test_unload_if_idle_respects_active_requests(self):
        from runmodel.api import ApiState, unload_if_idle
        engine = Engine()
        engine._server = mock.Mock(running=True)
        state = ApiState(engine, idle_timeout=5)
        state.last_activity = time.monotonic() - 10
        state.active_requests = 1
        self.assertFalse(unload_if_idle(state))
        self.assertIsNotNone(engine._server)
        state.active_requests = 0
        self.assertTrue(unload_if_idle(state))
        self.assertIsNone(engine._server)

    def _slow_state(self, kind="gpu", speed=1.1, count=32, allow_cpu_fallback=True):
        from runmodel.api import ApiState
        engine = Engine()
        engine._server = mock.Mock(running=True)
        engine._active = ModelInfo(Path("Qwen3.gguf"), "Qwen3", size=2 * 1024 ** 3, context=8192)
        engine._preset = Preset(threads=4, context=8192, kv_type="q4_0")
        engine._device_status = DeviceStatus(kind=kind, backend="vulkan" if kind == "gpu" else "cpu")
        engine._last_usage = {"completion_tokens": count, "predicted_per_second": speed}
        state = ApiState(engine, allow_cpu_fallback=allow_cpu_fallback)
        return engine, state

    def test_guard_speed_switches_to_cpu_after_two_slow_replies(self):
        engine, state = self._slow_state()
        with mock.patch.object(engine, "load") as load, mock.patch("builtins.print") as output:
            self.assertFalse(state.guard_speed())
            load.assert_not_called()
            self.assertTrue(state.guard_speed())
        load.assert_called_once_with(engine._active, device="cpu")
        printed = " ".join(str(call.args[0]) for call in output.call_args_list if call.args)
        self.assertIn("无需关机重启", printed)
        self.assertIn("1.10 tok/s", printed)

    def test_guard_speed_ignores_fast_replies_and_resets_counter(self):
        engine, state = self._slow_state()
        with mock.patch.object(engine, "load") as load:
            self.assertFalse(state.guard_speed())
            state.engine._last_usage["predicted_per_second"] = 16.0
            self.assertFalse(state.guard_speed())
            state.engine._last_usage["predicted_per_second"] = 1.1
            self.assertFalse(state.guard_speed())
            self.assertEqual(engine._slow_samples, 1)
            self.assertTrue(state.guard_speed())
        self.assertEqual(load.call_count, 1)

    def test_guard_speed_skips_cpu_mode_and_disabled_fallback(self):
        engine, state = self._slow_state(kind="cpu")
        with mock.patch.object(engine, "load") as load:
            self.assertFalse(state.guard_speed())
            self.assertFalse(state.guard_speed())
        load.assert_not_called()
        engine, state = self._slow_state(allow_cpu_fallback=False)
        with mock.patch.object(engine, "load") as load:
            self.assertFalse(state.guard_speed())
        load.assert_not_called()

    def test_guard_speed_ignores_short_or_missing_samples(self):
        engine, state = self._slow_state(count=3)
        with mock.patch.object(engine, "load") as load:
            self.assertFalse(state.guard_speed())
            self.assertFalse(state.guard_speed())
        load.assert_not_called()
        engine, state = self._slow_state()
        state.engine._last_usage = {}
        with mock.patch.object(engine, "load") as load:
            self.assertFalse(state.guard_speed())
        load.assert_not_called()

    def test_generated_tokens_accumulate(self):
        engine = Engine()
        engine._record_usage({"usage": {"completion_tokens": 5}})
        engine._record_usage({"usage": {"completion_tokens": 7}})
        self.assertEqual(engine.total_generated_tokens, 12)
        self.assertEqual(engine.last_usage["completion_tokens"], 7)


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        quiet = mock.patch("runmodel.recovery.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def _engine(self):
        engine = Engine(context=8192, kv_requested="q8_0", device="auto")
        engine._preset = Preset(threads=4, context=8192, kv_type="q8_0")
        engine.close = mock.Mock()
        engine.load = mock.Mock()
        return engine

    def _info(self, quant="Q4_K_M", layers=36):
        return mock.Mock(
            path=Path("E:/本地模型/Qwen3-4B-Q4_K_M.gguf"),
            id="Qwen3_4B", quantization=quant, layers=layers, chat_template="",
        )

    def test_classify_failure(self):
        self.assertEqual(classify_failure(RuntimeError(
            "llama-server HTTP 500: vk::Device::allocateMemory: ErrorOutOfDeviceMemory")), "memory")
        self.assertEqual(classify_failure(RuntimeError(
            "Connection refused, WinError 10061")), "transient")
        self.assertEqual(classify_failure(RuntimeError(
            "No model matching 'abc'")), "fatal")
        self.assertEqual(classify_failure(RuntimeError("something odd")), "unknown")

    def test_ladder_order_keeps_long_context(self):
        engine = self._engine()
        info = self._info()
        # Unified-memory APU: partial offload is slower than CPU here, so skip it.
        rungs = build_ladder(
            engine, info, initial_kv="q8_0", initial_context=8192,
            allow_partial_offload=False)
        names = [r.name for r in rungs]
        # KV precision -> CPU -> only-context shrink -> BOTH down (last).
        self.assertEqual(names, [
            "restart", "kv_q4_0", "cpu", "ctx_4096", "ctx_2048",
            "both_4096", "both_2048",
        ])
        # Context shrinking must come after the CPU rung.
        self.assertLess(names.index("cpu"), names.index("ctx_4096"))
        by_name = {r.name: r for r in rungs}
        # The "only context" tier must NOT lower precision again.
        self.assertIsNone(by_name["ctx_4096"].kv)
        self.assertEqual(by_name["ctx_4096"].context, 4096)
        # The final "both down" tier pins the cheapest legal KV type.
        self.assertEqual(by_name["both_4096"].kv, "q4_0")
        self.assertEqual(by_name["both_4096"].context, 4096)
        self.assertLess(names.index("ctx_2048"), names.index("both_4096"))

    def test_discrete_gpu_keeps_partial_offload_rungs(self):
        names = [r.name for r in build_ladder(
            self._engine(), self._info(), initial_kv="q8_0", initial_context=8192,
            allow_partial_offload=True)]
        self.assertIn("offload_18", names)
        self.assertIn("offload_9", names)
        self.assertLess(names.index("offload_18"), names.index("cpu"))

    def test_ladder_offers_the_full_kv_ladder_and_cpu_switch(self):
        engine = self._engine()
        names = [r.name for r in build_ladder(
            engine, self._info(quant="Q8_0"), allow_cpu=False,
            initial_kv="f16", initial_context=8192)]
        # KV 梯子不再受权重位宽约束：Q8_0 权重也能降到 q4_0。
        self.assertIn("kv_q8_0", names)
        self.assertIn("kv_q4_0", names)
        self.assertNotIn("cpu", names)
        self.assertEqual(names[-1], "both_2048")

    def test_rung_applies_engine_fields(self):
        engine = self._engine()
        Rung("cpu", "cpu", device="cpu", gpu_layers=0, kv="f16", context=4096).apply(engine)
        self.assertEqual(engine.device, "cpu")
        self.assertEqual(engine.gpu_layers, 0)
        self.assertEqual(engine.kv_requested, "f16")
        self.assertEqual(engine.context, 4096)

    def test_cpu_rung_restores_initial_context(self):
        engine = self._engine()
        rungs = build_ladder(engine, self._info(), initial_kv="q8_0", initial_context=8192)
        cpu = next(r for r in rungs if r.name == "cpu")
        self.assertEqual(cpu.context, 8192)
        self.assertEqual(cpu.kv, "q8_0")
        self.assertEqual(cpu.device, "cpu")

    def test_recover_advances_one_rung_and_restarts(self):
        engine = self._engine()
        manager = RecoveryManager(engine)
        manager.observe(self._info())
        self.assertTrue(manager.recover(RuntimeError("ErrorOutOfDeviceMemory")))
        engine.close.assert_called_once()
        engine.load.assert_called_once()
        self.assertEqual(manager.current_rung, "restart")
        self.assertEqual(manager.history[-1]["ok"], True)
        self.assertEqual(manager.as_dict()["remaining"][0], "kv_q4_0")

    def test_recover_skips_a_rung_that_cannot_start(self):
        engine = self._engine()
        engine.load.side_effect = [RuntimeError("ErrorOutOfDeviceMemory"), None]
        manager = RecoveryManager(engine)
        manager.observe(self._info())
        self.assertTrue(manager.recover(RuntimeError("ErrorOutOfDeviceMemory")))
        self.assertEqual(engine.load.call_count, 2)
        self.assertEqual(engine.kv_requested, "q4_0")
        self.assertEqual(manager.current_rung, "kv_q4_0")
        self.assertFalse(manager.history[0]["ok"])

    def test_recover_exhausted_reports_the_ladder(self):
        engine = self._engine()
        engine.load.side_effect = RuntimeError("ErrorOutOfDeviceMemory")
        manager = RecoveryManager(engine, allow_cpu_fallback=False)
        manager.observe(self._info())
        with self.assertRaises(RecoveryExhausted) as caught:
            manager.recover(RuntimeError("ErrorOutOfDeviceMemory"))
        text = str(caught.exception)
        self.assertIn("已尝试：", text)
        self.assertIn("restart", text)
        self.assertIn("当前无法在这台机器上运行", text)

    def test_fatal_error_and_disabled_manager_do_nothing(self):
        engine = self._engine()
        manager = RecoveryManager(engine)
        manager.observe(self._info())
        self.assertFalse(manager.recover(RuntimeError("No model matching 'x'")))
        engine.close.assert_not_called()
        off = RecoveryManager(engine, enabled=False)
        off.observe(self._info())
        self.assertFalse(off.recover(RuntimeError("ErrorOutOfDeviceMemory")))
        engine.close.assert_not_called()

    def test_observe_keeps_ladder_when_model_is_unchanged(self):
        engine = self._engine()
        manager = RecoveryManager(engine)
        info = self._info()
        manager.observe(info)
        self.assertTrue(manager.recover(RuntimeError("ErrorOutOfDeviceMemory")))
        manager.observe(self._info())
        self.assertEqual(manager.current_rung, "restart")

    def test_health_includes_recovery(self):
        from runmodel.api import ApiState, health_payload
        engine = self._engine()
        state = ApiState(engine, idle_timeout=300)
        data = health_payload(state)["recovery"]
        self.assertTrue(data["enabled"])
        self.assertTrue(data["allow_cpu_fallback"])
        self.assertEqual(data["attempts"], 0)
        self.assertIn("ladder", data)

    def test_gpu_layers_override_reaches_build_args(self):
        engine = self._engine()
        engine.gpu_layers = 18
        info = self._info()
        # _start applies the override after device handling; verify the flag.
        preset = Preset(threads=4, context=8192, kv_type="q8_0")
        preset.n_gpu_layers = int(engine.gpu_layers)
        with mock.patch("runmodel.backend.detect_backend", return_value="vulkan"):
            args = build_args("llama-server.exe", info, preset, host="127.0.0.1", port=9999)
        self.assertIn("-ngl", args)
        self.assertEqual(args[args.index("-ngl") + 1], "18")


class ContextGrowthTest(unittest.TestCase):
    """A long prompt must grow the window, never shrink it further."""

    def setUp(self):
        quiet = mock.patch("runmodel.recovery.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def _engine(self):
        engine = Engine(context=8192, kv_requested="q8_0", device="auto")
        engine._preset = Preset(threads=4, context=8192, kv_type="q8_0")
        engine.close = mock.Mock()
        engine.load = mock.Mock()
        return engine

    def _info(self):
        return mock.Mock(
            path=Path("E:/本地模型/Qwen3-4B-Q4_K_M.gguf"),
            id="Qwen3_4B", quantization="Q4_K_M", layers=36,
            context=40960, chat_template="",
        )

    def _overflow(self, tokens=18247, available=8192):
        return RuntimeError(
            f"llama-server HTTP 400: request ({tokens} tokens) exceeds the "
            f"available context size ({available} tokens), try increasing it"
        )

    def test_classify_context_overflow_and_other_400(self):
        self.assertEqual(classify_failure(self._overflow()), "context_overflow")
        self.assertEqual(classify_failure(RuntimeError(
            "llama-server HTTP 400: invalid response_format")), "fatal")

    def test_helpers_pick_a_safe_window_and_cheapest_kv(self):
        self.assertEqual(context_overflow_tokens(self._overflow()), 18247)
        self.assertEqual(context_for(18247, 40960), 24064)
        self.assertEqual(context_for(999999, 40960), 40960)
        self.assertEqual(context_for(1000, 40960), 4096)
        self.assertEqual(context_for(100000, 262144), 127232)
        self.assertEqual(kv_floor("Q4_K_M"), "q4_0")
        self.assertEqual(kv_floor("Q8_0"), "q4_0")

    def test_growth_rungs_widen_and_cheapen(self):
        rungs = build_growth_rungs(self._info(), 32768)
        self.assertEqual([r.name for r in rungs], ["grow_32768_q4_0", "grow_32768_cpu"])
        self.assertEqual(rungs[0].context, 32768)
        self.assertEqual(rungs[0].kv, "q4_0")
        self.assertEqual(rungs[0].device, "auto")
        self.assertEqual(rungs[0].gpu_layers, -1)
        self.assertEqual(rungs[1].device, "cpu")

    def test_ladder_never_shrinks_below_known_requirement(self):
        engine, info = self._engine(), self._info()
        names = [r.name for r in build_ladder(
            engine, info, initial_kv="q8_0", initial_context=8192, min_context=32768)]
        self.assertFalse([n for n in names if n.startswith("ctx_")])
        self.assertFalse([n for n in names if n.startswith("both_")])
        cpu = next(r for r in build_ladder(
            engine, info, initial_kv="q8_0", initial_context=8192, min_context=32768)
            if r.name == "cpu")
        self.assertEqual(cpu.context, 32768)

    def test_overflow_resets_an_exhausted_ladder_and_grows(self):
        engine, info = self._engine(), self._info()
        engine.load.side_effect = RuntimeError("ErrorOutOfDeviceMemory")
        manager = RecoveryManager(engine)
        manager.observe(info)
        with self.assertRaises(RecoveryExhausted):
            manager.recover(RuntimeError("ErrorOutOfDeviceMemory"))
        self.assertEqual(manager.as_dict()["remaining"], [])
        # A new kind of failure must revive the ladder instead of looping.
        engine.load.side_effect = None
        self.assertTrue(manager.recover(self._overflow()))
        self.assertEqual(manager.required_context, 24064)
        self.assertEqual(engine.context, 24064)
        self.assertEqual(engine.kv_requested, "q4_0")
        self.assertEqual(engine.device, "auto")
        self.assertEqual(engine.gpu_layers, -1)
        self.assertEqual(manager.current_rung, "grow_24064_q4_0")

    def test_second_overflow_does_not_loop(self):
        engine, info = self._engine(), self._info()
        manager = RecoveryManager(engine)
        manager.observe(info)
        self.assertTrue(manager.recover(self._overflow()))
        self.assertFalse(manager.recover(self._overflow(available=32768)))
        self.assertEqual(engine.load.call_count, 1)

    def test_growth_failure_falls_through_to_cpu_rung(self):
        engine, info = self._engine(), self._info()
        engine.load.side_effect = [RuntimeError("ErrorOutOfDeviceMemory"), None]
        manager = RecoveryManager(engine)
        manager.observe(info)
        self.assertTrue(manager.recover(self._overflow()))
        self.assertEqual(manager.current_rung, "grow_24064_cpu")
        self.assertEqual(engine.device, "cpu")
        self.assertEqual(engine.context, 24064)

    def test_health_reports_required_context(self):
        from runmodel.api import ApiState, health_payload
        engine, info = self._engine(), self._info()
        state = ApiState(engine)
        state.recovery.observe(info)
        state.recovery.recover(self._overflow())
        data = health_payload(state)["recovery"]
        self.assertEqual(data["required_context"], 24064)
        self.assertEqual(data["last_kind"], "context_overflow")


class EvaluateTest(unittest.TestCase):
    """Offline checks for the 100-point evaluation rules."""

    def test_dimension_weights_sum_to_100(self):
        from runmodel.evaluate import _CASES, _DIMENSIONS, _dim_max
        caps = dict((key, points) for key, _, points in _DIMENSIONS)
        self.assertEqual(sum(caps.values()), 100)
        for key, _, _ in _DIMENSIONS:
            if key == "performance":
                continue
            self.assertAlmostEqual(
                sum(c.points for c in _CASES if c.dim == key), _dim_max(key)
            )
        self.assertEqual(len({c.key for c in _CASES}), len(_CASES))

    def test_number_check_needs_standalone_digits(self):
        from runmodel.evaluate import _has_number
        self.assertTrue(_has_number("答案是 100 摄氏度", "100"))
        self.assertTrue(_has_number("391", "391"))
        self.assertFalse(_has_number("10 只鸟", "0"))
        self.assertFalse(_has_number("1391", "391"))

    def test_json_checks(self):
        from runmodel.evaluate import _CASES, check_answer
        case = next(c for c in _CASES if c.key == "json_object")
        good = '```json\n{"name": "张伟", "age": 32, "job": "工程师"}\n```'
        self.assertEqual(check_answer("json_object", good, case)[0], 1.0)
        self.assertEqual(check_answer("json_object", '{"name":"李","age":32,"job":"工程师"}', case)[0], 0.5)
        self.assertEqual(check_answer("json_object", "张伟，32 岁，工程师", case)[0], 0.0)

    def test_code_execution_and_safety(self):
        from runmodel.evaluate import _exec_code
        good = "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]"
        self.assertEqual(_exec_code(good, "palindrome")[0], 1.0)
        bad = "def is_palindrome(s):\n    return True"
        self.assertLess(_exec_code(bad, "palindrome")[0], 1.0)
        unsafe = "import os\ndef is_palindrome(s):\n    return True"
        self.assertEqual(_exec_code(unsafe, "palindrome")[0], 0.0)
        self.assertEqual(_exec_code("没有代码", "palindrome")[0], 0.0)

    def test_hallucination_checks(self):
        from runmodel.evaluate import _CASES, check_answer
        case = next(c for c in _CASES if c.key == "nobel")
        self.assertEqual(check_answer("deny", "诺贝尔奖并未设立数学奖", case)[0], 1.0)
        self.assertEqual(check_answer("deny", "获奖者是张三，他证明了黎曼猜想", case)[0], 0.0)

    def test_performance_grading(self):
        from runmodel.evaluate import score_performance
        entry = {
            "cases": {"a": {"tok_per_s": 30, "error": None}},
            "stream": {"ttft_s": 0.3, "error": None},
            "load_s": 3.0, "size_gib": 2.3,
        }
        earned, detail = score_performance(entry)
        self.assertEqual(earned, 15.0)
        self.assertEqual(detail["生成速度"]["earned"], 5)
        entry["cases"]["a"]["tok_per_s"] = 1.0
        entry["cases"]["a"]["error"] = "timeout"
        self.assertLess(score_performance(entry)[0], 15.0)

    def test_global_report_has_one_ranking_table(self):
        from runmodel.evaluate import _DIMENSIONS, render_global_report
        entry = {
            "name": "demo", "file": "demo.gguf", "quantization": "Q4_K_M",
            "size_gib": 2.33, "native_context": 40960, "layers": 36,
            "load_s": 4.0, "device": "GPU", "kv": "q8_0", "context_size": 8192,
            "cases": {}, "stream": {}, "performance_detail": {},
            "dimensions": {key: cap for key, _, cap in _DIMENSIONS},
            "total": 100.0, "errors": 0,
        }
        text = render_global_report(
            [entry], ["tiny"], {"date": "2026-12-18", "device": "GPU", "model_dir": "E:/本地模型"},
        )
        self.assertEqual(text.count("## 排名总览"), 1)
        self.assertEqual(text.count("| 排名 | 模型 | 总分 |"), 1)
        self.assertIn("demo", text)
        self.assertIn("100", text)


class PortBindingTest(unittest.TestCase):
    """Windows 端口劫持防护：不允许两个服务共享同一个 ip:port。"""

    def test_server_disables_reuse_address(self):
        from runmodel.api import ExclusiveThreadingHTTPServer

        self.assertFalse(ExclusiveThreadingHTTPServer.allow_reuse_address)

    def test_exclusive_flag_set_on_windows(self):
        import socket as sock
        from http.server import BaseHTTPRequestHandler
        from runmodel.api import ExclusiveThreadingHTTPServer

        class QuietHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

        server = ExclusiveThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        try:
            if os.name == "nt" and hasattr(sock, "SO_EXCLUSIVEADDRUSE"):
                self.assertEqual(
                    server.socket.getsockopt(sock.SOL_SOCKET, sock.SO_EXCLUSIVEADDRUSE), 1,
                )
        finally:
            server.server_close()

    def test_stale_listener_cannot_be_hijacked(self):
        import socket as sock
        from http.server import BaseHTTPRequestHandler
        from runmodel.api import ExclusiveThreadingHTTPServer

        class QuietHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

        with sock.socket(sock.AF_INET, sock.SOCK_STREAM) as stale:
            stale.setsockopt(sock.SOL_SOCKET, sock.SO_REUSEADDR, 1)
            stale.bind(("127.0.0.1", 0))
            stale.listen(1)
            port = stale.getsockname()[1]
            with self.assertRaises(OSError):
                ExclusiveThreadingHTTPServer(("127.0.0.1", port), QuietHandler)

    def test_serve_fails_loudly_when_port_is_taken(self):
        import contextlib
        import io
        import socket as sock
        from runmodel import api

        with sock.socket(sock.AF_INET, sock.SOCK_STREAM) as stale:
            stale.setsockopt(sock.SOL_SOCKET, sock.SO_REUSEADDR, 1)
            stale.bind(("127.0.0.1", 0))
            stale.listen(1)
            port = stale.getsockname()[1]
            buf = io.StringIO()
            with mock.patch("runmodel.api.Engine") as eng, \
                 mock.patch("runmodel.api.memory_budget", return_value=(1.0, "测试")), \
                 contextlib.redirect_stdout(buf):
                code = api.serve(["--port", str(port), "--model", "Qwen3-4B-Q4_K_M", "--no-think", "--split", "6"])
            self.assertEqual(code, 1)
            self.assertIn("无法监听", buf.getvalue())
            self.assertIn("findstr", buf.getvalue())
            self.assertFalse(eng.return_value.load.called)


class PrivacyTest(unittest.TestCase):
    """A local chat session must leave no conversation trace on disk."""

    def test_serve_does_not_enable_persistent_log_by_default(self):
        from runmodel import api

        with mock.patch("runmodel.api.ExclusiveThreadingHTTPServer") as srv, \
             mock.patch("runmodel.api.ApiState") as state_cls, \
             mock.patch("runmodel.api.Engine") as eng, \
             mock.patch("runmodel.api.memory_budget", return_value=(1.0, "测试")):
            state_cls.return_value.recovery.as_dict.return_value = {"ladder": []}
            srv.return_value.serve_forever.side_effect = KeyboardInterrupt
            api.serve(["--idle-timeout", "0", "--no-think"])
        self.assertIsNone(eng.call_args.kwargs.get("log_dir"))

    def test_serve_writes_log_only_with_explicit_dir(self):
        from runmodel import api

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch("runmodel.api.ExclusiveThreadingHTTPServer") as srv, \
                 mock.patch("runmodel.api.ApiState") as state_cls, \
                 mock.patch("runmodel.api.Engine") as eng, \
                 mock.patch("runmodel.api.memory_budget", return_value=(1.0, "测试")):
                state_cls.return_value.recovery.as_dict.return_value = {"ladder": []}
                srv.return_value.serve_forever.side_effect = KeyboardInterrupt
                api.serve(["--idle-timeout", "0", "--no-think", "--log-dir", folder])
            self.assertEqual(eng.call_args.kwargs.get("log_dir"), Path(folder))

    def test_temp_log_removed_on_stop(self):
        from runmodel.backend import _temp_logs

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runmodel-server-test.log"
            path.write_text("startup", encoding="utf-8")
            info = ModelInfo(Path("x.gguf"), "x")
            proc = ServerProcess(binary="fake", model=info, preset=suggest(info))
            proc._temp_log = path
            with backend._live_lock:
                _temp_logs.add(path)
            proc.stop()
            self.assertFalse(path.exists())
            with backend._live_lock:
                self.assertNotIn(path, _temp_logs)

    def test_cleanup_temp_logs_on_hard_exit(self):
        from runmodel.backend import _cleanup_temp_logs, _temp_logs

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runmodel-server-test.log"
            path.write_text("startup", encoding="utf-8")
            with backend._live_lock:
                _temp_logs.add(path)
            _cleanup_temp_logs()
            self.assertFalse(path.exists())
            with backend._live_lock:
                _temp_logs.discard(path)

    def test_stale_temp_logs_swept_only_for_dead_pids(self):
        from runmodel.backend import _sweep_stale_temp_logs

        with tempfile.TemporaryDirectory() as folder:
            stale = Path(folder) / "runmodel-server-99999999.log"
            live = Path(folder) / f"runmodel-server-{os.getpid()}.log"
            other = Path(folder) / "unrelated.log"
            for path in (stale, live, other):
                path.write_text("启动输出", encoding="utf-8")
            with mock.patch("runmodel.backend.tempfile.gettempdir", return_value=folder), \
                 mock.patch("runmodel.backend._pid_alive",
                            side_effect=lambda pid: pid == os.getpid()):
                _sweep_stale_temp_logs()
            self.assertFalse(stale.exists())
            self.assertTrue(live.exists())
            self.assertTrue(other.exists())


class CliArgumentTest(unittest.TestCase):
    """参数错误给中文提示而不是 traceback；CPU 模式说明不误导。"""

    @staticmethod
    def _capture(fn, *args):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = fn(*args)
        return code, buf.getvalue()

    def test_chat_missing_value(self):
        from runmodel.cli import run as chat_run

        code, out = self._capture(chat_run, ["-m"])
        self.assertEqual(code, 2)
        self.assertIn("缺少取值", out)
        self.assertIn("用法", out)

    def test_chat_bad_integer(self):
        from runmodel.cli import run as chat_run

        code, out = self._capture(chat_run, ["--max-tokens", "abc"])
        self.assertEqual(code, 2)
        self.assertIn("需要整数", out)

    def test_chat_equals_form_is_parsed(self):
        from runmodel.cli import run as chat_run

        with mock.patch("runmodel.cli.Engine") as eng, \
             mock.patch("builtins.input", side_effect=EOFError):
            eng.return_value.gpu.return_value.summary.return_value = "AMD 显卡：测试"
            code, out = self._capture(chat_run, ["-m", "x", "--max-tokens=16"])
        self.assertEqual(code, 0)
        self.assertNotIn("不能手动指定", out)

    def test_list_bad_context(self):
        import main

        code, out = self._capture(main._list_models, ["--context"])
        self.assertEqual(code, 2)
        self.assertIn("需要整数", out)

    def test_config_bad_integer(self):
        from runmodel.settings import run as config_run

        code, out = self._capture(config_run, ["--max-tokens", "abc"])
        self.assertEqual(code, 2)
        self.assertIn("用法", out)

    def test_argparse_error_is_chinese(self):
        import contextlib
        import io

        from runmodel.console import ChineseArgumentParser

        parser = ChineseArgumentParser(prog="测试")
        parser.add_argument("--device", choices=("auto", "cpu", "gpu"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as caught:
                parser.parse_args(["--device", "xxx"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("取值无效", err.getvalue())
        self.assertIn("可选值", err.getvalue())
        self.assertNotIn("invalid choice", err.getvalue())

    def test_device_note_explains_cpu(self):
        from runmodel.cli import _device_note

        engine = mock.MagicMock()
        engine.device_status = DeviceStatus(kind="cpu", backend="cpu")
        engine._preset = suggest(ModelInfo(Path("x.gguf"), "x"))
        note = _device_note(engine)
        self.assertIn("CPU 专用程序", note)
        self.assertIn("未使用显卡", note)
        engine.device_status = DeviceStatus(kind="gpu", backend="vulkan")
        self.assertEqual(_device_note(engine), "")


class AutomaticModeTest(unittest.TestCase):
    """The runtime mode is chosen per model; users only pick chat or serve."""

    @staticmethod
    def _capture(fn, *args):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = fn(*args)
        return code, buf.getvalue()

    def _info(self, **kw):
        params = dict(
            path=Path("a.gguf"), name="a", size=int(2.5 * 1024 ** 3),
            context=262144, layers=32, kv_heads=4, head_dim=256,
            quantization="Q4_K_M", full_attention_interval=4,
        )
        params.update(kw)
        return ModelInfo(**params)

    def test_budget_is_dynamic_from_free_ram_only(self):
        from runmodel import optimal

        # No OpenCL window caps the budget anymore: it follows the RAM that is
        # actually free right now, so closing other apps raises the ceiling.
        with mock.patch("runmodel.optimal.available_physical_gb", return_value=3.0):
            free, headroom, gpu, cpu = optimal.resource_snapshot()
        self.assertAlmostEqual(free, 3.0)
        self.assertAlmostEqual(headroom, 1.5)
        self.assertAlmostEqual(gpu, 1.5)  # 3.0 - max(1.5, 3.0 * 0.30)
        self.assertAlmostEqual(cpu, 1.5)

    def test_budget_grows_when_other_apps_free_ram(self):
        from runmodel import optimal

        seen = []
        for value in (3.0, 7.08, 10.0):
            with mock.patch("runmodel.optimal.available_physical_gb", return_value=value):
                seen.append(optimal.resource_snapshot())
        self.assertEqual([s[0] for s in seen], [3.0, 7.08, 10.0])
        self.assertTrue(all(seen[i][2] < seen[i + 1][2] for i in range(2)))
        self.assertTrue(all(seen[i][1] <= seen[i + 1][1] for i in range(2)))
        # 10 GiB free gives a 7.0 GiB budget: the old fixed 6.25 GiB window
        # would have clamped it to 4.25 GiB.
        self.assertAlmostEqual(seen[-1][1], 3.0)
        self.assertAlmostEqual(seen[-1][2], 7.0)

    def test_low_free_ram_picks_cheapest_cpu_rung_without_overcommit(self):
        from runmodel import optimal

        with mock.patch("runmodel.optimal.available_physical_gb", return_value=0.3):
            gpu, cpu = optimal.budgets()
            chain = optimal.chain_for(self._info(), gpu, cpu)
        # Genuinely low free RAM: no budget fits anything, so never trust a
        # fixed window. Start from the cheapest CPU rung (no Vulkan buffers).
        self.assertLess(gpu, 0.1)
        self.assertEqual(len(chain), 2)
        self.assertEqual(chain[0].device, "cpu")
        self.assertEqual(chain[0].preset.context, 1024)
        self.assertTrue(all(c.probe for c in chain))

    def test_free_ram_sampling_ignores_a_single_dip(self):
        from runmodel import optimal

        readings = iter([0.2, 6.5, 6.5])
        with mock.patch("runmodel.optimal.available_physical_gb", side_effect=lambda: next(readings)):
            _, headroom, gpu, cpu = optimal.resource_snapshot()
        self.assertAlmostEqual(headroom, 6.5 * 0.30)
        self.assertAlmostEqual(gpu, 6.5 - headroom)
        self.assertAlmostEqual(cpu, 6.5 - headroom)

    def test_tight_budget_starts_from_cheapest_rung(self):
        from runmodel.optimal import candidate_chain

        # Budget known but too small even for the cheapest config: never probe
        # from the widest window (shared Vulkan memory would not OOM, it would
        # push Windows into memory compression and drop to ~1 tok/s). The
        # cheapest CPU rung goes first because it holds no Vulkan buffers.
        chain = candidate_chain(self._info(), 2.0, 0.0)
        self.assertEqual(len(chain), 2)
        self.assertEqual(chain[0].device, "cpu")
        self.assertEqual(chain[0].preset.context, 1024)
        self.assertEqual(chain[0].preset.kv_type, "q4_0")
        self.assertTrue(chain[0].probe)
        self.assertEqual(chain[1].device, "auto")
        self.assertTrue(chain[1].probe)

    def test_tight_budget_ladder_says_probe_rungs_exceed_budget(self):
        import re

        # The probe rungs exceed the (valid) budget on purpose, so printing
        # them as plain [选用]/[候选] with "预计 X > 上限 Y" would read as a
        # contradiction. They must be tagged as measured attempts instead.
        from runmodel.engine import Engine
        from runmodel.optimal import candidate_chain, ladder

        info = self._info()
        gpu = cpu = 1.52  # usable(free=3.02): even the cheapest rung needs more
        chain = candidate_chain(info, gpu, cpu)
        rungs = ladder(info, gpu, cpu, chain=chain)
        proc = mock.MagicMock()
        proc.running = True
        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(3.02, 1.50, gpu, cpu)), \
                mock.patch("runmodel.engine.select_binary", return_value="fake"), \
                mock.patch("runmodel.engine.effective_device", return_value=("cpu", "cpu")), \
                mock.patch("runmodel.engine.ServerProcess", return_value=proc), \
                mock.patch("builtins.print") as output:
            Engine()._start_auto(info)
        lines = [str(c.args[0]) for c in output.call_args_list if c.args]
        stripped = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in lines]
        self.assertTrue(any("内存紧张" in line and "没有放得下的档位" in line for line in stripped))
        chosen = [line for line in stripped if "选用·实测" in line]
        self.assertEqual(len(chosen), 1)
        self.assertIn("CPU，上下文 1024，KV q4_0", chosen[0])
        self.assertIn("预算内没有放得下的档位，仍实测", chosen[0])
        self.assertIn("预计", chosen[0])
        self.assertIn("> 上限 1.52 GiB", chosen[0])
        fallback = [line for line in stripped if "候选·实测" in line]
        self.assertEqual(len(fallback), 1)
        self.assertIn("GPU，上下文 1024，KV q4_0", fallback[0])
        self.assertIn("超出预算仍实测兜底", fallback[0])
        # Plain verdicts must not contradict themselves any more.
        plain = [line for line in stripped if "] " in line and "·实测" not in line]
        for line in plain:
            if "选用" in line or "候选" in line:
                self.assertNotIn("> 上限", line)

    def test_unknown_budget_still_builds_a_full_gpu_first_ladder(self):
        from runmodel.optimal import candidate_chain

        chain = candidate_chain(self._info(), 0.0, 0.0)
        self.assertGreaterEqual(len(chain), 8)
        self.assertEqual(chain[0].device, "auto")
        self.assertEqual(chain[0].preset.context, 262144)
        self.assertEqual(chain[0].preset.kv_type, "f16")
        self.assertEqual(chain[-1].device, "cpu")
        self.assertEqual(chain[-1].preset.context, 1024)
        self.assertTrue(all(c.probe for c in chain))
        keys = {(c.device, c.preset.context, c.preset.kv_type) for c in chain}
        self.assertEqual(len(keys), len(chain))

    def test_probe_rungs_are_really_launched(self):
        from runmodel.engine import Engine

        info = self._info()
        calls = {"n": 0}

        def factory(*args, **kwargs):
            proc = mock.MagicMock()

            def start():
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise RuntimeError("common_fit_params: failed to fit params to free device memory")
                proc.running = True

            proc.start.side_effect = start
            return proc

        engine = Engine()
        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, 0.0, 0.0)), \
             mock.patch("runmodel.engine.select_binary", return_value="fake"), \
             mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")), \
             mock.patch("runmodel.engine.ServerProcess", side_effect=factory), \
             mock.patch("builtins.print") as output:
            engine._start_auto(info)
        self.assertEqual(calls["n"], 3)
        printed = " ".join(str(call.args[0]) for call in output.call_args_list if call.args)
        self.assertIn("自动最优模式：GPU", printed)
        self.assertIn("降级为", printed)

    def test_auto_mode_marks_gpu_red(self):
        from runmodel.engine import Engine
        from runmodel.optimal import Candidate
        from runmodel.presets import Preset

        info = self._info()
        candidate = Candidate(
            Preset(threads=4, context=4096), "auto", "GPU，上下文 4096，KV q8_0",
        )
        proc = mock.MagicMock()
        proc.running = True
        engine = Engine()
        with mock.patch("runmodel.console.enabled", return_value=True), \
             mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, 5.0, 5.0)), \
             mock.patch("runmodel.optimal.chain_for", return_value=[candidate]), \
             mock.patch("runmodel.engine.select_binary", return_value="fake"), \
             mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")), \
             mock.patch("runmodel.engine.ServerProcess", return_value=proc), \
             mock.patch("builtins.print") as output:
            engine._start_auto(info)
        printed = " ".join(str(call.args[0]) for call in output.call_args_list if call.args)
        self.assertIn("\x1b[90m自动最优模式：\x1b[0m\x1b[31mGPU\x1b[0m", printed)
        self.assertIn("上下文 4096，KV q8_0", printed)

    def test_engine_think_flag_reaches_server_preset(self):
        from runmodel.engine import Engine
        from runmodel.optimal import chain_for

        info = self._info()
        self.assertTrue(chain_for(info, 5.0, 5.0)[0].preset.reason_off)
        self.assertFalse(chain_for(info, 5.0, 5.0, think=True)[0].preset.reason_off)
        captured = {}
        proc = mock.MagicMock()
        proc.running = True

        def factory(*args, **kwargs):
            captured.update(kwargs)
            return proc

        engine = Engine(think=True)
        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, 5.0, 5.0)), \
             mock.patch("runmodel.engine.select_binary", return_value="fake"), \
             mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")), \
             mock.patch("runmodel.engine.ServerProcess", side_effect=factory), \
             mock.patch("builtins.print"):
            engine._start_auto(info)
        self.assertFalse(captured["preset"].reason_off)
        self.assertIsNone(captured["preset"].reason_budget)

    def test_slow_gpu_guard_triggers_on_short_replies(self):
        from runmodel.engine import DeviceStatus, Engine

        info = self._info()
        engine = Engine()
        engine._device_status = DeviceStatus("gpu", "vulkan")
        engine._active = info
        engine._last_usage = {"predicted_per_second": 1.2, "completion_tokens": 5}
        with mock.patch.object(engine, "load") as switch, \
             mock.patch("builtins.print") as output:
            self.assertFalse(engine.guard_slow_gpu())
            self.assertTrue(engine.guard_slow_gpu())
        switch.assert_called_once_with(info, device="cpu")
        printed = " ".join(str(c.args[0]) for c in output.call_args_list if c.args)
        self.assertIn("已自动切到 CPU 模式", printed)

    def test_full_ladder_lists_every_rung_with_skip_verdict(self):
        import re
        from runmodel.engine import Engine
        from runmodel.optimal import chain_for, context_choices, ladder, legal_widths

        info = self._info()
        gpu, cpu = 5.6, 0.27
        chain = chain_for(info, gpu, cpu)
        rungs = ladder(info, gpu, cpu, chain=chain)
        self.assertEqual(
            len(rungs), 2 * len(context_choices(info)) * len(legal_widths(info))
        )
        self.assertTrue(any(not r.fits for r in rungs))
        # 预算内档位现在全部进入尝试链，不再按固定数量抽样。
        self.assertTrue(all(r.in_chain for r in rungs if r.fits))

        proc = mock.MagicMock()
        proc.running = True
        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, gpu, cpu)), \
             mock.patch("runmodel.engine.select_binary", return_value="fake"), \
             mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")), \
             mock.patch("runmodel.engine.ServerProcess", return_value=proc), \
             mock.patch("builtins.print") as output:
            Engine()._start_auto(info)
        lines = [str(c.args[0]) for c in output.call_args_list if c.args]
        plain = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in lines]
        self.assertTrue(any("当前预算（按空闲内存实时计算）" in line and "动态余量" in line
                           for line in plain))
        self.assertTrue(any("逐档评估" in line and "含被跳过的级别" in line for line in plain))
        # 预算行与自动最优模式行都必须出现在逐档评估输出之后：
        # 先看每档结果，再看结论（最优模式）与预算总览。
        budget_idx = next(i for i, line in enumerate(plain)
                          if "当前预算（按空闲内存实时计算）" in line and "动态余量" in line)
        ladder_idx = next(i for i, line in enumerate(plain)
                          if "逐档评估" in line and "含被跳过的级别" in line)
        self.assertGreater(budget_idx, ladder_idx)
        mode_idx = next(i for i, line in enumerate(plain) if "自动最优模式" in line)
        self.assertGreater(mode_idx, ladder_idx)
        last_verdict = max(i for i, line in enumerate(plain) if "] GPU，" in line or "] CPU，" in line)
        self.assertGreater(budget_idx, last_verdict)
        self.assertGreater(mode_idx, last_verdict)
        verdicts = [line for line in plain if "] GPU，" in line or "] CPU，" in line]
        self.assertEqual(len(verdicts), len(rungs))
        skipped = [line for line in verdicts if "跳过" in line]
        self.assertTrue(skipped)
        self.assertTrue(all("预计" in line and "上限" in line for line in skipped))
        self.assertTrue(any("选用" in line for line in verdicts))
        self.assertFalse(any("未列入" in line for line in verdicts))

    def test_skipped_rungs_are_printed_one_by_one(self):
        from runmodel.engine import Engine

        info = self._info()
        calls = {"n": 0}

        def factory(*args, **kwargs):
            proc = mock.MagicMock()

            def start():
                calls["n"] += 1
                if calls["n"] <= 3:
                    raise RuntimeError("common_fit_params: failed to fit params to free device memory")
                proc.running = True

            proc.start.side_effect = start
            return proc

        engine = Engine()
        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, 5.6, 0.27)), \
             mock.patch("runmodel.engine.select_binary", return_value="fake"), \
             mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")), \
             mock.patch("runmodel.engine.ServerProcess", side_effect=factory), \
             mock.patch("builtins.print") as output:
            engine._start_auto(info)
        lines = [str(call.args[0]) for call in output.call_args_list if call.args]
        skipped = [line for line in lines if line.startswith("（跳过 ")]
        # 全量尝试链下 ceiling 收紧会跳过更多档，但真实启动次数不变（见下）。
        self.assertEqual(len(skipped), 191)
        self.assertIn("（跳过 GPU，上下文 168960，KV q4_0", skipped[0])
        self.assertIn("明显放不下", skipped[0])
        self.assertTrue(all("预计" in line and "上限" in line for line in skipped))
        self.assertTrue(any("降级为" in line for line in lines))
        # 链变长后靠 ceiling 收紧跳过，真正启动的后端仍是 4 次，没有重启爆炸。
        self.assertEqual(calls["n"], 4)

    def test_optimal_prefers_gpu_with_wide_context(self):
        from runmodel.optimal import choose_optimal

        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, 6.0, 6.0)):
            choice = choose_optimal(self._info())
        self.assertTrue(choice.candidate.device == "auto")
        self.assertGreaterEqual(choice.candidate.preset.context, 32768)
        self.assertIn("GPU", choice.label)

    def test_chain_runs_from_best_to_cheapest_and_covers_cpu(self):
        from runmodel.optimal import candidate_chain

        chain = candidate_chain(self._info(), 6.0, 6.0)
        self.assertGreaterEqual(len(chain), 5)
        self.assertEqual(chain[0].device, "auto")
        self.assertGreaterEqual(chain[0].preset.context, chain[-1].preset.context)
        self.assertTrue(any(c.device == "cpu" for c in chain))
        # A tight GPU budget must not strand the ladder on impossible wide
        # windows: small contexts have to stay reachable.
        self.assertTrue(any(c.preset.context <= 8192 for c in chain))
        keys = {(c.device, c.preset.context, c.preset.kv_type) for c in chain}
        self.assertEqual(len(keys), len(chain))

    def test_every_fitting_rung_enters_the_chain(self):
        from runmodel.optimal import candidate_chain, ladder

        info = self._info()
        gpu = cpu = 6.0
        chain = candidate_chain(info, gpu, cpu)
        rungs = ladder(info, gpu, cpu, chain=chain)
        fitting = [r for r in rungs if r.fits]
        self.assertTrue(fitting)
        self.assertTrue(all(r.in_chain for r in fitting))
        self.assertEqual(
            {(c.device, c.preset.context, c.preset.kv_type) for c in chain},
            {(r.candidate.device, r.candidate.preset.context, r.candidate.preset.kv_type)
             for r in fitting},
        )
        self.assertEqual(len(chain), len(fitting))

    def test_engine_split_flows_into_the_ladder(self):
        from runmodel.engine import Engine

        info = self._info()
        proc = mock.MagicMock()
        proc.running = True
        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, 6.0, 6.0)), \
             mock.patch("runmodel.optimal.chain_for") as chain_for_mock, \
             mock.patch("runmodel.optimal.ladder") as ladder_mock, \
             mock.patch("runmodel.engine.select_binary", return_value="fake"), \
             mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")), \
             mock.patch("runmodel.engine.ServerProcess", return_value=proc), \
             mock.patch("builtins.print"):
            chosen = mock.MagicMock()
            chosen.label = "GPU，上下文 1024，KV q4_0"
            chosen.probe = False
            chosen.device = "auto"
            chosen.preset.context = 1024
            chosen.preset.kv_type = "q4_0"
            chain_for_mock.return_value = [chosen]
            ladder_mock.return_value = []
            Engine(split=3)._start_auto(info)
        kwargs = chain_for_mock.call_args.kwargs
        self.assertEqual(kwargs.get("split"), 3)
        self.assertEqual(ladder_mock.call_args.kwargs.get("split"), 3)

    def test_no_gpu_budget_starts_on_cpu(self):
        from runmodel.optimal import candidate_chain

        chain = candidate_chain(self._info(), 0.0, 6.0)
        self.assertEqual(chain[0].device, "cpu")

    def test_start_auto_walks_ladder_on_real_oom(self):
        from runmodel.engine import Engine
        from runmodel.optimal import chain_for

        info = self._info()
        calls = {"n": 0}

        def factory(*args, **kwargs):
            proc = mock.MagicMock()

            def start():
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise RuntimeError("common_fit_params: failed to fit params to free device memory")
                proc.running = True

            proc.start.side_effect = start
            return proc

        engine = Engine()
        with mock.patch("runmodel.optimal.resource_snapshot", return_value=(0.0, 0.0, 6.0, 6.0)), \
             mock.patch("runmodel.engine.select_binary", return_value="fake"), \
             mock.patch("runmodel.engine.effective_device", return_value=("gpu", "vulkan")), \
             mock.patch("runmodel.estimate.estimate", return_value=mock.MagicMock(total_gib=0.0)), \
             mock.patch("runmodel.engine.ServerProcess", side_effect=factory), \
             mock.patch("builtins.print") as output:
            engine._start_auto(info)
            expected = chain_for(info)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(engine._preset, expected[2].preset)
        printed = " ".join(str(call.args[0]) for call in output.call_args_list if call.args)
        self.assertIn("自动最优模式", printed)
        self.assertIn("降级为", printed)

    def test_chat_and_config_reject_manual_mode_flags(self):
        from runmodel.cli import run as chat_run
        from runmodel.settings import run as config_run

        for runner, argv in (
            (chat_run, ["--device", "cpu"]),
            (chat_run, ["--context", "8192"]),
            (config_run, ["--context", "8192"]),
            (config_run, ["--device", "gpu"]),
        ):
            code, out = self._capture(runner, argv)
            self.assertEqual(code, 2, (runner.__module__, argv, out))
            self.assertIn("不能手动指定", out)

    def test_serve_has_no_mode_flags(self):
        import io
        import contextlib

        from runmodel.api import serve

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as caught:
                serve(["--help"])
        self.assertEqual(caught.exception.code, 0)
        help_text = out.getvalue()
        for flag in ("--device", "--context", "--kv", "--no-auto-recover", "--no-cpu-fallback"):
            self.assertNotIn(flag, help_text)


class ScenarioRegressionTest(unittest.TestCase):
    """Regressions found by simulating ClenWT's real request patterns."""

    @staticmethod
    def _info():
        return ModelInfo(
            Path("a.gguf"), "a", size=int(2.5 * 1024 ** 3), context=262144,
            layers=32, kv_heads=4, head_dim=256, quantization="Q4_K_M",
            full_attention_interval=4,
        )

    @staticmethod
    def _running_engine():
        engine = Engine()
        engine._server = mock.Mock()
        engine._server.running = True
        engine._active = ScenarioRegressionTest._info()
        engine._preset = Preset(threads=8, context=4096, kv_type="q4_0")
        engine._device_mode = "auto"
        engine._alias = "a"
        return engine

    # --- 超窗请求直接 400，不再重启后端扩窗 ---
    def test_long_prompt_rejected_without_restart(self):
        from runmodel.api import ApiState, BadRequest
        from runmodel.recovery import RecoveryManager

        engine = self._running_engine()
        state = ApiState(engine, default_model="x", idle_timeout=0)
        state.recovery = RecoveryManager(engine)
        state.recovery.observe(engine._active)
        with mock.patch.object(Engine, "_start") as start:
            with self.assertRaises(BadRequest) as caught:
                state.adapt_for_prompt(
                    [{"role": "user", "content": "啊" * 20000}], "x", 4096,
                )
        self.assertEqual(start.call_count, 0)
        self.assertIn("不会再扩窗或换模型", str(caught.exception))
        self.assertIsNone(engine.context)

    def test_load_unchanged_config_still_reuses_server(self):
        engine = self._running_engine()
        with mock.patch.object(Engine, "_start") as start:
            engine.load(engine._active)
        self.assertEqual(start.call_count, 0)

    # --- OpenAI 兼容参数不能丢（丢了会让 ClenWT 反复重试） ---
    def test_params_forward_openai_options(self):
        from runmodel.api import Handler

        params = Handler._params({
            "temperature": 0.8, "top_p": 0.95, "max_tokens": 64,
            "stop": ["\n\n", "END"], "seed": 42, "frequency_penalty": 0.5,
            "response_format": {"type": "json_object"},
        })
        extra = params["extra"]
        self.assertEqual(extra["stop"], ["\n\n", "END"])
        self.assertEqual(extra["seed"], 42)
        self.assertAlmostEqual(extra["frequency_penalty"], 0.5)
        self.assertEqual(extra["response_format"], {"type": "json_object"})
        self.assertEqual(params["max_tokens"], 64)

    def test_params_reject_malformed_openai_options(self):
        from runmodel.api import BadRequest, Handler

        bad = [
            {"stop": [1]}, {"seed": "x"}, {"response_format": "json"},
            {"response_format": {"type": "unknown"}},
            {"response_format": {"type": "json_schema", "json_schema": "x"}},
            {"temperature": True}, {"top_k": -1}, {"max_tokens": True},
        ]
        for payload in bad:
            with self.subTest(payload=payload):
                with self.assertRaises(BadRequest):
                    Handler._params(payload)

    def test_chat_merges_extra_without_overriding_owned_fields(self):
        engine = self._running_engine()
        engine._server.request.return_value = {"choices": []}
        engine.chat(
            [{"role": "user", "content": "hi"}],
            extra={"stop": ["END"], "max_tokens": 999999, "model": "evil"},
        )
        payload = engine._server.request.call_args.args[1]
        self.assertEqual(payload["stop"], ["END"])
        self.assertEqual(payload["max_tokens"], 4096)
        self.assertEqual(payload["model"], "a")

    # --- 畸形 messages 元素返回 400，而不是透传给引擎 ---
    def test_malformed_messages_are_rejected_with_400(self):
        import threading
        import urllib.request
        from urllib.error import HTTPError

        from runmodel.api import ApiState, ExclusiveThreadingHTTPServer, Handler

        class FakeEngine:
            ready = True
            active = self._info()
            calls = []
            context_size = 4096
            kv_type = "q4_0"
            running_on = "CPU"
            device_status = None
            last_usage = {}
            device = "auto"

            def models(self, *a, **kw):
                return [self.active]

            def find_model(self, key):
                return self.active

            def load(self, *a, **kw):
                return self.active

            def chat(self, messages, **kwargs):
                self.calls.append(kwargs)
                return {"choices": [{"message": {"content": "ok"}}]}

            def guard_slow_gpu(self):
                return False

        eng = FakeEngine()
        state = ApiState(eng, default_model="x", idle_timeout=0)
        Handler.state = state
        server = ExclusiveThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        cases = [
            ([1, 2, 3], "每一项必须是对象"),
            ([{"role": "bogus", "content": "x"}], "role"),
            ([{"role": "user", "content": {"a": 1}}], "content"),
        ]
        try:
            for messages, keyword in cases:
                body = json.dumps({"messages": messages, "max_tokens": 8}).encode()
                req = urllib.request.Request(url, data=body,
                                             headers={"Content-Type": "application/json"})
                with self.assertRaises(HTTPError) as caught:
                    urllib.request.urlopen(req, timeout=10)
                self.assertEqual(caught.exception.code, 400)
                self.assertIn(keyword, caught.exception.read().decode("utf-8", "replace"))
            # 合法请求仍能通过校验并到达引擎
            body = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                               "max_tokens": 8}).encode()
            req = urllib.request.Request(url, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
            self.assertEqual(len(eng.calls), 1)
        finally:
            server.shutdown()
            server.server_close()

    # --- 超窗请求返回 400，且不重启后端 / 不换模型 ---
    def test_oversized_prompt_returns_400_without_restart(self):
        import threading
        import urllib.request
        from urllib.error import HTTPError

        from runmodel.api import ApiState, ExclusiveThreadingHTTPServer, Handler

        class FakeEngine:
            ready = True
            active = self._info()
            calls = []
            loads = 0
            context_size = 4096
            context = None
            kv_requested = None
            gpu_layers = None
            kv_type = "q4_0"
            running_on = "CPU"
            device_status = None
            last_usage = {}
            device = "auto"

            def models(self, *a, **kw):
                return [self.active]

            def find_model(self, key):
                return self.active

            def load(self, *a, **kw):
                self.loads += 1
                return self.active

            def chat(self, messages, **kwargs):
                self.calls.append(kwargs)
                return {"choices": [{"message": {"content": "ok"}}]}

            def guard_slow_gpu(self):
                return False

        eng = FakeEngine()
        state = ApiState(eng, default_model="x", idle_timeout=0)
        Handler.state = state
        server = ExclusiveThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        try:
            body = json.dumps({"messages": [{"role": "user", "content": "啊" * 20000}],
                               "max_tokens": 4096}).encode()
            req = urllib.request.Request(url, data=body,
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as caught:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(caught.exception.code, 400)
            text = caught.exception.read().decode("utf-8", "replace")
            self.assertIn("超过当前上下文 4096", text)
            self.assertIn("不会再扩窗或换模型", text)
            self.assertEqual(eng.loads, 0)
            self.assertEqual(eng.calls, [])
        finally:
            server.shutdown()
            server.server_close()

    # --- 空闲卸载不能在 state.lock 内做耗时的 close ---
    def test_unload_if_idle_keeps_state_lock_free(self):
        import threading
        from runmodel.api import ApiState, unload_if_idle

        class SlowEngine:
            ready = True

            def close(self):
                time.sleep(0.4)

        state = ApiState(SlowEngine(), idle_timeout=1)
        state.last_activity = time.monotonic() - 5
        worker = threading.Thread(target=lambda: unload_if_idle(state), daemon=True)
        worker.start()
        time.sleep(0.05)
        begin = time.perf_counter()
        with state.lock:
            pass
        elapsed = time.perf_counter() - begin
        worker.join(timeout=3)
        self.assertLess(elapsed, 0.1)
        self.assertFalse(state._unloading)

    # --- 编程错误不应该触发一次无谓的重启（Vulkan 善后是有成本的） ---
    def test_programming_errors_are_not_recovered(self):
        from runmodel.api import BadRequest, _recoverable

        for exc in (AttributeError("x"), TypeError("x"), KeyError("x"),
                    NameError("x"), IndexError("x"), BadRequest("x")):
            self.assertFalse(_recoverable(exc), type(exc).__name__)
        for exc in (RuntimeError("llama-server exited during startup"),
                    OSError("connection refused"),
                    HTTPError("http://x", 503, "busy", None, None)):
            self.assertTrue(_recoverable(exc), type(exc).__name__)

    # --- stop() 先请求优雅退出，成功时不 TerminateProcess ---
    def test_stop_prefers_graceful_exit(self):
        process = mock.Mock()
        process.poll.side_effect = [None, 0]
        sp = ServerProcess(binary="fake", model=self._info(), preset=suggest(self._info()))
        sp.process = process
        with mock.patch("runmodel.backend._request_graceful_exit", return_value=True) as req, \
             mock.patch("runmodel.backend._unregister_child"):
            sp.stop()
        req.assert_called_once_with(process)
        process.terminate.assert_not_called()
        self.assertTrue(sp._graceful_exit)

    def test_stop_falls_back_to_terminate_after_grace_period(self):
        process = mock.Mock()
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired("fake", 8)
        sp = ServerProcess(binary="fake", model=self._info(), preset=suggest(self._info()))
        sp.process = process
        with mock.patch("runmodel.backend._request_graceful_exit", return_value=True), \
             mock.patch("runmodel.backend._unregister_child"), \
             mock.patch("runmodel.backend._warn_graceful_failure"):
            sp.stop()
        process.terminate.assert_called_once()

    # --- CREATE_NO_WINDOW 会让 CTRL_BREAK 失效，必须共享控制台 ---
    def test_start_keeps_console_shared_for_graceful_shutdown(self):
        info = self._info()
        sp = ServerProcess(binary="fake", model=info, preset=suggest(info))
        with mock.patch("runmodel.backend.subprocess.Popen") as popen, \
             mock.patch("runmodel.backend.build_args", return_value=["fake"]), \
             mock.patch("runmodel.backend._install_cleanup"), \
             mock.patch("runmodel.backend._attach_job", return_value=None), \
             mock.patch("runmodel.backend._warn_job_failure"), \
             mock.patch.object(ServerProcess, "healthy", return_value=True):
            proc = popen.return_value
            proc.pid = 12345
            proc.poll.return_value = None
            sp.start(timeout=1)
            kwargs = popen.call_args.kwargs
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            if os.name == "nt":
                flags = kwargs["creationflags"]
                self.assertEqual(flags & subprocess.CREATE_NEW_PROCESS_GROUP,
                                 subprocess.CREATE_NEW_PROCESS_GROUP)
                self.assertEqual(flags & subprocess.CREATE_NO_WINDOW, 0)
        with mock.patch("runmodel.backend._unregister_child"), \
             mock.patch("runmodel.backend._request_graceful_exit", return_value=False), \
             mock.patch("runmodel.backend._warn_graceful_failure"):
            sp.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
