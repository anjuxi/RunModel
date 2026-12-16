"""Offline tests: model discovery, presets, and command assembly.

No GPU or inference required; run with `python -m unittest discover -s tests`.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runmodel.backend import (
    build_args, effective_device, find_binary, parse_device, select_binary,
)
from runmodel.discovery import ModelInfo, alias_for_file, file_for_alias, inspect_model, scan_models
from runmodel.engine import DeviceStatus, Engine
from runmodel.gpu import detect_backend
from runmodel.presets import suggest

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

    def test_registry_aliases(self):
        self.assertEqual(alias_for_file("Qwen3.5-9B-Q4_K_M.gguf"), "Qwen35_9B")
        self.assertEqual(alias_for_file("MiniCPM5-1B-F16.gguf"), "MiniCPM5_1B")
        self.assertEqual(alias_for_file("Phi-4-mini-instruct-Q4_K_M.gguf"), "Phi_4_mini")
        self.assertEqual(file_for_alias("Qwen35_9B"), "Qwen3.5-9B-Q4_K_M.gguf")
        self.assertEqual(alias_for_file("unlisted.gguf"), "unlisted")

    def test_find_model_by_alias(self):
        if not MODEL_DIR.is_dir():
            self.skipTest("model directory not present")
        engine = Engine()
        info = engine.find_model("qwen35_9b")
        self.assertEqual(info.path.name, "Qwen3.5-9B-Q4_K_M.gguf")
        self.assertEqual(info.id, "Qwen35_9B")
        self.assertEqual(engine.find_model(info.path.name).id, "Qwen35_9B")
        with self.assertRaises(FileNotFoundError):
            engine.find_model("not-a-model")


class PresetTest(unittest.TestCase):
    def test_context_scales_with_size(self):
        small = ModelInfo(Path("a.gguf"), "a", size=400 * 1024 ** 2, context=4096)
        large = ModelInfo(Path("b.gguf"), "b", size=5 * 1024 ** 3, context=32768)
        self.assertGreater(suggest(large).context, suggest(small).context)

    def test_threads_positive(self):
        info = ModelInfo(Path("a.gguf"), "a", size=1024)
        self.assertGreaterEqual(suggest(info, threads=4).threads, 1)

    def test_all_models_skip_thinking(self):
        reasoning = ModelInfo(Path("a.gguf"), "a", size=1024, family="qwen")
        plain = ModelInfo(Path("b.gguf"), "b", size=1024, family="llama")
        self.assertTrue(suggest(reasoning).reason_off)
        self.assertTrue(suggest(plain).reason_off)


class BackendTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
