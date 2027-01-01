"""RunModel must not depend on PyAMDC; GPU detection uses OpenCL directly."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runmodel import opencl  # noqa: E402
from runmodel.gpu import detect  # noqa: E402

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "runmodel"


class NoPyAmdcDependencyTest(unittest.TestCase):
    def test_sources_never_import_pyamdc(self):
        offenders = []
        for path in sorted(PACKAGE_DIR.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith(("import pyamdc", "from pyamdc")):
                    offenders.append(f"{path.name}: {stripped}")
        self.assertEqual(offenders, [], "RunModel must not import PyAMDC")

    def test_bootstrap_only_keeps_model_dir(self):
        from runmodel import bootstrap

        self.assertFalse(hasattr(bootstrap, "ensure_siblings"))
        self.assertFalse(hasattr(bootstrap, "find_workspace_root"))
        self.assertTrue(str(bootstrap.default_model_dir()))

    def test_detect_works_when_pyamdc_is_blocked(self):
        script = (
            "import sys; sys.modules['pyamdc'] = None\n"
            "from runmodel.gpu import detect\n"
            "r = detect()\n"
            "print('available=', r.available, 'note=', r.note)\n"
            "print('summary=', r.summary())\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("available=", proc.stdout)
        self.assertNotIn("PyAMDC 不可用", proc.stdout)


class DetectTest(unittest.TestCase):
    def test_missing_runtime_degrades(self):
        with mock.patch.object(opencl, "ensure_runtime", side_effect=RuntimeError("no lib")):
            report = detect()
        self.assertFalse(report.available)
        self.assertIn("OpenCL 运行时不可用", report.note)

    def test_enumeration_failure_degrades(self):
        with mock.patch.object(opencl, "ensure_runtime", return_value=object()), \
             mock.patch.object(opencl, "list_devices", side_effect=RuntimeError("boom")):
            report = detect()
        self.assertFalse(report.available)
        self.assertIn("设备枚举失败", report.note)

    def test_no_amd_platform(self):
        with mock.patch.object(opencl, "ensure_runtime", return_value=object()), \
             mock.patch.object(opencl, "list_devices", return_value=[]):
            report = detect()
        self.assertTrue(report.available)
        self.assertEqual(report.devices, [])
        self.assertEqual(report.note, "未检测到 AMD 平台")

    def test_device_fields_and_summary(self):
        info = opencl.DeviceInfo(
            name="gfx1035",
            compute_units=6,
            global_memory=int(6.2 * 1024 ** 3),
            unified_memory=True,
        )
        with mock.patch.object(opencl, "ensure_runtime", return_value=object()), \
             mock.patch.object(opencl, "list_devices", return_value=[("AMD", "gfx1035")]), \
             mock.patch.object(opencl, "device_info", return_value=info):
            report = detect()
        self.assertTrue(report.available)
        self.assertEqual(report.devices, ["gfx1035"])
        self.assertEqual(report.device_name, "gfx1035")
        self.assertEqual(report.compute_units, 6)
        self.assertAlmostEqual(report.global_memory_gb, 6.2, places=1)
        self.assertTrue(report.unified)
        self.assertIn("gfx1035，6 CU", report.summary())
        self.assertTrue(report.summary().endswith("！"))

    def test_device_info_failure_keeps_device_list(self):
        with mock.patch.object(opencl, "ensure_runtime", return_value=object()), \
             mock.patch.object(opencl, "list_devices", return_value=[("AMD", "gfx1035")]), \
             mock.patch.object(opencl, "device_info", side_effect=RuntimeError("nope")):
            report = detect()
        self.assertTrue(report.available)
        self.assertEqual(report.devices, ["gfx1035"])
        self.assertIn("设备信息不可用", report.note)


class HelpersTest(unittest.TestCase):
    def test_query_string_reads_two_step_buffer(self):
        import ctypes

        text = b"gfx1035\x00"

        def query(handle, param, size, buf, out_size):
            if size == 0:
                out_size._obj.value = len(text)
                return 0
            ctypes.memmove(buf, text, len(text))
            out_size._obj.value = len(text)
            return 0

        self.assertEqual(opencl._query_string(query, 0, 0), "gfx1035")

    def test_query_uint_reads_four_bytes(self):
        def query(handle, param, size, buf, out_size):
            buf._obj.value = 6
            return 0

        self.assertEqual(opencl._query_uint(query, 0, 0), 6)

    def test_check_raises_on_error(self):
        with self.assertRaises(opencl.OpenClError):
            opencl._check(-5, "demo")


if __name__ == "__main__":
    unittest.main(verbosity=2)
