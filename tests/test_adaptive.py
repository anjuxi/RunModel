"""自适应服务：token 估算与超窗预检。"""

import unittest
from pathlib import Path
from unittest import mock

from runmodel.adaptive import estimate_tokens
from runmodel.discovery import ModelInfo


def _info(name, ctx, size_gb=2.0, family="qwen", healthy=True, quant="Q4_K_M"):
    return ModelInfo(
        Path(name + ".gguf"), name, alias=name,
        architecture="qwen3" if family == "qwen" else "chatglm",
        family=family, context=ctx, size=int(size_gb * 1024 ** 3),
        header_ok=healthy, quantization=quant,
    )


class AdaptiveTest(unittest.TestCase):
    def test_token_estimate_chinese_heavier_than_english(self):
        # Same character count: CJK chars weigh ~1 token, latin ~0.35.
        zh = estimate_tokens([{"role": "user", "content": "你好世界" * 25}], margin=1.0)
        en = estimate_tokens([{"role": "user", "content": "abcd" * 25}], margin=1.0)
        self.assertGreater(zh, en)

    def test_token_estimate_margin_and_empty(self):
        self.assertEqual(estimate_tokens([]), 0)
        base = estimate_tokens([{"role": "user", "content": "a" * 100}], margin=1.0)
        with_margin = estimate_tokens([{"role": "user", "content": "a" * 100}], margin=1.3)
        self.assertAlmostEqual(with_margin, int(base * 1.3), delta=1)



class ApiAdaptTest(unittest.TestCase):
    """serve 预检：超出启动档位窗口直接 400，不再扩窗或换模型。"""

    @staticmethod
    def _state():
        from runmodel.api import ApiState

        engine = mock.MagicMock()
        engine.ready = True
        engine.context_size = 4096
        engine.kv_requested = None
        engine.active = _info("Qwen3-4B-Q4_K_M", 40960)
        engine.models.return_value = [engine.active, _info("Qwen3.5-4B", 262144)]
        state = ApiState(engine)
        state.recovery = mock.MagicMock()
        state.recovery.required_context = 0
        return state

    def _reject(self, state, tokens, max_tokens=4096):
        from runmodel.api import BadRequest

        with mock.patch("runmodel.api.estimate_tokens", return_value=tokens):
            with self.assertRaises(BadRequest) as caught:
                state.adapt_for_prompt([{"role": "user", "content": "x"}], None, max_tokens)
        return str(caught.exception)

    def test_short_prompt_no_action(self):
        state = self._state()
        with mock.patch("runmodel.api.estimate_tokens", return_value=1000):
            self.assertIsNone(state.adapt_for_prompt([{"role": "user", "content": "x"}], None, 100))
        state.engine.load.assert_not_called()

    def test_prompt_plus_max_tokens_is_the_budget(self):
        state = self._state()
        text = self._reject(state, 1000, 4096)
        self.assertIn("共需 5096 tokens", text)
        self.assertIn("超过当前上下文 4096", text)
        self.assertIn("模型原生上限 40960", text)

    def test_error_gives_usable_max_tokens_ceiling(self):
        state = self._state()
        text = self._reject(state, 100, 5000)
        self.assertIn("把 max_tokens 调到不超过 3996", text)

    def test_no_restart_or_model_switch_on_overflow(self):
        state = self._state()
        text = self._reject(state, 100000)
        self.assertIn("不会再扩窗或换模型", text)
        state.engine.load.assert_not_called()
        self.assertIsNone(state.engine.kv_requested)
        self.assertIsNone(state.last_model)

    def test_no_engine_is_noop(self):
        state = self._state()
        state.engine.ready = False
        state.engine.active = None
        with mock.patch("runmodel.api.estimate_tokens", return_value=999999):
            self.assertIsNone(state.adapt_for_prompt([], None, 4096))


class DefaultModelTest(unittest.TestCase):
    """serve 的默认模型与旧调用端（ClenWT）名字的兼容。"""

    def test_default_serve_model(self):
        from runmodel.api import DEFAULT_SERVE_MODEL
        self.assertEqual(DEFAULT_SERVE_MODEL, "Qwen3.5-4B-abliterated.Q4_K_M")

    def test_legacy_request_alias_normalizes_to_default(self):
        from runmodel.api import DEFAULT_SERVE_MODEL, normalize_request_model
        self.assertEqual(normalize_request_model("Qwen3_4B"), DEFAULT_SERVE_MODEL)
        self.assertEqual(normalize_request_model("  qwen3_4b "), DEFAULT_SERVE_MODEL)
        self.assertEqual(
            normalize_request_model("Qwen3-4B-Q4_K_M"), "Qwen3-4B-Q4_K_M",
        )
        self.assertIsNone(normalize_request_model(None))

    def test_ensure_model_resolves_legacy_name(self):
        import contextlib
        import io
        from runmodel.api import ApiState, DEFAULT_SERVE_MODEL

        engine = mock.MagicMock()
        engine.ready = False
        engine.active = None
        engine.find_model.return_value = _info(DEFAULT_SERVE_MODEL, 262144)
        state = ApiState(engine)
        state.recovery = mock.MagicMock()
        with contextlib.redirect_stdout(io.StringIO()):
            state.ensure_model("Qwen3_4B")
        engine.find_model.assert_called_once_with(DEFAULT_SERVE_MODEL)
        self.assertEqual(state.last_model, DEFAULT_SERVE_MODEL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
