"""Intel Nano family selection through the actual launch command parser."""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest.mock import patch, Mock

from strata_cli import cli


class NanoLaunch(unittest.TestCase):
    base = ["launch", "--family", "nemochonk", "--model-path", "nano.gguf",
            "--engine-path", "nemochonk_intel"]

    def invoke(self, *flags):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(self.base + list(flags))
        return code, out.getvalue()

    def setUp(self):
        self.server = Mock()
        self.server.main.return_value = 0
        modules = patch.dict(sys.modules, {"serve.nemochonk": self.server})
        modules.start()
        self.addCleanup(modules.stop)
        plan = patch("strata_control.nemochonk_intel_gguf.plan",
                     return_value={"model_path": "/nano.gguf", "engine_path": "/nemochonk_intel",
                                   "context": 8192, "depth": 3, "warnings": []})
        self.plan = plan.start()
        self.addCleanup(plan.stop)

    @patch.dict(os.environ, {"STRATA_NANO_TEST": "secret-test-value"})
    def test_plan_only(self):
        code, text = self.invoke("--plan", "--output", "json", "--context", "8k",
                                 "--mtp", "on", "--port", "8844", "--api-key-env", "STRATA_NANO_TEST")
        self.assertEqual(code, 0, text)
        self.plan.assert_called_once_with("nano.gguf", "nemochonk_intel", context=8192, depth=3)
        plan = json.loads(text)["plan"]
        self.assertEqual(plan["port"], 8844)
        self.assertTrue(plan["authenticated"])
        self.assertNotIn("secret-test-value", text)
        self.server.main.assert_not_called()

    def test_foreground(self):
        code, text = self.invoke("--yes", "--no-tui", "--draft-tokens", "3", "--backend", "intel")
        self.assertEqual(code, 0, text)
        self.server.main.assert_called_once_with(
            ["--engine", "/nemochonk_intel", "--model", "/nano.gguf",
             "--host", "127.0.0.1", "--port", "8080", "--context", "8192", "--depth", "3"])

    def test_community_model_still_resolves(self):
        from strata_cli.launch.catalog import Catalog
        self.assertEqual(Catalog.resolve(None, "q4_k_m", "nemochonk"), ("nemochonk", "Q4_K_M"))

    def test_standard_nemochonk_launch_does_not_select_local_engine(self):
        with patch("strata_cli.launch.nemochonk.launch") as local:
            self.base = ["launch", "--family", "nemochonk", "--model", "Ultra"]
            with patch("strata_cli.launch.store.list_presets", return_value=[]) as presets:
                self.invoke("--list-presets")
            presets.assert_called_once_with()
            local.assert_not_called()

    def test_local_model(self):
        code, text = self.invoke("--plan", "--model", "nano", "--output", "json")
        self.assertEqual(code, 0, text)
        self.assertEqual(json.loads(text)["plan"]["model"], "nano")

    def test_unsafe_or_unsupported_settings_fail_before_start(self):
        for flags in (["--access", "lan"], ["--parallel", "2"], ["--kv", "int8"], ["--new-key"],
                      ["--vision", "on"], ["--mtp", "off", "--draft-tokens", "2"],
                      ["--backend", "amd"], ["--save-preset", "foo"]):
            with self.subTest(flags=flags):
                code, text = self.invoke("--yes", "--output", "json", "--plan", *flags)
                self.assertEqual(code, 2, text)
                self.assertFalse(json.loads(text)["ok"])
        self.plan.assert_not_called()
        self.server.main.assert_not_called()
