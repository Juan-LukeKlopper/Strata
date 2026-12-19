"""Check local Nano setup without an engine download or a live GPU."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from strata_control import nemochonk_intel_gguf as nano


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux SYCL only")
class NanoSetup(unittest.TestCase):
    cards = [{"vendor": "intel", "name": "Intel Arc B580", "vram_gb": 12}]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "nano.gguf"
        self.model.write_bytes(b"invalid")
        self.engine = sys.executable

    def test_rejects_missing_or_wrong_hardware(self):
        for cards in ([], [{"vendor": "nvidia"}], [{"vendor": "intel", "usable": False}]):
            with self.assertRaisesRegex(ValueError, "Intel Arc"):
                nano.plan(self.model, self.engine, hardware=cards)

    def test_model_header(self):
        with self.assertRaisesRegex(ValueError, "GGUF"):
            nano.plan(self.model, self.engine, hardware=self.cards)

    def test_invalid_inputs(self):
        for args in (dict(depth=4), dict(context=0), dict(context=1048577), dict(depth=3, mmproj=self.model)):
            with self.assertRaises(ValueError):
                nano.plan(self.model, self.engine, hardware=self.cards, **args)
        with self.assertRaisesRegex(ValueError, "executable"):
            nano.plan(self.model, self.model, hardware=self.cards)

    @patch.object(nano, "_inspect", return_value=5 * 1024**3)
    def test_memory(self, inspect):
        with self.assertRaisesRegex(ValueError, "GPU memory"):
            nano.plan(self.model, self.engine, hardware=[dict(self.cards[0], vram_gb=4)])
        with patch.object(nano.cgroup_memory, "ram_bytes", return_value=(None, 1024)):
            plan = nano.plan(self.model, self.engine, context=4096, depth=3, hardware=self.cards)
        self.assertEqual(plan["kv_bytes"], 9 * 640 * 2 * 4096)
        self.assertTrue(plan["warnings"])
        self.assertEqual(plan["backend"], "sycl")

    @unittest.skipUnless(os.getenv("STRATA_NEMOCHONK_GGUF"), "needs local Nano weights")
    def test_real_model(self):
        plan = nano.plan(os.environ["STRATA_NEMOCHONK_GGUF"], self.engine, hardware=self.cards)
        self.assertEqual(plan["kv_bytes"], 8 * 640 * 2 * 8192)
        self.assertGreater(plan["dense_bytes"], 0)
        self.assertLess(plan["dense_bytes"], plan["model_bytes"])
