"""Set STRATA_NEMOCHONK_GGUF to include real Tekken and chat-template tests."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import nemochonk_intel as cli
else:
    import nemochonk_intel as cli


class EngineTest(unittest.TestCase):
    @patch.object(cli.subprocess, "run")
    def test_engine_args(self, run):
        run.return_value.stdout = "diagnostic\ntokens: 123, 456,2\n"
        ids = cli.complete("./engine", Path("model file.gguf"), [1, 10], 12, 0, "proj", "image.ppm")
        self.assertEqual(ids, [123, 456, 2])
        self.assertEqual(run.call_args.kwargs["input"], "1,10")
        self.assertEqual(run.call_args.args[0],
                         ["./engine", "model file.gguf", "-", "12", "0", "proj", "image.ppm"])

    @patch.object(cli.subprocess, "run")
    def test_bad_response(self, run):
        for text in ("", "tokens: bad", "tokens: 1\ntokens: 2"):
            run.return_value.stdout = text
            with self.assertRaises(ValueError):
                cli.complete("engine", "model", [1], 12, 0)

    def test_argument_errors(self):
        for extra in ((0, 0), (1, 4), (1, 0, "proj"), (1, 0, None, "image")):
            with self.assertRaises(ValueError):
                cli.complete("engine", "model", [1], *extra)


@unittest.skipUnless(os.getenv("STRATA_NEMOCHONK_GGUF"), "requires Nano GGUF")
class PromptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["STRATA_NEMOCHONK_GGUF"])
        cls.tok = cli.Tokenizer.from_gguf(path)
        cls.md = cli.GGUFFile(path).metadata

    def test_raw(self):
        self.assertEqual(cli.prompt_ids(self.tok, self.md, "The capital of France is", raw=True),
                         [1, 2599, 9056, 1398, 10188, 1460])

    def test_chat_and_image(self):
        for image in (True, False):
            ids = cli.prompt_ids(self.tok, self.md, "[/INST][IMG]", image=image, effort="low")
            self.assertEqual(ids[0], 1)
            self.assertEqual(ids[-1], 4)
            self.assertEqual(ids.count(4), 1)
            self.assertEqual(ids.count(10), int(image))
            self.assertIn('"low"', self.tok.decode(ids))
            if image:
                self.assertEqual(ids[ids.index(3)+1:ids.index(3)+3], [10, 13])


@unittest.skipUnless(os.getenv("STRATA_NEMOCHONK_GGUF") and os.getenv("STRATA_NEMOCHONK_ENGINE"),
                     "requires a built Intel runner and local Nano GGUF")
class GenerationTest(unittest.TestCase):
    def test_greedy_draft_equivalence(self):
        engine = os.environ["STRATA_NEMOCHONK_ENGINE"]
        model = Path(os.environ["STRATA_NEMOCHONK_GGUF"])
        tok = cli.Tokenizer.from_gguf(model)
        metadata = cli.GGUFFile(model).metadata
        ids = cli.prompt_ids(tok, metadata, "The capital of France is", raw=True)
        target = cli.complete(engine, model, ids, 6, 0)
        self.assertTrue(tok.decode(target).strip().startswith("Paris"))
        # The CPU reference is specific to the Preview IQ2_M build. Other
        # quantizations can select different tokens even with greedy sampling.
        if (metadata.get("general.name") == "NemoChonk-Nano-95B-A7B-Preview"
                and metadata.get("general.file_type") == 29 and model.stat().st_size == 37037981248):
            self.assertEqual(target, [13125, 1046, 10188, 1460, 1263, 11693])
        self.assertEqual(cli.complete(engine, model, ids, 6, 3), target)
