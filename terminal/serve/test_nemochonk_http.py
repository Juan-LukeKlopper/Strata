"""Nano through the shared Strata server and a scripted token subprocess."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import nemochonk as nc


class Tokens(nc.server.ByteTokenizer):
    tokens = [str(i) for i in range(300)]


class NanoStartup(unittest.TestCase):
    def test_bind_failure_closes_resident_engine(self):
        with (patch.object(nc, "GGUFFile") as model,
              patch.object(nc.Tokenizer, "from_gguf") as tokenizer,
              patch.object(nc, "NanoEngine") as engine,
              patch.object(nc, "NanoService"),
              patch.object(nc.server, "serve", side_effect=OSError("bind failed"))):
            model.return_value.metadata = {"general.architecture": "nemochonk",
                                           "tokenizer.chat_template": "{{ messages }}"}
            tokenizer.return_value.pre = "tekken-num3"
            tokenizer.return_value.tokens = [""] * 34 + ["[THINK]", "[/THINK]"]
            with self.assertRaisesRegex(OSError, "bind failed"):
                nc.main(["--engine", sys.executable, "--model", "model.gguf"])
            engine.return_value.close.assert_called_once_with()


class NanoHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name)
        script = root / "engine.py"
        script.write_text("""import sys
import os
assert os.environ.get("GGML_NO_BACKTRACE") or os.environ.get("STRATA_BACKTRACE")
assert sys.argv[1:] == ["--serve", "model.gguf", "1024", "0"]
print("INFO engine=nemochonk_intel arch=nemochonk images=0")
print("READY 1024 stop", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    if line.strip() == "STOP":
        continue
    cmd, limit, *options, ids = line.split()
    assert cmd == "GEN"
    prompt = bytes(map(int, ids.split(",")))
    if b"Long" in prompt or b"Explicit" in prompt:
        assert b"[THINK]" not in prompt, "unexpected second prompt"
        budget = 16 if b"Explicit" in prompt else 32
        assert options == [f"reasoning_budget={budget}"]
        reply = b"[THINK]" + b"x"*(budget-1) + b"[/THINK]Paris"
    else:
        reply = b"[THINK]abc[/THINK]Paris"
    for token in [*reply, 2]:
        print("T", token)
    print("DONE", len(reply)+1, len(prompt), "1 1 stop 0 0 0", flush=True)
""")
        template = root / "template.jinja"
        template.write_text("{% for m in messages %}{{m.content}}{% endfor %}")
        # Run the fake executable with this interpreter, including on Windows.
        popen = nc.server.popen

        def spawn(label, argv, **kwargs):
            return popen(label, [sys.executable, *argv], **kwargs)

        with patch.object(nc.server, "popen", spawn):
            engine = nc.NanoEngine(str(script), ["model.gguf", "1024", "0"],
                                   env=nc.quiet_crash_env(dict(os.environ)))
        cls.engine = engine
        cls.addClassCleanup(engine.close)
        svc = nc.NanoService(engine, Tokens(), nc.ChatTemplate(template))
        svc.api_key = "test-key"
        http = nc.server.serve(svc, "127.0.0.1", 0)
        cls.addClassCleanup(http.server_close)
        cls.addClassCleanup(http.shutdown)
        cls.url = f"http://127.0.0.1:{http.server_port}/v1/"
        cls.req = dict(model="nemochonk", messages=[dict(role="user", content="Capital?")], max_tokens=64)

    def fetch(self, route, body=None, key="test-key"):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        with urlopen(Request(self.url + route, data, headers), timeout=10) as response:
            return response.read()

    def test_models_and_auth(self):
        self.assertEqual(json.loads(self.fetch("models"))["data"][0]["id"], "nemochonk")
        with self.assertRaises(HTTPError) as error:
            self.fetch("chat/completions", self.req, key="bad")
        error.exception.close()
        self.assertEqual(error.exception.code, 401)

    def test_process_reuse(self):
        child = self.engine.proc
        for _ in range(2):
            response = json.loads(self.fetch("chat/completions", self.req))
            self.assertEqual(response["choices"][0]["message"]["content"], "Paris")
            self.assertIs(self.engine.proc, child)
            self.assertIsNone(child.poll())

    def test_chat(self):
        response = json.loads(self.fetch("chat/completions", self.req))
        message = response["choices"][0]["message"]
        self.assertEqual(message["content"], "Paris")
        self.assertEqual(message["reasoning_content"], "abc")

    def test_answer_room(self):
        req = dict(self.req, messages=[dict(role="user", content="Long")])
        response = json.loads(self.fetch("chat/completions", req))
        message = response["choices"][0]["message"]
        self.assertEqual(message["content"], "Paris")
        self.assertTrue(message["reasoning_content"].startswith("x"))
        self.assertLess(response["usage"]["completion_tokens"], 64)

    def test_explicit_thinking_limit(self):
        req = dict(self.req, messages=[dict(role="user", content="Explicit")],
                   reasoning_budget_tokens=16, max_tokens=160)
        response = json.loads(self.fetch("chat/completions", req))
        self.assertEqual(response["choices"][0]["message"]["content"], "Paris")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertLessEqual(response["usage"]["completion_tokens"], 160)

    def test_stream(self):
        stream = self.fetch("chat/completions", dict(self.req, stream=True))
        self.assertIn(b"data: [DONE]", stream)
        self.assertNotIn(b"[THINK]", stream)

    def test_anthropic(self):
        response = json.loads(self.fetch("messages", self.req))
        self.assertEqual(response["content"][-1]["text"], "Paris")

    def test_responses(self):
        response = json.loads(self.fetch("responses", dict(model="nemochonk", input="Capital?")))
        self.assertIn("Paris", json.dumps(response["output"]))

    def test_reject_sampling(self):
        with self.assertRaises(HTTPError) as error:
            self.fetch("chat/completions", dict(self.req, temperature=1))
        error.exception.close()
        self.assertEqual(error.exception.code, 400)


@unittest.skipUnless(os.getenv("STRATA_NEMOCHONK_GGUF") and os.getenv("STRATA_NEMOCHONK_ENGINE"),
                     "requires Intel SYCL and a local Nano GGUF")
class ResidentGeneration(unittest.TestCase):
    def test_state_reset_after_cancel_and_error(self):
        model = os.environ["STRATA_NEMOCHONK_GGUF"]
        engine = nc.NanoEngine(os.environ["STRATA_NEMOCHONK_ENGINE"], [model, "128", "3"])
        self.addCleanup(engine.close)
        child = engine.proc
        self.assertTrue(engine.can_stop)
        tok = nc.Tokenizer.from_gguf(Path(model))
        prompt = [1] + tok.encode("The capital of France is")

        def generate(ids, limit):
            return engine.generate(ids, limit, {}, threading.Event())

        first = [t for t in generate(prompt, 6) if t is not None]
        self.assertTrue(tok.decode(first).strip().startswith("Paris"))
        with self.assertRaises(ValueError):
            list(generate([262144], 1))
        stream = generate([1] + tok.encode("Write a long story"), 100)
        try:
            next(t for t in stream if t is not None)
        finally:
            stream.close()
        self.assertEqual([t for t in generate(prompt, 6) if t is not None], first)
        self.assertIs(engine.proc, child)
        self.assertIsNone(child.poll())

    def test_short_reasoning_budget(self):
        model = Path(os.environ["STRATA_NEMOCHONK_GGUF"])
        md = nc.GGUFFile(model).metadata
        engine = nc.NanoEngine(os.environ["STRATA_NEMOCHONK_ENGINE"], [str(model), "8192", "0"])
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as directory:
            template = Path(directory) / "template.jinja"
            template.write_text(md["tokenizer.chat_template"], encoding="utf-8")
            svc = nc.NanoService(engine, nc.Tokenizer.from_gguf(model), nc.ChatTemplate(template))
        http = nc.server.serve(svc, "127.0.0.1", 0)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        body = dict(model="nemochonk", temperature=0, reasoning_effort="low",
                    reasoning_budget_tokens=16, max_tokens=96,
                    messages=[dict(role="user", content="What is 2 plus 2? Answer with a single digit.")])
        request = Request(f"http://127.0.0.1:{http.server_port}/v1/chat/completions",
                          json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=420) as response:
            result = json.load(response)
        usage = result["usage"]
        self.assertLessEqual(usage["completion_tokens_details"]["reasoning_tokens"], 16)
        self.assertLessEqual(usage["completion_tokens"], 96)
        choice = result["choices"][0]
        self.assertTrue(choice["message"]["content"].strip())
        # The exact greedy answer is specific to the tested Q8_0/MXFP4 MTP build.
        if md.get("general.name") == "Nano Official" and model.stat().st_size == 55182847168:
            self.assertEqual(choice["message"]["content"].strip(), "4")
            self.assertEqual(choice["finish_reason"], "stop")
