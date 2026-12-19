"""Nano through the shared Strata server and a scripted token subprocess."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import nemochonk as nc


class Tokens(nc.server.ByteTokenizer):
    tokens = [str(i) for i in range(300)]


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
prompt = bytes(map(int, sys.stdin.read().split(",")))
if b"Long" in prompt or b"Explicit" in prompt:
    assert b"[THINK]" not in prompt, "unexpected second prompt"
    assert sys.argv[4] == "--reasoning-budget"
    budget = int(sys.argv[5])
    assert budget == (16 if b"Explicit" in prompt else 32)
    reply = b"[THINK]" + b"x"*(budget-1) + b"[/THINK]Paris"
else:
    reply = b"[THINK]abc[/THINK]Paris"
print("tokens: "+",".join(map(str, [*reply, 2])))
""")
        template = root / "template.jinja"
        template.write_text("{% for m in messages %}{{m.content}}{% endfor %}")
        engine = nc.NanoEngine(sys.executable, script, 1024, 0)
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
