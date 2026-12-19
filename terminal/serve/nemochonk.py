"""Local text-only Nano adapter for Strata's HTTP server."""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import os
from pathlib import Path
import tempfile
import threading

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server
from strata_control.childenv import quiet_crash_env
from serve.frontend import OutputParser, Event, ChatTemplate
from gguf_reader import GGUFFile
from strata_tokenizer import Tokenizer


class NanoParser(OutputParser):
    """Nano emits its own opening tag. Read only the Nano channel markers."""

    wrap_up = "[/THINK]"

    def feed(self, delta):
        self.buf += delta
        events = []
        while self.buf:
            tag = "[/THINK]" if self.state == "reasoning" else "[THINK]"
            before, found, after = self.buf.partition(tag)
            if not found:
                keep = max(i for i in range(len(tag)) if before.endswith(tag[:i]))
                before, after = before[:len(before) - keep], before[len(before) - keep:]
            if before:
                events.append(Event(self.state, before))
            self.buf = after
            if not found:
                break
            self.state = "content" if self.state == "reasoning" else "reasoning"
        return events

    def finish(self, reason=None):
        tail, self.buf = self.buf, ""
        return [Event(self.state, tail)] if tail else []


class NanoEngine(server.StrataEngine):
    """Keep the model resident and use Strata's serial GEN transport."""

    inline_reasoning_budget = True

    @staticmethod
    def sampling_keys(sampling, **kwargs):
        budget = sampling.get("_nano_budget")
        return f" reasoning_budget={int(budget)}" if budget else ""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False,
                 reasoning_budget=None):
        if cancel.is_set():
            return
        options = dict(sampling or {}, _nano_budget=reasoning_budget)
        yield from super().generate(ids, max_new, options, cancel, embeddings, prefill_only)


class NanoService(server.Service):
    def __init__(self, engine, tokenizer, template):
        super().__init__(engine, tokenizer, template, model_name="nemochonk")
        self.model_arch = self.family = "nemochonk"
        self.stop_ids = {2}
        self.parser_cls = NanoParser
        self.think_end = "[/THINK]"
        self.emits_thinking_tag = True

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        req = req or {}
        if tools or force or any(m.get("tool_calls") for m in messages):
            raise ValueError("Nano HTTP does not support tools")
        if req.get("temperature", 0) != 0 or req.get("logit_bias"):
            raise ValueError("Nano supports greedy generation only")
        effort = req.get("reasoning_effort", "high")
        if effort not in ("low", "high", "max"):
            raise ValueError("Nano reasoning_effort must be low, high or max")
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Expected a final user message")
        marked, texts = [], {}
        for i, message in enumerate(messages):
            text = message.get("content")
            if message.get("role") not in ("system", "assistant", "user") or not isinstance(text, str):
                raise ValueError("Nano HTTP supports text messages only")
            marker = f"__STRATA_TEXT_{i}__"
            texts[marker] = text
            marked.append({"role": message["role"], "content": marker})
        rendered = self.template.render(marked, bos_token=self.tok.tokens[1], eos_token=self.tok.tokens[2],
                                        reasoning_effort=effort)
        # Substitute once, then protect every user-supplied literal from
        # special-token recognition, including strings that look like markers.
        plain, prompt = [], ""
        for marker, text in texts.items():
            prefix, found, rendered = rendered.partition(marker)
            if not found:
                raise ValueError("Unsupported Nano conversation layout")
            prompt += prefix
            plain.append((len(prompt), len(prompt) + len(text)))
            prompt += text
        ids = self.tok.encode(prompt + rendered, parse_special=True, plain=plain)
        room = self.engine.max_context - len(ids)
        if room <= 0:
            raise ValueError("Prompt exceeds Nano context")
        return ids, False, min(room, max_new if max_new and max_new > 0 else 256)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--host", choices=("localhost", "127.0.0.1"), default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--depth", type=int, choices=range(4), default=0)
    p.add_argument("--api-key-env")
    args = p.parse_args(argv)
    key = os.getenv(args.api_key_env, "") if args.api_key_env else ""
    if args.api_key_env and not key.strip():
        p.error("API key variable is empty")
    if not 1 <= args.context <= 1048576 or not 0 <= args.port <= 65535:
        p.error("invalid context or port")
    if not args.engine.is_file() or not os.access(args.engine, os.X_OK):
        p.error("expected executable Nano engine")
    md = GGUFFile(args.model).metadata
    tok = Tokenizer.from_gguf(args.model)
    if md.get("general.architecture") != "nemochonk" or tok.pre != "tekken-num3":
        p.error("expected a Nano GGUF with Tekken tokenizer")
    if tok.tokens[34:36] != ["[THINK]", "[/THINK]"]:
        p.error("expected Nano thinking markers at IDs 34 and 35")
    engine = NanoEngine(str(args.engine.resolve()),
                        [str(args.model.resolve()), str(args.context), str(args.depth)],
                        env=quiet_crash_env(dict(os.environ)))
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "template.jinja"
            path.write_text(md["tokenizer.chat_template"], encoding="utf-8")
            svc = NanoService(engine, tok, ChatTemplate(path))
        svc.api_key = key
        httpd = server.serve(svc, args.host, args.port)
        try:
            print(f"ready: http://{args.host}:{httpd.server_port}/v1", flush=True)
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
