"""Single-turn NemoChonk chat or raw completion with the Strata SYCL engine.

python terminal/tools/nemochonk_intel.py --engine ./nemochonk_intel --model model.gguf "What is GDP?"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from .gguf_reader import GGUFFile
    from .strata_tokenizer import Tokenizer
else:
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer


def prompt_ids(tok, md, prompt, *, raw=False, effort="high", image=False):
    if md.get("general.architecture") != "nemochonk" or tok.pre != "tekken-num3":
        raise ValueError("expected NemoChonk GGUF with tekken-num3 tokenizer")
    bos = md["tokenizer.ggml.bos_token_id"]
    if raw:
        if image:
            raise ValueError("image input requires chat mode")
        prefix = [bos] if md.get("tokenizer.ggml.add_bos_token", True) else []
        return prefix + tok.encode(prompt, plain=[(0, len(prompt))])

    from jinja2.sandbox import ImmutableSandboxedEnvironment

    template = md.get("tokenizer.chat_template")
    if not template:
        raise ValueError("GGUF has no chat template. Use --raw for completion")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)

    def reject(message):
        raise ValueError(message)

    # Only template literals may become control tokens, even if the user
    # supplied a literal [/INST] or [IMG] as part of the question.
    marker = "__STRATA_USER_CONTENT__"
    content = [{"type": "image"}, {"type": "text", "text": marker}] if image else marker
    rendered = env.from_string(template).render(
        messages=[{"role": "user", "content": content}], add_generation_prompt=True,
        reasoning_effort=effort, raise_exception=reject, bos_token=tok.tokens[bos],
        eos_token=tok.tokens[md["tokenizer.ggml.eos_token_id"]])
    if rendered.count(marker) != 1:
        raise ValueError("chat template did not render a single user prompt")
    before, after = rendered.split(marker)
    span = (len(before), len(before) + len(prompt))
    ids = tok.encode(before + prompt + after, parse_special=True, plain=[span])
    if image:
        # The template emits one placeholder. The engine expands it to patch
        # embeddings. Pixtral terminates the expanded image with IMG_END.
        if tok.tokens[10] != "[IMG]" or tok.tokens[13] != "[IMG_END]" or ids.count(10) != 1:
            raise ValueError("expected one Nano image placeholder")
        end = ids.index(10) + 1
        if ids[end:end + 1] != [13]:
            ids.insert(end, 13)
    return ids


def complete(engine, model, ids, max_new, depth, mmproj=None, ppm=None):
    if not ids or max_new < 1 or depth not in range(4):
        raise ValueError("expected prompt tokens, max-new >= 1 and depth 0..3")
    if bool(mmproj) != bool(ppm):
        raise ValueError("supply both --mmproj and --ppm")
    if mmproj and depth:
        raise ValueError("image input requires depth 0")
    command = [str(engine), str(model), "-", str(max_new), str(depth)]
    if mmproj:
        command.extend([str(mmproj), str(ppm)])
    result = subprocess.run(command, input=",".join(map(str, ids)), check=True, stdout=subprocess.PIPE, text=True)
    rows = [s.partition(":")[2].strip() for s in result.stdout.splitlines() if s.startswith("tokens:")]
    if len(rows) != 1:
        raise ValueError("expected one generated token list from the engine")
    return [int(x) for x in rows[0].split(",")] if rows[0] else []


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--depth", type=int, choices=range(4), default=0)
    p.add_argument("--raw", action="store_true", help="complete the literal prompt without chat formatting")
    p.add_argument("--effort", choices=("low", "high", "max"), default="high")
    p.add_argument("--mmproj", type=Path)
    p.add_argument("--ppm", type=Path)
    p.add_argument("prompt", help="user message or - for standard input")
    args = p.parse_args(argv)
    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    try:
        md = GGUFFile(args.model).metadata
        tok = Tokenizer.from_gguf(args.model)
        ids = prompt_ids(tok, md, prompt, raw=args.raw, effort=args.effort, image=bool(args.ppm))
        generated = complete(args.engine, args.model, ids, args.max_new, args.depth, args.mmproj, args.ppm)
        if any(i < 0 or i >= len(tok.tokens) for i in generated):
            raise ValueError("engine returned an invalid token ID")
        eos = md["tokenizer.ggml.eos_token_id"]
        if eos in generated:
            generated = generated[:generated.index(eos)]
        print(tok.decode(generated))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
