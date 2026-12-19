"""Explicit source-build launch of the local Intel Nano server."""
from __future__ import annotations

import argparse
import json
import os
import sys


def launch(a: argparse.Namespace) -> int:
    from strata_control import nemochonk_family
    from strata_cli.launch.catalog import resolve_nano
    _, model = resolve_nano(a.model or nemochonk_family.LOCAL_MODEL)

    # The general installer manages downloads, presets and background processes.
    # This opt-in path only accepts settings it can actually honor.
    supported = {
        "command", "raw_argv", "family", "model", "model_path", "engine_path", "context", "draft_tokens",
        "parallel", "kv", "vision", "mtp", "backend", "access", "listen", "port",
        "api_key_env", "no_api_key", "no_tui", "plan", "yes", "output",
    }
    for key, value in vars(a).items():
        if key not in supported and value not in (None, False, []):
            raise ValueError(f"NemoChonk does not support --{key.replace('_', '-')}")
    if not a.model_path or not a.engine_path:
        raise ValueError("NemoChonk needs --model-path GGUF and --engine-path FILE")
    if a.backend not in (None, "intel", "sycl"):
        raise ValueError("NemoChonk requires --backend intel")
    if a.parallel not in (None, 1) or a.kv not in (None, "fp16"):
        raise ValueError("NemoChonk requires --parallel 1 and --kv fp16")
    if a.vision not in (None, "off"):
        raise ValueError("For image input use terminal/tools/nemochonk_intel.py with --ppm and --mmproj")
    if a.access not in (None, "local") or a.listen not in (None, "127.0.0.1"):
        raise ValueError("NemoChonk serves on 127.0.0.1 only")
    if a.no_api_key and a.api_key_env is not None:
        raise ValueError("Choose either --no-api-key or --api-key-env")
    if a.api_key_env is not None and not os.environ.get(a.api_key_env, "").strip():
        raise ValueError("--api-key-env needs a non-empty environment variable")
    depth = a.draft_tokens if a.draft_tokens is not None else (3 if a.mtp == "on" else 0)
    if (a.mtp == "off" and depth) or (a.mtp == "on" and not depth):
        raise ValueError("--mtp and --draft-tokens disagree")
    if not a.plan and (not a.yes or a.output == "json"):
        raise ValueError("Use --plan to preview or --yes with human output to serve in the foreground")
    plan = nemochonk_family.plan(a.model_path, a.engine_path, context=a.context if a.context is not None else nemochonk_family.DEFAULT_CONTEXT, depth=depth)
    host, port = "127.0.0.1", a.port or 8080
    plan.update(model=model, host=host, port=port, foreground=True, authenticated=bool(a.api_key_env))
    if a.plan and a.output == "json":
        print(json.dumps({"schema_version": 1, "ok": True, "plan": plan}))
        return 0
    out = sys.stdout if a.plan else sys.stderr
    print(f"NemoChonk on Intel SYCL, foreground at http://{host}:{port}", file=out)
    print(f"Model {plan['model_path']}\nEngine {plan['engine_path']}", file=out)
    print(f"Context {plan['context']} tokens, MTP depth {depth}, one request at a time", file=out)
    for note in plan["warnings"]:
        print(note, file=out)
    if a.plan:
        return 0
    from serve.nemochonk import main
    args = ["--engine", str(plan["engine_path"]), "--model", str(plan["model_path"]),
            "--host", host, "--port", str(port), "--context", str(plan["context"]),
            "--depth", str(depth)]
    if a.api_key_env:
        args.extend(["--api-key-env", a.api_key_env])
    return main(args)
