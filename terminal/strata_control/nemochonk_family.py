"""Opt-in local file setup for the Linux SYCL Nano runner. No downloads or default selection."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

from strata_control import cgroup_memory, intel_app

ARCH = FAMILY = "nemochonk"
TITLE = "Mistral 5 NemoChonk Nano"
EXE = "nemochonk_intel"
DEFAULT_CONTEXT = 8192
CONTEXTS = tuple(8192 << power for power in range(8))
# A local GGUF has no release/quantization row. Never offer a download.
LOCAL_MODEL = "nano"
FAMILIES = {
    FAMILY: {"title": TITLE, "by": "Mistral AI", "tag": FAMILY, "name": FAMILY, "arch": ARCH,
             "local_only": True, "models": {LOCAL_MODEL: {"format": "gguf"}}},
}
_GIB = 1024 ** 3


def _inspect(path, depth):
    from tools.gguf_reader import BLOCK_GEOMETRY, GGUFFile

    gguf = GGUFFile(path)
    md = gguf.metadata
    expected = {"general.architecture": ARCH, "tokenizer.ggml.pre": "tekken-num3",
                "nemochonk.block_count": 41, "nemochonk.embedding_length": 3072,
                "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10,
                "nemochonk.moe_latent_size": 768, "nemochonk.hyper_connection.count": 3,
                "nemochonk.attention.indexer.top_k": 2048, "nemochonk.attention.head_count": 16,
                "nemochonk.router_bias_space": "score"}
    for key, value in expected.items():
        if md.get(key) != value:
            raise ValueError(f"Expected {TITLE} with {key} = {value}")
    available = path.stat().st_size - gguf.data_start
    dense = 0
    names = set()
    for t in gguf.tensors:
        if t.name in names or t.type_id not in (0, 1, 8, 21, 22, 39) or not t.shape or min(t.shape) <= 0:
            raise ValueError(f"Duplicate or unsupported Nano tensor {t.name} ({t.type_name})")
        names.add(t.name)
        unit, size = BLOCK_GEOMETRY[t.type_name]
        nbytes = math.prod(t.shape) // unit * size
        if t.shape[0] % unit or t.offset + nbytes > available:
            raise ValueError(f"Truncated or misaligned tensor {t.name}")
        if t.name.endswith((".ffn_up_exps.weight", ".ffn_down_exps.weight")):
            if t.type_id not in (21, 22, 39):
                raise ValueError(f"Expected IQ2_S, IQ3_S or MXFP4 experts in {t.name}")
        elif t.name == "token_embd.weight":
            if t.type_id != 8:
                raise ValueError("Nano requires a Q8_0 token embedding")
        elif t.name.endswith(".ssm_conv1d.weight") or t.shape[0] <= 3 or math.prod(t.shape[1:]) == 1:
            if t.type_id not in (0, 1):
                raise ValueError(f"Expected F16 or F32 weights in {t.name}")
        elif t.type_id not in (0, 8):
            raise ValueError(f"Expected Q8_0 or F32 projections in {t.name}")
        elif depth or not t.name.startswith("blk.40."):
            dense += nbytes
    required = {"token_embd.weight", "output.weight", "output_norm.weight", "hc_head_read.weight"}
    required.update(f"blk.{i}.attn_q.weight" for i in range(41 if depth else 40))
    if depth:
        required.add("blk.40.nextn.eh_proj.weight")
    if required - names:
        raise ValueError("Expected a single Nano GGUF. Missing " + sorted(required - names)[0])
    return dense


def plan(model_path, engine_path, *, context=DEFAULT_CONTEXT, depth=0, mmproj=None, hardware=None):
    """Validate one local GGUF and estimate memory for one sequence without launching the engine."""
    if not sys.platform.startswith("linux"):
        raise ValueError("NemoChonk needs Linux and Intel Arc")
    if depth not in range(4) or not 1 <= context <= 1048576:
        raise ValueError("Expected draft depth 0..3 and context 1..1048576")
    if not model_path or not engine_path:
        raise ValueError("Supply --model-path and --engine-path")
    model = Path(model_path).expanduser().resolve()
    engine = Path(engine_path).expanduser().resolve()
    if not model.is_file() or model.suffix.lower() != ".gguf":
        raise ValueError("Supply a single local Nano .gguf file")
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise ValueError(f"Supply an executable {EXE} built with -DSTRATA_SYCL_NEMOCHONK=ON")
    if mmproj:
        from tools.gguf_reader import GGUFFile
        projector = Path(mmproj).expanduser().resolve()
        if depth or not projector.is_file():
            raise ValueError("Vision needs a local projector and draft depth 0")
        vision = GGUFFile(projector)
        if (vision.metadata.get("clip.projector_type") != "pixtral" or not vision.tensors or
                any(t.type_id not in (0, 1) for t in vision.tensors)):
            raise ValueError("Expected a Pixtral F16/F32 GGUF projector")
    cards = intel_app.arc_cards() if hardware is None else hardware
    gpu = next((c for c in cards if c.get("vendor") == "intel" and c.get("usable", True)), None)
    if not gpu:
        raise ValueError("No usable Intel Arc card found. Check the Linux graphics driver")
    dense = _inspect(model, depth)
    # One FP16 key, value and index per position in each of the 8 attention layers, plus optional MTP.
    kv = (8 + int(bool(depth))) * (256 + 256 + 128) * 2 * context
    vram = float(gpu.get("vram_gb") or 0) * _GIB
    warnings = []
    if vram and dense > vram:
        raise ValueError(f"Nano projections alone need {dense / _GIB:.2f} GiB of GPU memory")
    if not vram or dense + (400000 + context * 321) * 4 >= vram:
        warnings.append("GPU memory for the weights and SYCL workspace is uncertain")
    _, free = cgroup_memory.ram_bytes()
    if free is None or free < model.stat().st_size + kv:
        warnings.append("The model and cache may exceed available RAM. Mapped expert reads may slow generation")
    return dict(family=FAMILY, arch=ARCH, backend="sycl", model_path=str(model), engine_path=str(engine),
                context=context, depth=depth, mmproj=str(projector) if mmproj else None,
                gpu=gpu, dense_bytes=dense, model_bytes=model.stat().st_size, kv_bytes=kv, warnings=warnings)


def setup(argv):
    parser = argparse.ArgumentParser(description=f"Check local {TITLE} files and Intel Arc memory")
    parser.add_argument("--family", choices=[FAMILY], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--engine-path", required=True)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--draft-tokens", type=int, default=0)
    parser.add_argument("--mmproj")
    parser.add_argument("--plan", action="store_true", help="Print the setup plan as JSON")
    args = parser.parse_args(argv)
    try:
        result = plan(args.model_path, args.engine_path, context=args.context,
                      depth=args.draft_tokens, mmproj=args.mmproj)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.plan:
        print(json.dumps(result, indent=2))
    else:
        print(f"{TITLE} on {result['gpu']['name']} with {result['model_path']}")
        for warning in result["warnings"]:
            print(warning)
        print("Use strata launch with the same family, model path and engine path to start the server.")
    return 0
