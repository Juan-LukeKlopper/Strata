# Local Mistral 5 Nano GGUF files on Intel Arc for Linux

This experimental Linux command runs one greedy completion or one chat turn.
It reads a local NemoChonk Nano 95B A7B Preview GGUF. You can also launch a
local text server from the Terminal source checkout. Select the family
explicitly. The desktop app and automatic model recommendations are unchanged.

For Compact and Ultra `.strata` packs, see the [ncsy engine](../engine/src/nemochonk/sycl/ncsy/README.md).
The local GGUF path below uses a source build and requires both
`--model-path` and `--engine-path`. Normal pack selection and release
availability are unchanged.

## Build and check

Use a oneAPI environment with icx, icpx, Level Zero, Ninja, CMake and Python 3.
Install the Terminal tokenizer dependencies and Jinja2 for chat.
Run these commands from the repository root.

```bash
cmake -S engine/sycl -B build-nano -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_SYCL_NEMOCHONK=ON \
  -DSTRATA_SYCL_PARITY=OFF
cmake --build build-nano -j4 --target nemochonk_check_build
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
ctest --test-dir build-nano -R nemochonk --output-on-failure
export STRATA_NEMOCHONK_GGUF=/path/to/NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf
export STRATA_NEMOCHONK_ENGINE="$PWD/build-nano/nemochonk_intel"
(cd terminal/tools && python3 -m unittest test_nemochonk_intel test_strata_tokenizer)
```

The optional real-model test checks six greedy tokens against the llama.cpp
CPU reference for the Nano Preview IQ2_M build. It also compares depth 3
with depth 0. Other builds can select different tokens.
Run `(cd terminal && python3 -m pytest -q serve/test_nemochonk_http.py)`
with both environment variables set to check that a rejected request and
a cancelled request leave the same process ready for another prompt.

For a rootless Podman wrapper, use the unittest command above or specify
the local container store in the wrapper. The Terminal pytest configuration
isolates XDG_DATA_HOME. This can hide an existing image from Podman. Use
`--pull=never` for an image that must already exist locally.

## Tested local weights

The [Q8_0/MXFP4 MTP GGUF](https://huggingface.co/sh0wie/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP-GGUF)
also works with the commands below. Set `STRATA_NEMOCHONK_GGUF` to its path.
The tested file has 55,182,847,168 bytes and SHA-256
`a350a65a5acf517b4cc999f956be6dec166e7642bdacb0c6abbf4dfd2e675193`.

On a 12 GB Arc B580 with 125 GiB host RAM, the highest sampled process
VRAM usage was 4.39 GiB for a 29-token HTTP prompt at depth 0 with
an 8192-token context setting. The CPU reads expert weights from the
mapped file. Allow for system RAM and disk space as well as GPU memory.
This measurement does not cover a full context.

## Run

```bash
export OMP_NUM_THREADS=10
python3 terminal/tools/nemochonk_intel.py --engine build-nano/nemochonk_intel \
  --model "$STRATA_NEMOCHONK_GGUF" --raw --max-new 6 "The capital of France is"
```

Remove `--raw` to use the embedded chat template. Use `--effort low`,
`high` or `max` for chat. A prompt of `-` reads standard input.
Use a trusted GGUF. The tokenizer reads the model's Tekken vocabulary.

For a single image, use chat mode with `--mmproj /path/to/mmproj-F16.gguf`
and `--ppm /path/to/image.ppm`. Supply an 8-bit RGB binary PPM (P6).
The Pixtral encoder reads F16 and F32 tensors. The tested projector file
from [Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-F16.gguf)
has SHA-256 `35d858593cc3a0e5a235e830a02a1aa01956e7f9ffc515475902eef2ae8776c0`.

## Scope and limits

- Tested hardware is a 12 GB Arc B580 with an i5-13400F and 125 GiB system RAM.
  Memory limits on smaller hosts are unmeasured.
- Use a single Nano GGUF with Q8_0 embedding, Q8_0 or F32 projections,
  score-space routing, and IQ2_S, IQ3_S or MXFP4 routed experts. The runner
  uses Strata's GGUF reader. It rounds input activations to Q8_0 for Q8_0
  and MXFP4 matrices and Q8_K for IQ2_S and IQ3_S matrices to match the
  CPU reference. It keeps dense projections on the GPU and reads
  selected expert rows on the CPU with Strata's vendored ggml decoders.
- All 40 trunk blocks run sequentially. The GGUF stores precomputed
  three-stream read, write and mixing weights. The router reads the
  pre-mixer state. The shared FFN reads the post-mixer state.
- The cache stores FP16 keys and values. The indexer selects 2048 positions
  after the dense prefix. Prompt processing is token by token. Long prompts
  and large images can take considerable time.
- Text supports `--depth 0` through `--depth 3`. Depth 0 is the default.
  The MTP layer proposes tokens and the trunk checks each token in order.
  This verifies draft behavior and adds work. No speedup is claimed.
  Images require depth 0.
- The numerical tests compare individual kernels against reference calculations.
  They do not establish model-wide equivalence with other runtimes.

## Start a local text server

Setup checks the local files and Intel GPU. It estimates the dense projection
and cache sizes. It does not download weights or save a preset.

```bash
python3 terminal/setup.py --family nemochonk --model-path "$STRATA_NEMOCHONK_GGUF" \
  --engine-path "$STRATA_NEMOCHONK_ENGINE" --plan
python3 terminal/strata.py launch --family nemochonk --model nano \
  --model-path "$STRATA_NEMOCHONK_GGUF" --engine-path "$STRATA_NEMOCHONK_ENGINE" \
  --context 8192 --port 8080 --yes --no-tui
```

The server listens on 127.0.0.1. Stop it with Ctrl+C. For authentication,
pass `--api-key-env NAME` with the name of a nonempty environment variable.
Use `--plan --output json` in place of `--yes --no-tui` to inspect settings.
Select text drafting with `--draft-tokens 0` through `3`.

From another terminal, try this request if authentication is off.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2 plus 2?"}],"max_tokens":192,"temperature":0,"reasoning_effort":"low"}'
```

HTTP supports greedy text only, one request at a time. StrataEngine starts
the Intel executable with `--serve` and waits for `READY` before listening.
The model stays loaded between requests. Each `GEN` starts with empty
attention and recurrent state. `STOP` cancels generation at a token boundary.
At the reasoning limit the engine emits the closing token and continues
in the same request. Rebuild the binary when updating the server. Tools,
image requests and nonzero temperature are unsupported. Use the command above in the Run section for images.

A very short reasoning budget can interrupt a sentence. The engine adds
the Nano closing marker before resuming. This limits the reasoning channel,
but it cannot guarantee that the model follows a requested output format.
For example, a 16-token reasoning cap failed a one-digit response check
on the IQ2_M model. The Q8_0/MXFP4 MTP model returned exactly `4`
and stopped for the same request. The CPU reference produced the same first five
continuation tokens from the identical interrupted prefix.
