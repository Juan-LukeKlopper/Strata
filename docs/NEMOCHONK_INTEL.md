# Mistral 5 Nano on Intel Arc

This experimental Linux command runs one greedy completion or one chat turn.
It reads a local NemoChonk Nano 95B A7B Preview GGUF. It has its own opt-in
SYCL target. Existing Strata model selection, the desktop app and the server
are unchanged.

## Build and check

Use a oneAPI environment with icx, icpx, Level Zero, Ninja, CMake and Python 3.
Install the Terminal tokenizer dependencies and Jinja2 for chat.
Run these commands from the repository root.

```bash
cmake -S engine/sycl -B build-nano -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_SYCL_NEMOCHONK=ON \
  -DSTRATA_SYCL_PARITY=OFF
cmake --build build-nano -j4 --target nemochonk_intel \
  nemochonk_gdp_parity nemochonk_mix_parity nemochonk_dsa_parity \
  nemochonk_moe_parity nemochonk_vision_parity nemochonk_vision_loader_parity
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
ctest --test-dir build-nano -R nemochonk --output-on-failure
export STRATA_NEMOCHONK_GGUF=/path/to/NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf
export STRATA_NEMOCHONK_ENGINE="$PWD/build-nano/nemochonk_intel"
(cd terminal/tools && python3 -m unittest test_nemochonk_intel test_strata_tokenizer)
```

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
  uses Strata's GGUF reader. It keeps dense projections on the GPU and reads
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
- Set `STRATA_NEMO_TRACE=1` to log the two highest scores at each
  prediction, including drafts. The numerical tests compare individual
  kernels against reference calculations. They do not establish model-wide
  equivalence with other runtimes.
