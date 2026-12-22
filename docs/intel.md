# Glimmer 1.0 and 1.5 on Intel GPUs

This experimental Linux x86-64 build runs the same native Glimmer exports as the ROCm build on one Intel GPU through ggml Vulkan. The tested GPU is an Arc Pro B70 with 32 GB of VRAM. The worker also needs system RAM for the server, weight loading and staging. Allow about 20 GB on disk per model version, plus space for the checkout, build cache and wheel.

## Building from source

Use a recent Intel Vulkan driver. The tested environment used Ubuntu 26.04, the kernel xe driver, Mesa 26.2.4, GCC 15 and Python 3.14. Run `vulkaninfo --summary` as the user who will serve the model and look for an Intel GPU with vendor ID `0x8086`. That user needs read and write access to the matching render node under `/dev/dri`.

On Ubuntu 26.04, install the system dependencies once.

```sh
sudo apt-get install build-essential git pkg-config patchelf python3-venv \
    libzip-dev zlib1g-dev libvulkan-dev glslc spirv-headers mesa-vulkan-drivers vulkan-tools
```

From the repository root, use separate build and runtime environments. The native build reads torchgen from the pinned CPU PyTorch package. Serving has no PyTorch dependency.

```sh
git submodule update --init --depth 1 -- third-party/executorch
python3 -m venv .wheel-venv
.wheel-venv/bin/python -m pip install 'cmake>=3.26,<4' 'setuptools>=77' 'wheel>=0.45' pyyaml build patchelf
.wheel-venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0'
MUSE_INFERENCE_NATIVE_BACKEND=intel CMAKE_BUILD_PARALLEL_LEVEL=8 \
    .wheel-venv/bin/python -m build --wheel --no-isolation
python3 -m venv .venv
. .venv/bin/activate
python -m pip install dist/muse_inference-*+intel-py3-none-linux_x86_64.whl
```

The first build fetches the required nested submodules and STB. Lower the parallelism on a memory-constrained host. This is a local Linux wheel. It uses the system libzip 5 ABI, zlib, GNU C++ runtime and Vulkan loader. Build and run on compatible systems.

## Running the model

```sh
muse-inference pull glimmer_1_5
muse-inference serve --native-device gpu --concurrency 1 --context 32768
```

The first command selects the native model, DFlash2 draft and matching vision package from [Meta's Glimmer 1.5 ExecuTorch release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/main/native-int4). It verifies each file and saves the selection. Check startup for the Intel device name, `libggml-vulkan.so` and the draft size. The CPU module also loads on a GPU run. The HTTP API, clients and tokenizer follow the [regular quickstart](../README.md#use-it).

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' -H 'x-muse-inference-timings: 1' -i \
    -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"What is 19 + 23?"}],"temperature":0,"reasoning_effort":"low","max_tokens":512}'
```

To switch to 1.0, stop the server, run `muse-inference pull 1.0`, then start the server again. Use `muse-inference pull 1.5` to switch back. The CLI reuses complete, verified downloads. A new selection takes effect at the next server start.

| Pull argument | HTTP model ID | Native export | GPU KV default | Draft file | Vision file |
| --- | --- | --- | --- | --- | --- |
| `1.5`, `glimmer_1_5` or `glimmer` | `glimmer_1_5` | `native-int4/model.ptn` | Q4_1 | `dflash2.ptn` | `vision/vision.ptn` |
| `1.0` or `glimmer_1_0` | `muse-glimmer-30B` | `muse-glimmer-k-quant-17G-128K-native.ptn` | FP16 | `dflash.ptn` | `vision.ptn` |

The [1.0 export](https://huggingface.co/executorch-test/Muse-Glimmer-30B-ExecuTorch-PTN/tree/104154e8079880ed0cdfadf0f7e959eb813c202d/muse-glimmer-k-quant-17G-128K-native) uses the original tokenizer and template. Check `/v1/models` for the active ID. Both versions support low, medium and high reasoning. Only 1.5 also accepts xhigh. Leave enough output tokens for reasoning before the answer. If the final text is empty and `finish_reason` is `length`, increase `max_tokens` or set `reasoning_effort` to `low`. A 1.5 image prompt on the B70 used 189 reasoning tokens with a 192-token limit. It answered correctly with a larger budget.

The Intel CLI uses three draft tokens per step on a GPU unless you set `--dflash-n-draft` or `dflash_n_draft` in the configuration. The shared model catalog keeps its original values. Use `--no-dflash` for ordinary decoding, `--dflash-n-draft 15` for wider speculation or `--native-kv-storage fp16` for an unquantized cache. Zero selects the full exported block. For a short context on the 32 GB B70, try `--native-kv-storage fp16 --context 8192 --concurrency 4 --prefix-cache-entries 8`. FP16 needs more memory on longer contexts. See the [native patch and GPU check](../packaging/native/intel/README.md). For a local export, use `--model /path/to/model.ptn` and optionally `--native-vision-ptn /path/to/vision/vision.ptn`. Add `--tokenizer tokenizers/glimmer_1_0` for a local 1.0 export. The native worker cannot load CUDA or Metal `.pte`, GGUF, OpenVINO IR or safetensors files directly.

## Concurrent prompts

Use the standard server to process up to four requests at once. The context limit applies to each request.

```sh
muse-inference serve --native-device gpu --context 32768 --concurrency 4 \
    --prefix-cache-entries 8 --dflash
```

The worker normally rotates between requests after one full prompt chunk. To let the first long prompt reach generation earlier, set `MUSE_INTEL_PREFILL_CHUNKS` to a number from 1 to 64 before starting this server. The value limits consecutive full chunks per turn. Queued generation still has priority. A larger value can make later prompts wait longer before they start and may change the generated text. This setting controls scheduling and leaves the per-request context limit unchanged.

With multiple slots on supported Xe2 GPUs, the worker can select the cache rows needed for one request's prompt chunk. This reduces work as unrelated histories accumulate. For implementation details and comparison switches, see [the cache design](../packaging/native/intel/README.md#sliding-windows).

## Sharing the start of a batch

If several trusted clients often send short requests together with the same system prompt, the native GPU worker can compute their common start once. This option is off by default. Use it only for clients that trust each other because timing may reveal whether their inputs have matching text.

```sh
MUSE_INTEL_SHARE_BATCH_PREFIX=1 muse-inference serve --native-device gpu \
    --context 8192 --concurrency 4 --prefix-cache-entries 0 --dflash
```

Sharing requires at least 64 identical leading token IDs after rendering. All participating requests must start at position zero, contain only text and fit in one target pass after removing duplicates. Each request keeps a private suffix, output and draft state. The scheduler does not wait for a match. Single requests, long prompt chunks, media inputs and resumed sessions use ordinary processing.

This setting adds no storage for later requests. The separate `--prefix-cache-entries` setting controls saved prefixes. Each request still consumes its full logical context and reports its full prompt length. The different batch shape can change floating-point rounding and the generated text.

## Long conversations

The Intel GPU worker uses the attention windows in the native checkpoint. In both Glimmer releases, 39 layers attend to at most 2,048 positions and 13 keep the full sequence. The five DFlash layers also slide. The worker reuses rows on the sliding layers during ordinary prefill, batched generation and draft verification. No alternate server or checkpoint conversion is required.

Use the normal `--context` option. It counts the rendered prompt, media tokens and generated output together. The 1.0 PTN advertises 131,072 positions and the 1.5 PTN advertises 1,048,576. Available memory and prefill time can impose lower practical limits. When testing a large input on one GPU, start with one request and disable stored prefixes.

```sh
muse-inference pull 1.5
muse-inference serve --native-device gpu --context 131072 --concurrency 1 --prefix-cache-entries 0 --dflash
```

With the standard 1.5 KV settings and three proposals, the raw target and draft KV for one full 128K sequence takes about 671 MiB. At 1M it takes about 4.21 GiB. These figures exclude weights, attention masks, activations and temporary allocations during growth. With FP16 global KV, each additional 1,024 positions costs 13 MiB, compared with 4.06 MiB for Q4_1. Additional requests and cached prefixes can retain more history.

For the largest 1.5 window, stop the previous server and run the following command with the default Q4_1 global cache.

```sh
muse-inference serve --native-device gpu --context 1048576 --concurrency 1 --prefix-cache-entries 0 --dflash
```

On one 32 GB Arc Pro B70, a 1,048,320-token text prompt with a 256-token output allowance took about 89.5 minutes to produce its first token. Peak sampled GPU memory was 25.93 GiB. The worker returned three requested records in order and answered a subsequent short request. A separate capacity test generated all 256 tokens and reached 1,048,576 positions. Use a client timeout that includes prompt processing. Both runs used one request at a time with three DFlash proposals and no saved prefixes.

For a lower memory footprint, replace `--dflash` with `--no-dflash`. The same retrieval peaked at 23.64 GiB in that configuration. These are sampled peaks on a 32 GB GPU. Leave room for other GPU users, driver reservations and brief allocation spikes.

Look for `ggml cache: bounded window` in the startup log. To follow a long prefill with one session and no stored prefixes, set `MUSE_INTEL_KV_STATS=1` before serving. It reports the target allocation every 16,384 positions. Allow for a long delay before the first streamed token. The global layers still compare each query against all earlier tokens.

For a short control run, set `MUSE_INTEL_DISABLE_WINDOWED_KV=1` before starting the server. The control keeps the entire history on every layer and can exhaust device memory at long contexts. See the [cache layout and CPU checks](../packaging/native/intel/README.md#sliding-windows).

## Device selection

* `--native-device gpu` requires that the worker report an Intel Vulkan GPU at ggml GPU index zero. Use it for benchmarks. The default `auto` prints a reason and runs on CPU when a valid report lists no suitable GPU. An unreadable device report stops startup. `--native-device cpu` skips the GPU check.
* The launcher sets `VK_LOADER_DRIVERS_SELECT=intel*` for its worker and probe unless Vulkan driver selection was configured explicitly. It leaves the calling shell unchanged. The Mesa driver manifest is typically `intel_icd.json`. For other driver names, set `VK_DRIVER_FILES` to the full manifest path.
* With several Intel GPUs, inspect the filtered list using `VK_LOADER_DRIVERS_SELECT='intel*' vulkaninfo --summary`. Set `GGML_VK_VISIBLE_DEVICES=1` to expose only the second physical device in that list. The visible GPU becomes ggml index zero. The worker uses one GPU per instance.
* A missing driver, incorrect device mapping or software Vulkan renderer can leave the CPU as the only usable device. To inspect the raw worker report with the default filter, run the following in the installed environment.

```sh
worker=$(python -c 'from muse_inference.resources import native_dir; print(native_dir() / "muse_glimmer_batching_worker")')
VK_LOADER_DRIVERS_SELECT='intel*' "$worker" --backend=native --native_list_devices
```

## Optional Docker runtime

Build the wheel on Ubuntu 26.04 first. The image installs the wheel with its runtime libraries. The helper mounts `build/intel-cache` at `/data` in the container and keeps separate selections for 1.0 and 1.5. Run these commands from the repository root.

```sh
docker build -f packaging/intel.Dockerfile -t local/muse-inference:intel dist
scripts/intel-docker.sh pull 1.5
scripts/intel-docker.sh pull 1.0
scripts/intel-docker.sh serve 1.5 --dflash-n-draft 3
# After stopping that server with Ctrl+C
scripts/intel-docker.sh serve 1.0 --dflash-n-draft 3
```

Only `pull` needs network access to the model repository. The helper runs as the calling user, maps one render device, enables offline Hub use for serving and publishes the API on `127.0.0.1:8000`. It requests one session and a 32,768-token context. Pass additional `serve` flags to change those settings. Set `MUSE_PORT` to change the host port. Set `MUSE_INTEL_IMAGE` to select a different local image tag. Use `ls -l /dev/dri/by-path/` to identify the Intel node and set `INTEL_RENDER_DEVICE` if it differs from `/dev/dri/renderD128`. Use a render node path such as `/dev/dri/renderD129`.
