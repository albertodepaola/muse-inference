# Glimmer on Intel GPUs

The experimental `+intel` wheel runs Glimmer 1.0 and 1.5 on one Intel Vulkan GPU under x86-64 Linux. It uses the published native PTN checkpoints without conversion.

## Building from source

On Ubuntu 26.04, install the build tools and Vulkan driver. Run `vulkaninfo --summary` as the serving user and confirm that it lists the Intel GPU.

```sh
sudo apt-get install build-essential git pkg-config patchelf python3-venv \
    libzip-dev zlib1g-dev libvulkan-dev glslc spirv-headers mesa-vulkan-drivers vulkan-tools
vulkaninfo --summary
```

From the repository root, build and install the wheel. Only the build environment needs PyTorch.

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

## Running the model

```sh
muse-inference pull glimmer_1_5
muse-inference serve --native-device gpu --context 32768 --concurrency 1
```

For Glimmer 1.0, run `muse-inference pull glimmer_1_0` and restart the server. `pull` selects the matching draft model and vision encoder. Both releases accept one JPEG or PNG per conversation. Video is unsupported. See the [client examples](../README.md#use-it).

| Model | HTTP model ID | Default global KV | Checkpoint context limit |
| --- | --- | --- | ---: |
| Glimmer 1.0 | `muse-glimmer-30B` | FP16 | 131,072 |
| Glimmer 1.5 | `glimmer_1_5` | Q4_1 | 1,048,576 |

`--context` counts prompt, media and output tokens per request. The table gives checkpoint limits. Cache memory grows with context and concurrency. Start with one request and increase either setting as GPU memory allows.

Use `--concurrency 4` for four request slots. GPU decoding defaults to three DFlash proposals. Use `--no-dflash` to disable drafting. On multi-GPU systems, set `GGML_VK_VISIBLE_DEVICES` to the desired Intel device index.

## Optional Docker runtime

After building the wheel, set `INTEL_RENDER_DEVICE` if the Intel render node differs from `/dev/dri/renderD128`.

```sh
docker build -f packaging/intel.Dockerfile -t local/muse-inference:intel dist
scripts/intel-docker.sh pull 1.5
scripts/intel-docker.sh serve 1.5
```

## Testing companion changes

The standard wheel uses Muse's pinned ExecuTorch and llama.cpp revisions. To test the cache and batching changes, use a fresh Muse checkout and prepare `.wheel-venv` as above. Set `ET_PR` to the [ExecuTorch PR](https://github.com/pytorch/executorch/pulls) number. Choose one [llama.cpp](https://github.com/ggml-org/llama.cpp) source per checkout.

| Source | Set `LLAMA_REF` to |
| --- | --- |
| Companion Vulkan PR | `refs/pull/NUMBER/head` with its PR number |
| Unmodified upstream | `refs/heads/master` |
| Upstream revision used for comparison | `b580dc116e822c85138c7dfcfc396ec60645cb23` |

The commands below stage the ExecuTorch changes on Muse's pin and select llama.cpp inside that submodule for an editable install. They leave the pins in both projects' commits unchanged. Use a separate checkout for release builds. The newer Vulkan backend downloads its pinned Shaderc sources at configure time.

```sh
(
set -eu
et=third-party/executorch
llama=backends/native/third-party/llama.cpp
git submodule update --init --depth 1 -- "$et"
git -C "$et" submodule update --init --depth 1 -- "$llama"
git -C "$et" fetch --no-tags --depth 64 origin "refs/pull/${ET_PR:?}/head"
git -C "$et" merge --ff-only --squash FETCH_HEAD
git -C "$et/$llama" fetch --no-tags --depth 1 -- origin "${LLAMA_REF:?}"
git -C "$et/$llama" switch --detach FETCH_HEAD
git -C "$et" add -- "$llama"
git -C "$et/$llama" rev-parse HEAD
MUSE_INFERENCE_NATIVE_BACKEND=intel CMAKE_BUILD_PARALLEL_LEVEL=8 \
    .wheel-venv/bin/python -m pip install --no-build-isolation -e .
.wheel-venv/bin/muse-inference pull glimmer_1_5
.wheel-venv/bin/muse-inference serve --native-device gpu --context 32768 --concurrency 4 \
    --prefix-cache-entries 8 --dflash --dflash-n-draft 3
)
```

Use the same GPU, driver and model files for both builds. Record the printed commit and `vulkaninfo --summary` with each result. The PR and upstream comparison use Vulkan alone.
