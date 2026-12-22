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
muse-inference serve --native-device gpu --context 32768
```

For Glimmer 1.0, run `muse-inference pull glimmer_1_0` and restart the server. `pull` selects the matching draft model and vision encoder. Both releases accept one JPEG or PNG per conversation. Video is unsupported. See the [client examples](../README.md#use-it).

| Model | HTTP model ID | Default global KV | Checkpoint context limit |
| --- | --- | --- | ---: |
| Glimmer 1.0 | `muse-glimmer-30B` | FP16 | 131,072 |
| Glimmer 1.5 | `glimmer_1_5` | Q4_1 | 1,048,576 |

`--context` counts prompt, media and output tokens per request. Sliding layers reuse cache rows, while full-attention layers retain all tokens. Available memory limits practical context and concurrency.

Use `--concurrency 4` for four request slots. GPU decoding defaults to three DFlash proposals. Use `--no-dflash` to disable drafting. On multi-GPU systems, set `GGML_VK_VISIBLE_DEVICES` to the desired Intel device index.

## Optional Docker runtime

After building the wheel, set `INTEL_RENDER_DEVICE` if the Intel render node differs from `/dev/dri/renderD128`.

```sh
docker build -f packaging/intel.Dockerfile -t local/muse-inference:intel dist
scripts/intel-docker.sh pull 1.5
scripts/intel-docker.sh serve 1.5
```

See [native integration and tests](../packaging/native/intel/README.md).
