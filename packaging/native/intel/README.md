# Intel native build

The [Intel wheel](../../../docs/intel.md#building-from-source) loads ggml Vulkan in the existing ExecuTorch worker. The build patches a private copy of the pinned sources and records the patch hashes in the build cache key and `_vendor/provenance.json`.

| Patch | Applied at | Changes |
| --- | --- | --- |
| [executorch.patch](executorch.patch) | ExecuTorch root | Cache management, batching and DFlash verification |
| [ggml.patch](ggml.patch) | `backends/native/third-party/llama.cpp` | Xe2 Vulkan kernels for attention, projections and token selection |

## Sliding windows

The worker reuses sliding-window cache rows while preserving positions, request ownership and speculative rollback. Full-attention layers retain all tokens. Supported Xe2 kernels skip unrelated cache rows during prefill. Other layouts use the standard ggml path.

Shared prefill is off by default. Set `MUSE_INTEL_SHARE_BATCH_PREFIX=1` only for trusted clients because timing can reveal matching text prefixes.

## Tests

Run the cache and scheduler tests with the pinned ExecuTorch submodule and development dependencies installed.

```sh
python -m pytest -q tests/test_linux_intel.py -k batched_sliding_windows
```

## Check the installed GPU kernels

From the repository root with the Intel wheel installed, compare Vulkan results against CPU references without model weights.

```sh
lib=$(python -c 'from muse_inference.resources import native_dir; print(native_dir())')
mkdir -p build
c++ -std=c++17 -O2 -Ithird-party/executorch/backends/native/third-party/llama.cpp/ggml/include \
    tests/intel/check_vulkan.cpp -L"$lib" -l:libggml.so.1 -l:libggml-base.so.1 -o build/check_vulkan
LD_LIBRARY_PATH="$lib" VK_LOADER_DRIVERS_SELECT='intel*' GGML_VK_XE2_SKIP_MASKED=1 \
    build/check_vulkan "$lib/libggml-vulkan.so"
```
