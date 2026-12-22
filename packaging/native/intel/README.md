# Intel native build

The Intel wheel uses the same ExecuTorch native worker, PTN loader, continuous batching scheduler and ggml backend interface as the ROCm wheel. The Intel build selects Vulkan and applies two source patches to its private copy. Neither the submodule revisions nor the original checkpoint files change.

| Patch | Base revision | Directory inside the ExecuTorch snapshot |
| --- | --- | --- |
| [executorch.patch](executorch.patch) | [ExecuTorch 3c0b0e2](https://github.com/pytorch/executorch/tree/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574) | Root |
| [ggml.patch](ggml.patch) | [llama.cpp 1715275](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44) | `backends/native/third-party/llama.cpp` |

The two patch digests enter the native build cache key. The installed wheel records them under `intel_patch_sha256` in `muse_inference/_vendor/provenance.json`. [Build instructions](../../../docs/intel.md#building-from-source) cover Linux dependencies.

## How a request reaches the GPU

The native worker factory opts into device-side token selection. The executor checks the sampling policy for every session in the current step. An all-greedy step can ask the engine for one token ID per selected row. The Vulkan implementation adds an argmax to the target graph, keeps separate cached graphs for reduced and full outputs, and leaves the draft features on their original path. A step that includes a sampling request still receives the full logits. The CPU engine and other callers of `NativeExecutor` retain their original defaults.

The Xe2 matrix and attention shaders require the Mesa Intel driver and compatible subgroup and matrix instructions. Unsupported layouts fall back to ggml's usual implementations.

### Reading a prompt on Xe2

Both Glimmer versions use Q4_K weights for the large gate and up projections. The new Vulkan path leaves those weights in the PTN layout. It packs a tile of eight activation rows into FP16 pairs in ggml's existing scratch buffer. Gate and up can read the same packed activation tile. A projection with a different input packs that input before use.

For short products with up to 32 input rows the GPU can use the existing XMX matrix-vector kernels. This includes short suffixes after a saved-prefix hit. A workgroup needs at most 24 KiB of shared memory for the reduction with 32 rows. The extended range runs only on devices that also qualify for wide prompt products, including a 32 KiB shared memory check. Other supported Xe2 devices keep the 16-row threshold. At 25–32 rows, the Q4_K and Q5_K shaders load each activation fragment as the matrix instruction consumes it. This limits register pressure when processing four fragments at once. The short kernels use FP32 accumulation. Moving a product to this path changes rounding and may change the generated text.

For Q4_K products with at least eight rows on the short path, the last eight-row activation tile can overlap the preceding tile. For example, three requests with three proposals per request produce twelve verification rows. The GPU can load rows 0 through 7 and 4 through 11 with full matrix loads. It stores rows 0 through 7 from the first tile and 8 through 11 from the second. Products with fewer than eight rows use guarded half pairs. At nine through sixteen rows each lane also loads four adjacent Q4_K payloads together. Wider products retain the smaller load group to limit register use.

The graph optimizer checks the same dependencies between tensor views on each cache miss. It now resolves the source and destination views once per pair and stops checking a fusion pattern at its first mismatch.

For wide projections, each workgroup computes a 128 by 128 output tile. It reads the low and high nibbles of each Q4_K payload together and stages 64 input channels in 32 KiB of shared memory. Each group of 32 has its own scale and minimum. The shader uses ggml's FP32 fused multiply-add before converting each weight to FP16. Four subgroups of prompt rows reuse the weights, preserving the order of the four 16-channel matrix products. Only valid rows are written.

This path requires contiguous two-dimensional matrices, Q4_K weights, FP32 input and output, and an operation that permits FP16 activations and accumulation. For wide products the supported input and output widths are 4,096 through 19,968, in multiples of 256 and 128 respectively, with 17 to 2,048 activation rows. An eligible short product takes precedence through 32 rows. The PTN and scheduler can impose a lower row limit.

For the 6,656 to 256 key and value projections, a 16 by 16 tile gives the GPU more independent workgroups. The kernel follows ggml's choice of how to partition the input channels. Each subgroup accumulates a contiguous partition in FP16. The first subgroup sums the partial results in FP32 in the original order. This path covers 17 to 511 prompt rows when the short product does not take precedence. Keys, values and queries can use the same packed input. Weight and cache formats remain unchanged.

When a split SwiGLU feeds only an eligible Q4_K down projection, the packer applies the gate before converting to FP16. This saves the write and subsequent read of an intermediate FP32 activation. A requested gate output, a second consumer or an incompatible layout prevents fusion. Eligible Q6_K products in Glimmer 1.0 use the same short kernels over the extended range.

Set `GGML_VK_DISABLE_XE2_PREFILL_SHORT=1` to restore the 16-row cutoff alone. Set `GGML_VK_DISABLE_XE2_PREFILL_MM=1` to restore that cutoff and the original prompt matrix path together. For separate comparisons, `GGML_VK_DISABLE_XE2_PREFILL_NARROW=1` disables the 256-output kernel and `GGML_VK_DISABLE_XE2_PREFILL_GLU=1` disables SwiGLU packing for prompts. Neither switch changes decode kernels.

### Shared text within a batch

The native GPU bootstrap reads `MUSE_INTEL_SHARE_BATCH_PREFIX=1` once. This opt-in is suitable for a single trust domain. A shorter wait can disclose a matching input. Leave it unset to keep the normal scheduler. The feature never waits for more requests.

`SharedPrefill` checks for complete text inputs starting at zero, one per session. It compares token IDs directly, requires at least 64 matching positions and leaves at least the last token private for every request. Each ordinary turn still prioritizes decodes. With no queued decode in the batch, the scheduler may admit one additional prefill chunk if the compacted rows fit. This bounds logical inputs to the normal token budget plus one chunk.

After the session table validates the logical batch, `NativeExecutor` builds the usual map of draft features, then removes duplicate rows and remaps the selected logits. `CellCache` sets the owner bits on the shared cells and starts each remaining suffix at the correct absolute position. Existing mask, rewind and clone operations use those bits. If the step is abandoned, every new owner rolls back to zero. Before the drafter consumes its features, disjoint device copies restore the original row order from the end of the buffer. Prepared inputs, rewinds, host-only draft buffers and multi-pass prompts follow the ordinary path.

### Draft execution on Xe2

The Vulkan module exposes its existing capability check through the ggml registry. The Muse factory opts in for GPU draft execution. A missing capability query leaves the standard loader and shared scheduler in use.

* The Glimmer 1.5 assistant stores ten convolution projection matrices and one candidate selector projection as FP32. For those exact immutable names and shapes, the loader converts weights to FP16 once. The constant sharing key records the conversion. The target and checkpoint files stay unchanged. The Xe2 matrix kernels accumulate in FP32.
* For 16 candidates per position, a subgroup reduces 128 scores at a time and keeps original indices through subsequent passes. Equal scores prefer the smaller index. The implementation reuses ggml's two scratch buffers.
* Accepted proposals change the number of context rows in the next draft step. The existing graph cache keeps up to six shapes for the draft method. Small steps with up to four requests, 16 draft positions and 16 context rows may also retain their ggml layouts. Retained compute buffers have a 64 MiB budget per context. The shared reservation handles larger steps and allocation failures. Input bytes and row indices are uploaded on every call. Rebinding a rows buffer or changing its column still drops the graphs.

Set `MUSE_INTEL_DISABLE_DRAFT_GRAPH_CACHE=1` to use the standard draft graph cache, or `MUSE_INTEL_DISABLE_DRAFT_FP16=1` to retain FP32 draft weights. Both take effect at startup.

## Sliding windows

The Intel GPU factory requests bounded windows for the target and its draft. The PTN supplies the per-layer policy. For a pool with sliding layers, the controller caps their row count at

```text
min(logical capacity, owners * (largest window - 1 + rollback) + maximum writes per forward)
```

The owner count includes active sessions, saved prefixes and in-flight snapshots. The 64-position rollback allowance covers four original Glimmer draft blocks. All owners share one write budget. A full step needs the previous window of its earliest query and space for all simultaneous writes. A simple modulo of each token position would overwrite rows that the first query or a sibling sequence still needs.

ExecuTorch's `CellCache` retains the logical position and owner bits. A second table maps physical rows to logical cells for windowed layers. It frees a row only after every owner has moved past its retained history. Cloning adds an owner to the existing cells. Rewinding or closing removes that owner's claims. A rewind into discarded history or a clone that cannot be served returns failure, so the serving layer can recompute an unavailable prefix. A complete reset is always possible.

The GGML pool grows on demand. It rounds the sliding target allocation up to the next multiple of 32 keys within the pool capacity. For one owner that gives 2,622 usable rows plus two masked rows. The draft uses 2,627 rows with three proposals. The controller never assigns a padding row. Global layers preserve every key and value.

The graph tracks the sliding and global read lengths separately. Each rounds up to a 256-key bucket within the allocation. That keeps a full history from extending every sliding mask. Cache writes still use physical row IDs. On growth, Vulkan copies the existing rows directly between device buffers, honoring each head's old and new stride.

In a mixed cache, once sliding layers reach their cap they use a separate buffer. Later growth reuses that buffer and moves only the global history. The pool checks space for the new allocation while the old one is still live. If the window and total cache have the same capacity, or all layers use the same policy, the pool keeps a single allocation.

For ordinary prompt chunks with a single owner and more than 16 rows, the controller can supply each key's logical position, marking holes and other owners with `-1`. The executor builds the FP16 mask from these positions, avoiding a second full byte mask. A contiguous causal prefix already has a simpler fast path. Mixed batches and DFlash keep their per-row masks.

On Xe2, a chunk of 17–512 queries can read a subset of a large shared cache. The executor selects 16-key tiles with at least one visible key, keeps their physical order, and pads the list to 256 keys. It uses this path only with at least 4,096 physical keys and at most 262,144 selected keys, when selection removes at least a quarter of the rows. It uploads one index list per attention window. Each layer gathers its own K and V into reusable GPU scratch space before attention. The gather copies FP16 or Q4_1 bytes exactly. The mask still enforces causal and window boundaries for each query. The graph cache key includes the resulting lengths, while row IDs are inputs that can change on every pass. Changing split boundaries can affect floating-point reduction and generated text.

The executor queries the Vulkan module before requesting ggml's indexed flash attention operator. Other devices and modules retain dense reads. Set `GGML_VK_DISABLE_XE2_KV_ROWS=1` to isolate the effect of row selection. Selection also requires the masked-tile optimization described below.

For global causal attention, later queries from the same owner in a batch can reuse the previous mask with one new visible key. The launcher also sets `GGML_VK_XE2_SKIP_MASKED=1` for concurrent GPU serving. The aligned Xe2 prefill kernels check the mask in groups of 16 key tiles. A tile with only negative infinities contributes nothing for any of the queries in that group, so the kernel can skip it. Set the variable to `0` to disable this check. With one slot, the default is off because most global keys are visible.

To inspect physical growth and selected row counts, set `MUSE_INTEL_KV_STATS=1`. For a single session with `--prefix-cache-entries 0`, the worker also logs the allocated target KV bytes, compute buffer size and row limits every 16,384 positions. The target count includes allocation alignment. It excludes the draft, weights and transient copies.

The graph uses ggml's existing flash attention operator. For the 1.5 global cache, the Xe2 Vulkan module reads Q4_1 blocks directly during prefill and decode. It expands 16 keys and values at a time in workgroup memory. Each group processes 16 query heads and either four or eight query rows. It applies the per-request mask and writes partial results for ggml's split-K reduction. Fully masked splits contribute zero. The reduction needs at most 65 MiB of scratch space regardless of the key count.

The packed kernel requires two KV heads, 32 query heads, 128 values per head, 1 to 512 queries, and 256 to 1,048,576 active keys in multiples of 16. Below 4,096 keys it uses at most eight partial results per query, dropping to one for a full prompt chunk. This reduces writes and reduction work on short prefixes. The Vulkan module checks the layout, mask, alignment, attention options and device support. Other shapes keep the general ggml path. Set `GGML_VK_DISABLE_XE2_Q4_ATTENTION=1` at startup to use that path for all packed inputs.

For up to 16 queries the shader keeps Q in shared memory and uses 27.25 KiB per workgroup. For wider prompt batches it scales each query once and holds it in the matrix fragments across all key tiles. Each subgroup loading V puts pairs of adjacent tokens in the order consumed by the matrix unit. The two subgroups computing one query share paired FP16 probabilities and preserve the order of the FP32 normalization sum. This layout needs 12,864 bytes of shared memory per workgroup.

The allocator requests at least 16-byte alignment on Xe2. Aligned FP16 prefill with 128-wide heads and 16 query heads per KV head uses 16 keys per iteration when the device has at least 47 KiB of shared memory per workgroup. The kernel stores Q in shared memory and keeps a single value accumulator live per subgroup. Each lane reads its query scores directly from the matrix accumulator, applies the request mask and computes the maximum. Separate storage for keys and values lets the next key load overlap the previous value calculation. Other shapes keep the original prefill layout.

Reusing a KV row never resets its rotary position. On the B70, evaluating sine and cosine directly on large angles can change the rotation by nearly half a turn. For Glimmer's unscaled per-pair RoPE factors, the Intel shader corrects division rounding and subtracts whole turns from large angles before calling the trigonometric functions. The same code serves the standalone and fused kernels. The GPU check compares both normal and NeoX rotations to a CPU reference through position 1,048,575.

Run the CPU regressions with the pinned ExecuTorch submodule initialized, the Muse development dependencies, Git and a C++17 compiler. The tests apply the cache and scheduling changes to a temporary copy.

```sh
python -m pytest -q tests/test_linux_intel.py -k batched_sliding_windows
```

The window test compares every visible token against the full-history controller through concurrent writes, forks, rewinds, aborted steps and DFlash blocks. It also walks 1,048,576 logical positions and checks the boundary. The sharing test checks scheduler admission, independent masks, cloning and rollback, retention for a slow reader and 4,000 randomized draft feature layouts. Use `-k check_shared` to run it alone. The GPU checker below samples outputs of both KV heads against CPU attention on the same Q4_1 values at up to 262,400 keys, including strided cache views and partially filled batches.

## Review or update a patch

Use separate checkouts at the table's revisions. Apply each patch from the corresponding checkout root with `git apply /absolute/path/to/the.patch`. After editing, mark any new files with `git add -N` and regenerate the patch using `git -c diff.suppressBlankEmpty=true diff` restricted to the affected source paths. Rebuild the wheel and check the recorded hashes before collecting results. A patch that no longer applies fails the Intel build.

## Check the installed GPU kernels

From the Muse root, with the Intel wheel installed and the native submodules initialized, run the following. This does not require model weights.

```sh
lib=$(python -c 'from muse_inference.resources import native_dir; print(native_dir())')
mkdir -p build
c++ -std=c++17 -O2 -Ithird-party/executorch/backends/native/third-party/llama.cpp/ggml/include \
    tests/intel/check_vulkan.cpp -L"$lib" -l:libggml.so.1 -l:libggml-base.so.1 -o build/check_vulkan
LD_LIBRARY_PATH="$lib" VK_LOADER_DRIVERS_SELECT='intel*' GGML_VK_XE2_SKIP_MASKED=1 \
    build/check_vulkan "$lib/libggml-vulkan.so"
```

The checker uses GPU index zero and prints the device name. It compares GPU output to a CPU calculation using the same dequantized weights. The product tolerance is 1% relative RMS to allow for Q8 activation packing and FP16 arithmetic. The masked attention tolerance is 0.3% and normalization uses 0.001%. The argmax check compares exact indices with the first CPU maximum, including equal values, masked rows and NaNs. The top-16 check compares the scores of 16 distinct IDs against a CPU partial sort, including ties and partial tiles. FP16 projection checks round the reference weights to the same storage precision. These are arithmetic checks. Use the server tests to verify the tokenizer, drafter, multimodal inputs and concurrent generation.

On a device with indexed attention enabled, the checker compares both FP16 and Q4_1 against dense CPU-gathered rows with negative padding, noncontiguous physical rows and head strides longer than the visible history.

Run the checker again with `GGML_VK_DISABLE_XE2_DECODE=1` to check the common operations with the optimizations disabled. The packed tests cover masked splits, interleaved owners, strided queries, and partial tiles. Setting `MUSE_INTEL_DISABLE_DRAFT_SPECIALIZATION=1` separately restores computation of the full exported draft block at the same proposal count. Set `MUSE_INTEL_DISABLE_GREEDY_REDUCTION=1` to transfer the full FP32 logits to the CPU for greedy decoding and verification.

Append `--prefill` to the checker command to run just the prompt and cache growth cases. They include the first eligible matrix size, a strided fallback, partial tiles, the shared gate and up input, narrow keys and values, fused and exposed SwiGLU outputs, Q6_K fallbacks and short Q4_1 attention on Xe2. Compare against `GGML_VK_DISABLE_XE2_PREFILL_MM=1` with all other settings unchanged.
