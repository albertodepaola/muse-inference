# Glimmer on Intel GPUs with OpenVINO GenAI

Serve a local Glimmer 1.0 or 1.5 OpenVINO export through the Muse API. Both releases support text, PNG and JPEG images, tool calls, streaming and concurrent requests. Glimmer 1.5 also accepts MP4 video. You can run the target alone or add the matching DFlash or DFlash2 assistant.

See [context and concurrency](#context-and-concurrency-with-genai) for the tested 128K single-client and 32K four-client settings.

Glimmer 1.5 also has an [experimental 1M text mode](#experimental-text-mode-for-glimmer-15-at-long-context) for one request at a time.

## Install from source

Use Linux x86-64, Git, Python 3.11 or newer and the Intel GPU compute runtime. The serving configuration was tested on an Intel Arc Pro B70 with 32 GB of VRAM, Python 3.14 and OpenVINO 2026.5.1. Your user needs access to the GPU render device.

From the repository root in a fresh virtual environment, run

```sh
python -m pip install 'setuptools>=77' 'wheel>=0.45'
MUSE_INFERENCE_NATIVE_BACKEND=openvino python -m pip install --no-build-isolation '.[openvino]'
python -c 'import openvino as ov; print(ov.Core().get_property("GPU", "FULL_DEVICE_NAME"))'
```

The build takes the Python server from the pinned ExecuTorch submodule. Git fetches the submodule if needed. The `+openvino` wheel skips native compilation, and the `[openvino]` extra installs GenAI and its Python dependencies. Using the prepared build environment above avoids fetching the native toolchain and PyTorch. Check that the last command names the intended GPU.

## Start a server

Pass the target directory or its `openvino_language_model.xml` file. The OpenVINO build requires a local export. `muse-inference pull` provides ExecuTorch checkpoints for the other builds.

```sh
# Target only
muse-inference serve --model /models/target --context 8192 --concurrency 4

# Stop the first server before launching with a matching assistant.
muse-inference serve --model /models/target --context 8192 --concurrency 4 \
    --dflash-draft /models/assistant --dflash-n-draft 3
```

The assistant is optional. Passing its directory enables drafting. `--no-dflash` disables it. The draft width defaults to three proposals per step. Zero selects the export's block size minus one. Set the width at startup for all clients.

For a shared TOML file, put the model path at the top level and use `[backends.openvino]` for the IR settings. Run `muse-inference serve --config glimmer.toml`. This example uses GenAI continuous batching.

```toml
model = "/models/target"

[backends.openvino]
context = 8192
concurrency = 4
prefix_cache_entries = 8
dflash = true
dflash_draft = "/models/assistant"
dflash_n_draft = 3
```

Command-line options override the OpenVINO table, which overrides top-level values. The CUDA, Metal and native tables apply to ExecuTorch models. Remove the assistant path and set `dflash = false` to use only the target.

Use the ID returned by `/v1/models`. The defaults are `glimmer_1_5` for 1.5 and `muse-glimmer-30B` for 1.0.

```sh
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"What is 15 percent of 240?"}],"reasoning_effort":"low","temperature":0,"max_tokens":512}'
```

## Images and video

While the server runs, use the existing Python client. With a Glimmer 1.5 target, try the following in a second terminal.

```python
from muse_inference import Client

client = Client(model="glimmer_1_5")
print(client.generate("What is in this photo?", image="photo.jpg"))
print(client.generate("What changes between the first and last frames?", video="clip.mp4"))
```

The client sends local MP4 bytes as an inline `video_url`. The worker enables video when the target includes the 1.5 video compression settings, the matching `processor_config.json` and PyAV from the OpenVINO extra. It accepts one MP4 with a single video stream and a known frame count and duration. Audio is ignored. Use a short clip under the client's 20 MiB limit.

The worker decodes frames in presentation order and selects complete pairs across the clip. The tested processor requests two frames per second, up to 600 frames and 256 visual tokens per pair. Each pair also consumes timestamp and delimiter tokens. The worker checks the expanded prompt against `--context`. For a longer clip, increase the context or shorten the clip. The decoder also limits source frames to 18,000, frame size to 32 megapixels, and the total pixel counts to 8,589,934,592 before sampling and 100,663,296 after scaling.

## Prepare the exports

Each target needs the Glimmer configuration, generation and preprocessor settings, tokenizer JSON, and OpenVINO XML and BIN pairs for the language model, text and vision embeddings, tokenizer and detokenizer. These are the tested snapshots. Use the original Glimmer 1.0 target directly.

| Release | Target | Assistant |
| --- | --- | --- |
| 1.0 | [OpenVINO INT4](https://huggingface.co/OpenVINO/Muse-Glimmer-30B-int4-ov/tree/53a0450269262f068d5b39088faf79379efb0656) | [DFlash](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant/tree/e8192f3a8f617f74be2ce220360c89ef4789f39f) |
| 1.5 | [Meta Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) | [DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) |

To convert local snapshots, use a separate environment for Optimum Intel. The tested converter used Optimum Intel 2.4.1, Transformers 5.15.0, NNCF 3.5.0 and OpenVINO 2026.5.1. Use empty output directories. The first command converts the 1.5 target. The second converts the assistant for either release.

```sh
optimum-cli export openvino -m /snapshots/target --task image-text-to-text \
    --weight-format int4 --group-size 64 --ratio 1.0 /models/target
optimum-cli export openvino -m /snapshots/assistant --task text-generation-with-past \
    --weight-format int4 --group-size 64 --ratio 1.0 --all-layers \
    --disable-convert-tokenizer /models/assistant
```

The assistant needs a `token_type_ids` input. DFlash2 also requires the exported Markov head. When an older 1.0 target lacks decoder residual metadata, the worker validates every layer and writes the missing metadata in a temporary directory. The source exports stay unchanged.

## How it works

Muse retains its existing API server, chat templates, tool parsing and session history. It starts a Python worker using the same multiplexed request protocol as the compiled workers. By default the child runs one GenAI `ContinuousBatchingPipeline` on `GPU`, including the optional draft model. No separate model server is required.

### Context and concurrency with GenAI

**The default is 8,192 tokens per request. The largest validated text window is 131,072 tokens (128K) for one request.** The budget includes the chat template, prompt, expanded media and reserved output. The launcher rejects `--context` above the export's `text_config.max_position_embeddings`. A value within that limit can still exceed available memory.

| Release | Export limit | Largest tested window, one client | Largest tested window per client, four clients |
| --- | ---: | ---: | ---: |
| Glimmer 1.0 | 131,072 (65,536 on older exports) | 131,072 | 32,768 |
| Glimmer 1.5 | 1,048,576 | 131,072 | 32,768 |

The retrieval tests on a 32 GB Intel Arc Pro B70 used the listed snapshots with and without their assistants. Each request reserved 256 output tokens, leaving 130,816 input tokens at 128K or 32,512 per client at 32K. For the single-client case, start a fresh server with prefix caching off.

```sh
muse-inference serve --model /models/target --context 131072 --concurrency 1 --prefix-cache-entries 0
```

GenAI shares the KV cache among active requests and divides it between target and assistant when drafting. The scheduler requests 3 GB for up to 65,536 tokens of combined context (`--context` times `--concurrency`) and 5 GB above that. Reduce concurrency or shorten the prompt if the cache runs out. Long prompts can finish sooner with `--no-dflash` because both models have to process the prompt when drafting.

Long prompts need free host RAM as well as GPU memory. GenAI 2026.5.1 can hold three full float32 prompt embeddings before GPU prefill. For these exports that is about 9.7 GiB for a 128K prompt. The worker checks the estimated peak plus 512 MiB against available host RAM and the visible cgroup v2 budget before adding a request. Under pressure it can return an invalid-argument response. Reduce the prompt length or concurrency. This estimate cannot guarantee that a request will fit, especially with other processes using memory.

The Glimmer 1.5 export allows 1M positions, but **1M is outside the validated GenAI serving range**. On this device, reaching 1M through continuous batching requires two changes in OpenVINO GenAI. Compute and consume text embeddings in bounded chunks so the worker never materializes the whole prompt as embeddings (related [embedding discussion #5208](https://github.com/openvinotoolkit/openvino.genai/issues/5208)). Recycle KV pages for the 39 sliding layers while retaining the full prefix for the 13 global layers ([sliding-window storage #4734](https://github.com/openvinotoolkit/openvino.genai/issues/4734)). Reducing the scheduler batch size alone leaves the initial embedding allocation unchanged.

### Scheduling and prefix caching

When drafting with prefix caching in windows up to 8,192 tokens, the scheduler uses 256-token batches. Other configurations use 2,048 tokens to reduce the number of prefill steps for long prompts. A reply limited to one token finishes during prefill. In that case GenAI can reuse only the prefix processed by both target and assistant before the last step. An identical prompt that fits in one step can therefore report zero cache hits on repeat.

For Glimmer 1.5, the worker sets the GPU property `ACTIVATIONS_SCALE_FACTOR` to 32. With the export defaults, GenAI 2026.5.1 could emit only token zero for repeated images or for an image split between prefill steps. This is a runtime setting. The exported weights and configuration stay unchanged.

Prefix caching is enabled by default. Set `--prefix-cache-entries 0` to disable it. Any positive value enables caching for the pipeline. GenAI controls block eviction and cannot enforce an exact entry count. Native KV formats and CPU offload are unsupported.

## Experimental text mode for Glimmer 1.5 at long context

This opt-in path demonstrates the two memory changes described under [GenAI context limits](#context-and-concurrency-with-genai). It uses OpenVINO Runtime directly while GenAI lacks these capabilities in the pinned release. No custom OpenVINO build or new model conversion is required. Use a Glimmer 1.5 INT4 target and the pinned OpenVINO 2026.5.1 dependencies. The following command reserves a total window of 1,048,576 positions for one request, including the chat template and generated tokens.

```sh
muse-inference serve --model /models/target --openvino-windowed --context 1048576
```

For TOML, set `windowed = true` in `[backends.openvino]`. The mode selects one slot and disables prefix caching. Omit assistant paths. Explicitly requesting an assistant, multiple slots or a positive prefix cache size fails at startup. Only text is supported. For images, video, concurrent requests, DFlash or prefix reuse, use the default GenAI mode.

Muse still renders the chat, handles sessions and exposes the usual API. The worker calls OpenVINO Runtime directly for this mode. It embeds at most 2,048 positions at a time. The 39 sliding layers reuse groups of 16 pages once all queries in the next chunk have moved beyond them. Each page holds 16 tokens. Evicting 256 tokens at a time keeps the attention reductions aligned with the full-history calculation. The 13 global layers retain the entire prefix, with absolute position IDs throughout. The worker checks the graph, window sizes and U4 cache layout at startup because the paged-attention conversion is internal to the pinned runtime. The export stays unchanged.

At a context of 1,048,576, this layout requires 4.22 GiB of U4 cache on top of the weights and execution buffers. Allocate enough headroom for model loading, tokenization and the HTTP service. Set a smaller context if the GPU cannot allocate the full cache. A one-million-token input can take hours to prefill on a single GPU because the global layers read a growing history. Set the client and any proxy timeouts accordingly. For progress on stderr, set `OPENVINO_LOG_LEVEL=2`. The worker checks for cancellation between forwards.

The worker uses greedy decoding at temperature zero. For sampling it applies temperature, top-k and top-p to the final row with a NumPy generator. Identical seeds across different runtimes can produce different sequences. Each new request reprocesses its entire transcript, including later turns of the same session.

### Moving long prompts into GenAI

The goal is to serve these requests through the same continuous batching pipeline as shorter prompts. The two changes are independent.

- **Prompt embeddings.** Schedule text embeddings per chunk, including the first request with an empty prefix cache. Reuse cached prefixes when possible. [GenAI #5208](https://github.com/openvinotoolkit/openvino.genai/issues/5208) covers related work on text-only inputs through a vision-language pipeline. Glimmer also needs bounded memory during a cold prefill.
- **KV storage.** [GenAI #4734](https://github.com/openvinotoolkit/openvino.genai/issues/4734) tracks bounded storage for sliding attention. Global layers must keep the full prefix. A cached prefix can be reused only when its required local pages are still available. Draft verification must preserve pages needed if proposed tokens are rejected.

Before replacing this mode, verify the full window through GenAI with the same export, including retrieval, a one-token overflow and recovery. Check memory use and rerun the ordinary multi-client, prefix-reuse, drafting and media tests. The 1M result here covers single-client text only.
