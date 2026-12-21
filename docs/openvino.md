# Glimmer on Intel GPUs with OpenVINO GenAI

Serve a local Glimmer 1.0 or 1.5 OpenVINO export through the Muse API. Both releases support text, PNG and JPEG images, tool calls, streaming and concurrent requests. You can run the target alone or add the matching DFlash or DFlash2 assistant.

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

Use the ID returned by `/v1/models`. The defaults are `glimmer_1_5` for 1.5 and `muse-glimmer-30B` for 1.0.

```sh
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"What is 15 percent of 240?"}],"reasoning_effort":"low","temperature":0,"max_tokens":512}'
```

## Prepare the exports

Each target needs the Glimmer configuration, generation and preprocessor settings, tokenizer JSON, and OpenVINO XML and BIN pairs for the language model, text and vision embeddings, tokenizer and detokenizer. Glimmer 1.0 has a [prebuilt INT4 target](https://huggingface.co/OpenVINO/Muse-Glimmer-30B-int4-ov). For Glimmer 1.5, use the [target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and its [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant). Glimmer 1.0 uses the [original DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant).

To convert local snapshots, use a separate environment for Optimum Intel. The tested converter used Optimum Intel 2.4.1, Transformers 5.15.0, NNCF 3.5.0 and OpenVINO 2026.5.1. Use empty output directories.

```sh
optimum-cli export openvino -m /snapshots/target --task image-text-to-text \
    --weight-format int4 --group-size 64 --ratio 1.0 /models/target
optimum-cli export openvino -m /snapshots/assistant --task text-generation-with-past \
    --weight-format int4 --group-size 64 --ratio 1.0 --all-layers \
    --disable-convert-tokenizer /models/assistant
```

The assistant needs a `token_type_ids` input. DFlash2 also requires the exported Markov head. When an older 1.0 target lacks decoder residual metadata, the worker validates every layer and writes the missing metadata in a temporary directory. The source exports stay unchanged.

## How it works

Muse retains its existing API server, chat templates, tool parsing and session history. It starts a Python worker using the same multiplexed request protocol as the compiled workers. The child runs one GenAI `ContinuousBatchingPipeline` on `GPU`, including the optional draft model. No separate model server is required.

The scheduler uses a 3 GB KV cache and the requested concurrency. Target-only serving uses a 2,048-token batch budget. At the GenAI 2026.5.1 default of 256 tokens, Glimmer 1.5 could return an empty image answer when three text requests were already active. The batch budget is independent of the per-request context, tested at 8,192 tokens.

For Glimmer 1.5, prefix caching defaults to off because repeated image requests can return empty responses with GenAI 2026.5.1. Keep `--prefix-cache-entries 0` for multimodal use. A positive value enables prefix caching for the pipeline. GenAI controls block eviction and cannot enforce an exact entry count. Video, native KV formats and CPU offload are unsupported.
