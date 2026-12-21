# Reproduce the Muse Glimmer OpenVINO exports

This standalone kit covers both targets, both assistants and the OpenVINO GenAI serving path on Linux x86-64. It contains scripts, pinned versions, reference hashes and test clients. Each recipient obtains the checkpoints from the model publishers with their own access. The conversion environment runs on CPU. Serving uses an Intel GPU.

[Verification results](VERIFICATION.md) cover the clean 1.0 release and a fresh rebuild of all 29 locally converted files. Check the kit itself with `sha256sum -c SHA256SUMS`.

Run the commands in this guide from `scripts/openvino` in the kit checkout. Install Muse from a separate checkout. Both branches use the same exports.

| What to check | Muse branch | Client |
| --- | --- | --- |
| GenAI serving, media and concurrency on 1.0 and 1.5 | [feat/openvino-genai](https://github.com/albertodepaola/muse-inference/tree/feat/openvino-genai) | `smoke.py` and `benchmark.py` |
| Experimental 1.5 text at 1M, one client | [feat/openvino-long-context](https://github.com/albertodepaola/muse-inference/tree/feat/openvino-long-context) | `check_context.py` |

GenAI defaults to 8,192 positions. The largest validated retrieval windows were 131,072 for one client and 32,768 per client with four requests. The 1M check requires the follow-up branch.

For a quick check with existing exports, skip the build and download. Point the verifier at a directory containing `exports/target15` and `exports/draft15` and run `python3 reproduce.py verify --version 1.5 --root "$HOME/glimmer-data"`. For the long-context test alone you can use an existing 1.5 target directly with [check_context.py](check_context.py).

## What gets downloaded

| Role | Source at exact revision | Operation | Local result under the data directory |
| --- | --- | --- | --- |
| 1.0 target | [OpenVINO/Muse-Glimmer-30B-int4-ov](https://huggingface.co/OpenVINO/Muse-Glimmer-30B-int4-ov/tree/53a0450269262f068d5b39088faf79379efb0656) | Use the published INT4 IR directly | `exports/target10` |
| 1.0 DFlash | [meta-models/Muse-Glimmer-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant/tree/e8192f3a8f617f74be2ce220360c89ef4789f39f) | Convert from `sources/assistant10` | `exports/draft10` |
| 1.5 target | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) | Convert from `sources/target15` | `exports/target15` |
| 1.5 DFlash2 | [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) | Convert from `sources/assistant15`, including its Markov head | `exports/draft15` |

[sources.json](sources.json) pins all four revisions, 54 source files, file sizes and SHA-256 digests. [exports.json](exports.json) covers 29 locally generated files. The prebuilt 1.0 target is already in the source manifest. Leave its 131,072-position configuration and original XML intact. At startup Muse supplies missing residual metadata in a private view for DFlash and sets or removes the assistant budget there. No permanent edits to model files, model server graphs or converter code are required.

## Rebuild

Use Linux, Python 3.11 or later, Docker and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Check the linked model cards and any access requirements. Authenticate on the host with `hf auth login` if needed. Conversion runs offline without a token or network access. The container only sees the selected read-only snapshot and its own empty output folder.

Both versions together occupy approximately 82.4 GiB for the four downloads and 19.8 GiB for the three generated exports. Allow additional space for the image, download cache and temporary conversion data. The 1.5 target needs substantial scratch space on the Docker filesystem. Allow at least 60 GiB there. The tested run used a 20 GiB memory limit, a 21 GiB memory-plus-swap limit and nine CPU cores. Stop competing model jobs during that conversion.

Run from this folder. Choose a new data directory outside it.

```sh
data="$HOME/glimmer-data"
python3 reproduce.py build
python3 reproduce.py fetch --root "$data"
python3 reproduce.py convert --root "$data"
python3 reproduce.py verify-sources --root "$data"
python3 reproduce.py verify --root "$data"
```

To build only the 1.5 target for the long-context test, run the build once, then fetch with `--version 1.5` and convert with `--version 1.5 --only target15`. Fetch also downloads the much smaller 1.5 assistant snapshot. The conversion verifies the target immediately. The separate `verify --version 1.5` command expects both outputs.

Use `--version 1.0` or `--version 1.5` consistently after the build to limit the run to one family. Use `convert --only draft10`, `convert --only draft15` or `convert --only target15` to create one missing export. The script rejects nonempty output directories and returns a failure on a missing or changed reference file. It prints the exact Docker invocation before each conversion. Existing inputs are checked in place.

[Dockerfile](Dockerfile) pins the base by digest. [converter.lock](converter.lock) records the tested Python 3.12 environment, including CPU PyTorch, Optimum Intel, NNCF, Transformers, OpenVINO and the tokenizer package. The 1.5 target uses `image-text-to-text` with group-64 INT4 weight compression and ratio 1.0. The embedding and vision passes use INT8. Both assistants use `text-generation-with-past`, group-64 INT4, ratio 1.0, `--all-layers` and `--disable-convert-tokenizer`. The internal input paths are fixed because Optimum records them in metadata.

## Serve with Muse

Use a separate Python environment for Muse. The converter and server use different versions of Transformers and tokenizers. Follow the [OpenVINO installation guide](https://github.com/albertodepaola/muse-inference/blob/feat/openvino-genai/docs/openvino.md) in the Muse checkout. The commands below assume that installation is active. Use the same data directory as above.

```sh
data="$HOME/glimmer-data"
ulimit -s 65536
OPENVINO_LOG_LEVEL=2 muse-inference serve --port 8124 \
  --model "$data/exports/target15" --context 8192 --concurrency 4 \
  --dflash-draft "$data/exports/draft15" --dflash-n-draft 3 >server.log 2>&1
```

For Glimmer 1.0, replace both `15` suffixes with `10`. For target-only runs, replace the two draft flags and their values with `--no-dflash`. Run one model server at a time. Check `server.log` for the expected GPU, runtime and assistant settings.

## Exercise the HTTP API

In a second terminal in this kit directory, set `model=muse-glimmer-30B` for 1.0 or use the 1.5 default below. The two HTTP clients and the counter parser use only the Python standard library.

```sh
base=http://127.0.0.1:8124
model=glimmer_1_5
curl -fsS "$base/v1/models"
python3 benchmark.py --base "$base" --model "$model" --varied --repeats 3 >timing.jsonl
python3 smoke.py --base "$base" --model "$model" --repeat-images
```

The benchmark requests greedy, forced 256-token completions after a 64-token warmup. Each batch uses distinct prompts. The smoke client checks math, geography, a tool call and an image concurrently, then repeats and alternates six color images. Its ten checks must pass. After an assistant run, use `python3 counters.py <server.log >drafts.csv` to inspect per-request proposals and estimated acceptances. GenAI logs a rounded acceptance percentage. Run the benchmark first on a fresh server to keep request IDs comparable.

## Optional Glimmer 1.5 long-context check

Install the [long-context follow-up](https://github.com/albertodepaola/muse-inference/tree/feat/openvino-long-context) in a fresh environment. Confirm that `muse-inference serve --help` lists `--openvino-windowed`. The GenAI branch does not include this flag. Only the 1.5 target is needed for this check. The test starts a local text-only server on port 8124 and stops it when finished. Stop the previous server first. Choose a fresh log path for each run.

```sh
data="$HOME/glimmer-data"
export TOKENIZERS_PARALLELISM=false
python check_context.py --target "$data/exports/target15" \
  --context 8192 --checks --overflow 8192 --server-log small.log
```

Expect a successful warm-up, correct code retrieval, HTTP 400 for one extra token and a correct short follow-up. Run the full test only after the short one passes. On the 32 GB Arc Pro B70, one million positions took about two hours per request. The test supplies 1,048,320 input tokens including template overhead and reserves 256 output positions. It asks for three codes near 10%, 50% and 90% of the input in a different order.

```sh
python check_context.py --target "$data/exports/target15" \
  --context 1048576 --overflow 1048576 --server-log million.log
```

For a separate capacity test that consumes every output position, replace `--overflow 1048576` with `--fill` and change the log path. The test ignores EOS for that request and checks token counts. The long-context mode does not use an assistant, media, prefix reuse or concurrent requests. The target weights and conversion settings are the same as for regular serving.

## Reporting a difference

Include the source revision, failing relative file names, their actual and expected digests, converter package versions and the runtime command. For performance, add GPU model, driver, power policy, context, concurrency, prefix cache and prompt lengths. Keep credentials, checkpoints, caches, prompts containing private data and unrelated machine logs out of the report. This kit describes one verified environment. A matching file digest is a stronger claim than a successful inference test. Report the two outcomes separately.
