# Reference verification

The reproduction used the unmodified upstream converter packages in [converter.lock](converter.lock). The serving environment is separate. No checkpoint weights or local caches are included.

## Checkpoint and conversion checks

All four revision identifiers resolved in the public Hugging Face model metadata. The file sizes and available large-file digests agreed with [sources.json](sources.json). Local reads independently matched all 54 source SHA-256 values, totaling 88,478,822,300 bytes. A fresh build from the included Dockerfile matched all Python package versions in the lock.

| Output | Origin | Files checked | Bytes checked | Result |
| --- | --- | ---: | ---: | --- |
| `target10` | Published OpenVINO snapshot | 20 | 18,240,608,788 | Matches pinned source |
| `draft10` | Fresh CPU conversion | 4 | 1,378,758,609 | Exact match |
| `target15` | Fresh CPU conversion | 18 | 18,240,636,952 | Exact match |
| `draft15` | Fresh CPU conversion | 7 | 1,650,208,228 | Exact match |

The three independent conversions used empty output directories and no network access. All 29 generated files matched [exports.json](exports.json), including the DFlash2 Markov head, exported weights, XML and tokenizer artifacts. The pinned OpenVINO 1.0 target went straight to the server.

## How to interpret a mismatch

- Start with `python3 reproduce.py verify-sources --root "$data"`. A source mismatch calls for checking the snapshot revision and whether a Git LFS pointer was fetched instead of its contents.
- A matching BIN and different XML or JSON still fails the comparison. Check the package lock and input paths. Model metadata may contain the export paths. The same conversion launched from a different mount point can change that metadata.
- The server's temporary view of the model has different generation settings and may include extra 1.0 residual metadata. Compare the source export directories before serving.
- A functional test is useful even when hashes agree. It checks that the local runtime can load the target and assistant, handle concurrent prompts and produce output with the selected GPU and driver.
