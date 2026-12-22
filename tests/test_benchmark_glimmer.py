# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

benchmark = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/benchmark_glimmer.py"))


def response(messages, *, max_tokens, reasoning_effort, temperature):
    assert reasoning_effort == "low" and temperature == 0
    prompt = messages[0]["content"]
    # Each task has a different template length.
    return {
        "choices": [{"finish_reason": "length"}],
        "usage": {
            "prompt_tokens": 160 + len(prompt.split("\n\n")[1]) + prompt.count(" pad"),
            "completion_tokens": max_tokens,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        "timings": {"ttft_ms": 400, "prefill_tok_s": 600, "decode_tok_s": 30},
    }


@pytest.mark.parametrize("model", ["glimmer_1_5", "muse-glimmer-30B"])
def test_benchmark_measures_exact_uncached_lengths_without_warmup(capsys, model):
    client = Mock(model=model)
    client.chat.side_effect = response
    benchmark["measure"](client, [512, 2048], 128, 3)
    out, err = capsys.readouterr()
    rows = [json.loads(line) for line in out.splitlines()]
    assert [row["prompt_tokens"] for row in rows] == [512] * 3 + [2048] * 3
    assert all(row["completion_tokens"] == 128 for row in rows)
    assert all(row["model"] == model for row in rows)
    assert err.count("median of 3") == 2


@pytest.mark.parametrize("invalid", ["cache", "timing", "tokens"])
def test_benchmark_refuses_invalid_samples(invalid, capsys):
    def chat(messages, **kwargs):
        result = response(messages, **kwargs)
        if kwargs["max_tokens"] == 128:
            if invalid == "cache":
                result["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
            elif invalid == "timing":
                result["timings"]["decode_tok_s"] = float("nan")
            else:
                result["usage"]["completion_tokens"] = 8
        return result

    client = Mock()
    client.chat.side_effect = chat
    with pytest.raises(ValueError):
        benchmark["measure"](client, [512], 128, 1)
    assert not capsys.readouterr().out
