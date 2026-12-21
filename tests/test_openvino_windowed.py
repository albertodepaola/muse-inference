# SPDX-License-Identifier: Apache-2.0
"""Page tables, generation and sampling without a GPU or model weights."""

from types import SimpleNamespace

import pytest
from muse_inference._openvino_windowed import (
    BLOCK,
    CHUNK,
    MAX_CONTEXT,
    PARTITION,
    WINDOW,
    WindowedModel,
    _sample,
    _tables,
)


def test_allocation_and_bounds():
    full, local = _tables(MAX_CONTEXT)
    assert full.capacity == 65536 and local.capacity == 272
    assert (full.capacity * 13 + local.capacity * 39) * 328 * BLOCK == 4526798848
    assert _tables(127)[1].capacity == 8
    for context in (0, 1, MAX_CONTEXT + 1):
        with pytest.raises(ValueError):
            _tables(context)
    with pytest.raises(ValueError):
        full.span(MAX_CONTEXT, 1)
    with pytest.raises(ValueError):
        local.span(-1, 1)
    with pytest.raises(ValueError):
        local.span(0, 0)


def test_page_eviction_across_window_and_wrap_boundaries():
    full, local = _tables(MAX_CONTEXT)
    # Check every possible offset in a page, including a full chunk that
    # intersects both a partial first page and a partial last page.
    for base in (
        0,
        WINDOW - BLOCK,
        WINDOW,
        WINDOW * 2,
        local.capacity * BLOCK,
        MAX_CONTEXT - CHUNK - PARTITION,
    ):
        for past in range(base, base + PARTITION):
            for length in (1, 15, 16, 17, 1001, CHUNK - 1, CHUNK):
                first, end = local.span(past, length)
                oldest = max(0, past - WINDOW + 1)
                assert first * BLOCK % PARTITION == 0
                assert first * BLOCK <= oldest < first * BLOCK + PARTITION
                assert (end - 1) * BLOCK < past + length <= end * BLOCK
                assert end - first <= local.capacity
                assert full.span(past, length) == (0, end)
    assert local.span(6160, 16)[0] == 256  # Releasing the 257th block would shift the reduction.
    assert local.span(6398, 2048) == (256, 528)  # Worst-case offset, all 272 blocks in use.
    assert local.span(6399, 2048)[0] == 272
    assert local.span(MAX_CONTEXT - 1, 1) == (65408, 65536)


def test_physical_blocks_survive_multiple_rotations():
    pytest.importorskip("numpy")
    _, table = _tables(MAX_CONTEXT)
    pages = {}
    past = 0
    for n in (2048, 2048, 17, 1001, 2048, 2048, 2047, 2048, 2048, 1):
        inputs = table.bindings(past, n, "local_")
        physical = list(inputs["local_block_indices"])
        first, end = table.span(past, n)
        assert len(set(physical)) == len(physical) == end - first
        assert list(inputs["local_block_indices_begins"]) == [0, end - first]
        assert int(inputs["local_past_lens"][0]) == past - first * BLOCK
        assert int(inputs["local_max_context_len"]) == past - first * BLOCK + n
        for logical, slot in enumerate(physical, first):
            if logical * BLOCK < past:
                assert pages[slot] == logical
            pages[slot] = logical
        past += n


def test_absolute_positions_and_local_retention():
    np = pytest.importorskip("numpy")
    model = WindowedModel.__new__(WindowedModel)
    model.context = MAX_CONTEXT
    model.full, model.local = _tables(MAX_CONTEXT)
    seen = {}
    model.embeddings = SimpleNamespace(
        infer=lambda *a, **kw: None,
        get_output_tensor=lambda: SimpleNamespace(data=np.zeros((1, 1, 4))),
    )
    model.language = SimpleNamespace(
        infer=lambda inputs, **kw: seen.update(inputs),
        get_output_tensor=lambda: SimpleNamespace(data=np.zeros(202048)),
    )
    model._step([17], MAX_CONTEXT - 1)
    assert seen["position_ids"].tolist() == [MAX_CONTEXT - 1]
    assert seen["past_lens"].tolist() == [MAX_CONTEXT - 1]
    assert seen["local_past_lens"].tolist() == [2047]
    assert seen["block_indices"][-1] == 65535
    assert seen["local_block_indices"][-1] == 65535 % 272
    with pytest.raises(ValueError, match="context"):
        model._step([17], MAX_CONTEXT)


def test_chunked_generation_with_an_unaligned_tail():
    np = pytest.importorskip("numpy")
    model = WindowedModel.__new__(WindowedModel)
    model.context, model.verbose = 2 * CHUNK + 9, False
    steps = []

    def step(ids, past):
        steps.append((past, len(ids)))
        return np.array([0.1, 0.3, 0.2])

    model._step = step
    cfg = SimpleNamespace(do_sample=False, max_new_tokens=2)
    assert list(model.generate([4] * (2 * CHUNK + 7), cfg)) == [None, None, 1, 1]
    assert steps == [(0, CHUNK), (CHUNK, CHUNK), (2 * CHUNK, 7), (2 * CHUNK + 7, 1)]
    for ids in ([], [1] * model.context):
        with pytest.raises(ValueError, match="budget"):
            list(model.generate(ids, cfg))


def test_seed_temperature_and_probability_filters():
    np = pytest.importorskip("numpy")
    logits = np.array([4.0, 6.0, 5.5, 1.0], dtype=np.float32)
    cfg = SimpleNamespace(do_sample=True, temperature=0.7, top_p=1.0, top_k=2)

    def draws():
        rng = np.random.default_rng(12)
        return [_sample(logits, cfg, rng) for _ in range(40)]

    assert set(draws()) == {1, 2} and draws() == draws()
    cfg.top_p = 0.1
    assert set(draws()) == {1}
    cfg.top_k, cfg.top_p = 1, 1.0
    assert set(draws()) == {1}
    with pytest.raises(RuntimeError, match="Non-finite"):
        _sample(np.array([np.nan]), cfg, None)
