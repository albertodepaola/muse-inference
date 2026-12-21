# SPDX-License-Identifier: Apache-2.0
"""The optional Intel runtime is not needed to test the Muse/OpenVINO boundary."""

import base64
import io
import json
import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest
from muse_inference import _openvino, _openvino_media, _openvino_worker, download, glimmer, runtime
from muse_inference._openvino_ir import stage_ir
from muse_inference._openvino_media import Video, image_positions, sample_indices, video_processor
from muse_inference._openvino_worker import (
    Generation,
    Worker,
    render,
    sampling,
    scheduler_config,
)
from muse_inference.cli import main
from muse_inference.resources import OPENVINO_MODEL


@pytest.fixture
def export(tmp_path):
    target, assistant = tmp_path / "target", tmp_path / "assistant"
    target.mkdir()
    assistant.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "text_config": {"hidden_size": 6656, "max_position_embeddings": 1048576},
            }
        )
    )
    for name in ("tokenizer.json", "generation_config.json", "preprocessor_config.json"):
        (target / name).write_text("{}")
    for part in (
        "language_model",
        "text_embeddings_model",
        "vision_embeddings_model",
        "tokenizer",
        "detokenizer",
    ):
        for suffix in ("xml", "bin"):
            (target / f"openvino_{part}.{suffix}").touch()
    for suffix in ("xml", "bin"):
        (assistant / f"openvino_model.{suffix}").touch()
    (assistant / "config.json").write_text(
        '{"architectures":["DFlash2DraftModel"], "dflash_config":{"block_size":16}}'
    )
    return target, assistant


def test_local_ir_selection_and_existing_formats(export):
    target, _ = export
    model = target / OPENVINO_MODEL
    assert runtime.resolve_model(target) == runtime.resolve_model(model) == model
    with pytest.raises(ValueError):
        runtime.resolve_model(target / "openvino_tokenizer.xml")
    (target / "model.ptn").touch()
    assert runtime.resolve_model(target) == target / "model.ptn"


def test_openvino_wheel_requires_local_ir(export, monkeypatch, capsys):
    target, _ = export
    for module in (download, glimmer):
        monkeypatch.setattr(module, "installed_backend", lambda: "openvino")
    monkeypatch.setattr(download, "default_model", lambda: None)
    assert main(["pull", "glimmer"]) == 1
    assert "local Glimmer IR" in capsys.readouterr().err
    assert main(["serve"]) == 1
    assert "serve --model" in capsys.readouterr().err
    model = target / "model.pte"
    model.touch()
    assert main(["serve", "--model", str(model)]) == 1
    assert "local Glimmer IR" in capsys.readouterr().err


def test_legacy_residuals_and_assistant_budget_are_private(export, tmp_path):
    target, draft = export
    view = tmp_path / "view"
    view.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "text_config": {"hidden_size": 16, "num_hidden_layers": 1},
            }
        )
    )
    (target / "generation_config.json").write_text('{"num_assistant_tokens":8}')
    (target / OPENVINO_MODEL).write_text(
        '<net><layers><layer type="Add" name="model.layers.0/aten::add/Add_1">'
        "<output><port><dim>-1</dim><dim>-1</dim><dim>16</dim></port></output>"
        "</layer></layers></net>"
    )
    (draft / "config.json").write_text('{"block_size":16}')
    (draft / "openvino_model.xml").write_text('<net><layer name="token_type_ids"/></net>')
    stage_ir(view, target, draft, 3)
    info = ET.parse(view / OPENVINO_MODEL).find("rt_info/hidden_states_decoder_layers")
    assert json.loads(info.attrib["value"])["layers"]["0"]["producer"].endswith("/Add_1")
    assert ET.parse(target / OPENVINO_MODEL).find("rt_info") is None
    assert (view / "openvino_language_model.bin").samefile(target / "openvino_language_model.bin")
    assert json.loads((view / "generation_config.json").read_text())["num_assistant_tokens"] == 3
    plain = tmp_path / "plain"
    plain.mkdir()
    stage_ir(plain, target, None, 0)
    assert (plain / OPENVINO_MODEL).samefile(target / OPENVINO_MODEL)
    assert "num_assistant_tokens" not in json.loads((plain / "generation_config.json").read_text())
    assert json.loads((target / "generation_config.json").read_text())["num_assistant_tokens"] == 8


def test_reject_old_assistants_or_incomplete_dflash2(export, tmp_path):
    target, draft = export
    view = tmp_path / "view"
    view.mkdir()
    with pytest.raises(ValueError, match="Re-export"):
        stage_ir(view, target, draft, 3)
    (draft / "openvino_model.xml").write_text('<net><layer name="token_type_ids"/></net>')
    with pytest.raises(ValueError, match="Markov"):
        stage_ir(view, target, draft, 3)
    assert not list(view.iterdir())


@pytest.mark.parametrize(
    "version,limit,name",
    [
        ("glimmer_1_5", 1048576, "glimmer_1_5"),
        ("glimmer_1_0", 131072, "muse-glimmer-30B"),
        ("glimmer_1_0", 65536, "muse-glimmer-30B"),
    ],
)
def test_cli_uses_catalog_profile(export, monkeypatch, version, limit, name):
    target, _ = export
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "text_config": {"hidden_size": 6656, "max_position_embeddings": limit},
            }
        )
    )
    launches = []
    monkeypatch.setattr(
        runtime, "serve", lambda model, settings: launches.append((model, settings))
    )
    assert main(["serve", "--model", str(target)]) == 0
    [(model, settings)] = launches
    assert settings.tokenizer == f"tokenizers/{version}"
    assert settings.model_id == name and not settings.dflash
    assert glimmer.accepts_images(model, settings)
    options = glimmer.server_options(model, settings)
    assert options[options.index("--backend") + 1] == "openvino"
    assert "--native-device" not in options
    assert "openvino_genai" not in sys.modules


@pytest.mark.parametrize("use_draft", [True, False])
def test_image_prefill_with_optional_assistant(export, monkeypatch, use_draft):
    target, draft = export
    model = target / OPENVINO_MODEL
    monkeypatch.setattr(_openvino, "find_spec", lambda name: True)
    assistant = str(draft) if use_draft else None
    for options, enabled in [({}, True), ({"prefix_cache_entries": 0}, False)]:
        settings = _openvino.settings_for_export(model, {**options, "dflash_draft": assistant})
        assert settings.dflash == use_draft
        assert ("--prefix-cache" in _openvino.worker_command(model, settings)) == enabled

    genai = SimpleNamespace(draft_model=lambda path, device: (path, device))
    config = json.loads((target / "config.json").read_text())
    props = _openvino_worker.pipeline_properties(genai, assistant, config)
    assert props["ACTIVATIONS_SCALE_FACTOR"] == 32.0
    if use_draft:
        assert props["draft_model"] == (assistant, "GPU")
    else:
        assert "draft_model" not in props
    config["text_config"]["max_position_embeddings"] = 131072
    assert _openvino_worker.pipeline_properties(genai, None, config) == {}


def test_width_and_pairing(export, monkeypatch):
    target, draft = export
    model = target / OPENVINO_MODEL
    settings = _openvino.settings_for_export(model, {"dflash_draft": str(draft)})
    assert settings.dflash and settings.dflash_n_draft == 3
    monkeypatch.setattr(_openvino, "find_spec", lambda name: None)
    with pytest.raises(ValueError, match=r"muse-inference\[openvino\]"):
        _openvino.worker_command(model, settings)
    monkeypatch.setattr(_openvino, "find_spec", lambda name: True)
    cmd = _openvino.worker_command(model, settings)
    assert cmd[:3] == [sys.executable, "-m", "muse_inference._openvino_worker"]
    assert cmd[cmd.index("--draft") + 1] == str(draft)
    assert cmd[cmd.index("--width") + 1] == "3"
    values = {"dflash": False, "prefix_cache_entries": 0}
    plain = _openvino.settings_for_export(model, {**values, "dflash_draft": str(draft)})
    assert not plain.dflash and not plain.dflash_draft
    assert "--draft" not in _openvino.worker_command(model, plain)
    assert "--prefix-cache" not in _openvino.worker_command(model, plain)
    for width in (0, 4):
        configured = _openvino.settings_for_export(
            model, {"dflash_n_draft": width, "dflash_draft": str(draft)}
        )
        assert configured.dflash_n_draft == (width or 15)
    with pytest.raises(ValueError, match="width"):
        _openvino.settings_for_export(model, {"dflash_n_draft": 16, "dflash_draft": str(draft)})
    with pytest.raises(ValueError, match="requires"):
        _openvino.settings_for_export(model, {"dflash": True})
    (draft / "config.json").write_text('{"architectures":["MuseGlimmerAssistantModel"]}')
    with pytest.raises(ValueError, match="matching"):
        _openvino.settings_for_export(model, {"dflash_draft": str(draft)})


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("max_position_embeddings", [], "max_position_embeddings"),
        ("hidden_size", "6656", "hidden_size"),
        ("hidden_size", 0, "hidden_size"),
        ("hidden_size", True, "hidden_size"),
        ("architectures", None, "matching"),
        ("architectures", "DFlash2DraftModel", "matching"),
        ("dflash_config", None, "block size"),
    ],
)
def test_malformed_export_config_reports_a_cli_error(export, capsys, field, value, reason):
    target, draft = export
    is_target = field in ("max_position_embeddings", "hidden_size")
    path = (target if is_target else draft) / "config.json"
    config = json.loads(path.read_text())
    section = config["text_config"] if is_target else config
    section[field] = value
    path.write_text(json.dumps(config))
    assert main(["serve", "--model", str(target), "--dflash-draft", str(draft)]) == 1
    assert reason in capsys.readouterr().err


def test_images_and_history():
    tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens: "<|eom|>" if ids == [200007] else ""
    )
    request = {"prompt_segments": [{"text": "a"}, {"ids": [200007]}, {"text": "b"}]}
    assert render(request, tokenizer) == ("<|begin_of_text|>a<|eom|>b", [], [])
    vision = {"max_image_tokens": 4096, "merge_size": 2, "patch_size": 14}
    assert image_positions(224, 224, vision) == 66
    assert image_positions(224, 112, vision) == 34
    assert image_positions(4096, 4096, vision) == 4098
    with pytest.raises(ValueError, match="aspect"):
        image_positions(1, 1000000, vision)


def test_video_requires_a_capable_tower_processor_and_decoder(export, monkeypatch):
    target, _ = export
    path = target / "processor_config.json"
    processor = {
        "video_processor_type": "MuseGlimmerVideoProcessor",
        "fps": 2.0,
        "num_frames": 600,
        "temporal_patch_size": 2,
        "patch_size": 14,
        "merge_size": 2,
        "max_video_frame_tokens": 256,
        "do_sample_frames": True,
    }
    path.write_text(json.dumps({"video_processor": processor}))
    monkeypatch.setattr(_openvino_media, "find_spec", lambda _: True)
    # The 1.0 IR also includes video processor settings.
    assert video_processor(target, {}) is None
    config = {"vision_config": {"video_compression_ratio": 4}}
    assert video_processor(target, config) == processor
    monkeypatch.setattr(_openvino_media, "find_spec", lambda _: None)
    assert video_processor(target, config) is None
    monkeypatch.setattr(_openvino_media, "find_spec", lambda _: True)
    processor["temporal_patch_size"] = 1
    path.write_text(json.dumps({"video_processor": processor}))
    assert video_processor(target, config) is None


def test_sample_temporal_pairs():
    processor = {"num_frames": 600, "fps": 2.0}
    assert sample_indices(1, 0.1, processor) == [0, 0]
    assert sample_indices(12, 2.5, processor) == [0, 3, 7, 11]
    assert sample_indices(3, 6, processor) == [0, 2]
    indices = sample_indices(18000, 600, processor)
    assert len(indices) == 600 and indices[0] == 0 and indices[-1] == 17999
    for count, duration in [(0, 1), (1, 0), (18001, 3), (1, float("nan"))]:
        with pytest.raises(ValueError):
            sample_indices(count, duration, processor)


def test_decode_mp4_without_gpu(monkeypatch):
    """Encode an in-memory clip and verify sampled frames and expanded prompt size."""
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    pytest.importorskip("openvino")
    monkeypatch.setitem(
        sys.modules, "openvino_genai", SimpleNamespace(VideoMetadata=SimpleNamespace)
    )
    clip = io.BytesIO()
    with av.open(clip, mode="w", format="mp4") as mux:
        stream = mux.add_stream("mpeg4", rate=6)
        stream.codec_context.width, stream.codec_context.height = 56, 84
        stream.codec_context.pix_fmt = "yuv420p"
        for value in range(0, 240, 20):
            frame = av.VideoFrame.from_ndarray(
                np.full((84, 56, 3), value, np.uint8), format="rgb24"
            )
            mux.mux(stream.encode(frame))
        mux.mux(stream.encode())
    processor = {
        "fps": 2.0,
        "num_frames": 600,
        "patch_size": 14,
        "merge_size": 2,
        "max_video_frame_tokens": 256,
    }
    tokenizer = SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=range(7)))
    video = _openvino_media.video_tensor(
        {"data": base64.b64encode(clip.getvalue())}, processor, tokenizer
    )
    assert list(video.tensor.shape) == [4, 84, 56, 3]
    assert video.metadata.frames_indices == [0, 1, 2, 3]
    assert 3 / video.metadata.fps == pytest.approx(11 / 6)
    assert video.positions == 1 + 2 * (7 + 6 + 1)
    assert video.tensor.data[:, 0, 0, 0].tolist() == pytest.approx([0, 60, 140, 220], abs=5)
    with pytest.raises(ValueError, match="MP4"):
        _openvino_media.video_tensor(
            {"data": base64.b64encode(clip.getvalue()[:32])}, processor, tokenizer
        )


def test_video_context_and_pipeline_arguments(export, monkeypatch):
    target, _ = export
    output = io.StringIO()
    calls = []
    handle = SimpleNamespace(
        can_read=lambda: False, get_status=lambda: SimpleNamespace(name="IGNORED")
    )

    def submit(*args, **kwargs):
        calls.append((args, kwargs))
        return handle

    monkeypatch.setitem(
        sys.modules, "openvino_genai", SimpleNamespace(GenerationConfig=SimpleNamespace)
    )
    video = Video(object(), object(), 761)
    monkeypatch.setattr(_openvino_worker, "video_tensor", lambda *args: video)
    worker = Worker(
        SimpleNamespace(add_request=submit),
        SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=[1, 2, 3])),
        SimpleNamespace(target=target, context=800, concurrency=2, width=0),
        output,
        {"text_config": {"hidden_size": 16}},
    )
    req = dict(
        request_id=1,
        op="generate",
        temperature=0,
        max_new_tokens=38,
        prompt_segments=[{"text": "Watch "}, {"video": {}}, {"text": " now"}],
    )
    worker.command(req)
    assert json.loads(output.getvalue().splitlines()[-1])["code"] == "invalid_argument"
    worker.video_processor = {}
    worker.command(req)
    overflow = json.loads(output.getvalue().splitlines()[-1])
    assert overflow["code"] == "context_length_exceeded"
    assert overflow["context_overflow"]["prompt_tokens"] == 763
    assert not calls
    worker.command({**req, "max_new_tokens": 37})
    [(args, kwargs)] = calls
    assert args[:5] == (1, "<|begin_of_text|>Watch <|video|> now", [], [video.tensor], [])
    assert kwargs == {"videos_metadata": [video.metadata]}
    assert args[-1].max_new_tokens == 37
    worker.drain(1, worker.active[1])
    assert not worker.active
    assert json.loads(output.getvalue().splitlines()[-1])["code"] == "device_memory_exhausted"


def test_sampling():
    backend = SimpleNamespace(GenerationConfig=SimpleNamespace)
    greedy = sampling(backend, dict(temperature=0), 10, 3)
    assert not greedy.apply_chat_template and not greedy.do_sample
    assert greedy.stop_token_ids == {200001, 200008}
    assert greedy.num_assistant_tokens == 3
    request = dict(temperature=0.6, top_k=32, top_p=0.7, seed=42, ignore_eos=True, stop=["end"])
    sampled = sampling(backend, request, 19, 0)
    assert sampled.ignore_eos and sampled.do_sample and sampled.max_new_tokens == 19
    assert sampled.rng_seed == 42 and sampled.top_k == 32 and sampled.top_p == 0.7
    assert sampled.stop_strings == {"end"}


@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize("width", [0, 3])
def test_scheduler_preserves_cache_mode_and_concurrency(prefix_cache, width):
    backend = SimpleNamespace(SchedulerConfig=SimpleNamespace)
    args = SimpleNamespace(concurrency=4, context=8192, prefix_cache=prefix_cache, width=width)
    config = scheduler_config(backend, args)
    assert config.max_num_seqs == 4
    assert config.max_num_batched_tokens == (256 if prefix_cache and width else 2048)
    assert config.enable_prefix_caching is prefix_cache
    assert config.cache_size == 3
    args.context = 8193
    assert scheduler_config(backend, args).max_num_batched_tokens == 2048
    args.context = 16384
    assert scheduler_config(backend, args).cache_size == 3
    args.context += 1
    assert scheduler_config(backend, args).cache_size == 5
    args.context, args.concurrency = 131072, 1
    assert scheduler_config(backend, args).cache_size == 5


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_terminal_usage_and_session_ids(export, monkeypatch, ignore_eos):
    metrics = SimpleNamespace(
        get_num_input_tokens=lambda: 120,
        get_num_prefix_cache_hit_tokens=lambda: 80,
    )
    events = [
        SimpleNamespace(generated_ids=[7, 8, 200008], finish_reason=SimpleNamespace(name="STOP"))
    ]
    handle = SimpleNamespace(
        can_read=lambda: bool(events),
        read=lambda: {0: events.pop()},
        get_status=lambda: SimpleNamespace(name="FINISHED"),
        get_perf_metrics=lambda: metrics,
    )
    output = io.StringIO()
    worker = Worker(
        None, None, SimpleNamespace(target=export[0]), output, {"text_config": {"hidden_size": 16}}
    )
    decoder = SimpleNamespace(step=lambda tokenizer, token: str(token))
    gen = Generation(handle, decoder, 1.0, 119, "chat", ignore_eos, first=3.0)
    worker.active[1] = gen
    monkeypatch.setattr(_openvino_worker, "time", SimpleNamespace(monotonic=lambda: 4.0))
    worker.drain(1, gen)
    text, done = map(json.loads, output.getvalue().splitlines())
    assert text["token"] == ("78200008" if ignore_eos else "78")
    assert done["generated_token_ids"] == ([7, 8, 200008] if ignore_eos else [7, 8])
    assert done["completion_tokens"] == len(done["generated_token_ids"])
    assert done["prompt_tokens"] == 120 and done["reused_prompt_tokens"] == 80
    assert done["prefilled_prompt_tokens"] == 40 and done["prefill_tok_s"] == 20
    assert done["prefill_ms"] == 2000 and done["decode_ms"] == 1000
    assert done["decode_tok_s"] == done["completion_tokens"] - 1


def test_host_headroom_counts_reclaimable_cache(tmp_path):
    info = tmp_path / "meminfo"
    info.write_text("MemTotal: 16384 kB\nMemAvailable: 8192 kB\n")
    maximum = tmp_path / "memory.max"
    maximum.write_text("max\n")
    assert _openvino_worker.host_headroom(info, tmp_path) == 8 * 1024**2
    maximum.write_text(str(6 * 1024**2))
    (tmp_path / "memory.current").write_text(str(4 * 1024**2))
    (tmp_path / "memory.stat").write_text(f"inactive_file {1024**2}\n")
    assert _openvino_worker.host_headroom(info, tmp_path) == 3 * 1024**2
    info.write_text("MemAvailable: 1024 kB\n")
    assert _openvino_worker.host_headroom(info, tmp_path) == 1024**2
    maximum.write_text("max\n")
    info.write_text("")
    assert _openvino_worker.host_headroom(info, tmp_path) is None


def test_oversized_prefill_leaves_worker_available(export, monkeypatch):
    target, _ = export
    config = json.loads((target / "config.json").read_text())
    output = io.StringIO()
    calls = []
    tokenizer = SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=range(261888)))
    worker = Worker(
        SimpleNamespace(add_request=lambda *args: calls.append(args[0])),
        tokenizer,
        SimpleNamespace(target=target, context=262144, concurrency=1, width=0),
        output,
        config,
    )
    monkeypatch.setitem(
        sys.modules, "openvino_genai", SimpleNamespace(GenerationConfig=SimpleNamespace)
    )
    monkeypatch.setattr(_openvino_worker, "host_headroom", lambda: 12 * 1024**3)
    request = dict(op="generate", session_id="A", prompt="test", max_new_tokens=256, temperature=0)
    worker.command(dict(request, request_id=1))
    error = json.loads(output.getvalue())
    assert error["code"] == "invalid_argument" and "host memory" in error["error"]
    assert not calls and not worker.active and not worker.sessions
    tokenizer.encode = lambda *a, **k: SimpleNamespace(ids=range(130816))
    worker.command(dict(request, request_id=2))
    assert calls == [2] and worker.sessions == {"A"}


def test_worker_protocol(export, monkeypatch):
    target, _ = export
    handle = SimpleNamespace(cancel=lambda: None)
    pipeline = SimpleNamespace(add_request=lambda *_: handle)
    output = io.StringIO()
    tokenizer = SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=[1, 2]))
    worker = Worker(
        pipeline,
        tokenizer,
        SimpleNamespace(target=target, context=128, concurrency=1, width=0),
        output,
        {"text_config": {"hidden_size": 16}},
    )
    monkeypatch.setitem(
        sys.modules, "openvino_genai", SimpleNamespace(GenerationConfig=SimpleNamespace)
    )

    def op(id_, name, **kwargs):
        worker.command(dict(request_id=id_, op=name, **kwargs))
        return json.loads(output.getvalue().splitlines()[-1]) if output.tell() else None

    req = dict(session_id="A", prompt="hello", max_new_tokens=127, temperature=0)
    over = op(1, "generate", **req)
    assert over["code"] == "context_length_exceeded"
    assert over["context_overflow"]["prompt_tokens"] == 2
    assert not worker.sessions
    req["max_new_tokens"] = 16
    op(2, "generate", **req)
    assert worker.active[2].handle is handle and worker.sessions == {"A"}
    assert op(3, "open", session_id="B")["code"] == "session_capacity_exhausted"
    assert op(4, "reset", session_id="A")["code"] == "session_busy"
    assert op(5, "cancel", target_request_id=2) == dict(request_id=5, cancelled=True)
    handle.get_status = lambda: SimpleNamespace(name="CANCEL")
    handle.can_read = lambda: False
    worker.drain(2, worker.active[2])
    terminal = json.loads(output.getvalue().splitlines()[-1])
    assert terminal["request_id"] == 2 and terminal["done"] and terminal["cancelled"]
    assert op(6, "reset", session_id="A")["reset"]
    assert op(7, "close", session_id="A")["existed"]
    assert not op(8, "close", session_id="A")["existed"]
    assert op(9, "open", session_id="B")["opened"]
    req["session_id"] = "B"
    op(10, "generate", **req)

    def fail():
        raise RuntimeError("Read error")

    handle.can_read = lambda: True
    handle.read = fail
    handle.get_status = lambda: SimpleNamespace(name="FAILED")
    worker.drain(10, worker.active[10])
    terminal = json.loads(output.getvalue().splitlines()[-1])
    assert terminal["code"] == "generation_failed" and terminal["request_id"] == 10
    assert not worker.active
    assert op(11, "reset", session_id="B")["reset"]


def test_ir_uses_common_config_without_native_or_cuda_overrides(export, tmp_path, monkeypatch):
    target, draft = export
    config = tmp_path / "serve.toml"
    config.write_text(
        f'model = "{target}"\ncontext = 16384\nport = 8123\n'
        "[backends.cuda]\ndflash = false\ndflash_n_draft = 15\ncontext = 4096\n"
        '[backends.native]\nkv_cache = "q4_1"\ndevice = "cpu"\ndflash_draft = "/old/draft.ptn"\n'
    )
    calls = []
    monkeypatch.setattr(runtime, "serve", lambda model, settings: calls.append(settings))
    assert main(["serve", "--config", str(config), "--dflash-draft", str(draft)]) == 0
    [settings] = calls
    assert settings.context == 16384 and settings.port == 8123
    assert settings.dflash and settings.dflash_draft == str(draft)
    assert settings.dflash_n_draft == 3 and settings.prefix_cache_entries == 8
    assert main(["serve", "--config", str(config)]) == 0
    assert not calls[-1].dflash and calls[-1].dflash_draft is None


def test_openvino_config_and_cli_precedence(export, tmp_path, monkeypatch):
    from muse_inference.config import load_settings

    target, draft = export
    config = tmp_path / "serve.toml"
    base = (
        "context = 4096\n[backends.openvino]\ncontext = 16384\nconcurrency = 2\n"
        f'dflash_draft = "{draft}"\ndflash_n_draft = 7\nprefix_cache_entries = 0\n'
    )
    config.write_text(base)
    # The regular ExecuTorch path keeps the common values and ignores IR settings.
    other = load_settings({}, config)
    assert other.context == 4096 and other.dflash_draft is None
    calls = []
    monkeypatch.setattr(runtime, "serve", lambda model, settings: calls.append(settings))
    cmd = ["serve", "--config", str(config), "--model", str(target)]
    assert main(cmd) == 0
    first = calls[-1]
    assert first.context == 16384 and first.concurrency == 2
    assert first.dflash and first.dflash_draft == str(draft) and first.dflash_n_draft == 7
    assert main([*cmd, "--no-dflash", "--context", "8192"]) == 0
    assert not calls[-1].dflash and calls[-1].dflash_draft is None and calls[-1].context == 8192
    config.write_text(base + "dflash = false\n")
    assert main(cmd) == 0 and not calls[-1].dflash
    assert main([*cmd, "--dflash-draft", str(draft), "--dflash-n-draft", "3"]) == 0
    assert calls[-1].dflash and calls[-1].dflash_n_draft == 3


@pytest.mark.parametrize(
    "bad",
    [
        "backends.openvino = 1",
        '[backends.openvino]\nkv_cache = "q4_1"',
        '[backends.openvino]\ncontext = "a lot"',
        "[backends.openvino]\ncontext = 1048577",
        "[backends.openvino]\ndflash_draft = 7",
    ],
)
def test_invalid_openvino_config_reports_an_error(export, tmp_path, capsys, bad):
    config = tmp_path / "bad.toml"
    config.write_text(bad)
    assert main(["serve", "--config", str(config), "--model", str(export[0])]) == 1
    assert "muse-inference:" in capsys.readouterr().err


def test_windowed_cli_and_config(export, tmp_path, monkeypatch):
    target, _ = export
    launches = []
    monkeypatch.setattr(
        runtime, "serve", lambda model, settings: launches.append((model, settings))
    )
    monkeypatch.setattr(_openvino, "find_spec", lambda name: True)
    toml = tmp_path / "long.toml"
    toml.write_text(
        f'model = "{target}"\n[backends.openvino]\nwindowed = true\ncontext = 1048576\n'
    )
    assert main(["serve", "--config", str(toml)]) == 0
    assert main(["serve", "--model", str(target), "--openvino-windowed"]) == 0
    assert main(["serve", "--config", str(toml), "--no-openvino-windowed"]) == 0
    assert launches[0][1].context == 1048576
    for model, settings in launches[:2]:
        assert settings.openvino_windowed and settings.concurrency == 1
        assert settings.prefix_cache_entries == 0 and not settings.dflash
        assert not glimmer.accepts_images(model, settings)
        cmd = _openvino.worker_command(model, settings)
        assert "--windowed" in cmd and "--prefix-cache" not in cmd and "--draft" not in cmd
    model, plain = launches[2]
    assert not plain.openvino_windowed and glimmer.accepts_images(model, plain)
    assert "--windowed" not in _openvino.worker_command(model, plain)


def test_windowed_rejects_incompatible_profiles(export):
    target, assistant = export
    profile = {"openvino_windowed": True}
    for flags in (
        {"context": 1048577},
        {"dflash": True},
        {"dflash_draft": str(assistant)},
        {"concurrency": 2},
        {"prefix_cache_entries": 1},
    ):
        with pytest.raises(ValueError, match="Windowed|limit"):
            _openvino.settings_for_export(target / OPENVINO_MODEL, profile | flags)
    config = json.loads((target / "config.json").read_text())
    config["text_config"]["max_position_embeddings"] = 131072
    (target / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Glimmer 1.5"):
        _openvino.settings_for_export(target / OPENVINO_MODEL, profile)


def test_windowed_admission_and_cancel(export, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "openvino_genai", SimpleNamespace(GenerationConfig=SimpleNamespace)
    )
    monkeypatch.setattr(_openvino_worker, "host_headroom", lambda: 1024**3)
    calls = []

    def generate(ids, cfg):
        calls.append((len(ids), cfg.max_new_tokens))
        yield None
        pytest.fail("A cancelled prompt should perform no further prefill")

    output = io.StringIO()
    worker = Worker(
        SimpleNamespace(generate=generate, chunk_size=2048),
        SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=range(1048320))),
        SimpleNamespace(target=export[0], context=1048576, concurrency=1, width=0, windowed=True),
        output,
        {"text_config": {"hidden_size": 6656}},
    )
    req = dict(
        request_id=1,
        op="generate",
        temperature=0,
        max_new_tokens=256,
        prompt="long",
    )

    def last():
        return json.loads(output.getvalue().splitlines()[-1])

    for media in ("image", "video"):
        worker.command({**req, "prompt_segments": [{media: {}}]})
        assert last()["code"] == "invalid_argument" and "text only" in last()["error"]
    worker.command({**req, "max_new_tokens": 257})
    assert last()["code"] == "context_length_exceeded"
    assert last()["context_overflow"]["prompt_tokens"] == 1048320
    assert not calls
    worker.command(req)
    assert worker.busy()
    worker.drain(1, worker.active[1])
    assert calls == [(1048320, 256)]
    worker.command({**req, "request_id": 2})
    assert last()["code"] == "session_capacity_exhausted"
    worker.command(dict(request_id=3, op="cancel", target_request_id=1))
    worker.drain(1, worker.active[1])
    assert not worker.busy() and last()["cancelled"]
    assert last()["prefilled_prompt_tokens"] == last()["completion_tokens"] == 0
    monkeypatch.setattr(_openvino_worker, "host_headroom", lambda: 550 * 1024**2)
    worker.command(req)
    assert last()["code"] == "invalid_argument" and not worker.busy()


@pytest.mark.parametrize(
    "tokens,ignore,stops,limit,ids,reason",
    [
        ([1, 2, 200008], False, (), 4, [1, 2], "stop"),
        ([1, 200001], True, (), 2, [1, 200001], "length"),
        ([1, 2, 3], False, ("12",), 3, [1, 2], "stop"),
        ([1, 2, 3], False, (), 3, [1, 2, 3], "length"),
    ],
)
def test_windowed_finish(export, tokens, ignore, stops, limit, ids, reason):
    output = io.StringIO()
    worker = Worker(
        None,
        None,
        SimpleNamespace(target=export[0], windowed=True),
        output,
        {"text_config": {"hidden_size": 6656}},
    )
    gen = Generation(
        iter([None, *tokens]),
        SimpleNamespace(step=lambda tokenizer, token: str(token)),
        1.0,
        1048320,
        None,
        ignore,
        limit=limit,
        stops=stops,
    )
    worker.active[1] = gen
    while worker.busy():
        worker.drain(1, gen)
    *messages, done = map(json.loads, output.getvalue().splitlines())
    assert [msg["token"] for msg in messages] == list(map(str, ids))
    assert done["finish_reason"] == reason
    assert done["generated_token_ids"] == ids
    assert done["completion_tokens"] == len(ids)
    assert done["prompt_tokens"] == done["prefilled_prompt_tokens"] == 1048320
    assert done["reused_prompt_tokens"] == 0


def test_windowed_generator_failure_releases_slot(export):
    output = io.StringIO()
    worker = Worker(
        None,
        None,
        SimpleNamespace(target=export[0], windowed=True),
        output,
        {"text_config": {"hidden_size": 6656}},
    )
    gen = Generation(iter(()), None, 1.0, 100, None, limit=2)
    worker.active[1] = gen
    worker.drain(1, gen)
    assert not worker.busy()
    assert json.loads(output.getvalue())["code"] == "generation_failed"
