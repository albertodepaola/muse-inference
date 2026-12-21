# SPDX-License-Identifier: Apache-2.0
"""The optional Intel runtime is not needed to test the Muse/OpenVINO boundary."""

import io
import json
import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest
from muse_inference import _openvino, download, glimmer, runtime
from muse_inference._openvino_ir import stage_ir
from muse_inference._openvino_worker import (
    Worker,
    image_positions,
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
            {"model_type": "muse_glimmer", "text_config": {"max_position_embeddings": 1048576}}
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
        ("glimmer_1_0", 65536, "muse-glimmer-30B"),
    ],
)
def test_cli_uses_catalog_profile(export, monkeypatch, version, limit, name):
    target, _ = export
    (target / "config.json").write_text(
        json.dumps(
            {"model_type": "muse_glimmer", "text_config": {"max_position_embeddings": limit}}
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
def test_glimmer_15_cache_is_opt_in_for_repeated_images(export, monkeypatch, capsys, use_draft):
    target, draft = export
    model = target / OPENVINO_MODEL
    monkeypatch.setattr(_openvino, "find_spec", lambda name: True)
    assistant = str(draft) if use_draft else None
    for options in ({}, {"prefix_cache_entries": 0}):
        settings = _openvino.settings_for_export(model, options, assistant)
        assert settings.dflash == use_draft and settings.prefix_cache_entries == 0
        assert "--prefix-cache" not in _openvino.worker_command(model, settings)
    assert not capsys.readouterr().err
    cached = _openvino.settings_for_export(model, {"prefix_cache_entries": 8}, assistant)
    assert "--prefix-cache" in _openvino.worker_command(model, cached)
    assert "--prefix-cache-entries 0" in capsys.readouterr().err


def test_width_and_pairing(export, monkeypatch):
    target, draft = export
    model = target / OPENVINO_MODEL
    settings = _openvino.settings_for_export(model, {}, str(draft))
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
    plain = _openvino.settings_for_export(model, values, str(draft))
    assert not plain.dflash and not plain.dflash_draft
    assert "--draft" not in _openvino.worker_command(model, plain)
    assert "--prefix-cache" not in _openvino.worker_command(model, plain)
    for width in (0, 4):
        configured = _openvino.settings_for_export(model, {"dflash_n_draft": width}, str(draft))
        assert configured.dflash_n_draft == (width or 15)
    with pytest.raises(ValueError, match="width"):
        _openvino.settings_for_export(model, {"dflash_n_draft": 16}, str(draft))
    with pytest.raises(ValueError, match="requires"):
        _openvino.settings_for_export(model, {"dflash": True}, None)
    (draft / "config.json").write_text('{"architectures":["MuseGlimmerAssistantModel"]}')
    with pytest.raises(ValueError, match="matching"):
        _openvino.settings_for_export(model, {}, str(draft))


def test_images_and_history():
    tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens: "<|eom|>" if ids == [200007] else ""
    )
    request = {"prompt_segments": [{"text": "a"}, {"ids": [200007]}, {"text": "b"}]}
    assert render(request, tokenizer) == ("<|begin_of_text|>a<|eom|>b", [])
    vision = {"max_image_tokens": 4096, "merge_size": 2, "patch_size": 14}
    assert image_positions(224, 224, vision) == 66
    assert image_positions(224, 112, vision) == 34
    assert image_positions(4096, 4096, vision) == 4098
    with pytest.raises(ValueError, match="aspect"):
        image_positions(1, 1000000, vision)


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


@pytest.mark.parametrize("draft,budget", [(None, 2048), ("assistant", 256)])
def test_scheduler_keeps_concurrency_and_target_only_image_budget(draft, budget):
    backend = SimpleNamespace(SchedulerConfig=lambda: SimpleNamespace(max_num_batched_tokens=256))
    args = SimpleNamespace(concurrency=4, prefix_cache=False, draft=draft)
    config = scheduler_config(backend, args)
    assert config.max_num_seqs == 4
    assert config.max_num_batched_tokens == budget
    assert not config.enable_prefix_caching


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
