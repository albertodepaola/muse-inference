# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

from . import __version__
from .config import Settings, backend_overrides, load_defaults, load_settings
from .resources import OPENVINO_MODEL, resource_path

CLIENTS = ("muse", "pi", "omp", "hermes", "opencode", "open-webui")
#: Settings a running server does not advertise: script mode reuses one only when none is set.
UNADVERTISED_SETTINGS = frozenset({
    "tokenizer", "kv_storage", "helion_kernels", "helion_attention", "device_optimized_linears", "native_device",
    "native_dflash_on_cpu", "dflash_draft", "native_dflash_stats", "native_dflash_max_verify_rows",
    "native_cpu_threads", "native_kv_storage", "native_vision_ptn", "default_max_tokens", "openvino_windowed",
})


def selection_needs_its_own_server() -> bool:
    """Whether the pulled selection serves with a .ptn companion that a running server cannot confirm."""
    from .catalog import DFLASH_DRAFTS
    from .download import default_model

    try:
        pulled = default_model()
    except ValueError:
        return False
    if pulled is None or pulled.path.suffix != ".ptn":
        return False
    drafts = bool(pulled.dflash_draft) or any(name in DFLASH_DRAFTS for name in pulled.files or ())
    return drafts or pulled.vision is not None


def tokenizer_folder(value: str) -> str:
    folder = resource_path(str(Path(value).expanduser()))
    if not (folder / "tokenizer.json").is_file():
        raise argparse.ArgumentTypeError(f"Expected a tokenizer folder containing tokenizer.json: {folder}")
    return str(folder)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="muse-inference", description="Run Meta’s Muse models locally",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Quickstart:
  muse-inference pull glimmer
  muse-inference serve

Run muse-inference pull --help or muse-inference serve --help for options.""",
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command")
    command = commands.add_parser(
        "pull", help="Download or select a model", allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Select the model for the next serve. Complete downloads are reused offline.\n"
        "Glimmer 1.5 uses NVFP4 on SM120 and INT4 on SM80 through SM119. On SM121 or newer,\n"
        "pass --variant cuda-int4-text. ROCm uses native INT4 with vision and DFlash2.\n"
        "A running server keeps its current model until restarted.",
        epilog="""Examples:
  muse-inference pull --list
  muse-inference pull glimmer
  muse-inference pull 1.0
  muse-inference pull glimmer --variant <folder-name>
  muse-inference pull glimmer --force
  muse-inference pull --remove
  muse-inference pull glimmer --variant <folder-name> --remove""",
    )
    command.add_argument(
        "model_name", nargs="?", help="Model name or family alias from --list (e.g. glimmer or glimmer_1_5)"
    )
    command.add_argument(
        "--variant",
        help="Checkpoint folder name. Downloads default to the model's preferred variant.",
    )
    actions = command.add_mutually_exclusive_group()
    actions.add_argument(
        "--force", action="store_true", help="Re-download the model even if it is cached"
    )
    actions.add_argument(
        "--list", action="store_true",
        help="List models, download status, and local artifact locations",
    )
    actions.add_argument(
        "--remove", action="store_true",
        help="Delete the specified download or the current selection. Use --variant to disambiguate cached CUDA exports.",
    )
    # Help must remain usable even when the serving defaults need repair.
    try:
        defaults = load_defaults()
    except (OSError, ValueError):
        defaults = {}

    def default_value(name: str) -> str:
        field = Settings.model_fields.get(name)
        fallback = field.default if field is not None and not field.is_required() else "unavailable"
        return str(defaults.get(name, fallback)).replace("%", "%%")

    dflash = defaults.get("dflash")
    dflash_mode = "on" if dflash is True else "off" if dflash is False else "unavailable"
    cpu_dflash = Settings.model_fields["native_dflash_on_cpu"].default
    cpu_dflash_mode = "on" if cpu_dflash is True else "off" if cpu_dflash is False else "unavailable"
    command = commands.add_parser(
        "serve", help="Start the local server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Serve the selected model, or a local model supplied with --model.\n"
        "Scripts can reuse a running muse-inference server when neither the model nor the tokenizer is explicitly selected. A server started for a script\n"
        "or client stops when it exits. Stop a standalone server with Ctrl+C.",
        epilog="""Examples:
  muse-inference serve
  muse-inference serve opencode
  muse-inference serve foo.py
  muse-inference serve --port 8001 foo.py -- --count 3
  muse-inference serve --model /path/to/model.pte --no-dflash
  muse-inference serve --config ./config.toml --port 8001

Shown defaults come from default_config.toml. CLI flags override --config settings;
both override the selected model's defaults. Temperature and max_tokens are set
by the client on each request.""",
    )
    command.add_argument("--config", type=Path, help="TOML overrides; read only when explicitly supplied")
    command.add_argument("--model", help="Local Glimmer OpenVINO IR directory, .pte or .ptn file, or a directory holding one (with one of each, this build's format); "
        "otherwise use the selected model")
    command.add_argument(
        "--tokenizer", type=tokenizer_folder, metavar="DIR",
        help=f"Absolute or bundled tokenizer folder (default for --model: {default_value('tokenizer')})",
    )
    targets = command.add_mutually_exclusive_group()
    targets.add_argument("target", nargs="?", help="Client name or path to a Python script")
    targets.add_argument(
        "--launch",
        choices=CLIENTS,
        help="Launch a client using the local server",
    )
    command.add_argument("--host", help=f"Listening address (default: {default_value('host')})")
    command.add_argument("--port", type=int, help=f"Listening port (default: {default_value('port')})")
    command.add_argument("--context", type=int, help=f"Tokens per conversation (default: selected model's context, otherwise {default_value('context')})")
    command.add_argument(
        "--default-max-tokens",
        type=int,
        help="Reply limit for requests that set no max_tokens, lowered to the room left in the context; "
        f"0 turns it off (default: {default_value('default_max_tokens')})",
    )
    command.add_argument("--concurrency", type=int, help=f"Concurrent sessions; higher values use more memory (default: {default_value('concurrency')})")
    command.add_argument("--prefix-cache-entries", type=int, help=f"Cached prompt prefixes; 0 disables caching (default: {default_value('prefix_cache_entries')})")
    command.add_argument(
        "--prefix-checkpoint-prompt-end",
        choices=["initial", "every"],
        help=f"Cache the first prompt per session or every turn (default: {default_value('prefix_checkpoint_prompt_end')}; requires prefix caching)",
    )
    command.add_argument(
        "--dflash", action=argparse.BooleanOptionalAction, default=None,
        help=f"Speculative decoding; requires a matching model (default: selected model's mode, otherwise {dflash_mode} "
        "for a .pte; a .ptn uses it when a draft is set or found next to the model)",
    )
    command.add_argument("--dflash-n-draft", type=int, help=f"Draft tokens per step; 0 uses the model's maximum (default: {default_value('dflash_n_draft')})")
    command.add_argument(
        "--kv-storage",
        choices=["fp32", "q4_gs32_zpf16", "q4_1"],
        help="KV storage of the full-attention layers; q4_gs32_zpf16 keeps them in 4 bits (default: the worker's, unquantized on Mac)",
    )
    command.add_argument(
        "--helion-kernels", action=argparse.BooleanOptionalAction, default=None,
        help="CUDA: run all exported Helion prefill kernels (attention and any int4 x int8 GEMMs) "
        f"on a matching GPU (default: {default_value('helion_kernels')})",
    )
    command.add_argument(
        "--helion-attention", action=argparse.BooleanOptionalAction, default=None,
        help="Mac only: run the built-in Helion attention kernels for Apple M-series chips (on by default)",
    )
    command.add_argument(
        "--device-optimized-linears", action=argparse.BooleanOptionalAction, default=None,
        help=f"Mac: run the Helion linear kernels a model was exported with (default: {default_value('device_optimized_linears')})",
    )
    command.add_argument(
        "--openvino-windowed", action=argparse.BooleanOptionalAction, default=None,
        help="Experimental Glimmer 1.5 text-only OpenVINO prefill with bounded sliding caches "
        "(one client, no prefix reuse or drafting)",
    )
    command.add_argument(
        "--native-device",
        choices=["auto", "gpu", "cpu"],
        help=f"Device for .ptn models (default: {default_value('native_device')})",
    )
    command.add_argument(
        "--native-cpu-threads", type=int, metavar="N",
        help=f"CPU threads for .ptn models; 0 uses half the available CPUs on the CPU and keeps the engine's default "
        f"on a GPU (default: {default_value('native_cpu_threads')})",
    )
    command.add_argument(
        "--native-kv-storage",
        choices=["fp16", "q4_1"],
        help="KV cache of .ptn models: fp16 is unquantized (F16 on a GPU); q4_1 packs the full-attention "
        f"layers in Q4_1 and needs a launcher that supports it (default: {default_value('native_kv_storage')})",
    )
    command.add_argument("--native-vision-ptn", metavar="PATH", help="Vision package for image prompts to a .ptn model, exported from the same model")
    command.add_argument(
        "--native-dflash-on-cpu", action=argparse.BooleanOptionalAction, default=None,
        help=f"DFlash for .ptn models on the CPU, where it can be slower (default: {cpu_dflash_mode})",
    )
    command.add_argument(
        "--native-dflash-max-verify-rows", type=int, metavar="ROWS",
        help="Rows each DFlash step verifies across sessions; 0: no limit (.ptn models; default: the worker's)",
    )
    command.add_argument(
        "--native-dflash-stats", action=argparse.BooleanOptionalAction, default=None,
        help="Log each DFlash generation's draft acceptance to the server log (.ptn models; diagnostic)",
    )
    command.add_argument(
        "--dflash-draft",
        metavar="PATH",
        help="DFlash or DFlash2 assistant directory for OpenVINO or draft .ptn for a .ptn model; turns DFlash on unless --no-dflash "
        "(default: dflash.ptn or dflash2.ptn next to the model)",
    )
    return root


def ptn_dflash(model: Path, settings: Settings, values: dict, args: argparse.Namespace, pulled) -> bool:
    """DFlash for a .ptn model: --dflash or --no-dflash, else a --dflash-draft, else [backends.native] dflash from
    --config, else the pulled selection's, else the default, which uses DFlash only with a draft to use."""
    from .glimmer import dflash_draft

    if args.dflash is not None:
        dflash = args.dflash
    elif args.dflash_draft:
        dflash = True
    elif "native_dflash" in values:
        dflash = values["native_dflash"]
    elif pulled is not None:
        dflash = pulled.dflash
    else:
        dflash = settings.native_dflash and dflash_draft(model, settings) is not None
    if not dflash and (args.dflash_draft or values.get("dflash_draft")):
        print("A DFlash draft is set, but DFlash is off; serving without it.", file=sys.stderr)
    return dflash


def main(argv: list[str] | None = None) -> int:
    root = parser()
    argv = sys.argv[1:] if argv is None else argv
    script_args = []
    if argv[:1] == ["serve"] and "--" in argv:
        separator = argv.index("--")
        script_args = argv[separator + 1:]
        argv = argv[:separator]
    args = root.parse_args(argv)
    if args.command is None:
        root.print_help()
        return 0
    if args.command == "pull":
        if args.list and args.variant is not None:
            root.error("--variant cannot be used with --list")
        if args.remove and args.variant is not None and args.model_name is None:
            root.error("--variant requires a model name")
        if not (args.list or args.remove) and args.model_name is None:
            root.error("a model name is required; use pull --list to see available models")
    script = None
    if args.command == "serve":
        target = args.target or args.launch
        if target and target not in CLIENTS:
            script = Path(target)
            if script.suffix != ".py" or not script.is_file():
                root.error(f"Expected a client name or an existing .py script, got {target!r}")
        if script_args and script is None:
            root.error("Arguments after -- require a Python script target")
    try:
        if args.command == "pull":
            from .download import list_models, pull, remove_model
            from .terminal import print_path

            if args.list:
                list_models(args.model_name)
                return 0
            if args.remove:
                model = remove_model(args.model_name, args.variant)
                if model is not None:
                    print(f"Removed artifact: {model.name}")
                    print_path(model)
                return 0
            model = pull(args.model_name, args.variant, force=args.force)
            print(f"Selected artifact: {model.name}")
            print_path(model)
            print("Run muse-inference serve to start serving.")
            return 0

        from .runtime import check_platform, resolve_model, serve

        values, ir_values = backend_overrides(args.config) if args.config else ({}, {})
        flags = {
            key: value for key, value in vars(args).items()
            if key in Settings.model_fields and value is not None
        }
        values.update(flags)
        settings = load_settings(values)
        if script is not None:
            from .launch import launch_script, reusable_server

            # A running server advertises a model ID, not which tokenizer, KV storage or
            # Helion settings it serves with, so a request for any of them starts its own.
            if (
                settings.model is None
                and not values.keys() & UNADVERTISED_SETTINGS
                and not selection_needs_its_own_server()
                and reusable_server(settings, expected_id=values.get("model_id"))
            ):
                return launch_script(None, settings, script, script_args)
        check_platform()
        pulled = None
        if settings.model:
            model = Path(settings.model)
        else:
            from .download import default_model, export_file

            pulled = default_model()
            model = pulled.path if pulled else None
            if pulled:
                # A pulled export's files and digests describe the download, not the server.
                defaults = pulled.model_dump(exclude={"path", "files", "sha256"}, exclude_none=True)
                from .catalog import DFLASH_DRAFTS

                drafts = [name for name in pulled.files or () if name in DFLASH_DRAFTS]
                if not defaults.get("dflash_draft") and len(drafts) == 1:
                    # Serve the draft the pull fetched, not another one beside it.
                    defaults["dflash_draft"] = drafts[0]
                # Resolve companions relative to the snapshot, preserving the model's symlink.
                for name, setting in (("dflash_draft", "dflash_draft"), ("vision", "native_vision_ptn")):
                    if defaults.get(name):
                        defaults[setting] = str(export_file(pulled.path.parent, defaults.pop(name)))
                settings = load_settings(values, model_defaults=defaults)
        if model is None:
            from .download import missing_model_hint

            raise ValueError(missing_model_hint())
        model = resolve_model(model)
        if model.suffix == ".pte" and platform.system() == "Linux" and "helion_attention" in values:
            raise ValueError(
                "helion_attention is Mac-only. On CUDA use [backends.cuda] helion_kernels "
                "or serve --helion-kernels / --no-helion-kernels."
            )
        if settings.openvino_windowed and model.name != OPENVINO_MODEL:
            raise ValueError("--openvino-windowed requires a Glimmer 1.5 OpenVINO export")
        if model.name == OPENVINO_MODEL:
            from ._openvino import settings_for_export

            ir_values.update(flags)
            if args.dflash_draft and args.dflash is None:
                ir_values["dflash"] = True
            settings = settings_for_export(model, ir_values)
        elif model.suffix == ".ptn":
            settings = settings.model_copy(update={"dflash": ptn_dflash(model, settings, values, args, pulled)})
        elif settings.dflash_draft and not args.dflash_draft:
            # The [backends.native] table is for .ptn models; a .pte carries its own DFlash program.
            settings = settings.model_copy(update={"dflash_draft": None})
        print(f"Model: {model.absolute()}", file=sys.stderr, flush=True)
        print(
            f"Config: {settings.model_dump_json(exclude={'model'}, indent=2)}",
            file=sys.stderr,
            flush=True,
        )
        if script is not None:
            return launch_script(model, settings, script, script_args)
        if target == "open-webui":
            from .webui import launch_open_webui

            return launch_open_webui(model, settings)
        if target:
            from .launch import launch_agent

            return launch_agent(model, settings, target)
        serve(model, settings)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, ImportError) as error:
        print(f"muse-inference: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
