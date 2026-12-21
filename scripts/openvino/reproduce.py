#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch exact snapshots, run offline conversion, or compare a local export with the reference."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
EXPORTS = json.loads((HERE / "exports.json").read_text())
IMAGE = "local/muse-glimmer-repro:2026.5.1"
RECIPES = {
    "draft10": ("assistant10", "/assistant10"),
    "draft15": ("assistant15", "/work/assistant"),
    "target15": ("target15", "/work/base"),
}


def run(cmd):
    print("+", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def verify(root, name, files):
    """Check every expected byte. Report all differences without modifying the reference."""
    failures = 0
    total = 0
    for filename, expected in files.items():
        path = root / name / filename
        if not path.is_file():
            print(f"MISSING {name}/{filename}")
            failures += 1
            continue
        size = path.stat().st_size
        total += size
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if size != expected["size"] or digest != expected["sha256"]:
            print(f"MISMATCH {name}/{filename} size={size} sha256={digest}", flush=True)
            failures += 1
    print(
        f"{name} matched {len(files) - failures}/{len(files)} files, read {total:,} bytes",
        flush=True,
    )
    return failures == 0


def fetch(root, name, spec):
    """Run on the host so the converter needs neither network access nor Hugging Face credentials."""
    target = root / name
    missing = [f for f in spec["files"] if not (target / f).is_file()]
    if missing:
        target.mkdir(parents=True, exist_ok=True)
        run(
            [
                "hf",
                "download",
                spec["repo"],
                *missing,
                "--revision",
                spec["revision"],
                "--local-dir",
                str(target),
            ]
        )
    if not verify(root, name, spec["files"]):
        raise SystemExit(
            f"Source verification failed for {name}. Use a fresh data directory."
        )


def convert(root, image, name):
    source_name, source = RECIPES[name]
    location = f"sources/{source_name}"
    if not verify(root, location, SOURCES[location]["files"]):
        raise SystemExit(f"Missing or different source for {name}. Run fetch first.")
    output = root / "exports" / name
    if output.exists() and any(output.iterdir()):
        raise SystemExit(
            f"Refusing to replace existing files under {output}. Use a fresh output directory."
        )
    output.mkdir(parents=True, exist_ok=True)
    destination = f"/work/{name}"
    draft = name.startswith("draft")
    task = "text-generation-with-past" if draft else "image-text-to-text"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--memory=20g",
        "--memory-swap=21g",
        "--cpus=9",
        "--mount",
        f"type=bind,src={(root / location).resolve()},target={source},readonly",
        "--mount",
        f"type=bind,src={output.resolve()},target={destination}",
        image,
        "-m",
        source,
        "--task",
        task,
        "--weight-format",
        "int4",
        "--group-size",
        "64",
        "--ratio",
        "1.0",
    ]
    if draft:
        cmd += ["--all-layers", "--disable-convert-tokenizer"]
    run([*cmd, destination])


def select(version):
    versions = {"1.0": ("10",), "1.5": ("15",), "both": ("10", "15")}[version]
    return [name for name in SOURCES if name.endswith(versions)], [
        name for name in RECIPES if name.endswith(versions)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["build", "fetch", "convert", "verify", "verify-sources"]
    )
    parser.add_argument("--root", type=Path, default=Path("glimmer-data"))
    parser.add_argument("--version", choices=["1.0", "1.5", "both"], default="both")
    parser.add_argument("--image", default=IMAGE, help="Converter image tag or digest")
    parser.add_argument(
        "--only", choices=tuple(RECIPES), help="Limit conversion to one local export"
    )
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    inputs, outputs = select(args.version)
    if args.only:
        if args.action != "convert" or args.only not in outputs:
            parser.error("--only requires convert and a matching --version")
        outputs = [args.only]
    if args.action == "build":
        run(["docker", "build", "-t", args.image, str(HERE)])
        return
    if args.action == "fetch":
        for name in inputs:
            fetch(root, name, SOURCES[name])
        return
    ok = True
    if args.action == "verify-sources":
        for name in inputs:
            ok &= verify(root, name, SOURCES[name]["files"])
    else:
        if args.action == "verify" and "exports/target10" in inputs:
            ok &= verify(root, "exports/target10", SOURCES["exports/target10"]["files"])
        for name in outputs:
            if args.action == "convert":
                convert(root, args.image, name)
            key = "exports/" + name
            ok &= verify(root, key, EXPORTS[key])
    if not ok:
        raise SystemExit(
            "Reference comparison failed. Review every MISSING or MISMATCH entry."
        )


if __name__ == "__main__":
    main()
