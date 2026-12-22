# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Tag wheels containing an executable as platform-specific, without a Python ABI."""

import json
import os
import platform
import runpy
import shutil
import tomllib
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.command.egg_info import egg_info
from setuptools.command.sdist import sdist
from setuptools.dist import Distribution

root = Path(__file__).resolve().parent
SHARED_DATA = (
    "default_config.toml",
    "models.yaml",
    *(
        str(p.relative_to(root)) for p in sorted((root / "tokenizers").glob("*/*"))
        if p.is_file() and (p.suffix in {".json", ".jinja"} or p.name == "README.md")
    ),
)


class BuildPy(build_py):
    def run(self):
        if not self.editable_mode:
            # Removed modules and native assets must not survive a previous build.
            for name in ("muse_inference", "muse_glimmer"):
                package = Path(self.build_lib) / name
                if package.is_dir():
                    shutil.rmtree(package)
        super().run()
        if not self.editable_mode:
            for name in SHARED_DATA:
                destination = Path(self.build_lib) / "muse_inference" / name
                self.mkpath(str(destination.parent))
                self.copy_file(str(Path(__file__).parent / name), str(destination))

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        for name in SHARED_DATA:
            path = str(Path(self.build_lib) / "muse_inference" / name)
            if path not in outputs:
                outputs.append(path)
        return outputs

    def get_output_mapping(self):
        return {
            **super().get_output_mapping(),
            **{
                str(Path(self.build_lib) / "muse_inference" / name): str(Path(__file__).parent / name)
                for name in SHARED_DATA
            },
        }


class SourceDist(sdist):
    user_options = [*sdist.user_options, ("cuda-stb-dir=", None, "include prepared STB headers for an offline CUDA build")]

    def initialize_options(self):
        super().initialize_options()
        self.cuda_stb_dir = None

    def run(self):
        self.acquisition = runpy.run_path(str(Path(__file__).parent / "packaging/source.py"))
        self.source = self.acquisition["source_checkout"](all_backends=self.cuda_stb_dir is None)
        super().run()

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        destination = Path(base_dir) / "third-party/executorch"
        self.acquisition["copy_sources"](self.source, destination)
        if self.cuda_stb_dir:
            shutil.copytree(self.cuda_stb_dir, destination.parent / "stb")
        # Omit upstream docs and media to keep the source archive small.
        for path in destination.rglob("*"):
            if path.is_file() and (
                "docs" in path.relative_to(destination).parts
                or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".mp4", ".svg", ".pdf"}
            ):
                path.unlink()
        (destination.parent / "executorch-source.json").write_text(
            json.dumps(self.acquisition["source_metadata"]()) + "\n"
        )


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        # Linux native payloads must install into platlib for auditwheel.
        return platform.system() == "Linux" or super().has_ext_modules()


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        if platform.system() == "Linux" and platform.machine() == "x86_64":
            return "py3", "none", "linux_x86_64"
        # pip uses major-only compatibility tags for macOS 11+.
        major = metadata["tool"]["muse-inference"]["macos-deployment-target"].split(".")[0]
        return "py3", "none", f"macosx_{major}_0_arm64"


metadata = tomllib.loads((root / "pyproject.toml").read_text())
version = metadata["project"]["version"]
repository = "https://github.com/meta-models/muse-inference"
source_url = f"{repository}/tree/v{version}"
# Resolve relative README links against the release tag in package metadata.
readme = (root / "README.md").read_text()
readme = readme.replace(
    "(default_config.toml)", f"({repository}/blob/v{version}/default_config.toml)"
)
readme = readme.replace('src="img/', f'src="{repository}/raw/v{version}/img/')
readme = readme.replace("](docs/", f"]({repository}/blob/v{version}/docs/")


class EggInfo(egg_info):
    def finalize_options(self):
        # Native Linux wheels have distinct local versions. Like the
        # build, only Linux reads the backend variable, and the build's environment decides
        # over the tag an sdist saves in its setup.cfg. Source archives stay unlabelled.
        backend = os.environ.get("MUSE_INFERENCE_NATIVE_BACKEND")
        local = platform.system() == "Linux" and "sdist" not in self.distribution.commands
        if local and backend == "intel":
            self.tag_build = "+intel"
        elif local and backend == "rocm":
            self.tag_build = "+" + runpy.run_path(str(root / "packaging/rocm.py"))["LOCAL_VERSION"]
        else:
            self.tag_build = ""
        super().finalize_options()


setup(
    distclass=NativeDistribution,
    cmdclass={"bdist_wheel": PlatformWheel, "build_py": BuildPy, "egg_info": EggInfo, "sdist": SourceDist},
    long_description=readme,
    long_description_content_type="text/markdown",
    project_urls={"Repository": repository, "Source": source_url, "Issues": f"{repository}/issues"},
)
