# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0
# Build with dist/ as the context after compiling the wheel on Ubuntu 26.04.
FROM ubuntu:26.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates libzip5 libvulkan1 mesa-vulkan-drivers python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/muse
ENV PATH="/opt/muse/bin:$PATH" HOME=/data HF_HOME=/data/huggingface
COPY muse_inference-*+intel-py3-none-linux_x86_64.whl /tmp/
RUN pip install --no-cache-dir --only-binary=:all: /tmp/muse_inference-*.whl \
    && rm /tmp/muse_inference-*.whl
USER ubuntu
ENTRYPOINT ["muse-inference"]
