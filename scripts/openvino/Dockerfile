# SPDX-License-Identifier: Apache-2.0
FROM python:3.12-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
COPY converter.lock /opt/converter.lock
RUN python -m pip install --disable-pip-version-check --only-binary=:all: --no-cache-dir --no-deps \
        --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu && \
    python -m pip install --disable-pip-version-check --only-binary=:all: --no-cache-dir \
        -r /opt/converter.lock && python -m pip check
ENV HOME=/tmp USER=muse LOGNAME=muse HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2
WORKDIR /work
ENTRYPOINT ["optimum-cli", "export", "openvino"]
