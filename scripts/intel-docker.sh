#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

# Keep each version's selected export separate while sharing downloaded files.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-} ${2:-}" in
    "pull 1.0"|"pull 1.5"|"serve 1.0"|"serve 1.5") ;;
    *) echo "Usage: $0 {pull|serve} {1.0|1.5} [additional CLI options]" >&2; exit 2 ;;
esac
action=$1
version=$2
shift 2
mkdir -p build/intel-cache
image=${MUSE_INTEL_IMAGE:-local/muse-inference:intel}
args=(--rm --init --user "$(id -u):$(id -g)" -v "$PWD/build/intel-cache:/data"
      -e "XDG_DATA_HOME=/data/profiles/$version")
if [[ $action == pull ]]; then
    exec docker run "${args[@]}" "$image" pull "$version" "$@"
fi

device=${INTEL_RENDER_DEVICE:-/dev/dri/renderD128}
if [[ ! -c $device ]]; then
    echo "Set INTEL_RENDER_DEVICE to the Intel render node in /dev/dri." >&2
    exit 1
fi
port=${MUSE_PORT:-8000}
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "MUSE_PORT must be an integer from 1 through 65535." >&2
    exit 2
fi
exec docker run "${args[@]}" --name "muse-glimmer-intel-$port" \
    --device "$device" --group-add "$(stat -Lc %g "$device")" \
    -p "127.0.0.1:$port:8000" -e HF_HUB_OFFLINE=1 "$image" \
    serve --host 0.0.0.0 --native-device gpu --concurrency 1 --context 32768 "$@"
