#!/bin/bash
# Recreate the environment (Apple Silicon macOS). Everything stays inside the project.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.tools/uv-cache}"
D=.tools/uv-0.14.0
if [ ! -x $D/uv ]; then
  mkdir -p $D
  curl -sSfL -o $D/uv.tar.gz https://github.com/astral-sh/uv/releases/download/0.14.0/uv-aarch64-apple-darwin.tar.gz
  echo "9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1  $D/uv.tar.gz" | shasum -a 256 -c
  tar -xzf $D/uv.tar.gz -C $D --strip-components 1
fi
$D/uv python install --no-bin 3.12.16
[ -d .venv ] || $D/uv venv --python 3.12.16 .venv
$D/uv pip sync --python .venv/bin/python --require-hashes requirements.lock
