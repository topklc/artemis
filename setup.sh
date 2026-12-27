#!/bin/bash
# Gets llama.cpp at the pinned commit, applies the patches and builds it.
#   setup.sh             first time: download, patch, build
#   setup.sh --no-build  download and patch only
# Result: llama.cpp/ (branch artemis) and llama.cpp/build/bin/llama-server
set -euo pipefail
BASE=7de1119facdc7d8184594929e9182774beaf16c4
here=$(dirname "$(realpath "$0")")
src=$here/llama.cpp

if [ -e "$src" ]; then
  echo "$src already exists. To build it again: ninja -C $src/build" >&2
  echo "To start over, move it away first." >&2
  exit 1
fi

git init -q "$src"
cd "$src"
git remote add origin https://github.com/ggml-org/llama.cpp
git fetch -q --depth 1 origin "$BASE"   # only this commit, not the whole history
git checkout -q -b artemis FETCH_HEAD
git tag base
git -c user.name=artemis -c user.email=artemis@localhost am -q --whitespace=nowarn "$here"/patches/*.patch
n=$(git rev-list --count base..HEAD)
git tag x5-engine "HEAD~$((n - 21))"   # the first 21 patches are x5-engine
echo "$n patches applied"
[ "${1:-}" = --no-build ] && exit

cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF
ninja -C build llama-server llama-perplexity test-backend-ops
