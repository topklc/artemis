#!/bin/bash
# [BIN=build-dir] moe.sh LABEL [type-regex]: microseconds per expert op at generation size, 1-3 tokens
set -o pipefail
here=$(dirname "$(realpath "$0")")
params="type_a=(${2:-iq3_s}),type_b=f32,n_mats=256,n_used=8,b=0,m=(512|2048),n=[123],"
timeout 100 "${BIN:-$here/../llama.cpp/build}/bin/test-backend-ops" perf -b Vulkan0 -o MUL_MAT_ID -p "$params" 2>&1 | python3 "$here/optable.py" "$1" 3
