#!/bin/bash
# [BIN=build-dir] mv.sh LABEL [ROWS] [type-regex]: microseconds per dispatch of the model's dense matrices at 1-4 tokens
# ROWS goes to GGML_VK_X5_ROWS, for example q8_0:1,q5_K:2
set -o pipefail
here=$(dirname "$(realpath "$0")")
[ -n "$2" ] && export GGML_VK_X5_ROWS="$2"
params="type_a=(${3:-q5_K|q4_K|iq4_xs|q8_0|q2_K}),type_b=f32,m=(12288|2048|8192|260|248320|512|256),n=[1234],k=(2048|4096|256|8192),bs=\[1,1\]"
timeout 100 "${BIN:-$here/../llama.cpp/build}/bin/test-backend-ops" perf -b Vulkan0 -o MUL_MAT -p "$params" 2>&1 | python3 "$here/optable.py" "$1" 4
