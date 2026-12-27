# artemis

llama.cpp for **Qwen4-35B-A3B** (GSQ-RCO IQ3_XXS, with MTP drafts) on an **AMD Radeon 860M** (RDNA3, 8 CUs) with Vulkan.
It generates 81% faster than llama.cpp with default options and 60% faster than with tuned options.

This repository holds only the changes: 27 patches on top of llama.cpp `7de1119` (2026-12-10). The first 21 are
[x5-engine](https://github.com/rrenz80/x5-engine) by rrenz80, made for the Radeon 890M and included unmodified. The names with `x5` in the
code and the switches come from there. The last 6 are artemis.

## Speed
Qwen4-35B-A3B on the Radeon 860M, tok/s, 2026-12-26, plugged in:

| | llama.cpp, default options | llama.cpp, tuned options | artemis |
|---|---|---|---|
| code | 20.1 | 24.9 | 41.7 |
| prose | 19.9 | 20.2 | 31.4 |
| reasoning | 20.0 | 23.0 | 37.0 |
| **all six answers** | **20.1** | **22.7** | **36.4** |
| reading a 4,745-token prompt | 187 | 225 | 409 |

artemis is 81% faster than llama.cpp with default options and 60% faster than with tuned options, and reads prompts 2.2 and 1.8 times as fast.

Six prompts, two of each kind, 220 tokens per answer, one run each, temperature 1, so single numbers can be off by a few percent.
llama.cpp is unmodified commit f81a5a7 (2026-12-19).
- Default options: no drafts, 32k context, and only the options that the model needs to load (`--ple`, `-ot per_layer_token_embd=CPU`, `--no-host`).
- Tuned options: 1 MTP draft, `-ub 2048`, q8_0 K/V, 256k context.
- artemis: the options of `~/models/run-qwen4.sh`, see "Run".

## Build
Needs Linux, git, cmake, ninja, a C++17 compiler, the Vulkan headers and loader, and `glslc`.

```
git clone https://github.com/topklc/Artemis artemis
cd artemis && ./setup.sh
```
`setup.sh` downloads llama.cpp at the pinned commit into `llama.cpp/`, applies the patches and builds. By hand it is:
```
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout -b artemis 7de1119
git am ../patches/*.patch
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF
ninja -C build llama-server llama-perplexity test-backend-ops
```

## Run
The server is `llama.cpp/build/bin/llama-server`, with the usual llama.cpp options and API. The options used here:
```
LLAMA_X5_CACHE=CACHE_DIR llama.cpp/build/bin/llama-server -m MODEL.gguf --ple PLE.gguf \
  -ot per_layer_token_embd=CPU -ngl 99 --no-host -lm mmap \
  -c 262144 -np 2 --kv-unified --jinja -fa on --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.4 --spec-draft-p-cont 0.9 \
  -b 2048 -ub 1024 -cram 4096 -ctxcp 16 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```
`LLAMA_X5_CACHE` is a folder for the 2-bit copy of the output head (161 MB, made on the first start).
Stop the server before rebuilding.

## What artemis changes on top of x5-engine (patches 22-27)
- `x5_mv.comp`: matrix-vector products for generation, 1 to 4 tokens at a time. It replaces the expert kernels of x5-engine and runs the experts (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, Q4_K) and the dense matrices (BF16, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ4_XS). An expert that several tokens of a batch use is read once. `GGML_VK_DISABLE_X5_MOE=1` turns the experts off, `GGML_VK_DISABLE_X5_MV=1` the dense matrices.
- `x5_indexer.comp`, `x5_indexer_few.comp`: the block scores of the QSA layers. `GGML_VK_DISABLE_X5_INDEXER=1` turns them off.
- `x5_fa_few.comp`: attention over the cell lists for a few tokens, and the lists of `x5_top_k_rows.comp` say which tokens see a cell, so `x5_fa_rows.comp` needs no mask.
- `x5_conv.comp` also runs for a few tokens, and replays the stored columns of the state in the same pass.
- The scale of the expert results is folded into the down projection for small batches too, and `rms_norm.comp` has compact code (56 KB of unrolled code did not fit the 32 KB instruction cache).
- The K/V types of the draft context follow the ones of the target (`-ctk`, `-ctv`) unless `-ctkd`, `-ctvd` are given.
- `--spec-draft-p-cont P`: MTP drafts another token only while the probabilities of the drafted ones multiply to at least P. A drafted token costs little to verify, but the next one takes a draft pass, so `--spec-draft-p-min` can be lower than this.
- More rows per workgroup in `mul_mat_vec` for Q8_0, Q4_K, Q5_K, BF16 (4) and Q2_K (8). `GGML_VK_X5_ROWS="q8_0:1,q5_K:2"` overrides.
- A ready graph and scheduler per small batch size (`src/llama-context.cpp`). With one scheduler, every change of the draft length rebuilt the graph, 3-7 ms per round. Same text, 6-12% faster with a cutoff. `LLAMA_SMALL_GRAPHS=0` turns it off.
- Test and timing cases for these shapes in `tests/test-backend-ops.cpp`. No engine effect.

Known weakness: the Q4_K expert kernel takes up to 1.8 times as long as the stock one with 2 or 3 tokens. This model has Q4_K experts in one layer only,
`docs/new-model.md` (section 4) shows how to leave such entries out.

## Changing the code
Commit in `llama.cpp/`, then write the patches of artemis again (`setup.sh` tags the commits `base` and `x5-engine`):
```
git -C llama.cpp format-patch -N --zero-commit --no-signature --full-index --start-number 22 -o ../patches x5-engine..HEAD
```

## Layout
```
setup.sh   download, patch, build
patches/   0001-0021 x5-engine, 0022-0027 artemis
docs/      results.md     measurements, draft settings, what was tried and dropped
           new-model.md   what to change to run another model at full speed
           x5/            the notes of x5-engine, engine.md lists the switches
tools/     benchmarks and tests
```
Tools: `tools/bench.py` (paired server benchmark), `prof.py` (GPU time per operation), `mv.sh` (dense matrix microbenchmark), `moe.sh` (expert microbenchmark), `trace.py` and `draftsim.py` (draft confidences recorded with `X5_TRACE_SPEC=file`, cutoff simulation), `stress.py SERVER_BINARY` (parallel, cancelled, tool and long requests, exits with 1 when a check fails). `server.py` holds the server options that `bench.py` and `stress.py` share, `optable.py` the table that `mv.sh` and `moe.sh` print.

## Contributors
- Toprak Kilic ([@topklc](https://github.com/topklc))
- Claude (Anthropic), through Claude Code

Built on [x5-engine](https://github.com/rrenz80/x5-engine) by rrenz80 and [llama.cpp](https://github.com/ggml-org/llama.cpp) by its authors.

## License
MIT, like both of them: see `LICENSE` and `docs/x5/NOTICE`. The model is not included and has its own license.
