# Optimizing artemis for another model

artemis is tuned for one model, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, on one GPU, the Radeon 860M. Any model that this llama.cpp
version supports still loads and runs: a tuned kernel checks type and shape first, and what does not fit goes to the stock kernel.
So another model is not broken by default, it is only slower than it could be.

This page lists what decides whether a tuned path is used, and what to change so that another model gets it.
Line numbers move, so it names functions and tables. Source paths start in `llama.cpp/`, the checkout that `setup.sh` makes. Short paths:

- `VK` = `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- `SH` = `ggml/src/ggml-vulkan/vulkan-shaders/`
- `GEN` = `SH/vulkan-shaders-gen.cpp`, which compiles the shader variants
- `TYPES` = `ggml/src/ggml-vulkan/ggml-vulkan-types.h`

**Not tested:** no other model has been run on artemis. The author of x5-engine once ran Gemma 4 26B-A4B on x5-engine, speed only:
prompts 8-9% faster than llama.cpp, generation without drafts 1% slower (`x5/benchmarks.md`).

## 1. What another model gets

| Part | Used when | Another model |
|---|---|---|
| Dense kernels, generation (`x5_mv`) | type and K are in the table of section 3, 1-4 tokens | often |
| Dense kernels, prompts (`x5_mm`) | Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, BF16, at least 64 rows and 64 tokens | mostly |
| Expert kernels, generation (`x5_mv` with `MUL_MAT_ID`) | type and K are in the table of section 4, 1-4 tokens | only low-bit IQ types and Q4_K |
| Expert kernels, prompts (`x5_moe`) | same types, more than 32 tokens | only low-bit IQ types and Q4_K |
| Ready graph per batch size of 1-8 tokens | always | yes |
| Compact `rms_norm`, norm and gate fusions | the graph has the pattern | yes |
| Gated delta net scan | state size 128 | Qwen3-Next/3.5 style models, if the size fits |
| Convolution of the delta net (`x5_conv`) | kernel of 4, channels a multiple of 64, same graph pattern | same |
| Hyper-connection mix (`x5_hc_*`) | exactly the shapes of Qwen4-35B-A3B, Q8_0 | no |
| Sparse attention (`x5_fa_rows`, `x5_fa_few`) | exactly 16 heads of 256, 2 K/V heads, q8_0 cache, QSA cell lists | no |
| Block scores (`x5_indexer*`) | see section 6 | rarely |
| Two-pass output head, BF16 routers | architecture is `qwen4exp` | no |
| MTP drafts, `--spec-draft-p-cont` | the GGUF has MTP layers | yes |
| One MTP draft decode per round | single MTP head and M-RoPE | some |

All tuned kernels also need the GPU: `x5_mv` runs on RDNA3 and RDNA4 with 64-wide subgroups, the rest only on RDNA3 with shared memory
(`x5_coopmat` in `VK`).

## 2. First: list the shapes and types of the model

Everything below depends on them. K is the first number of a shape, the rows M the second.

```
cd ~/Projects/artemis/llama.cpp && python3 - MODEL.gguf <<'EOF'
import collections, re, sys
sys.path.insert(0, 'gguf-py')
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
for k, f in r.fields.items():
    if len(f.data) == 1 and not k.startswith(('tokenizer', 'GGUF')):
        print(k, f.contents())
shapes = collections.defaultdict(collections.Counter)
for t in r.tensors:
    shapes[re.sub(r'blk\.\d+\.', 'blk.N.', t.name), tuple(map(int, t.shape))][t.tensor_type.name] += 1
for (name, shape), types in shapes.items():
    print(name, shape, dict(types))
EOF
```

It reads one file, so run it on every part of a split model.

For comparison, Qwen4-35B-A3B: embedding 2048, 256 experts of which 8 are used, expert size 512, 4 hyper-connection streams, 30 delta-net
layers and 11 attention layers (one of them in the MTP block), vocabulary 248320.

Then run the model once with the profiler, and optimize only what is large in its output:

```
GGML_VK_PERF_LOGGER=1 build/bin/llama-server -m MODEL.gguf ... 2> run.log
```

It prints every operation with type, shape, count and time. It runs operations one after the other, so judge a change by the speed without it.

## 3. Dense matrices

### Generation: `X5_MV_CREATE` table in `VK`, shader `SH/x5_mv.comp`

| Type | K covered now |
|---|---|
| BF16, Q2_K | 2048 |
| Q8_0 | 256, 512, 2048 |
| Q4_K, Q5_K, IQ4_XS | 2048, 4096 |
| Q6_K | 4096 |

They take 1 to 8 tokens, 6 or 7 for some types with K = 4096. `ggml_vk_x5_mul_mat_parts()` splits 9 to 16 tokens into two calls (BF16 with up to
512 rows: up to 32 tokens).

The number of rows does not matter. What to change:

- **Same type, K = 256, 512, 1024, 2048 or 4096:** one line in the table. For example, a model with embedding 1024 and Q4_K:
  `X5_MV_CREATE(GGML_TYPE_Q4_K, q4_k, 2, 256, 128, 16, 1, 6)`. The arguments are type, shader name, log2(K / 256), weights per invocation (64 for
  Q8_0, 128 for BF16, 256 for the others), invocations (128 or 256), blocks of rows per workgroup, and the first and last number of tokens.
  K / weights per invocation has to be 2, 4, 8 or 16.
- **IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M as dense type:** the decoder exists. Add the name to the `x5_mv_` list in `GEN` and a line to the table.
  Tried with IQ3_S and K = 2048: correct results, speed not measured.
- **Another type (Q3_K, Q4_0, IQ4_NL, F16, ...):** write a `decode()` in `x5_mv.comp`, following the block layout in `SH/types.glsl`, then as above.
- **K = 8192:** add a cluster size of 32 to `row_add()`, and make `pipeline_x5_mv` in `TYPES` one entry larger. At most 3 tokens, 4 do not fit into the
  64 KB of shared memory.
- **K that is not a power of two (1536, 2560, 3072, 3584, 5120, ...), common in other models:** this needs new code. The sum over a row uses
  `subgroupClusteredAdd`, which only knows powers of two, and the table is indexed by log2(K). The row sum has to go through shared memory, and the
  table and its lookup in `ggml_vk_get_dequantize_mul_mat_vec` have to store K itself. This is the most valuable change for such a model.

Measure 128 against 256 invocations and 1, 8, 16 and 32 blocks for each new entry, the best choice differs by type and K. A block is
invocations / (K / weights per invocation) rows. More blocks copy the vectors to shared memory less often, and the next block loads while one is
computed. Keep an entry only if it beats the stock kernel: IQ4_XS and K = 4096 lost with 128 invocations and won with 256.

### Prompts: `ggml_vk_x5_mm_pipeline()` in `VK`, shader `SH/x5_mm.comp`

This one is general. K has to be a multiple of 256 (Q4_K, Q5_K, IQ4_XS), 512 (Q6_K), 64 (Q8_0) or 32 (BF16).

- **Another type:** a decoder in `x5_mm.comp` (`X5_A_<TYPE>`), its name in the `x5_mm_` list in `GEN`, an `X5_MM_CREATE` line, and a `case` with the K rule.
- **Tile size** (`X5_MM_BM`, `X5_MM_BN`): leave it. 64 x 64 is only as fast as the 64 x 128 used now, and 128 x 64 is slower.

## 4. Experts

Skip this section for a model without experts.

### Generation: `X5_MV_ID_CREATE` table in `VK`, shader `SH/x5_mv.comp`

Covered: IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M and Q4_K, with K = 512, 1024 or 2048.
K is the embedding size for gate and up, and the expert size for down, so both have to fit.

- **Q2_K, Q5_K, Q6_K, IQ4_XS experts:** the decoder exists. Add the name to the `x5_mv_id_` list in `GEN` and an `X5_MV_ID_CREATE(TYPE, name, 1)` line.
  Tried in a copy: the results are correct for all four, but it is not always faster. Time per operation against the stock kernel
  (64 experts, 8 used, random ids, K = 512 and 2048, average of two runs):

  | Type | 1 token | 2-4 tokens | Add it? |
  |---|---|---|---|
  | Q2_K | 27-63% less | 22-67% less | yes |
  | Q6_K | K = 512: 23% less, K = 2048: same | K = 512: 28-36% less, K = 2048: 0-13% less | yes |
  | IQ4_XS | K = 512: 36% less, K = 2048: same | up to 4.7 times as long | only K = 512 with 1 token |
  | Q5_K | K = 512: 10% less, K = 2048: same | up to 1.8 times as long | only K = 512 with 1 token |

  The macro creates every K and every number of tokens. To leave some out, limit its loops, **and** change the lookup in
  `ggml_vk_mul_mat_vec_id_q_f16`: it only checks the entry for 1 token, so a missing entry for 2-4 tokens would crash. This version goes to the
  stock kernel instead (tested, with the slow entries of IQ4_XS and Q5_K left out):

  ```
  // dispatches of 4 tokens, the last one takes the rest
  const uint32_t n_ids = (uint32_t) ids->ne[1];
  x5 = pipelines[(n_ids - 1) % 4] != nullptr && (n_ids <= 4 || pipelines[3] != nullptr) ? pipelines : nullptr;
  ```

  Q4_K, which is in the table, has the same weakness with 2 and 3 tokens (up to 1.8 times as long).
  Qwen4 has it only in one layer, a model with Q4_K experts in every layer should leave those entries out.
- **Q8_0 or BF16 experts:** as above, but the macro assumes 256 weights per invocation (`lanes = 2u << i`). It needs K / 64 or K / 128 there.
- **K = 4096:** a fourth entry in `pipeline_x5_mv_id` (`TYPES`), in the loop of the macro, and in the K check of `ggml_vk_mul_mat_vec_id_q_f16`.
- **K not a power of two:** same work as for the dense matrices.
- The number of experts and how many are used are free. Experts that several tokens share are read once, `find_cols()` compares all used slots
  for that, so check its cost if a model uses many more than 8.

### Prompts: `X5_MOE_CREATE` table in `VK`, shader `SH/x5_moe.comp`

Used by `ggml_vk_x5_moe_pipeline()` for the same 7 types with more than 32 tokens, K a multiple of 512, and rows a multiple of 64
(32 when gate and up run together).

- **Another type:** a `decode16()` and the block constants `BLKW`, `PAIR` and `ODD` in `x5_moe.comp`, the name in the `x5_moe_` list in `GEN`, and an
  `X5_MOE_CREATE` line. `x5_moe.comp` has its own decoders, the ones of `x5_mv.comp` do not help here. They have to give the same F16 values as
  `SH/mul_mm_funcs.glsl`.
- **Gate and up in one pass** needs SwiGLU without swap, and the same type and shape for both. For GeGLU or ReGLU, change the formula at the end of the shader and
  the check in `ggml_vk_can_fuse_x5_moe_glu()`.
- **Tile size:** leave it. 32 tokens for down and 64 for gate/up are the measured best, 64 for down is 40% slower.

## 5. Output head and routers

`load_tensors_x5()` in `src/llama-model.cpp` returns at once unless the architecture is `LLM_ARCH_QWEN4EXP`. It does two things that could help any model
on this GPU, because reading memory limits the generation:

1. **Two-pass output head.** A 2-bit copy of the output matrix ranks the vocabulary, the real matrix scores the best 256 tokens and 768 fixed ones.
   For another architecture:
   - allow it in `load_tensors_x5()`
   - move `build_x5_output()` from `src/models/qwen4exp.cpp` to `src/llama-graph.cpp`, and call it in the model's graph in place of the last
     `build_lora_mm(model.output, cur)`
   - check quality again: `LLAMA_X5_HEAD_K` (256) and `LLAMA_X5_HEAD_FIX` (768) were chosen for this vocabulary. Compare with `LLAMA_X5_HEAD_EXACT=1`
   - the copy is Q2_K, so `x5_mv` needs a Q2_K entry for the embedding size of the model
   - it does nothing when the output matrix is not quantized
2. **Routers as BF16.** F32 routers that hold BF16 values are stored as BF16 again. Works for every architecture that uses `layers[il].ffn_gate_inp`.

`load_prec_x5()`, for precision experiments with `LLAMA_X5_FLOAT` and `LLAMA_X5_ACC32`, has the same architecture check.

## 6. Parts written for the architecture of Qwen4

They matter only if the new model has the same building blocks.

| Building block | Where the shape is fixed | What to change |
|---|---|---|
| Hyper-connections | `ggml_vk_can_fuse_x5_hc_mix()` and `ggml_vk_dsv4_hc_post()`: embedding 2048, 4 streams, low rank 256 + 4, both matrices Q8_0, more than 32 tokens | the checks, the sizes in `x5_hc_norm`, `x5_hc_down`, `x5_hc_gate` and `x5_hc_post.comp` (loops over 2048 values, 4 streams), and a decoder if the matrices are not Q8_0 |
| Sparse attention over cell lists | `ggml_vk_x5_fa_rows_shape()`: heads of 256, 16 query and 2 K/V heads, q8_0 K/V, F16 mask, groups of 8 tokens or 1 | the check and the constants of `x5_fa_rows.comp` and `x5_fa_few.comp`. The graph has to build the lists like `qsa_top_k_rows()` in `qwen4exp.cpp` |
| Block scores of the attention | `ggml_vk_lightning_indexer()`: `x5_indexer_few` needs 4 heads of 128 and 1-4 tokens, `x5_indexer` F32 keys and at least 16 tokens | the check and the constants of the shaders |
| Gated delta net | `ggml_vk_x5_gdn_tile()`: state size 128 | allow the other size and measure `lanes_per_column` again (4 was best, 8 took 1.5 times as long) |
| Convolution of the delta net | `x5-conv-chain.h`: kernel of 4, channels a multiple of 64, SiLU after it | `X5_CONV_TAPS`, and the taps in `x5_conv.comp` |
| Rollback without a second pass after rejected drafts | `rs_replay` in `src/llama-context.cpp`, a list of architectures | add the architecture, its graph has to use `build_conv_state_replay()` and `build_recurrent_attn_replay()` |

Ordinary full attention goes through the stock flash attention kernels. Nothing in artemis speeds it up, so for a model with full attention in every layer
that is probably the largest untouched part at a long context.

## 7. Start options

`~/models/run-qwen4.sh` is written for Qwen4. For another model:

| Option | Qwen4 | Another model |
|---|---|---|
| `-m`, `--alias` | the GGUF, `qwen4` | change, and add the model to `~/.pi/agent/models.json` |
| `--ple`, `-ot per_layer_token_embd=CPU` | per-layer embeddings in RAM | remove, unless the model has them |
| `-c 262144` | cheap here, only 11 of 41 layers keep K/V | full attention needs far more memory per token, start with 32768 |
| `--spec-type draft-mtp` and its options | MTP layers in the GGUF | `none` without MTP layers, or a draft model |
| `--spec-draft-n-max 3 --spec-draft-p-min 0.4 --spec-draft-p-cont 0.9` | measured | measure again, they depend on how often drafts are accepted and on the time per pass |
| `-ub 1024` | speed against memory | measure 512, 1024, 2048 |
| `--cache-type-k/v q8_0` | needed by the attention kernels | keep, unless quality suffers |
| `--temp`, `--top-p`, `--top-k`, `--min-p`, `--reasoning-budget` | values of the Qwen team | values of the model's publisher |
| `LLAMA_X5_CACHE` | cached 2-bit head | unused unless section 5 is done |

The model has to fit into 24 GiB of GPU memory together with its context.

At most 3 drafts: 4 drafts make a batch of 5 tokens, and the tuned kernels take 4. To go further, extend the last dimension of `pipeline_x5_mv` and
`pipeline_x5_mv_id`, the loops of both macros, and the arrays with 4 entries in `x5_mv.comp`.

## 8. Tests and measuring tools

- `tests/test-backend-ops.cpp`: add every new type and shape. The lists to extend are marked by the comments "experts with the few tokens of generation",
  "the x5_moe tile of prompt processing", "the dense matrices of qwen4exp over a few tokens" and "dense matrices of Qwen4-35B-A3B" (timing).
- `tools/server.py`: model path, `--ple`, `-ot` and alias are fixed there, `bench.py` and `stress.py` use it.
- `tools/prof.py`: recognizes the passes of Qwen4 by `VOCAB`, by the delta net and by a Q8_0 matrix with 8192 rows. Change these three.
- `tools/mv.sh`, `moe.sh`: the row and K filters of the microbenchmarks.

## 9. Order of work

1. List shapes and types (section 2), measure the speed as it is, and save logits as reference: `llama-perplexity --kl-divergence-base FILE`.
2. Run the profiler, once for a long prompt and once for generation with drafts, and sort by time.
3. Cheap entries first: table lines for types that already have a decoder (sections 3 and 4).
4. The two-pass head, if the output matrix is a large part of a generation pass (section 5).
5. Then new decoders, or K that is not a power of two, for whatever is still on top.
6. Architecture parts last (section 6). They are the most work.
7. After every step: `test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID`, `llama-perplexity --kl-divergence` against the saved logits, and the speed without the
   profiler. Compare ms per pass and not only tok/s, since rounding changes the text and with it how many drafts are accepted.
8. At the end tune the draft options (section 7) and run `stress.py`.

What to expect: reading memory limits the generation (about 80 GB/s here). A kernel that already reads at that speed does not get faster, and a model that reads more
bytes per token is slower whatever is done. Bytes per token are roughly the active weights, not the file size.

Switches to turn single parts off while searching for an error are in `x5/engine.md`. What was tried without success is in `results.md`.

To keep a change, commit it in `llama.cpp/` and export it as the next patch, see "Changing the code" in the README.
