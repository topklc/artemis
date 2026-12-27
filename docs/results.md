# Results and notes

Measurements behind the numbers in the README. Commit names like `9837d63` are from the full llama.cpp fork that artemis was until
2026-12-26, they are not in this repository.

## Overnight round of 2026-12-26/27
Finished build against the build before it, alternating (`tools/ab.py`, 5 pairs, plugged in, greedy, 65k context, Q8_0 n-gram table):

| | before (`cfae2b0`) | now (`ce73e58`) | change |
|---|---|---|---|
| generation, 6 prompts x 300 tokens, tok/s | 38.5 | 49.4 | +28.3% +- 2.3% |
| time per pass, ms | 58.8 | 45.8 | -22.0% +- 1.4% |
| time per pass after 35k tokens, ms | 62.9 | 49.7 | -20.9% +- 2.7% |
| wait for a follow-up of 8 tokens, ms | 188 | 106 | -44% +- 5% |
| 16 tokens | 374 | 160 | -57% +- 2% |
| 24 tokens | 471 | 216 | -54% +- 1% |
| 36 tokens | 539 | 298 | -45% +- 2% |
| 48 tokens | 422 | 330 | -22% +- 2% |
| prompt reading, 35k tokens, tok/s | 405 | 429 | +5.9% +- 2.6% |

The greedy texts of the two builds differ, because new kernels round differently. See "Accuracy" for what that means.

### What made it faster
Commits of the engine, newest last. Each one was compared in alternating runs with the code before it, passed the stress test and
`test-backend-ops`, and kept the text or the accuracy (below). "Round" is a pass of the model with its drafts.

| commit | change | effect |
|---|---|---|
| f3de601 | expert kernels of generation for 9 to 20 new tokens, the prompt tile from 21 | follow-ups of 16 tokens 407 -> 279 ms, 24: 475 -> 344, 36: 592 -> 380 |
| ef81a36 | the sampler collects only candidates for the top-k | time per pass -2.0% +- 0.9% |
| 60b14c2 | rows of drafted tokens are read from the n-gram table at once | -0.6 ms per round with new text (1%) |
| b0e2a53 | the last 4 tokens of a prompt no longer need their own pass | follow-ups of 12 tokens -15%, 64: -9%, 1,000: -4% |
| 33e893f | own kernels for the hyper-connection mix of 1 to 8 tokens | time per pass -0.7 to -2.2%, follow-ups of 5 to 8 tokens -6 to -14% |
| cdc78ec | the delta net reads its waiting inputs in place | -0.5 ms per pass (1%) |
| 85557fe | more threads for products with one row | -0.05 to -0.10 ms per pass |
| 684d669 | checkpoints reuse memory, 4 threads copy | 22 -> 6 ms per checkpoint, follow-ups of 4 tokens -20%, 24: -11% |
| e174e3f | faster reordering of new graphs | 9.2 -> 5.9 ms per new graph |
| e3c7430 | commands of unchanged graphs are submitted again | time per pass -1.1% +- 0.5% |
| 909432c | independent steps run at the same time | time per pass -1.8% +- 0.5% |
| 48def89 | several blocks of rows per workgroup in `x5_mv.comp` | **tok/s +8.8% +- 2.5%**, follow-ups of 4 to 8 tokens -12 to -17% |
| db46e57 | the draft head ranks only common tokens while the text allows it | **tok/s +5.9% +- 0.7%**, other languages +0.2% +- 0.6% |
| 1db9a72 | dense products and mixes of 9 to 24 tokens in parts | follow-ups of 9 tokens 147 -> 113 ms, 16: 179 -> 160 |
| 562493c | expert kernels of generation up to 28 tokens | follow-ups of 22 tokens 223 -> 205 ms, 28: 244 -> 231 |
| 98b447b | the draft layer computes only what is read | 1,000 new tokens -3.0%, tok/s +0.6% +- 0.4% |
| 3cbaf1c | rows of the n-gram table are read ahead of a prompt | 1,000 tokens of new text -3.1%, of known text -1.4% |
| 4a60c64, d0b533c | no extra submissions and waits in a round | time per pass -0.6% +- 0.25% |
| d1bfdc6 | the sampler reads only the candidates of the output head | -0.11 to -0.15 ms per round (0.3%) |
| 7c37fc6 | top-k from the maxima of blocks | -0.17 +- 0.04 ms per round (0.4%) |
| 08c447f | candidates are scored directly from the quantized rows | -0.35 +- 0.04 ms per round (0.8%) |
| ce73e58 | a thread makes the last copy of a checkpoint | follow-ups of 5 tokens -5.3 ms (7%), 24: -5.5 ms (2.5%) |

### Accuracy
Both builds against batches of 512 tokens of the build before (Q8_0 n-gram table, 10 x 512 tokens):

| tokens per batch | KLD before | KLD now | perplexity before | now | same top token before | now |
|---|---|---|---|---|---|---|
| 4 | 0.0243 +- 0.0013 | 0.0257 +- 0.0018 | 5.622 | 5.620 | 95.0% | 95.3% |
| 16 | 0.0276 +- 0.0022 | 0.0166 +- 0.0011 | 5.578 | 5.589 | 94.1% | 95.1% |
| 512 | 0 | 0 | 5.574 | 5.574 | 100% | 100% |

KLD of the sizes in between, before and after the commit that changed their kernels (6 to 12 x 512 tokens, +- 0.002):

| tokens per batch | before | after |
|---|---|---|
| 8 | 0.0262 | 0.0249 |
| 12 | 0.0198 | 0.0120 |
| 21 | 0.0235 | 0.0177 |
| 24 | 0.0223 | 0.0162 |
| 28 | 0.0194 | 0.0198 |

Each row was measured by itself and is only comparable within itself. The commits not in this table give the same logits, or change them by rounding only.

### How to measure small changes
- The first run of a text is up to 2% slower, it waits for rows of the n-gram table from the disk. Alternate the order.
- CPU times of two servers differ by up to 0.5 ms per round. Changes below 1% need a switch inside one server and the same text, compared
  round by round. A comparison of identical code gave +10 +- 40 us per round (0.08%) that way.
- Times of the profiler (`GGML_VK_PERF_LOGGER=1`) are measured with every step alone. A gain there can vanish in real time, if the step
  runs next to others (see the delta net below).
- Test long prompts with several ubatches too. A bug of the draft layer change only showed there.

## Against the previous version (2026-12-26, plugged in, 256k context, greedy, commit 9837d63)
| | 9837d63 | now |
|---|---|---|
| generation, 8 short prompts x 300 tokens, tok/s | 31.2 | 39.8 |
| time per pass with 0-2 drafts, ms | 68.2 | 53.3 |
| generation after 38k tokens, tok/s | 26.0 | 34.0 |
| time per pass after 38k tokens, ms | 70.4 | 53.2 |
| prompt reading, 38k tokens, tok/s | 353 | 418 |

Compare the time per pass between builds: rounding changes the greedy text, and with it how many drafts are accepted.
Accuracy against 9837d63: 4-token batches KLD 0.0080, PPL 2.775 vs 2.777, same top token 97.6%; 1024-token batches over 8k of
context KLD 0.0024, PPL 2.294 vs 2.293, same top token 99.0%.

### Draft settings
36 answers of 250 tokens each (6 prompts, 6 seeds, temperature 1), interleaved on one server, tok/s:

| n-max / p-min / p-cont | code | prose | reasoning | mean | against 2 / 0.75 / 0 |
|---|---|---|---|---|---|
| 2 / 0.75 / 0 | 43.1 | 31.2 | 36.2 | 36.2 | |
| 2 / 0.6 / 0 | 43.3 | 31.3 | 36.9 | 36.5 | +0.9% +- 0.5% |
| 3 / 0.4 / 0.9 | 43.6 | 32.1 | 37.3 | 37.1 | +2.3% +- 0.5% |

A round with 0 to 4 drafts takes about 41, 49, 61, 77 and 123 ms. 4 drafts made a batch of 5 tokens, which the fast kernels did not cover
then. Now they do, and 4 drafts are still no faster than 3 (tok/s -0.4% +- 1.2%).

## Results of 2026-12-24 (plugged in, same setup as below)
| | code | prose | reasoning |
|---|---|---|---|
| stock f81a5a7, draft 1 | 26.8 | 21.0 | 25.1 |
| r860m f078c6d, draft 2, p-min 0.75, ub 1024 | 36.4 | 26.6 | 32.7 |

Cutoffs with the ready graphs, mean over 6 prompts: draft 2 at 0.6/0.75/0.85: 30.6/30.8/30.4, draft 3 at 0.85: 29.9, draft 1 at 0.6: 30.1.

## Earlier results, before the ready graphs (2026-12-24, 256k context, 2 slots, automatic clocks, temperature 1, 3 seeds x 250 tokens, tok/s)
| | code | prose | reasoning |
|---|---|---|---|
| stock f81a5a7, draft 1 | 27.3 | 21.3 | 25.4 |
| r860m, draft 1 | 33.3 | 26.7 | 28.7 |
| r860m, draft 2, p-min 0.6 | 35.8 | 24.2 | 29.6 |
| r860m, draft 2, p-min 0.75 | 34.7 | 24.4 | 30.7 |

Prompt reading, one long source-file prompt: 240 (stock, ub 2048), 437 (ub 2048, 22.8 GiB GTT), 410 (ub 1024, 20.2 GiB), 363 (ub 512, 18.9 GiB).

Accuracy, 1,536 positions, 4-token batches, against the same build with these changes off: mean KLD 0.0029, same top token 98.7%,
PPL 5.480 vs 5.487. The original kernels differ from themselves by KLD 0.0079 / 96.7% between 1-token and 4-token batches.

## Tried and dropped
- Reading experts shared between tokens once, first version: 31.6 ms vs 24.7 ms of expert time per 4-token pass. `x5_mv.comp` now does it without the loss.
- Separate MTP Q4_K file, Strix Halo fork, newer upstream: no faster. Draft 3 or 4 with a single cutoff: slower on prose, no better on code. Draft 3 pays off since `--spec-draft-p-cont` and the faster passes.
- Adaptive draft length, before the faster kernels: simulated on recorded confidences (`trace.py`, `draftsim.py`), the best rule gave 30.8 tok/s against 30.7 for a plain 0.75 cutoff. Knowing every acceptance in advance would give about 35. A round takes about 39/59/77/100/128 ms with 0-4 drafts, so a guess must be right about half the time to pay off.
- Faster IQ3_S expert kernel: not possible, it waits for memory. A version that reads the same data with almost no math takes 138 us against 145 (3 tokens), about 78 of the 89.6 GB/s the RAM can do. Applying four signs with one XOR was slower (160 us).
- Wave32 for IQ4_XS and for Q8_0 with 256 columns (branch `exp-wave32`): 8-13% faster per kernel at 3 tokens, nothing in the model (78.8 vs 78.6 ms per round).
- Not the cause of slower kernels in the model than in isolation: CPU threads (one busy, `-t` and `--poll` change nothing), large against small matrices, IOMMU (GPU is in passthrough).
- Integer dot product for the 2-bit output head only: head 5.8 -> 3.9 ms at 3 tokens, but only about 1% more passes per second, and it needs a newer glslc than Ubuntu's (shaderc v2026.5 worked). Code is in commit 9b68f9f.
- Integer dot product for all dense matrices (`GGML_VK_X5_MMVQ=1`): 2-7% more passes per second, but KLD 0.030 vs 0.0056 without.
- DFlash2 drafter (`--spec-type draft-dflash2`), draft 2, back to back with MTP on battery: 22.9/16.4/21.8 vs 29.5/20.3/24.8 tok/s. Draft 3 is slower still.
- GPU sampling (`-bs`): +1%, noise. `--spec-draft-sampling probabilistic`: code -4%, reasoning +7%, needs more samples.

- Expert tiles with 64 columns for the down projection (8.5 -> 12.3 ms) or 32 for gate and up (11.5 -> 11.8 ms), 128 columns for the first half of the hyper-connection mix (2.7 -> 9.2 ms) or 64 for the second (3.0 ms).
- Submitting the first part of a graph earlier (8 or 24 nodes), sleeping instead of spinning on the fence: no change.

### Dropped in the overnight round of 2026-12-26/27
Drafts and sampling:
- 4 drafts instead of 3: tok/s -0.4% +- 1.2%, time per pass +5.8%. Looser `--spec-draft-p-cont`, 0.8 and 0.6: +0.4% +- 1.1% and 0.0% +- 1.4%.
- Fewer exactly scored candidates in the draft head: 64: +0.2% +- 0.4%, none: -1.8% tok/s, fewer drafts are accepted.
- Ranking the vocabulary with a low-rank projection of the output matrix: even with rank 1024 the 256 candidates miss 0.14% of the probability.
- The best blocks of all logits for the sampler, found on the GPU: costs as much as the copy that it saves. The candidates of the output head do the job.
- Software prefetch or several streams for the search in the logits on the CPU: no gain.

Kernels:
- Hyper-connection mix with row blocks and early loads like `x5_mv.comp`: 20 variants, 77-98 us against 81. Other tiles for it at 65-150 tokens:
  +10 to +21 ms. Its merged form only above 64 tokens: 5% faster at 40 tokens, but less accurate (KLD 0.0149 -> 0.0199).
- `x5_mv.comp`: unrolled row blocks are 2-7 times slower (code larger than the 32 KB instruction cache), workgroups of 512 for K = 2048 and 1024
  slower, vector stride 64 instead of 65 has bank conflicts (IQ2_XXS and IQ2_XS twice as slow), the grid of the 2-bit types as 2-bit codes is no
  better than as bytes, several rows per invocation are not needed any more.
- Expert kernels of generation at 40 tokens: +15 ms. Dense products in parts at 32 tokens: +25 ms.
- Delta net with a whole state column per invocation: 5.4 -> 6.4 ms per layer. With one workgroup per head and shared loads: 163 -> 99 ms in the
  profile of 1,024 tokens, but nothing in real time (+0.2 +- 11 ms), because it runs next to other steps.

Order of work on the GPU:
- A barrier between gate and up of the experts, narrower barriers, fewer driver calls per pass (-0.3% +- 0.4%), a longer search window alone: no change.
- Hiding the lookup in the n-gram table behind layer 0: at most 0.1 ms per pass.
- Keeping the memory plan across the ubatches of a long prompt: at most 0.2%.

CPU and memory:
- Checkpoints in huge pages: faster in the median, but slower on average (the kernel stalls to make huge pages). In memory pinned for the GPU: does not
  fit, 32 of them take 2.2 GB per slot.
- Main thread only on the fast cores: +0.1% +- 0.5%, Linux does that already.
- Reading rows of the n-gram table ahead with 4 threads in random order: -18 ms per 1,000 tokens instead of -33 to -73 with 8 threads in sorted order.
- What is left of the waits for the n-gram table is the disk, 0.16-0.19 ms per round for the 16 rows of the last drafted token.

## Notes
What made the generation kernels faster: every invocation owns a whole block of 256 weights per row and loads it at once, as the last thing
before the barrier; the vectors are in shared memory at half precision; compact code, because small operations mostly wait for instructions.
The chip runs at its power limit (24 W) during generation, with the GPU at about 2.55 of 3.0 GHz.

Benchmark plugged in, or only compare runs made back to back: on battery the same build fell from about 33 to 29.5 tok/s on code within half an hour.
`--spec-type` adds up when given twice, it does not override.
