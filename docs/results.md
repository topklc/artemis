# Results and notes

Measurements behind the numbers in the README. Commit names like `9837d63` are from the full llama.cpp fork that artemis was until
2026-12-26, they are not in this repository.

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

A round with 0 to 4 drafts takes about 41, 49, 61, 77 and 123 ms: 4 drafts make a batch of 5 tokens, which the fast kernels do not cover.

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

## Notes
What made the generation kernels faster: every invocation owns a whole block of 256 weights per row and loads it at once, as the last thing
before the barrier; the vectors are in shared memory at half precision; compact code, because small operations mostly wait for instructions.
The chip runs at its power limit (24 W) during generation, with the GPU at about 2.55 of 3.0 GHz.

Benchmark plugged in, or only compare runs made back to back: on battery the same build fell from about 33 to 29.5 tok/s on code within half an hour.
`--spec-type` adds up when given twice, it does not override.
