# Verification Log

Job: sable-lm. Mode: standard.

## Automated tests

Command: `cd sable-lm && OPENBLAS_NUM_THREADS=4 python -m pytest -q`

Observed: 42 tests passed. The run covers the tokenizer, float64 gradient checks, KV-cache equivalence, sampling filters and subnormal positive temperatures, engine admission, staggered mid-batch admission, KV pool limits, cancellation, multi-token streaming stops with a nonzero prefix, checkpoint reload, training, validation bits per byte, the CLI, and HTTP keep-alive, 411 body framing, 405 for other methods, auth, SSE streaming, disconnect cancellation, errors, and concurrent requests.

## Training

Command: `cd sable-lm && OPENBLAS_NUM_THREADS=4 python -m sable train --corpus data/corpus.txt --out checkpoints/sable-shakespeare`

Observed: exit 0. Tokenizer vocabulary 1,024 with 767 merges. Token stream 857,089 tokens. Model 742,528 parameters. 600 steps, 1,228,800 tokens seen, 1.5584 epochs. Training loop 406.542 seconds, 3,022.57 tokens per second. Initial validation loss 6.9487, final validation loss 3.8322, perplexity 46.1627. Validation bytes per token 2.3253, validation bits per byte 2.3776. Checkpoint files: config.json, weights.npz, tokenizer.json, metrics.json, sample.txt.

Source: `checkpoints/sable-shakespeare/metrics.json`, `artifacts/carstair/sable-lm/train.log`.

Note: the validation bits-per-byte field in `metrics.json` was corrected after the audit to use the validation slice's own bytes-per-token ratio. The weights and validation loss did not change.

## Sample

Command: generation with prompt `HAMLET.\n`, `max_tokens=80`, temperature 0.8, top_k 40, top_p 0.95, seed 1338.

Observed with the final sampler: finish_reason length, 80 completion tokens, text matches `checkpoints/sable-shakespeare/sample.txt`.

## Live HTTP smoke test

Command: `OPENBLAS_NUM_THREADS=4 python -m sable serve --checkpoint checkpoints/sable-shakespeare --host 127.0.0.1 --port 8000`, with curl requests.

Final pass on the delivered server code: `/health` returned 200 with model `sable-shakespeare` and context 128. A subnormal-temperature request (`1e-310`, `max_tokens=4`, `seed=5`) returned 200 with text `en\nAnd I`, identical to the greedy request with `temperature=0`. A standard request returned a 40-token completion with usage and timings. A streaming request with `max_tokens=12` ended with `finish_reason=length` and `[DONE]`. `HEAD /health` returned 405 with `Allow: GET, POST`. A chunked request body returned 411 with the JSON error. `/metrics` showed 4 completed requests, 60 generated tokens, 0 active sequences, and 256 free KV blocks. The server process was stopped afterward and port 8000 no longer responded. The automated HTTP suite also covers over-limit 400 and unknown-route 404 responses.

Source: `artifacts/carstair/sable-lm/serve.log` and `artifacts/carstair/sable-lm/smoke_final.txt`.

## Benchmark

Command: `cd sable-lm && OPENBLAS_NUM_THREADS=4 python scripts/benchmark.py --out artifacts/carstair/sable-lm/benchmark.json`

Observed: 16 requests per mode, `max_tokens=48`, max batch 8, block size 16, 256 blocks. Concurrency 1: 1.3611 s, 768 completion tokens, 564.246 tokens/s, average latency 83.926 ms, p95 104.249 ms. Concurrency 8: 0.5053 s, 768 completion tokens, 1,519.878 tokens/s, average latency 244.985 ms, p95 256.353 ms. Throughput ratio 1519.878 / 564.246 = 2.6936. Engine: 32 completed requests, 0 failed, 0 cancelled, max batch observed 8, average batch 1.774 over 866 steps, average time to first token 12.668 ms, KV blocks in use at end 0.

Source: `artifacts/carstair/sable-lm/benchmark.json`.

## Static checks

Command: `python -m compileall -q sable scripts tests` inside `sable-lm`.

Observed: exit 0.

## Hygiene scan

Command: code search across project text files (excluding corpus, checkpoint, and artifacts) for em dashes, banned prose words, TODO/FIXME, placeholder text, AI marks, and tool names.

Observed: 0 matches.

## Audit findings handled

- Tiny positive temperature: `sample_token` subtracts the max logit before dividing, so subnormal positive temperatures yield greedy output without NaN. Per-request sampling errors are caught and fail only that request. Regression tests cover sampling and co-batched engine requests.
- Validation bits per byte: training computes validation bytes per token from the validation slice and reports it in metrics. Regression test checks the formula. The saved metrics file and README carry the corrected value 2.3776.
- HTTP contract: unknown methods route to the JSON 405 handler, including HEAD without a body; missing and chunked request bodies return JSON 411; keep-alive reuse is tested; SSE disconnect cancellation is tested and releases blocks.
- Streaming stop: the test now uses a stop string that spans multiple tokens after a nonzero prefix and checks streamed chunks equal the final truncated text.
- Docs: tokenizer round-trip wording now notes the literal special token exception; corpus rebuild instructions match the script; training defaults in `train_model` match the CLI.

## GitHub publication

Repository: https://github.com/MichaelSwann2x/sable-lm

Observed: public repository, default branch `main`, created on 2026-12-17. Initial commit `3f0c262a7369dc4d1173469fcdd3789e5f1da55a`; remote commit SHA matched local SHA after push. Topics set: continuous-batching, from-scratch, gpt, inference-server, kv-cache, language-model, llm, machine-learning, numpy, python, tokenizer, transformer.

GitHub Actions workflow `ci` run 50015578988 completed with conclusion `success` for the initial commit. Both matrix jobs passed all steps: `test (3.10)` and `test (3.14)`.

The repository includes the full source, tests, scripts, corpus, trained checkpoint, sample, README, license, CI workflow, and the support artifacts in this folder.

## Gaps

- No GPU path exists. All numbers are CPU only.
- Model output is structurally play-like but not fluent prose at this size.
- No prefix sharing or eviction; blocks are reserved for `max_tokens` at admission.
