# Task Plan

- Job ID: sable-lm
- Mode: standard
- Started: 2026-12-17
- Ship target: `sable-lm/` local project, no push until the CEO asks
- State: COMPLETED

## CEO brief

- Outcome: a small GPT-style language model trained from scratch, plus a serving engine with continuous batching and a paged KV cache, with code, tests, measured results, and a README.
- Constraints: pure Python plus NumPy, CPU only, no copied code or branding, keep the work in a new local project folder.
- Done test: tests pass, model trains on a real public-domain corpus, checkpoint reloads, HTTP server starts and serves completions, streaming works, batching forms batches above one, README numbers match measured output.

## Shared contract

- Package: `sable`.
- Model config: `vocab_size`, `d_model`, `n_layers`, `n_heads`, `max_seq_len`, `dropout`.
- Checkpoint files: `config.json`, `weights.npz`, `tokenizer.json`, `metrics.json`.
- Model API: `GPT.forward_inference(tokens, past_kv, past_lens, valid_mask, return_cache)` and `GPT.forward_train(tokens, rng)` plus `GPT.backward(dlogits, cache)`.
- Engine: continuous batching with a block-paged KV pool, block size 16, reserved blocks per request.
- HTTP: `GET /health`, `GET /v1/models`, `POST /v1/completions`, `GET /metrics`, SSE when `"stream": true`.
- Default bind: `127.0.0.1:8000`.

## Tickets

| Ticket | Owner | Wave | Files owned | Done check | Status |
|---|---|---|---|---|---|
| T-1 | Command | 1 | core modules and their tests | unit tests and gradient check pass | DONE |
| T-2 | Command | 1 | checkpoint, train, engine, server, CLI, their tests | engine, server, and CLI tests pass | DONE |
| T-3 | Command | 2 | `data/`, `scripts/`, `checkpoints/sable-shakespeare/` | corpus built, model trained, sample generated, benchmark recorded | DONE |
| T-4 | Command | 2 | `tests/`, `README.md`, `LICENSE`, `evidence.md` | all tests pass and docs match measured output | DONE |
| T-5 | Command | 3 | final fix set | verification gate and single audit handled | DONE |

## Open questions and blockers

- None. Reading picked from the attached list: the "best pair for hiring" path, built as one original stack.
- Push to GitHub and CV linking need CEO approval and were not done.

## Verification log

- `OPENBLAS_NUM_THREADS=4 python -m pytest -q` -> 42 passed on the final tree.
- `OPENBLAS_NUM_THREADS=4 python -m sable train --corpus data/corpus.txt --out checkpoints/sable-shakespeare` -> exit 0; val loss 6.9487 -> 3.8322; perplexity 46.16; validation bytes per token 2.3253; validation bits per byte 2.3776; 1.56 epochs; 406.5 s.
- `OPENBLAS_NUM_THREADS=4 python scripts/benchmark.py` -> 32/32 completed; concurrency 1 564.2 tokens/s, concurrency 8 1,519.9 tokens/s (2.69x); max batch 8; all KV blocks free at end.
- Live server on `127.0.0.1:8000` (final code) -> health 200, tiny temperature 1e-310 200 and matched greedy output, completion 200, streaming finished with `[DONE]`, HEAD 405, chunked body 411, metrics 4 completed requests and 256 free blocks; port closed after stop. Automated HTTP tests cover 400 and 404 errors.
- Sample regenerated with the documented settings and final sampler -> finish_reason length, 80 completion tokens, matches `sample.txt`.
- `python -m compileall -q sable scripts tests` -> exit 0.
- Hygiene scan -> 0 matches.
- Single independent audit -> findings fixed: tiny-temperature sampling stability and per-request error isolation, validation bits-per-byte ratio, HTTP 405 method fallback, 411 framing, keep-alive, SSE disconnect cancellation test, multi-token streaming stop test, tokenizer and corpus README edge-case wording.
- `artifacts/carstair/sable-lm/ledger.json` -> 7 supported claims, 0 open.

## Gaps

- No GPU path; CPU only.
- Model prose is structurally play-like but not fluent at this size.
- No prefix sharing or eviction; blocks are reserved for `max_tokens` at admission.
- No GitHub remote, push, or CV link; that needs CEO approval.

## CEO report

- Result: Sable is a working NumPy GPT training stack and HTTP inference server with a trained 742,528-parameter Shakespeare checkpoint, measured training results, a live benchmark, 42 passing tests, and a README.
- Proof: see Verification log and `artifacts/carstair/sable-lm/evidence.md`.
- Gaps: CPU only; small model quality; no GPU kernels or prefix cache sharing; no push.
- Decision: none required for local use. Say if you want a public repo, a push, or a larger model run.
- Artifacts: `sable-lm/`, `checkpoints/sable-shakespeare/`, `README.md`, `artifacts/carstair/sable-lm/`.
