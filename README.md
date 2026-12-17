# Sable

[![tests](https://github.com/MichaelSwann2x/sable-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/MichaelSwann2x/sable-lm/actions/workflows/ci.yml)

A small GPT-style language model trained from scratch in NumPy, plus an HTTP inference server with continuous batching and a block-paged KV cache.

No training framework, no autograd library, and no GPU are needed. The model, backward pass, optimizer, tokenizer, scheduler, and server are in this repository.

## Results

These numbers come from the included checkpoint and a live HTTP benchmark on a 12-core AMD64 CPU with `OPENBLAS_NUM_THREADS=4`.

| Item | Value |
| --- | --- |
| Corpus | 1,999,983 characters (2,022,800 UTF-8 bytes) from public-domain Shakespeare |
| Tokenizer | Byte-level BPE, vocabulary 1,024, 767 merges |
| Token stream | 857,089 tokens, 2.3601 bytes per token |
| Split | 788,522 train tokens, 68,567 validation tokens (8%) |
| Model | 742,528 parameters, 128 width, 3 layers, 4 heads, 128 context, dropout 0.05 |
| Training | 600 steps, batch 16, block 128, 1,228,800 tokens seen (1.56 epochs) |
| Training time | 406.5 seconds (about 0.68 seconds per step, 3,023 tokens per second) |
| Validation loss | 6.9487 at step 0, 3.8322 at step 600 |
| Validation perplexity | 46.16 |
| Validation bytes per token | 2.3253 |
| Validation bits per byte | 2.3776 |
| Final train loss | 3.9127 (mean of the last 20 steps) |

Validation bits per byte uses the validation slice's own 2.3253 bytes per token, not the full-corpus ratio.

### Serving benchmark

The benchmark used 16 requests per mode, `max_tokens=48`, greedy decoding, `max_batch_size=8`, block size 16, and 256 KV blocks. Both modes ran against the same live HTTP server.

| Concurrency | Wall time | Completion tokens | Throughput | Avg latency | p95 latency |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.3611 s | 768 | 564.2 tokens/s | 83.9 ms | 104.2 ms |
| 8 | 0.5053 s | 768 | 1,519.9 tokens/s | 245.0 ms | 256.4 ms |

Concurrency 8 gives 2.69 times the completion throughput of concurrency 1. The cost is higher per-request latency because eight requests share the CPU. The engine observed batch sizes up to 8, an average batch size of 1.774 over 866 scheduler steps, an average time to first token of 12.7 ms, and 32 completed requests out of 32. All KV blocks were free at the end of the run.

These are single-machine CPU measurements. Exact timings will vary by hardware and load. Run `scripts/benchmark.py` to measure your machine.

### Generated sample

Prompt: `HAMLET.\n`. Decoding: 80 tokens, temperature 0.8, top-k 40, top-p 0.95, seed 1338.

```text
HAMLET.
Was, I am in his peelses,
The Near the sickeralt. This was,
As you knownal, if they have not been.

 Enter At.

SCENE II.

Enter Ca, Suy and NDius.

Yorphnother.

CINC
```

The model learns play layout, speaker labels, line breaks, and common words. Word choice and spelling remain rough at this size. See [Limits](#limits) for the scope of the checkpoint.

## How it works

```mermaid
flowchart LR
  subgraph Train["Training path"]
    C[Text corpus] --> BPE[Byte-level BPE tokenizer]
    BPE --> T[Token stream]
    T --> G[Decoder-only transformer]
    G --> CK[Checkpoint: config, weights, tokenizer, metrics]
  end
  subgraph Serve["Serving path"]
    R[HTTP request] --> H[HTTP server]
    H --> Q[Scheduler: batch slots, token budget, KV block reservation]
    Q --> P[Paged KV cache pool]
    Q --> F[Model forward pass: batched, left padded]
    P --> F
    F --> S[Sampler and stop checks]
    S --> H
    H --> O[JSON response or SSE stream]
    H --> M[/metrics/]
  end
  CK --> F
```

### Tokenizer

`BPETokenizer` splits text into word-like chunks with a small regex, encodes each chunk as UTF-8 bytes, and learns byte-pair merges over the chunk vocabulary. Token ids 0 to 255 are single bytes, id 256 is `<|endoftext|>`, and merged tokens start at id 257. Decoding joins the byte expansion of each token, so UTF-8 text that does not contain the literal special token round-trips exactly. The literal `<|endoftext|>` string encodes to the EOS id and is not emitted by `decode`. The trained tokenizer is stored in `tokenizer.json` with its merge list.

### Model and training

`GPT` is a decoder-only transformer:

- Token embedding plus a learned position embedding for each position from 0 to 127.
- Pre-norm blocks with causal multi-head self-attention and a GELU feed-forward network (4x width).
- Tied input embedding and output projection.
- Residual and embedding dropout during training.
- Manual forward and backward passes in `sable/model.py`, with float64 finite-difference gradient checks in the test suite.

Training uses next-token cross entropy, AdamW with decoupled weight decay (excluding the tied embedding), global gradient norm clipping, 60 warmup steps, and cosine decay to 10% of the peak learning rate. Random contiguous windows of 128 tokens feed each batch. The last 8% of the token stream is held out for validation; validation uses fixed batches and runs without dropout.

One `train` command trains the BPE tokenizer if needed, trains the model, saves the checkpoint, reloads it, and writes `sample.txt`.

### Serving engine

The engine in `sable/engine.py` runs a single scheduler thread over a fixed pool of KV blocks. A KV cache stores the attention keys and values for tokens already processed, so each decode step reads one new token instead of the whole prefix.

- **Paged KV cache.** Memory is split into 256 blocks of 16 token slots by default (4,096 slots). Each block holds keys and values for every layer and head. A request gets a block table, and token position `p` maps to block table entry `p // block_size`, offset `p % block_size`. With the default checkpoint, the key and value arrays use about 12 MiB.
- **Reservation at admission.** A request reserves `ceil((prompt_tokens + max_tokens) / block_size)` blocks before it starts. This prevents mid-generation eviction and keeps the scheduler simple. Long `max_tokens` values use more blocks and reduce how many requests fit at once.
- **Continuous batching.** The scheduler admits queued requests while batch slots, the per-step token budget, and free KV blocks permit. New requests are added as soon as a batch slot opens, not only after the whole batch finishes.
- **Mixed prefill and decode.** In one forward pass, new requests process their full prompts while active requests process one token. Inputs are left-padded to the longest row, and an attention mask ignores padding and future positions. The model returns keys and values only for the new tokens; the engine writes them into the request's blocks.
- **Dense view for attention.** Before each step, cached blocks are gathered into a dense padded array for the model's attention math. The block table is the storage layout; the NumPy attention uses a per-step dense view. There is no custom paged-attention kernel.
- **Sampling.** Temperature 0 selects the most likely token. Otherwise the sampler applies temperature, optional top-k, and optional top-p filters, using a per-request RNG seeded from the request or the engine.
- **Stopping.** Generation stops at `max_tokens`, at the end-of-text token, or at the earliest stop string. Stop strings can span tokens. In streaming mode the engine holds back a short suffix until the text cannot be part of a stop string, so stop text is not sent to the client.
- **Cancellation.** Cancelled requests release their blocks on the next scheduler step. This includes disconnecting streaming clients.

When a request finishes or is cancelled, its blocks return to the pool. `/metrics` exposes batch sizes, queue depth, token counts, latency, and KV block usage.

### HTTP server

`sable/server.py` uses Python's standard library HTTP server. It supports JSON responses, server-sent events for streaming, request size limits, strict field validation, and an optional bearer API key.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness check. No API key needed. |
| GET | `/v1/models` | Lists the served model. |
| POST | `/v1/completions` | Text completion, JSON or SSE stream. |
| GET | `/metrics` | Engine, scheduler, latency, and KV pool counters. |

#### Completion request

Send `Content-Type: application/json` and a `Content-Length` body (maximum 1 MiB by default).

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `prompt` | string | required | Must tokenize to at least one token. Prompt arrays are rejected. |
| `model` | string | served model | If given, it must match the served model name. |
| `max_tokens` | integer | 64 | At least 1. `prompt_tokens + max_tokens` must not exceed 128. |
| `temperature` | number | 1.0 | From 0 to 2. 0 means greedy decoding. |
| `top_k` | integer | 0 | 0 turns top-k off. |
| `top_p` | number | 1.0 | Greater than 0 and at most 1. 1.0 turns top-p off. |
| `seed` | integer or null | null | 0 to 2^63 - 1. Seeds the per-request RNG so repeated runs with the same settings are reproducible. |
| `stop` | string or array of strings | empty | Up to 8 non-empty strings. Returned text excludes the stop string. |
| `stream` | boolean | false | When true, the response is a `text/event-stream`. |

Unknown fields, unsupported fields, and invalid values return a 400 error. Only one choice (`n=1`) is supported.

Non-streaming response:

```json
{
  "id": "cmpl-c568e89384524a69af658b2a",
  "object": "text_completion",
  "created": 1797494513,
  "model": "sable-shakespeare",
  "choices": [
    {
      "text": "en in this,\nIncome to genixting condon a king,\nBut,\nAnd heelted to the King.\n\nAMN",
      "index": 0,
      "logprobs": null,
      "finish_reason": "length"
    }
  ],
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 40,
    "total_tokens": 54
  },
  "timings": {
    "queue_ms": 0.153,
    "time_to_first_token_ms": 7.039,
    "total_ms": 100.84,
    "tokens_per_second": 397.27
  }
}
```

`finish_reason` is `length` or `stop`. `completion_tokens` counts sampled tokens, including an end-of-text token or the token that completes a stop string.

Streaming responses send one `data: {json}\n\n` event per chunk. Each chunk has the same envelope, with `choices[0].text` as the text delta and `finish_reason` set to null until the final chunk. The stream ends with `data: [DONE]\n\n`. If a failure happens after streaming starts, the server sends an error object as an event and then closes the stream.

Errors use this shape:

```json
{"error": {"message": "prompt tokens (2) + max_tokens (999) exceed the context length of 128", "type": "invalid_request_error", "code": 400}}
```

Status codes: 400 for validation errors, 401 for a missing or wrong API key, 404 for unknown routes or models, 405 for other HTTP methods, 411 for missing `Content-Length` or chunked bodies, 413 for a body over the limit, 415 for a wrong content type, 500 for internal failures, 503 when the engine is stopped, and 504 for generation timeouts.

If `SABLE_API_KEY` is set or `--api-key` is passed, `/v1/*` and `/metrics` require `Authorization: Bearer <key>`. `/health` stays open. The default bind is `127.0.0.1` and there is no TLS. Use a reverse proxy with TLS if you expose the server beyond localhost.

## Quick start

Requirements: Python 3.10 or newer and NumPy. From `sable-lm/`, the commands below work directly with `python -m sable`. Optional editable install:

```bash
python -m pip install -e .
```

Run the tests:

```bash
OPENBLAS_NUM_THREADS=4 python -m pytest -q
```

GitHub Actions runs the same suite on Python 3.10 and 3.14 for every push and pull request. See `.github/workflows/ci.yml`.

Generate text from the included checkpoint:

```bash
python -m sable generate --checkpoint checkpoints/sable-shakespeare \
  --prompt "HAMLET.
To be, or not to be" \
  --max-tokens 60 --temperature 0.8 --top-k 40 --top-p 0.95 --seed 7
```

Add `--stream` to print tokens as they arrive. Add `--stop "..."` to stop on a string.

Start the server:

```bash
OPENBLAS_NUM_THREADS=4 python -m sable serve --checkpoint checkpoints/sable-shakespeare --port 8000
```

Call it from another terminal:

```bash
curl -sS http://127.0.0.1:8000/health

curl -sS http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"sable-shakespeare","prompt":"HAMLET.\nTo be, or not to be","max_tokens":40,"temperature":0.8,"top_k":40,"top_p":0.95,"seed":7}'

curl -sS -N http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"HAMLET.\nTo be, or not to be","max_tokens":12,"temperature":0,"seed":7,"stream":true}'

curl -sS http://127.0.0.1:8000/metrics
```

Useful server flags: `--host`, `--port`, `--max-batch-size`, `--block-size`, `--num-blocks`, `--token-budget`, `--api-key`, `--max-body-bytes`.

### Retrain from scratch

The corpus in `data/corpus.txt` comes from Project Gutenberg eBook #100, *The Complete Works of William Shakespeare* (public domain in the United States). The build script strips the Project Gutenberg header and footer, normalizes line endings, collapses blank lines, and keeps the first 2,000,000 characters, cut at a line boundary. See `data/README.md`.

```bash
# Optional: rebuild data/corpus.txt from the public source (needs network)
python scripts/prepare_corpus.py --out data/corpus.txt --max-chars 2000000

# Train the tokenizer, model, metrics, and sample (about 7 minutes on the test machine)
OPENBLAS_NUM_THREADS=4 python -m sable train --corpus data/corpus.txt --out checkpoints/sable-shakespeare
```

The `train` command defaults match the measured run: BPE vocabulary 1,024, 600 steps, batch 16, block 128, width 128, 3 layers, 4 heads, context 128, dropout 0.05, peak learning rate 0.003, 60 warmup steps, cosine decay to 10%, weight decay 0.05, gradient clip 1.0, and 8% validation split. Use `python -m sable train --help` for all flags.

Tips:

- Set `OPENBLAS_NUM_THREADS=4` for this model size. On the 12-core test machine, four threads were about 1.5 times faster than the default thread count because the matrices are small.
- If you change `--bpe-vocab-size`, delete `checkpoints/sable-shakespeare/tokenizer.json` or pass a different `--out` directory. An existing tokenizer file is reused.
- The checkpoint directory contains `config.json`, `weights.npz`, `tokenizer.json`, `metrics.json`, and `sample.txt`.

Run the benchmark against a saved checkpoint:

```bash
OPENBLAS_NUM_THREADS=4 python scripts/benchmark.py --out artifacts/carstair/sable-lm/benchmark.json
```

## Verification

What was run on the delivered tree:

- `OPENBLAS_NUM_THREADS=4 python -m pytest -q`: 42 tests passed. The suite covers tokenizer round-trip and serialization, float64 gradient checks across every parameter family, cached inference against full-sequence logits, stepwise KV-cache equivalence, sampling filters and subnormal positive temperatures, request validation, continuous batching with a maximum batch of 4, staggered mid-batch admission, KV-pool exhaustion and block reuse, active and queued cancellation, multi-token streaming stops with a nonzero prefix, checkpoint reload, training, validation bits per byte, the CLI, and the HTTP server including keep-alive reuse, 411 body framing, 405 for other methods, auth, SSE streaming, disconnect cancellation, and error codes.
- Training command above: exit 0, checkpoint saved, validation loss 3.8322, validation bits per byte 2.3776, sample written.
- Live server on `127.0.0.1:8000` with the included checkpoint: `/health` returned 200, a subnormal-temperature request (`1e-310`) returned 200 and matched greedy output, `/v1/completions` returned a 40-token completion, a 12-token streaming request sent chunk events and `[DONE]`, `HEAD /health` returned 405, a chunked request body returned 411, and `/metrics` showed 4 completed requests and 256 free KV blocks.
- `scripts/benchmark.py`: results in the table above; 32 of 32 requests completed and all KV blocks were free after the run.
- GitHub Actions CI: the `ci` workflow passed on Python 3.10 and 3.14 (run 50015578988, initial commit `3f0c262`).

## Project layout

```text
sable-lm/
  sable/
    config.py        model configuration and validation
    tokenizer.py     byte-level BPE tokenizer
    model.py         transformer forward, inference cache, backward pass, loss
    train.py         AdamW, learning-rate schedule, training loop, evaluation
    checkpoint.py    save and load checkpoints
    sampling.py      greedy, temperature, top-k, top-p sampling
    engine.py        scheduler, paged KV pool, continuous batching, streaming
    server.py        standard-library HTTP server and SSE
    cli.py           train-bpe, train, generate, serve commands
  scripts/
    prepare_corpus.py  build data/corpus.txt from the public source
    benchmark.py       live HTTP benchmark
  tests/             pytest suite
  data/corpus.txt    training corpus (public-domain text)
  checkpoints/sable-shakespeare/
  artifacts/carstair/sable-lm/  plan, training log, benchmark, evidence ledger
```

## Limits

- **Model quality.** The checkpoint has 742,528 parameters and trained for 1.56 epochs on 2 million characters. It produces play-like formatting and some real words, but meaning and spelling are often wrong. This is a working systems project, not a chat assistant.
- **CPU NumPy implementation.** Attention materializes a dense per-step view of cached blocks. There is no fused GPU kernel, CUDA backend, weight quantization, or tensor parallelism.
- **No prefix sharing or eviction.** Each request owns its blocks, and blocks are reserved for `max_tokens` up front. Two requests with the same prompt do not share KV blocks. A very large `max_tokens` reduces concurrency.
- **Single process, single engine thread.** The HTTP server uses threads, but model steps run on one engine thread. There is no multi-worker model replication or distributed serving.
- **API scope.** The server supports one completion per request (`n=1`), string prompts only, no logprobs, no chat template, and no prompt arrays. Unknown fields return 400 instead of being ignored.
- **Context window.** The learned position table and validation limit are 128 tokens. Requests longer than that are rejected with a message that states the token counts.
- **Security defaults.** The server binds to localhost by default, has no TLS, and uses an optional shared bearer key. It is not designed to face the public internet directly.
- **Training reproducibility.** CPU math libraries and thread counts can change low-order floating-point results. Seeds and data order are fixed.

## Data and license

Code is released under the MIT License. See `LICENSE`.

The training text is derived from Project Gutenberg eBook #100, *The Complete Works of William Shakespeare*, which is public domain in the United States. The Project Gutenberg header, footer, and license block are not included in `data/corpus.txt`. The source URL and rebuild command are in `data/README.md`.
