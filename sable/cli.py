"""Command line interface for training, generation, and serving."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig
from .engine import Engine
from .model import GPT
from .server import create_server
from .tokenizer import BPETokenizer
from .train import train_model


def _engine_blocks_for_single_request(max_seq_len: int, block_size: int = 16) -> int:
    return max(8, math.ceil(max_seq_len / block_size) + 2)


def cmd_train_bpe(args: argparse.Namespace) -> int:
    text = Path(args.corpus).read_text(encoding="utf-8")
    tokenizer = BPETokenizer.train(
        text,
        vocab_size=args.vocab_size,
        sample_chars=args.sample_chars,
        min_frequency=args.min_frequency,
    )
    tokenizer.save(args.out)
    print(
        f"tokenizer saved to {args.out}: vocab={tokenizer.vocab_size} merges={len(tokenizer.merges)}"
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    corpus_path = Path(args.corpus)
    out_dir = Path(args.out)
    text = corpus_path.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = Path(args.tokenizer) if args.tokenizer else out_dir / "tokenizer.json"
    if tokenizer_path.exists() or args.tokenizer:
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer file not found: {tokenizer_path}")
        tokenizer = BPETokenizer.load(tokenizer_path)
        print(f"loaded tokenizer from {tokenizer_path}: vocab={tokenizer.vocab_size}")
    else:
        tokenizer = BPETokenizer.train(
            text,
            vocab_size=args.bpe_vocab_size,
            sample_chars=args.bpe_sample_chars,
        )
        tokenizer.save(tokenizer_path)
        print(
            f"trained tokenizer: vocab={tokenizer.vocab_size} merges={len(tokenizer.merges)} "
            f"saved to {tokenizer_path}"
        )

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
    )
    if args.block_size > config.max_seq_len:
        raise ValueError("block_size must not exceed max_seq_len")
    model = GPT(config, seed=args.seed)
    metrics = train_model(
        model,
        tokenizer,
        text,
        steps=args.steps,
        batch_size=args.batch_size,
        block_size=args.block_size,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        val_fraction=args.val_fraction,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        log_interval=args.log_interval,
        progress=lambda message: print(message, flush=True),
    )
    metrics["training_args"] = {
        "tokenizer": str(tokenizer_path),
        "corpus": str(corpus_path),
        "out": str(out_dir),
    }
    save_checkpoint(
        out_dir,
        model,
        tokenizer,
        metrics=metrics,
        model_name=args.model_name or out_dir.name,
    )
    print(f"checkpoint saved to {out_dir}", flush=True)

    if not args.no_sample:
        loaded_model, loaded_tokenizer, loaded_name = load_checkpoint(out_dir)
        prompt_ids = loaded_tokenizer.encode(args.sample_prompt)
        available = loaded_model.config.max_seq_len - len(prompt_ids)
        if available < 1:
            print("warning: sample prompt fills the context; sample skipped", file=sys.stderr)
        else:
            sample_tokens = min(args.sample_tokens, available)
            block_size = 16
            with Engine(
                loaded_model,
                loaded_tokenizer,
                model_name=loaded_name,
                max_batch_size=1,
                block_size=block_size,
                num_blocks=_engine_blocks_for_single_request(loaded_model.config.max_seq_len, block_size),
                token_budget=max(64, loaded_model.config.max_seq_len),
                seed=args.seed + 1,
            ) as engine:
                result = engine.generate(
                    args.sample_prompt,
                    max_tokens=sample_tokens,
                    temperature=0.8,
                    top_k=40,
                    top_p=0.95,
                    seed=args.seed + 1,
                )
            sample_text = args.sample_prompt + result["choices"][0]["text"]
            (out_dir / "sample.txt").write_text(sample_text + ("" if sample_text.endswith("\n") else "\n"), encoding="utf-8")
            print("--- sample ---", flush=True)
            print(sample_text, flush=True)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    model, tokenizer, model_name = load_checkpoint(args.checkpoint)
    block_size = 16
    with Engine(
        model,
        tokenizer,
        model_name=model_name,
        max_batch_size=1,
        block_size=block_size,
        num_blocks=_engine_blocks_for_single_request(model.config.max_seq_len, block_size),
        token_budget=max(64, model.config.max_seq_len),
        seed=args.seed,
    ) as engine:
        kwargs = dict(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
            stop=args.stop,
        )
        if args.stream:
            req = engine.submit(args.prompt, stream=True, **kwargs)
            last_char = ""
            while True:
                item = req.stream_queue.get()
                if item is None:
                    break
                if "error" in item:
                    print(f"error: {item['error']['message']}", file=sys.stderr)
                    return 1
                piece = item["choices"][0]["text"]
                if piece:
                    sys.stdout.write(piece)
                    sys.stdout.flush()
                    last_char = piece[-1]
            if last_char != "\n":
                sys.stdout.write("\n")
            return 0
        result = engine.generate(args.prompt, **kwargs)
        text = result["choices"][0]["text"]
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        return 0


def cmd_serve(args: argparse.Namespace) -> int:
    model, tokenizer, model_name = load_checkpoint(args.checkpoint)
    api_key = args.api_key or os.environ.get("SABLE_API_KEY") or None
    with Engine(
        model,
        tokenizer,
        model_name=model_name,
        max_batch_size=args.max_batch_size,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        token_budget=args.token_budget,
        seed=args.seed,
    ) as engine:
        try:
            server = create_server(
                engine,
                host=args.host,
                port=args.port,
                api_key=api_key,
                max_body_bytes=args.max_body_bytes,
            )
        except OSError as exc:
            print(f"error: could not bind {args.host}:{args.port}: {exc}", file=sys.stderr)
            return 1
        if args.host not in ("127.0.0.1", "localhost", "::1") and not api_key:
            print(
                "warning: serving beyond localhost without an API key; set SABLE_API_KEY or --api-key",
                file=sys.stderr,
            )
        print(
            f"Sable serving {model_name} at http://{args.host}:{server.server_port} "
            f"(context={model.config.max_seq_len}, max_batch={args.max_batch_size}, "
            f"kv_tokens={args.num_blocks * args.block_size})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sable",
        description="Train a small GPT-style model and serve it with batching and a paged KV cache.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bpe = sub.add_parser("train-bpe", help="train a byte-level BPE tokenizer")
    p_bpe.add_argument("--corpus", required=True)
    p_bpe.add_argument("--out", required=True)
    p_bpe.add_argument("--vocab-size", type=int, default=1024)
    p_bpe.add_argument("--sample-chars", type=int, default=300_000)
    p_bpe.add_argument("--min-frequency", type=int, default=2)
    p_bpe.set_defaults(func=cmd_train_bpe)

    p_train = sub.add_parser("train", help="train a model and write a checkpoint")
    p_train.add_argument("--corpus", required=True)
    p_train.add_argument("--out", default="checkpoints/sable-shakespeare")
    p_train.add_argument("--tokenizer", default=None, help="existing tokenizer.json; trained if omitted")
    p_train.add_argument("--bpe-vocab-size", type=int, default=1024)
    p_train.add_argument("--bpe-sample-chars", type=int, default=300_000)
    p_train.add_argument("--steps", type=int, default=600)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--block-size", type=int, default=128)
    p_train.add_argument("--max-seq-len", type=int, default=128)
    p_train.add_argument("--d-model", type=int, default=128)
    p_train.add_argument("--n-layers", type=int, default=3)
    p_train.add_argument("--n-heads", type=int, default=4)
    p_train.add_argument("--dropout", type=float, default=0.05)
    p_train.add_argument("--lr", type=float, default=3e-3)
    p_train.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_train.add_argument("--warmup-steps", type=int, default=60)
    p_train.add_argument("--weight-decay", type=float, default=0.05)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--val-fraction", type=float, default=0.08)
    p_train.add_argument("--eval-interval", type=int, default=60)
    p_train.add_argument("--eval-batches", type=int, default=8)
    p_train.add_argument("--log-interval", type=int, default=20)
    p_train.add_argument("--seed", type=int, default=1337)
    p_train.add_argument("--model-name", default=None)
    p_train.add_argument("--sample-prompt", default="HAMLET.\n")
    p_train.add_argument("--sample-tokens", type=int, default=80)
    p_train.add_argument("--no-sample", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_gen = sub.add_parser("generate", help="generate text from a checkpoint")
    p_gen.add_argument("--checkpoint", default="checkpoints/sable-shakespeare")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-tokens", type=int, default=64)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=0)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--seed", type=int, default=7)
    p_gen.add_argument("--stop", action="append", default=None)
    p_gen.add_argument("--stream", action="store_true")
    p_gen.set_defaults(func=cmd_generate)

    p_serve = sub.add_parser("serve", help="serve completions over HTTP")
    p_serve.add_argument("--checkpoint", default="checkpoints/sable-shakespeare")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--max-batch-size", type=int, default=8)
    p_serve.add_argument("--block-size", type=int, default=16)
    p_serve.add_argument("--num-blocks", type=int, default=256)
    p_serve.add_argument("--token-budget", type=int, default=512)
    p_serve.add_argument("--api-key", default=None)
    p_serve.add_argument("--seed", type=int, default=1337)
    p_serve.add_argument("--max-body-bytes", type=int, default=1_048_576)
    p_serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ValueError, FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
