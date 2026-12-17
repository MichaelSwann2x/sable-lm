#!/usr/bin/env python3
"""Build the training corpus from a public-domain Project Gutenberg text.

Usage:
    python scripts/prepare_corpus.py --out data/corpus.txt --max-chars 2000000
    python scripts/prepare_corpus.py --raw data/gutenberg_raw.txt --out data/corpus.txt

When --raw is given, no download is made. The raw file is not needed after the
clean corpus is written.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

SOURCE_URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"
START_MARKER = "*** START OF THE PROJECT GUTENBERG EBOOK"
END_MARKER = "*** END OF THE PROJECT GUTENBERG EBOOK"


def clean_gutenberg_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start < 0 or end < 0 or end <= start:
        raise ValueError("could not find the Project Gutenberg start and end markers")
    body = text[text.find("\n", start) + 1 : end].strip()
    while "\n\n\n" in body:
        body = body.replace("\n\n\n", "\n\n")
    return body + "\n"


def trim_to_chars(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    if cut <= 0:
        cut = max_chars
    return text[:cut].rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="existing raw Gutenberg text file")
    parser.add_argument("--out", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--max-chars", type=int, default=2_000_000)
    args = parser.parse_args()

    if args.raw is not None:
        raw = args.raw.read_text(encoding="utf-8", errors="replace")
    else:
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            raw = response.read().decode("utf-8", errors="replace")
    cleaned = trim_to_chars(clean_gutenberg_text(raw), args.max_chars)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(cleaned, encoding="utf-8")
    print(f"wrote {len(cleaned):,} characters to {args.out}")


if __name__ == "__main__":
    main()
