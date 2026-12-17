# Corpus

`corpus.txt` is the first 2,000,000 characters of the cleaned text from
Project Gutenberg eBook #100, *The Complete Works of William Shakespeare*
(public domain in the United States). The Project Gutenberg header, footer,
and license block are removed. The text is normalized to LF line endings and
trimmed at a line boundary.

Source: https://www.gutenberg.org/cache/epub/100/pg100.txt

Rebuild it from the public source (needs network access):

```bash
python scripts/prepare_corpus.py --out data/corpus.txt --max-chars 2000000
```

If you already downloaded the raw Gutenberg text to `data/gutenberg_raw.txt`,
you can avoid the download step:

```bash
python scripts/prepare_corpus.py --raw data/gutenberg_raw.txt --out data/corpus.txt --max-chars 2000000
```

The raw file is not kept in the project. Remove it after use if you download it.
