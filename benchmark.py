"""Measure greedy CPU text generation on pinned GPT-2 and DistilGPT2 checkpoints."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import transformers

from main import generate_tokens, prepare_generation

MODELS = {
    "openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "distilbert/distilgpt2": "2290a62682d06624634c1f46a6ad5be0f47f38aa",
}
PROMPT = "The archive contained"
BUDGET = 24


def measure(name, revision, cache_dir, repeats, online):
    options = {"revision": revision, "cache_dir": cache_dir, "max_new_tokens": BUDGET}
    first_load = None
    if online:
        start = perf_counter()
        first = prepare_generation(PROMPT, name, **options)
        first_load = perf_counter() - start
        del first
    start = perf_counter()
    tokenizer, inputs, budget, model = prepare_generation(PROMPT, name, **options, local_files_only=True)
    cached_load = perf_counter() - start
    generate_tokens(tokenizer, inputs, budget, model)
    rates = []
    for _ in range(repeats):
        start = perf_counter()
        tokens = generate_tokens(tokenizer, inputs, budget, model)
        rates.append(len(tokens) / (perf_counter() - start))
    return {
        "model": name, "revision": revision, "parameter_count": model.num_parameters(),
        "first_load_including_download_s": round(first_load, 3) if first_load is not None else None,
        "cached_load_s": round(cached_load, 3), "new_tokens": len(tokens),
        "median_tokens_per_second": round(median(rates), 2),
        "completion": tokenizer.decode(tokens, skip_special_tokens=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--cache-dir", type=Path, help="Use a populated cache and measure offline")
    cache.add_argument("--fresh-download", action="store_true", help="Measure a first load using an empty cache")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("Use positive thread and repeat counts")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    try:
        with TemporaryDirectory() as temporary:
            cache_dir = Path(temporary) if args.fresh_download else args.cache_dir
            rows = [measure(name, revision, cache_dir, args.repeats, args.fresh_download)
                    for name, revision in MODELS.items()]
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "prompt": PROMPT, "max_new_tokens": BUDGET, "cpu_threads": args.threads,
        "repeats": args.repeats, "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__, "models": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
