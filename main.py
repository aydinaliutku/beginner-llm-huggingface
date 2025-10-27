#!/usr/bin/env python3
"""
Simple text generation script using Hugging Face transformers.

This script loads a text‑generation pipeline from the transformers library and
generates text from a user‑provided prompt.  By default it uses the GPT‑2
model, which is open source and widely available【205737095059162†L229-L239】.

Usage examples:

    python main.py "Once upon a time" --max_length 100
    python main.py "Hello" --model distilgpt2 --max_length 60

The first argument is the prompt to begin generating text from.  You can
optionally specify a different model and maximum generation length.
"""

import argparse
import sys

from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command‑line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate text from a prompt using a Hugging Face model"
    )
    parser.add_argument(
        "prompt",
        type=str,
        help="Seed text to start generation",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt2",
        help=(
            "Model name or path to load (default: gpt2).  You can choose any causal"
            " language model from the Hugging Face hub."
        ),
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=50,
        help="Maximum length of the generated text (including the prompt)",
    )
    return parser.parse_args(argv)


def generate_text(prompt: str, model_name: str, max_length: int) -> str:
    """Generate text from a prompt using a specified model.

    This function wraps the transformers `pipeline` API.  It loads the model on
    demand and returns the generated text as a string.

    Args:
        prompt: The seed text to start generating from.
        model_name: The Hugging Face model identifier to load.
        max_length: The maximum length of the generated sequence.

    Returns:
        The generated text (including the original prompt).
    """
    # The pipeline API handles downloading and caching models automatically.
    generator = pipeline("text-generation", model=model_name)
    # Generate text.  The pipeline returns a list of dictionaries.
    outputs = generator(prompt, max_length=max_length)
    # Extract the generated text from the first (and only) output.
    return outputs[0]["generated_text"]


def main(argv: list[str] | None = None) -> None:
    """Entry point when run as a script."""
    args = parse_args(argv or sys.argv[1:])
    try:
        text = generate_text(args.prompt, args.model, args.max_length)
    except Exception as exc:
        print(f"Error generating text: {exc}", file=sys.stderr)
        sys.exit(1)
    print(text)


if __name__ == "__main__":
    main()