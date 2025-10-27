# Beginner Hugging Face LLM Project

This repository is a simple starting point for experimenting with large language models (LLMs) using the
open‑source [Hugging Face Transformers](https://huggingface.co/docs/transformers/index) library.  It demonstrates
how to perform basic text generation with a small model and provides a command‑line interface for interacting
with the model.

## Why GPT‑2?

The text‑generation pipeline in the Transformers library defaults to the GPT‑2 model.  GPT‑2 is an early
member of the Generative Pre‑trained Transformer family and remains widely used because it is fully open
source and relatively lightweight compared to its successors.  According to a 2024 article on text generation
with Hugging Face, the pipeline defaults to GPT‑2 and you can adjust the length of the generated text by
providing a `max_length` argument【205737095059162†L229-L239】.

## Getting started

To run the example scripts locally:

1. **Clone this repository**
   ```sh
   git clone https://github.com/your‑username/beginner‑llm‑project.git
   cd beginner‑llm‑project
   ```

2. **Create a virtual environment (optional but recommended)**
   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install the dependencies**
   ```sh
   pip install -r requirements.txt
   ```

4. **Run the text generator**
   ```sh
   # Generate text from a prompt
   python main.py "Once upon a time in a city by the sea" --max_length 100
   ```

   You can also specify a different model from the Hugging Face hub using the `--model` flag.  For example,
   to try a distilled GPT‑2 variant:
   ```sh
   python main.py "Hello, world" --model distilgpt2 --max_length 60
   ```

## Files in this repository

| File                  | Purpose                                           |
|----------------------|-----------------------------------------------------|
| `main.py`             | Command‑line script for text generation.            |
| `requirements.txt`    | Lists Python dependencies required for this project. |
| `README.md`           | Project overview and instructions (this file).      |
| `.gitignore`          | Ignores typical Python and environment files.       |

## How it works

The `main.py` script uses the `transformers.pipeline` API to load a model and perform text generation.  By
default, the pipeline will download the GPT‑2 model if you haven't specified another.  The script accepts
a prompt, an optional model name, and a `max_length` parameter to control how long the generated text should be.

When you run the script, it loads the model on demand and prints the resulting text to the console.  The
transformers library caches the model locally, so subsequent runs are faster.

## Next steps

This project is intentionally minimal to help you get started quickly.  Once you’re comfortable generating text,
consider exploring other tasks (such as summarization or translation) or fine‑tuning a model on your own
dataset.  Hugging Face offers many open models and datasets, and the same `pipeline` API makes it easy
to experiment.

## License

This project is licensed under the MIT License.  See the [LICENSE](LICENSE) file for details.
