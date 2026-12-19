# privacy-filter-jp.cpp

[日本語](README-JP.md)

Privacy Filter JP detects and masks personal information in Japanese text. It builds on [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) and runs a Japanese fine-tune of [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual) in a fork of [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp).

The training data targets Japanese names next to titles and honorifics, addresses with building and room numbers, and identifiers in forms and support logs. On a [held-out Japanese benchmark](#evaluation), the app masked every annotated character in 40 of 45 documents containing personal information.

## Quick start

Get the app from [GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases) and the [recommended Q8 model from Hugging Face](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true) (1.64 GB). Both interfaces use the same model and masking settings.

### GUI

Open `privacy-filter-jp.exe`. **Download recommended model** opens the Q8 download in your browser. Choose **Select local Q8…** to open it. The app automatically detects `privacy-filter-jp-q8.gguf` beside the executable.

Use **Select file…** or drop a UTF-8 `.txt` file onto the window. The included [`sample.txt`](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/ca3a459a551f7cab9fa1d7efc5e424cc49a752e4/samples/sample.txt) is a fictional handover with email, billing details and a notification log. Its output is `sample.masked.txt`.

### CLI

Place `privacy-filter-jp-q8.gguf` beside `pf-cli` or pass its path with `--model`.

```sh
./pf-cli mask sample.txt
```

For pipelines, `redact` writes masked text to stdout and `classify` returns detections with UTF-8 byte offsets. Use `--labels` for replacements such as `[PERSON]` and `--jsonl` for a stream of `{"text":"…"}` records.

```sh
./pf-cli redact privacy-filter-jp-q8.gguf --structured --label-threshold private_address=0.85 < sample.txt
./pf-cli redact privacy-filter-jp-q8.gguf --jsonl --labels < input.jsonl > output.jsonl
```

## Evaluation

[Privacy Filter JP Datasets](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/ca3a459a551f7cab9fa1d7efc5e424cc49a752e4) contains hand-written Japanese records with eight labels covering names, addresses, phone numbers, email, dates, URLs, identifiers and credentials. The held-out `challenge2` split has 98 annotated spans in 45 documents and 9 documents with no annotated spans. Training excludes matching templates after replacing entities with their labels and normalizing digits.

All three Q8 models ran on CPU with the same CLI. **Default F1** uses a threshold of 0.5. **App F1** adds structured-field rules and sets the address threshold to 0.85. The last three columns use the app settings.

| Q8 model | Default F1 | App F1 | PII characters masked | Fully masked positive documents | Non-PII characters masked |
| --- | ---: | ---: | ---: | ---: | ---: |
| [OpenAI Privacy Filter](https://huggingface.co/LocalAI-io/privacy-filter-GGUF/tree/935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a) | 0.536 | 0.616 | 1,170 / 1,392 | 30 / 45 | 68 / 1,319 |
| [OpenMed Privacy Filter Multilingual](https://huggingface.co/LocalAI-io/privacy-filter-multilingual-GGUF/tree/97a8fa7afd35eee8578594cbb6d4c8662faaba06) | 0.448 | 0.528 | 926 / 1,392 | 20 / 45 | 59 / 1,319 |
| [Privacy Filter JP](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) | **0.869** | **0.885** | **1,375 / 1,392** | **40 / 45** | **25 / 1,319** |

Micro F1 requires an exact match on both boundaries and the label. The scorer maps known label aliases to the eight categories and counts unmatched predictions as false positives. Character coverage ignores labels. A document counts as fully masked only if every annotated character is covered.

We used `eval2` (52 documents) and `formats` (64 documents) for development. JP scored 0.979 and 0.890 respectively with app settings. The table above uses only `challenge2`.

## Build and reproduce

From a source checkout with CMake 3.25+ and a C++17 compiler, build the CLI and run the unit tests.

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --output-on-failure
```

The benchmark downloads the three pinned GGUFs into `runs/models` and verifies their SHA-256 checksums. Use Python 3.11+ and curl. The command assumes the CLI is at `build/release/pf-cli`. For other build layouts, pass `--cli PATH`.

```sh
uv run python scripts/bench_candidate.py --compare-models runs/models --challenge2
```

To fine-tune from OpenMed and export F16 and Q8, choose a new output directory.

```sh
uv venv --python 3.13
uv pip install --torch-backend=auto -r scripts/requirements.txt
uv run python scripts/train_jp.py --out runs/japanese
```

GitHub tags identify app releases. Each package pins a Hugging Face revision in `model.json`. Run `./pf-cli --version` for its Q8 URL and SHA-256. The [runtime](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/LICENSE) uses the MIT License. The [model](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) uses Apache 2.0.

**Limitations.** These are small, fictional datasets. Real documents can contain missed or incorrectly masked text. `mask` keeps the original file and refuses to overwrite existing output. `classify` includes the original detected text.
