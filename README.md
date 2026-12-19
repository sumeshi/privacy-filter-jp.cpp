# privacy-filter-jp.cpp

[日本語](README-JP.md)

Privacy Filter JP detects and masks personal information in Japanese text.

The [Japanese model](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF) is a fine-tuned version of [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual). Training examples include names with titles and honorifics, addresses with building and room numbers, and identifiers in application forms and support logs.

## Quick start

- [Download the app from GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases)
- [Download the recommended Q8 model from Hugging Face (1.64 GB)](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true)

### GUI (Windows only)

1. Open `privacy-filter-jp.exe`.
2. Click **Download recommended model (1.64 GB)**.
3. Click **Select local Q8…** and choose the downloaded model.
4. Click **Select file…** and choose a UTF-8 `.txt` file. Selecting the included [`sample.txt`](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/969269ee10bef05c9294461fd4d21420b52c6b3e/samples/sample.txt) saves the result as `sample.masked.txt`.

If `privacy-filter-jp-q8.gguf` is in the same folder as the executable, the app loads it at startup and you can skip steps 2 and 3.

### CLI

Place `privacy-filter-jp-q8.gguf` alongside `pf-cli` and run these commands from that directory.

```sh
./pf-cli mask sample.txt
./pf-cli redact sample.txt --labels
./pf-cli classify sample.txt
```

| Command | Output |
| --- | --- |
| `mask` | Replaces detected text with `***` and saves the result as `sample.masked.txt` |
| `redact` | Writes masked text to stdout. Use `--labels` for replacements such as `[PERSON]` |
| `classify` | Returns the detected text, category and UTF-8 byte offsets as JSON |

Use `--model PATH` with any command to select a different model. Without a filename, `redact` and `classify` read from stdin. Run `./pf-cli --help` for all options.

## Evaluation

We compared three Q8 models using the same settings on the [Privacy Filter JP evaluation set, version 1](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/969269ee10bef05c9294461fd4d21420b52c6b3e/benchmark/v1). It covers names, addresses, phone numbers, email addresses, dates, URLs, identifiers and credentials.

We used 52 documents for development and 64 to test formatting variations. We evaluated on 54 separate documents. Of the 45 with sensitive text, we counted how many had every sensitive character masked.

| Model | Documents with all sensitive text masked | Sensitive characters missed | Other characters masked |
| --- | ---: | ---: | ---: |
| [OpenAI Privacy Filter](https://huggingface.co/LocalAI-io/privacy-filter-GGUF/tree/935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a) | 30 / 45 | 222 / 1,392 | 68 / 1,319 |
| [OpenMed Privacy Filter Multilingual](https://huggingface.co/LocalAI-io/privacy-filter-multilingual-GGUF/tree/97a8fa7afd35eee8578594cbb6d4c8662faaba06) | 20 / 45 | 466 / 1,392 | 59 / 1,319 |
| [Privacy Filter JP](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) | **40 / 45** | **17 / 1,392** | **25 / 1,319** |

## Build

Run these commands from the repository root with CMake 3.25 or later and a C++17 compiler.

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --output-on-failure
```

### Compare models

Use [uv](https://docs.astral.sh/uv/) and curl to download the three models into `runs/models` and evaluate them.

```sh
uv run scripts/bench_candidate.py --compare-models runs/models --holdout
```

### Fine-tune

Fine-tune the OpenMed model and export F16 and Q8 weights. Choose a new directory for `--out`.

```sh
uv run --group train scripts/train_jp.py --out runs/japanese
```

For CPU-only training, use `--group train-cpu`. Both scripts accept `--cli PATH` if your executable is outside `build/release/pf-cli`.

## Limitations

The model can miss personal information or mask unrelated text in real documents.

## License

- [Inference engine](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/LICENSE) — MIT
- [Japanese model](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) — Apache 2.0

We thank the developers of the projects that made Privacy Filter JP possible.

- [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp)
- [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter)
- [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual)
