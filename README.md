# privacy-filter-jp.cpp

English | [日本語](README-ja.md)

A fine-tuned model and inference engine specialized for Japanese PII (personally identifiable information) detection.

![privacy-filter-jp.cpp scanning a Japanese document and masking PII spans in real time](demo/out/pfj.gif)

## Overview

[OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) is a token-classification model for PII detection: instead of generating text, it returns the labeled spans of personal information contained in the input.  
[privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp) is an inference engine that runs models fine-tuned from OpenAI Privacy Filter on top of C++/GGML with minimal setup.

This fork adds a model fine-tuned for Japanese on top of that engine. It preserves the base model's detection capability while improving accuracy on Japanese addresses and names, as well as business contexts such as application forms, billing addresses, and shipping addresses. It targets eight labels including names, addresses, email addresses, and phone numbers (see [Labels](#labels)).

Note: this is an experimental initial release and does not guarantee complete anonymization or production-grade accuracy.

## Features

- Improved detection of Japanese addresses, names, and business contexts, on top of the base model
- Retains the base model's detection of emails, phone numbers, URLs, identifiers, and secrets
- Runs entirely locally on CPU or GPU (CUDA / Vulkan); no external API required
- C API bindable from other languages ([`include/pf.h`](include/pf.h))

## Installation

Prebuilt CLI binaries (Linux x86-64 `.tar.gz`, Windows x86-64 `.zip`) are attached to [GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases): download, extract, and run `pf-cli` / `pf-cli.exe` from the extracted folder (it loads the bundled ggml libraries next to it) — no toolchain required. Then grab a GGUF from Hugging Face as shown below.

Or build from source:

```sh
git clone --recursive https://github.com/sumeshi/privacy-filter-jp.cpp
cd privacy-filter-jp.cpp
cmake --preset release && cmake --build --preset release -j
```

To enable GPU, add `-DPF_VULKAN=ON` or `-DPF_CUDA=ON`.

Download the fine-tuned model (GGUF) from Hugging Face:

```sh
pip install huggingface_hub
huggingface-cli download sumeshi/privacy-filter-jp-GGUF privacy-filter-jp-f16.gguf --local-dir .
```

## Usage

The main CLI workflow is redaction. It reads UTF-8 text from stdin and writes the
redacted text to stdout after inference finishes.

```sh
echo "配送先：〒160-0022 東京都新宿区新宿3-99-88 サンプルマンション101号室" | \
  ./pf-cli redact privacy-filter-jp-f16.gguf
```

Default output replaces each detected span with `***`:

```text
配送先：***
```

Use `--labels` when you want category names instead:

```sh
echo "配送先：〒160-0022 東京都新宿区新宿3-99-88 サンプルマンション101号室" | \
  ./pf-cli redact privacy-filter-jp-f16.gguf --labels
```

```text
配送先：[ADDRESS]
```

Useful options:

```sh
./pf-cli redact privacy-filter-jp-f16.gguf --threshold 0.6 --device cuda
cat input.txt | ./pf-cli classify privacy-filter-jp-f16.gguf --threshold 0.5
./pf-cli info privacy-filter-jp-f16.gguf
```

Source builds use `build/release/pf-cli` instead of `./pf-cli`. On Windows
PowerShell, use `.\pf-cli.exe redact privacy-filter-jp-f16.gguf`.

To use it from a program, call the flat C API in [`include/pf.h`](include/pf.h). `pf_ctx` is an opaque handle, buffers are owned by the caller, and exceptions never cross the API boundary.

```c
#include "pf.h"
#include <string.h>
#include <stdio.h>

pf_ctx * ctx = pf_load("privacy-filter-jp-f16.gguf", NULL, 0);
if (pf_last_error(ctx)) { fprintf(stderr, "%s\n", pf_last_error(ctx)); return 1; }

const char * text = "お問い合わせは山田太郎（taro@example.com）まで";
pf_entity * ents = NULL;
size_t n = 0;
if (pf_classify(ctx, text, strlen(text), /*threshold=*/0.5f, &ents, &n) == 0) {
    for (size_t i = 0; i < n; i++)
        printf("%-12s [%d,%d) %.2f  %.*s\n", ents[i].label, ents[i].start,
               ents[i].end, ents[i].score, ents[i].end - ents[i].start,
               text + ents[i].start);
}
pf_entities_free(ents, n);
pf_free(ctx);
```

`pf_classify` returns the detected spans (byte offsets, score, label). Spans below the threshold are dropped, and the result is freed with `pf_entities_free`.

### Streaming and tuning on develop

Use `--jsonl` to load the model once and flush one result per input line.

```sh
printf '%s\n' '{"text":"Mail:taro@example.test"}' '{"text":"first\nsecond"}' | \
  ./pf-cli redact privacy-filter-jp-f16.gguf --jsonl --structured --labels
```

Each UTF-8 JSON object must have a string `text` field. Escape embedded line
breaks as `\n`. Invalid records stop the stream with a nonzero exit and a line
number on stderr. Earlier output remains valid. Redaction emits only a
`{"text":"..."}` object per line. Classification emits one array per line,
including the original sensitive substrings and UTF-8 byte offsets.

- Repeat `--label-threshold private_email=0.4` for exceptions to the global
  threshold (default 0.5). Use the eight canonical label names.
- The C API and CLI join retained `private_person` fragments across one ASCII
  or fullwidth space, using the smaller score. Newlines, list separators and
  parentheses keep names separate. A detected credential also covers its
  adjacent `Bearer ` prefix.
- `--structured` supplements model predictions with rules for common ASCII
  emails, HTTP(S) URLs, Japanese phone numbers (including fullwidth, parenthesized,
  spaced and +81 formats) and fields such as `customer_id=`, `会員番号：`,
  `X-API-Key` and `Authorization: Bearer`. Unseparated phone digits need a phone field.
  Short attendance lists can recover one missing surname when the model
  recognizes at least two others and every other entry is accounted for.
  Rules bypass model thresholds and carry `"source":"rule"` with a fixed `"score":1`. Check for
  false positives and partial matches on your own formats.
- `--jsonl --batch-tokens 256` packs short records into one forward pass
  (budget 1–1024). Each record keeps independent attention, positions and decoding.
  Larger documents use the normal single-document path. This mode can buffer
  up to 64 records. Omit the option for interactive, line-by-line requests.
  Numerical differences across batch shapes can affect borderline detections.
- CPU inference on Linux and macOS uses read-only file mappings when available.
  Keep the GGUF file intact while it is mapped. Set `PF_NO_MMAP=1` to use
  buffered loading.
- `--threads 4` selects CPU threads. `--window auto` selects a forward limit
  from input length and reported memory, up to 8192 tokens on CPU and 16384
  on GPU. The default remains 4096. Use a fixed window on constrained hosts.
  On long inputs, numerical differences across window sizes can affect
  predictions, as observed with Q8. Use the same window (e.g. `--window 4096`)
  for reproducible comparisons.

Run `python3 scripts/eval_gguf.py --model model.gguf` from the repository root
to measure the CLI on eval2, including character coverage and overmasking.
See [training and evaluation](docs/finetuning-jp.md) for details.

## Labels

The eight target labels are listed below. Their definitions live in [`label_space/jp-basic.json`](label_space/jp-basic.json).

| Label | Target |
|---|---|
| `private_person` | Personal names |
| `private_address` | Addresses |
| `private_date` | Dates |
| `private_email` | Email addresses |
| `private_phone` | Phone numbers |
| `private_url` | URLs |
| `account_number` | Customer/contract numbers and similar identifiers |
| `secret` | API keys, tokens, etc. |

## Benchmark

Exact-match span micro F1 on the regression datasets (`datasets/benchmark/`).

The current benchmark (`eval2.jsonl` / `challenge2.jsonl`, 106 hand-written examples) targets realistic conditions: multi-paragraph business documents (emails with signature blocks, application forms, support logs), Japanese phone-number format variants, Japan-specific identifiers (My Number, driver's license, passport, pension, health insurance — all mapped to `account_number`), furigana name pairs, and PII-free negatives.

| Benchmark | OpenAI no-custom | Latest (2026-07-03) |
|---|---:|---:|
| `eval2` (realistic documents) | 0.366 | **0.717** |
| `challenge2` (blind held-out) | 0.400 | **0.693** |
| `challenge` (legacy regression split) | 0.561 | **0.964** |

Both columns are measured with the same span post-processing (edge trimming and person-span splitting on enumeration/furigana separators). `OpenAI no-custom` is `openai/privacy-filter` without this repository's Japanese fine-tune. The legacy splits (`train`/`eval`/`challenge`, 56 short single-sentence rows) turned out to share template-generated texts with earlier local training data, so previously published smoke numbers on those splits were optimistic; those splits are kept for regression checking only. Exact-match F1 is also strict: on `eval2`, most remaining errors in the latest model are span-boundary differences, not missed detections.

This benchmark is still small and does not represent production accuracy. The latest f16 and q8 GGUF files are published at [sumeshi/privacy-filter-jp-GGUF](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF). For dataset design and reproduction steps, see [`docs/finetuning-jp.md`](docs/finetuning-jp.md).

## Fine-tuning

The dataset design and full reproduction steps (data generation, fine-tuning, evaluation, GGUF conversion, and publishing) are documented in [`docs/finetuning-jp.md`](docs/finetuning-jp.md) (in Japanese). Japanese training-data generators live in the `datasets/jp-data` submodule. Only selected synthetic JSONL files are redistributed.

## License

This repository is licensed under the MIT License ([LICENSE](LICENSE)).

## Third-Party Licenses

- [json11](https://github.com/dropbox/json11/tree/2df9473fb3605980db55ecddf34392a2e832ad35) (CLI JSON, [MIT](third_party/json11/LICENSE.txt))
- Fork source [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp) (the inference engine): MIT License
- [ggml](https://github.com/ggml-org/ggml) (submodule, inference-engine dependency): MIT License
- Base model [OpenMed/privacy-filter-multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual) (a fine-tune of [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter)): Apache License 2.0
- Part of the training data uses [Stockmark ner-wikipedia-dataset](https://github.com/stockmarkteam/ner-wikipedia-dataset) (CC-BY-SA 3.0)
- Address generation uses [Japan Post's public postal code data](https://www.post.japanpost.jp/service/search/zipcode/download/)
