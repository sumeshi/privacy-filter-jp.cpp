# privacy-filter-jp.cpp

[日本語](README-JP.md)

Privacy Filter JP detects and masks personal information in Japanese text.

[sumeshi/privacy-filter-jp-GGUF](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF) is a Japanese fine-tune of [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual). Training examples include names next to titles and honorifics, addresses with building and room numbers, and identifiers in application forms and support logs.

## Quick start

Download the tool from [GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases) and the recommended model (Q8, 1.64 GB) from [Hugging Face](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true).

### GUI (Windows only)

1. Double-click `privacy-filter-jp.exe`.
2. Click **Download recommended model (1.64 GB)**.
3. Click **Select local Q8…** and select the downloaded model.
4. Click **Select file…** and choose a UTF-8 `.txt` file.
5. The app saves the result next to the original file. For the included [`sample.txt`](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/8b9fae444f7a94b08d8ae290f3da3e1c01dbcb51/samples/sample.txt), the output is `sample.masked.txt`.

If `privacy-filter-jp-q8.gguf` is in the same folder as the executable, the app loads it automatically. You can skip steps 2 and 3.

### CLI

Place `privacy-filter-jp-q8.gguf` next to `pf-cli` or specify the model path with `--model PATH`.

Run this command to mask `sample.txt` and save the result as `sample.masked.txt`.

```sh
./pf-cli mask sample.txt
```

`redact` writes masked text to stdout. Use `--labels` to replace each match with a label such as `[PERSON]` instead of `***`.
`classify` returns the detected text, type and UTF-8 byte offsets as JSON.

```sh
./pf-cli redact sample.txt --labels
./pf-cli classify sample.txt
```

Run `./pf-cli --help` for all options.

## Evaluation

We compared three Q8 models using the same CLI with a threshold of 0.5 for all labels and structured detection rules disabled.

F1 counts a match when both the boundaries and the label are correct. It approaches 1 as false positives and missed detections decrease. The last two columns show the relative change in F1 for Privacy Filter JP against each baseline.

| Dataset | [OpenAI Privacy Filter](https://huggingface.co/LocalAI-io/privacy-filter-GGUF/tree/935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a) | [OpenMed Multilingual](https://huggingface.co/LocalAI-io/privacy-filter-multilingual-GGUF/tree/97a8fa7afd35eee8578594cbb6d4c8662faaba06) | [Privacy Filter JP](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) | JP vs. OpenAI | JP vs. OpenMed |
| --- | ---: | ---: | ---: | ---: | ---: |
| JP v1 holdout | 0.536 | 0.451 | **0.869** | +62.2% | +92.9% |
| Sumi test | 0.470 | 0.318 | **0.602** | +28.3% | +89.4% |
| Sumi ood | **0.703** | 0.352 | 0.592 | -15.8% | +68.4% |

### Privacy Filter JP Datasets

[Our v1 benchmark](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/14e8b1c0f62316b4aecc12345f7a9fb914046baf/benchmark/v1) covers names, addresses, phone numbers, email addresses, dates, URLs, identifiers and credentials. We used 52 documents for development and 64 to check formatting variations.

The public `holdout` split has 54 documents, including 45 with a total of 98 annotated spans. The document column counts how many documents with sensitive text had every sensitive character masked.

| Model (Q8) | F1 (95% CI) | Sensitive characters masked | Fully masked documents | Other characters masked |
| --- | ---: | ---: | ---: | ---: |
| OpenAI | 0.536 (0.4095–0.6490) | 1,070 / 1,392 | 25 / 45 | 87 / 1,319 |
| OpenMed | 0.451 (0.3421–0.5492) | 860 / 1,392 | 17 / 45 | 59 / 1,319 |
| JP | 0.869 (0.7922–0.9348) | 1,369 / 1,392 | 39 / 45 | 25 / 1,319 |

### Sumi

[NagaYu’s Sumi corpus](https://huggingface.co/datasets/NagaYu/sumi-ja-pii-corpus/tree/c7cc4536f00d78d00504c33ea14cc74931764014) contains synthetic Japanese personal information. We evaluated business documents (`test`, 2,000) separately from prose such as laws and literature with personal information inserted (`ood`, 520).

| Split | Model (Q8) | F1 (95% CI) | Sensitive characters masked | Fully masked documents | Other characters masked |
| --- | --- | ---: | ---: | ---: | ---: |
| test | OpenAI | 0.470 (0.4628–0.4764) | 144,178 / 179,365 | 72 / 2,000 | 57,943 / 723,107 |
| test | OpenMed | 0.318 (0.3123–0.3235) | 105,828 / 179,365 | 3 / 2,000 | 64,535 / 723,107 |
| test | JP | 0.602 (0.5967–0.6079) | 164,414 / 179,365 | 557 / 2,000 | 65,836 / 723,107 |
| ood | OpenAI | 0.703 (0.6825–0.7221) | 23,248 / 27,437 | 187 / 520 | 1,047 / 158,133 |
| ood | OpenMed | 0.352 (0.3299–0.3729) | 17,687 / 27,437 | 70 / 520 | 1,975 / 158,133 |
| ood | JP | 0.592 (0.5706–0.6124) | 23,911 / 27,437 | 237 / 520 | 4,312 / 158,133 |

Among 2,000 documents without annotated personal information (`negatives`), the number with at least one false positive was 992 for OpenAI, 1,737 for OpenMed and 1,634 for JP.

On `ood`, JP classified 996 of its 1,362 false positives as names.

### Comparison excluding dates

[Sumi labels only dates of birth](https://huggingface.co/datasets/NagaYu/sumi-ja-pii-corpus/blob/c7cc4536f00d78d00504c33ea14cc74931764014/README.md#L77-L116). [Privacy Filter JP](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/14e8b1c0f62316b4aecc12345f7a9fb914046baf/labels.json#L26-L29) also covers appointment and application dates linked to an individual. [OpenAI’s evaluation examples](https://github.com/openai/privacy-filter/blob/f7f00ca7fb869683eb732c010299d901457f19c3/examples/data/sample_eval_five_examples.jsonl#L1-L4) label a date and a deadline for contacting a specific person as `private_date`.

To measure the effect of this difference, we rescored the same documents and predictions after removing `private_date` from both the annotations and the predictions.

| Dataset | OpenAI | OpenMed | JP | JP vs. OpenAI | JP vs. OpenMed |
| --- | ---: | ---: | ---: | ---: | ---: |
| JP v1 holdout | 0.558 | 0.390 | **0.852** | +52.7% | +118.6% |
| Sumi test | 0.498 | 0.349 | **0.642** | +28.9% | +83.9% |
| Sumi ood | **0.729** | 0.327 | 0.580 | -20.5% | +77.3% |

After excluding dates, the counts of documents with false positives in the 2,000 negatives were 654 for OpenAI, 1,481 for OpenMed and 1,453 for JP.

<details>
<summary>Evaluation protocol, precision and recall</summary>

We ran [this revision](https://github.com/sumeshi/privacy-filter-jp.cpp/tree/d01d753c97a0f23abcb392910c681de4b6b21eba) of `pf-cli classify --model-only --threshold 0.5` on CPU. We used the CLI’s shared boundary processing and [label mapping](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/d01d753c97a0f23abcb392910c681de4b6b21eba/scripts/evaluation/labels.py), then matched start, end and label within each document. Every unmatched prediction counts as a false positive. Micro F1 pools true positives, false positives and false negatives across all labels. We calculated relative changes before rounding. Character counts ignore labels.

[The Sumi converter](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/14e8b1c0f62316b4aecc12345f7a9fb914046baf/scripts/convert_sumi.py) maps ten labels to six categories (names, addresses, phone numbers, email addresses, dates and identifiers) and preserves all span boundaries.

| Dataset | Model | Precision | Recall | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| JP v1 holdout | OpenAI | 0.643 | 0.459 | 45 | 25 | 53 |
| JP v1 holdout | OpenMed | 0.488 | 0.418 | 41 | 43 | 57 |
| JP v1 holdout | JP | 0.892 | 0.847 | 83 | 10 | 15 |
| Sumi test | OpenAI | 0.513 | 0.433 | 7,747 | 7,350 | 10,152 |
| Sumi test | OpenMed | 0.309 | 0.327 | 5,854 | 13,068 | 12,045 |
| Sumi test | JP | 0.548 | 0.668 | 11,958 | 9,847 | 5,941 |
| Sumi ood | OpenAI | 0.788 | 0.634 | 1,245 | 335 | 719 |
| Sumi ood | OpenMed | 0.350 | 0.353 | 694 | 1,290 | 1,270 |
| Sumi ood | JP | 0.507 | 0.712 | 1,398 | 1,362 | 566 |

The 95% confidence intervals use the 2.5th and 97.5th percentiles of 10,000 bootstrap samples of whole documents. They do not account for repeated templates or differences between synthetic and real documents.

We ran the same models and settings twice. The tables use the second run, which scored both label sets from the same predictions. OpenMed’s `holdout` F1 changed from 0.448 to 0.451 and the number of `negatives` documents flagged by JP changed from 1,633 to 1,634.

We have used the public `holdout` split to compare multiple model versions. Neither benchmark had any text matches with the 9,818 bundled training documents. After replacing spans with labels and normalizing numbers, whitespace, case and character width, one `holdout` document and no Sumi documents shared a template with that training set.

That check excludes data generated at training time. When we included generated data and reproduced the [earlier split procedure](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/0d9a517e3f2888adf051dd3863c9c9b87a2c98c7/scripts/training_data.py), 6 of the 54 `holdout` documents shared a template with the training split. The exact overlap in the published model's original training run is unknown.

</details>

## Build

Run the following commands from the repository root with CMake 3.25 or later and a C++17 compiler to build the CLI and run the unit tests.

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --output-on-failure
```

### Compare models

Use [uv](https://docs.astral.sh/uv/) and curl to fetch the Sumi evaluation splits and download the three models into `runs/models`. Both commands verify SHA-256 checksums.

```sh
uv run --directory datasets --group parquet scripts/convert_sumi.py
uv run scripts/bench_candidate.py --compare-models runs/models --holdout --external datasets/generated/sumi --exclude-label private_date
```

### Fine-tune

Fine-tune the OpenMed model and export the checkpoint with the lowest validation loss to F16 and Q8. Choose a new directory for `--out`.

```sh
uv run --group train scripts/train_jp.py --out runs/japanese
uv run scripts/bench_candidate.py --candidate runs/japanese/privacy-filter-jp-q8.gguf
```

The script holds out entire templates and uses up to four examples per template for validation. It also downloads [246 synthetic business documents from NVIDIA and 24 statutory excerpts from the Digital Agency of Japan](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/develop/README.md#checkpoint-selection) on the first run. These 270 documents are reserved for checkpoint selection. Validation loss averages over full documents. Compare losses only for the same validation method and SHA-256 digest.

To inspect the split without training, run the following command. Add `--internal-validation` to omit the 270 external documents.

```sh
uv run --group validation scripts/train_jp.py --check-data --out runs/split
```

To reuse the generated training files, pass `--reuse-data runs/split/data` with a new output directory. The bundled files come from the current dataset checkout. Two optional training sets are added after the split. `--records` adds 2,500 contact records and `--context` adds 1,200 pairs contrasting personal and public uses of the same date, surname or number. Sumi is used only for external evaluation.

`--compare-epochs` keeps each epoch's checkpoint and Q8 and compares them with the current Q8 on 180 development documents after training. The model in the output directory still comes from the epoch with the lowest validation loss.

`--candidate` compares the local model with the current JP Q8 on 180 documents covering general text (52), formatting (64) and context (64). The command exits with an error if the candidate exposes even one sensitive character that the current model masked.

Add `--diagnose` to count newly exposed and newly masked characters by label. It also shows how many newly exposed characters the candidate masks at a threshold of 0. This diagnostic does not affect the pass or fail result.

For CPU-only training, use `--group train-cpu`. Both scripts accept `--cli PATH` if your executable is outside `build/release/pf-cli`.

## Limitations

Both benchmarks use synthetic personal information. The model can miss personal information or mask unrelated text in real documents.

## License

- [Inference engine](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/LICENSE) — MIT
- [Model](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) — Apache 2.0

We thank the developers of the projects that made Privacy Filter JP possible.

- [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp)
- [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter)
- [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual)
