# Privacy Filter JP

[日本語](../README.md)

Mask names, addresses, phone numbers and other sensitive information in Japanese text on your own computer.
The CPU packages run offline once you have the model. Always review the output before sharing it. The original document remains on disk.

## Try the development build

1. Sign in to GitHub and open a successful [Packages run for develop](https://github.com/sumeshi/privacy-filter-jp.cpp/actions/workflows/release.yml?query=branch%3Adevelop). Download the artifact for Windows x64 or Linux x86-64. Extract the outer ZIP and the archive inside it. Keep the libraries and executable together.
2. Get the [recommended Japanese Q8 model](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true) (1.64 GB). Save it beside the executable using its original filename. See `model.json` in the package for the precise Hugging Face revision and SHA-256.
3. On Windows, open `privacy-filter-jp.exe` and drop [sample.txt](../packaging/sample.txt) onto its window. On Linux, run `./pf-cli mask sample.txt`. Both create `sample.masked.txt` next to `sample.txt` and refuse to overwrite an existing file.

For a longer test, try the included [scan_doc_ja.txt](../packaging/scan_doc_ja.txt). Compare the fictional shipping addresses, contact details and log entries with the output in `scan_doc_ja.masked.txt`.

For a terminal on either platform, the CLI also accepts a model path and UTF-8 text on stdin.

```sh
echo '宛先：taro@example.test' | ./pf-cli redact privacy-filter-jp-q8.gguf --structured --labels
```

The [current stable CLI](https://github.com/sumeshi/privacy-filter-jp.cpp/releases/latest) has its own [instructions](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/20260703.5/README.md).
To build from source, see [CONTRIBUTING](../CONTRIBUTING.md).
