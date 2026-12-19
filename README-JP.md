# privacy-filter-jp.cpp

[English](README.md)

Privacy Filter JP は、日本語の文章から個人情報を検出してマスクするツールです。

[日本語モデル](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF) は、[OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual) をベースに追加学習したものです。学習データには、役職や敬称を伴う氏名、建物名や部屋番号を含む住所、申込書や問い合わせログに記載された識別番号などを含めています。

## クイックスタート

- [アプリをダウンロード（GitHub Releases）](https://github.com/sumeshi/privacy-filter-jp.cpp/releases)
- [推奨モデルをダウンロード（Hugging Face、Q8、1.64 GB）](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true)

### GUI（Windows のみ）

1. `privacy-filter-jp.exe` を起動します。
2. **Download recommended model (1.64 GB)** でモデルをダウンロードします。
3. **Select local Q8…** でダウンロードしたモデルを選びます。
4. **Select file…** で UTF-8 の `.txt` ファイルを選びます。同梱の [`sample.txt`](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/969269ee10bef05c9294461fd4d21420b52c6b3e/samples/sample.txt) を選ぶと、結果は `sample.masked.txt` に保存されます。

`privacy-filter-jp-q8.gguf` を実行ファイルと同じフォルダーに置くと、起動時に自動で読み込まれるため、手順2と3を省略できます。

### CLI

`privacy-filter-jp-q8.gguf` を `pf-cli` と同じディレクトリに置き、そこで実行します。

```sh
./pf-cli mask sample.txt
./pf-cli redact sample.txt --labels
./pf-cli classify sample.txt
```

| コマンド | 出力 |
| --- | --- |
| `mask` | 検出した箇所を `***` に置き換え、`sample.masked.txt` に保存 |
| `redact` | マスク後の本文を標準出力に表示。`--labels` を付けると `[PERSON]` などのラベルに置換 |
| `classify` | 検出した文字列、種類、位置を JSON で出力。位置は UTF-8 のバイト単位 |

別のモデルを使う場合は、各コマンドに `--model PATH` を指定します。`redact` と `classify` はファイル名を省略すると標準入力を読み込みます。その他のオプションは `./pf-cli --help` で確認できます。

## 評価

[Privacy Filter JP Datasets の評価セット第1版](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/969269ee10bef05c9294461fd4d21420b52c6b3e/benchmark/v1) を使い、3つの Q8 モデルを同じ設定で比較しました。対象は氏名、住所、電話番号、メールアドレス、日付、URL、識別番号、認証情報の8種類です。

開発には一般的な文書52件と表記ゆれを確認するための64件を使いました。最終評価には別の54件を使い、マスク対象を含む45件について、1文字も漏らさずに処理できた文書を数えました。

| モデル | 漏れなくマスクできた文書 | マスク漏れの文字数 | 余分にマスクした文字数 |
| --- | ---: | ---: | ---: |
| [OpenAI Privacy Filter](https://huggingface.co/LocalAI-io/privacy-filter-GGUF/tree/935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a) | 30 / 45 | 222 / 1,392 | 68 / 1,319 |
| [OpenMed Privacy Filter Multilingual](https://huggingface.co/LocalAI-io/privacy-filter-multilingual-GGUF/tree/97a8fa7afd35eee8578594cbb6d4c8662faaba06) | 20 / 45 | 466 / 1,392 | 59 / 1,319 |
| [Privacy Filter JP](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) | **40 / 45** | **17 / 1,392** | **25 / 1,319** |

## ビルド

CMake 3.25 以上と C++17 対応コンパイラを用意し、リポジトリのルートで実行します。

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --output-on-failure
```

### モデルの比較

[uv](https://docs.astral.sh/uv/) と curl を使い、3つのモデルを `runs/models` にダウンロードして評価します。

```sh
uv run scripts/bench_candidate.py --compare-models runs/models --holdout
```

### 追加学習

OpenMed のモデルを追加学習し、F16 版と Q8 版を出力します。`--out` には新しいディレクトリを指定します。

```sh
uv run --group train scripts/train_jp.py --out runs/japanese
```

CPU のみで学習する場合は `--group train-cpu` を使います。比較・学習のどちらも、CLI が `build/release/pf-cli` 以外にある場合は `--cli PATH` で指定できます。

## 注意事項

実際の文書では見落としや誤検出が起こることがあります。

## ライセンス

- [推論エンジン](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/LICENSE) — MIT
- [日本語モデル](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) — Apache 2.0

開発にあたり、以下のプロジェクトの成果を利用しています。開発者の皆さまに感謝します。

- [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp)
- [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter)
- [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual)
