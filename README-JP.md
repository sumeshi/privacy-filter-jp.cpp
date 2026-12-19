# privacy-filter-jp.cpp

[English](README.md)

Privacy Filter JP は、日本語の文章から個人情報を検出してマスクするツールです。

マスキング用のモデル [sumeshi/privacy-filter-jp-GGUF](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF) は、[OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual) をベースに日本語向けの追加学習を施したものです。  
既存のマスキング対象に加えて、役職や敬称に隣接する氏名、建物名や部屋番号を含む住所、申込書や問い合わせログに現れる識別番号などを学習データに含めています。

## クイックスタート

ツールは [GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases) から取得してください。  
推奨モデルは [Hugging Face](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true)（1.64 GB）から取得できます。

### GUI (Windowsのみ)

次のように実行できます。

1. `privacy-filter-jp.exe` をダブルクリックで起動  
2. **Download recommended model** をクリックしてモデルを取得
3. **Select local Q8…** で取得したモデルを選択 *1
4. **Select file…** で UTF-8 の `.txt` を選択 *2
5. 処理結果が `元ファイル名.masked.拡張子` として保存 *3

*1: `privacy-filter-jp-q8.gguf` が実行ファイルと同じフォルダーにある場合は自動で読み込まれます。  
*2: 検証には同梱の [`sample.txt`](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/ca3a459a551f7cab9fa1d7efc5e424cc49a752e4/samples/sample.txt) をご利用ください。

### CLI

選択したファイルをマスクする場合、次のコマンドを入力してください。

```sh
./pf-cli mask sample.txt
```

マスク用モデルは、`pf-cli` と同じディレクトリに置くか、`--model` でパスを指定してください。

`redact` はマスク後の本文を標準出力に書き出します。  
`classify` は検出結果と位置を UTF-8 のバイト単位で返します。

`--labels` オプションをつけると、`***` によるマスクの代わりに `[PERSON]` のように種類別の置換を行います。

```sh
./pf-cli redact --models privacy-filter-jp-q8.gguf --labels
./pf-cli classify --models privacy-filter-jp-q8.gguf
```

その他詳細なオプションは、 `--help` を参照してください。

## 評価

氏名、住所、電話番号、メール、日付、URL、識別番号、秘密情報の8種類を含む評価文書 [Privacy Filter JP Datasets](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/ca3a459a551f7cab9fa1d7efc5e424cc49a752e4) を評価に使用しました。
モデルの開発には `eval2`（52文書）と `formats`（64文書）を使用しています。

以下は、最終評価用の `challange2` の結果です。

| モデル (Q8) | F1 | マスクできた対象文字 | 漏れのない文書 | 余分にマスクした文字 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [OpenAI Privacy Filter](https://huggingface.co/LocalAI-io/privacy-filter-GGUF/tree/935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a) | 0.536 | 1,170 / 1,392 | 30 / 45 | 68 / 1,319 |
| [OpenMed Privacy Filter Multilingual](https://huggingface.co/LocalAI-io/privacy-filter-multilingual-GGUF/tree/97a8fa7afd35eee8578594cbb6d4c8662faaba06) | 0.448 | 926 / 1,392 | 20 / 45 | 59 / 1,319 |
| [Privacy Filter JP](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) | **0.869** | **1,375 / 1,392** | **40 / 45** | **25 / 1,319** |

## ビルド

CMake 3.25 以上と C++17 対応コンパイラを使用します。  
ソースのルートで以下を実行すると CLI のビルドと単体テストができます。

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --output-on-failure
```

比較用コマンドは3モデルを `runs/models` に取得し、SHA-256 を照合します。  
Python 3.11 以上と curl が必要です。CLI が `build/release/pf-cli` 以外にある場合は `--cli PATH` を指定してください。

```sh
uv run python scripts/bench_candidate.py --compare-models runs/models --challenge2
```

OpenMed から追加学習して F16 と Q8 を出力する場合は、新しい出力ディレクトリを指定します。

```sh
uv venv --python 3.13
uv pip install --torch-backend=auto -r scripts/requirements.txt
uv run python scripts/train_jp.py --out runs/japanese
```

## 注意事項

モデルの出力には、見落としや誤検出が起こり得ます。

## ライセンス

[推論エンジン](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/LICENSE): MIT
[モデル](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce): Apache 2.0

このソフトウェアは以下をもとに作成されています。開発者の方々に深く感謝いたします。

- privacy-filter.cpp
- OpenAI Privacy Filter
- OpenMed Privacy Filter Multilingual

