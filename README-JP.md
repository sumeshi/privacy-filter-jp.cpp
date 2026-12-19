# privacy-filter-jp.cpp

[English](README.md)

Privacy Filter JP は、日本語の文章から個人情報を検出してマスクするツールです。[OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) をベースとする [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual) を日本語向けに追加学習し、[privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp) をフォークした推論エンジンで実行します。

役職や敬称に隣接する氏名、建物名や部屋番号を含む住所、申込書や問い合わせログに現れる識別番号を学習データに含めています。[日本語の最終評価セット](#評価) では、個人情報を含む45文書のうち40文書で、正解として指定された文字をすべてマスクできました。

## クイックスタート

アプリは [GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases)、推奨モデルは [Hugging Face の Q8](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true)（1.64 GB）から取得できます。GUI と CLI のファイル処理には同じモデルと設定を使います。

### GUI

`privacy-filter-jp.exe` を起動します。**Download recommended model** でブラウザーから Q8 を取得し、**Select local Q8…** で開きます。`privacy-filter-jp-q8.gguf` が実行ファイルと同じフォルダーにあれば自動で読み込みます。

**Select file…** で UTF-8 の `.txt` を選ぶか、ウィンドウにドロップします。同梱の [`sample.txt`](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/ca3a459a551f7cab9fa1d7efc5e424cc49a752e4/samples/sample.txt) は、メール、請求明細、通知ログを含む架空の業務引継書です。処理結果は `sample.masked.txt` に保存されます。

### CLI

`privacy-filter-jp-q8.gguf` を `pf-cli` と同じフォルダーに置くか、`--model` でパスを指定します。

```sh
./pf-cli mask sample.txt
```

`redact` はマスク後の本文を標準出力に書き出し、`classify` は検出結果と位置を UTF-8 のバイト単位で返します。`--labels` で `[PERSON]` などの種類別の置換、`--jsonl` で `{"text":"…"}` 形式の複数文書の処理ができます。

```sh
./pf-cli redact privacy-filter-jp-q8.gguf --structured --label-threshold private_address=0.85 < sample.txt
./pf-cli redact privacy-filter-jp-q8.gguf --jsonl --labels < input.jsonl > output.jsonl
```

## 評価

[Privacy Filter JP Datasets](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/ca3a459a551f7cab9fa1d7efc5e424cc49a752e4) の評価文書は人手で作成し、氏名、住所、電話番号、メール、日付、URL、識別番号、秘密情報の8種類に正解を付けています。最終評価用の `challenge2` は、対象を含む45文書（98箇所）と対象を含まない9文書で構成されます。個人情報をラベルに置き換えて数字列を正規化したときに、評価文書と同じ文型になる例は学習から除外します。

3モデルとも Q8 版を同じ CLI で CPU 実行しました。**標準 F1** は全ラベルのしきい値を 0.5 にした結果です。**アプリ F1** は構造化項目の補完ルールを有効にし、住所のしきい値を 0.85 に変更した結果です。右の3列はアプリ設定での実測値です。

| Q8 モデル | 標準 F1 | アプリ F1 | マスクできた対象文字 | 漏れのない文書 | 余分にマスクした文字 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [OpenAI Privacy Filter](https://huggingface.co/LocalAI-io/privacy-filter-GGUF/tree/935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a) | 0.536 | 0.616 | 1,170 / 1,392 | 30 / 45 | 68 / 1,319 |
| [OpenMed Privacy Filter Multilingual](https://huggingface.co/LocalAI-io/privacy-filter-multilingual-GGUF/tree/97a8fa7afd35eee8578594cbb6d4c8662faaba06) | 0.448 | 0.528 | 926 / 1,392 | 20 / 45 | 59 / 1,319 |
| [Privacy Filter JP](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) | **0.869** | **0.885** | **1,375 / 1,392** | **40 / 45** | **25 / 1,319** |

micro F1 は開始位置、終了位置、ラベルのすべてが一致した場合に正解とします。モデルごとの既知のラベル名を8分類に対応付け、正解に一致しない予測は誤検出として数えます。文字単位の集計ではラベルを問いません。対象を含む文書で1文字でも露出すれば、漏れのある文書として数えます。

開発には `eval2`（52文書）と `formats`（64文書）を使用しました。JP のアプリ設定での F1 はそれぞれ 0.979、0.890 です。上の表には `challenge2` の結果だけを掲載しています。

## ビルドと再現手順

CMake 3.25 以上と C++17 対応コンパイラを使用します。ソースのルートで以下を実行すると CLI のビルドと単体テストができます。

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --output-on-failure
```

比較用コマンドは3モデルを `runs/models` に取得し、SHA-256 を照合します。Python 3.11 以上と curl が必要です。CLI が `build/release/pf-cli` 以外にある場合は `--cli PATH` を指定します。

```sh
uv run python scripts/bench_candidate.py --compare-models runs/models --challenge2
```

OpenMed から追加学習して F16 と Q8 を出力する場合は、新しい出力ディレクトリを指定します。

```sh
uv venv --python 3.13
uv pip install --torch-backend=auto -r scripts/requirements.txt
uv run python scripts/train_jp.py --out runs/japanese
```

GitHub のタグはアプリの版を表します。各パッケージの `model.json` に Hugging Face のリビジョンを固定しています。`./pf-cli --version` で Q8 の URL と SHA-256 を確認できます。[推論エンジン](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/LICENSE) は MIT、[モデル](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) は Apache 2.0 です。

**注意事項**　評価には少数の架空文書を使っています。実際の文書では見落としや誤検出が起こり得ます。`mask` は原稿を保持し、既存の出力を上書きしません。`classify` の出力には検出部分の原文が含まれます。
