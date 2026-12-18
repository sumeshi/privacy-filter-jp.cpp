# privacy-filter-jp.cpp

[English](README.md) | 日本語

日本語の PII（個人識別情報）検出に特化したファインチューニングモデルと推論エンジン。

![日本語文書をスキャンして PII をリアルタイムにマスクする様子](demo/out/pfj.gif)

## Overview

[OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) は、入力文字列に含まれる個人情報の範囲（span）をラベル付きで返す、PII 検出用のトークン分類モデルです。  
[privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp) は、この OpenAI Privacy Filter をファインチューニングしたモデルを C++/GGML 上で手軽に動かすための推論エンジンです。

本フォークは、上記のプロダクトを日本語向けにファインチューニングしたものです。元モデルの検知能力を維持したまま、日本語の住所・氏名、および申込書・請求先・配送先といった業務文脈での検出精度を改善します。対象のラベルは氏名・住所・メールアドレス・電話番号など 8 種類です（[Labels](#labels)）。

注意: これは実験的な初期リリースであり、完全な匿名化や実運用水準の精度を保証するものではありません。

## Features

- 元モデルに加えて、日本語の住所・氏名、および業務文脈での検出精度を強化
- メール・電話番号・URL・識別番号・secret など、元モデルの検知能力を維持
- CPU / GPU（CUDA・Vulkan）でローカルに完結し、外部 API が不要
- 他言語からバインドできる C API（[`include/pf.h`](include/pf.h)）

## Installation

ビルド済み CLI バイナリ（Linux x86-64 `.tar.gz` / Windows x86-64 `.zip`）を [GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases) に添付しています。ダウンロードして展開し、展開先フォルダの `pf-cli` / `pf-cli.exe` をそのまま実行できます（同梱の ggml ライブラリを隣から読み込みます）。ツールチェーンは不要です。モデル（GGUF）は下記の手順で Hugging Face から取得してください。

ソースからビルドする場合:

```sh
git clone --recursive https://github.com/sumeshi/privacy-filter-jp.cpp
cd privacy-filter-jp.cpp
cmake --preset release && cmake --build --preset release -j
```

GPU を利用する場合は `-DPF_VULKAN=ON` または `-DPF_CUDA=ON` を付与します。

ファインチューニング済みモデル（GGUF）は Hugging Face から取得します。

```sh
pip install huggingface_hub
huggingface-cli download sumeshi/privacy-filter-jp-GGUF privacy-filter-jp-f16.gguf --local-dir .
```

## Usage

CLI の基本用途は redact です。UTF-8 テキストを stdin から読み取り、推論完了後にマスク済みテキストを stdout に出力します。

```sh
echo "配送先：〒160-0022 東京都新宿区新宿3-99-88 サンプルマンション101号室" | \
  ./pf-cli redact privacy-filter-jp-f16.gguf
```

デフォルトでは検出した span を `***` に置換します。

```text
配送先：***
```

カテゴリ名を残したい場合は `--labels` を付けます。

```sh
echo "配送先：〒160-0022 東京都新宿区新宿3-99-88 サンプルマンション101号室" | \
  ./pf-cli redact privacy-filter-jp-f16.gguf --labels
```

```text
配送先：[ADDRESS]
```

よく使うオプション:

```sh
./pf-cli redact privacy-filter-jp-f16.gguf --threshold 0.6 --device cuda
cat input.txt | ./pf-cli classify privacy-filter-jp-f16.gguf --threshold 0.5
./pf-cli info privacy-filter-jp-f16.gguf
```

ソースビルドの場合は `./pf-cli` の代わりに `build/release/pf-cli` を使います。Windows PowerShell では `.\pf-cli.exe redact privacy-filter-jp-f16.gguf` の形で実行します。

プログラムから利用する場合は、[`include/pf.h`](include/pf.h) のフラット C API を使います。`pf_ctx` は不透明ハンドラで、バッファは呼び出し側が所有し、例外は API 境界を越えません。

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

`pf_classify` は検出した span（バイトオフセット・スコア・ラベル）を返します。しきい値未満の span は除外され、結果は `pf_entities_free` で解放します。

### 連続処理と検出の調整（develop）

複数文書を処理するときは `--jsonl` でモデルを一度だけ読み込めます。UTF-8 の各行を独立した文書として処理し、結果を行ごとに出力します。

```sh
printf '%s\n' '{"text":"Mail:taro@example.test"}' '{"text":"一行目\n二行目"}' | \
  ./pf-cli redact privacy-filter-jp-f16.gguf --jsonl --structured --labels
```

- 入力は文字列の `text` を持つ JSON オブジェクトです。文中の改行は `\n` にエスケープします。空行や不正なレコードで行番号を stderr に出して停止し、それまでの出力は残ります。
- `redact` はマスク後の `{"text":"..."}` のみを返し、他の入力フィールドは転記しません。`classify` は従来どおり UTF-8 バイト位置と検出文字列を含む配列を返します。検出結果には個人情報が含まれます。
- `--label-threshold private_email=0.4` で指定カテゴリの閾値だけを変更できます。8 ラベルの名前で複数指定できます。通常の閾値は 0.5 です。
- C API と CLI は、閾値を通った `private_person` 同士の間隔が半角・全角スペース1つなら1件にまとめ、低い方のスコアを使います。改行・読点・括弧をまたいで結合しません。検出済みの秘密情報の直前に `Bearer ` があれば接頭辞も隠します。
- `--structured` は ASCII のメール、HTTP(S) URL、日本の電話番号（全角・括弧・空白・+81 など）、`会員番号`・`service_account_id`・`X-API-Key`・`Authorization: Bearer` などを補足します。区切りのない電話番号には電話の項目名が必要です。短い出席者欄では他の少なくとも2名をモデルが検出したときに限り、未検出の姓を1件補います。ルール検出には閾値を適用せず、`"source":"rule"` と固定値 `"score":1` が付きます。実際の書式で誤検出や取りこぼしを確認してください。
- 大量の短文は `--jsonl --batch-tokens 256` でまとめて処理できます（指定範囲 1〜1024）。文書間の注意を遮断し、位置番号とラベル復号を文書ごとにリセットします。上限を超える文書は単独で処理します。最大64件を先読みするので、1件ずつ応答を待つ場合はこのオプションを省略してください。バッチの形による数値誤差で、閾値付近の検出が変わる可能性があります。
- Linux / macOS の CPU では既定で GGUF を読み取り専用でメモリマップします。使用中にファイルを直接上書き・切り詰めないでください。`PF_NO_MMAP=1` で従来の読み込みに戻せます。
- `--threads 4` は CPU スレッド数を指定します。`--window auto` は入力長とバックエンドが報告するメモリから上限を選びます。通常は 4096、auto では CPU 最大 8192、GPU 最大 16384 トークンです。メモリの厳しい環境では固定値を指定してください。
  長文ではウィンドウ幅による丸め誤差が予測に影響することがあります。Q8 などで結果を比較するときは `--window 4096` のように幅を揃えてください。

開発用には [GGUF の直接評価と学習手順](docs/finetuning-jp.md) を参照してください。

## Labels

対象とする 8 ラベルは次のとおりです。定義は [`label_space/jp-basic.json`](label_space/jp-basic.json) にあります。

| ラベル | 対象 |
|---|---|
| `private_person` | 個人名 |
| `private_address` | 住所 |
| `private_date` | 日付 |
| `private_email` | メールアドレス |
| `private_phone` | 電話番号 |
| `private_url` | URL |
| `account_number` | 顧客番号・契約番号などの識別子 |
| `secret` | API キー・トークンなど |

## Benchmark

回帰確認用データセット（`datasets/benchmark/`）での span 完全一致 micro F1 です。

現行ベンチマーク（`eval2.jsonl` / `challenge2.jsonl`、手書き 106 例）は現実的な条件を対象にしています: 複数段落の業務文書（署名ブロック付きメール・申込フォーム・問い合わせ対応ログ）、日本の電話番号フォーマット変種、日本特有の識別番号（マイナンバー・運転免許証番号・旅券番号・基礎年金番号・保険証記号番号。いずれも `account_number` に集約）、フリガナ併記の氏名、PII を含まない負例です。

| ベンチマーク | OpenAI ノンカスタム | 最新版（2026-07-03） |
|---|---:|---:|
| `eval2`（現実的な文書） | 0.366 | **0.717** |
| `challenge2`（blind held-out） | 0.400 | **0.693** |
| `challenge`（旧回帰確認 split） | 0.561 | **0.964** |

両列とも、同じスパン後処理（端のトリムと、連名・フリガナ区切りでの人名スパン分割）込みで測定しています。`OpenAI ノンカスタム` は、このリポジトリの日本語 fine-tune を入れていない `openai/privacy-filter` です。旧 split（`train`/`eval`/`challenge`、短文 56 行）は以前のローカル学習データとテンプレート由来の同一テキストを共有していたことが後から判明したため、過去に公表した smoke 数値は楽観的でした。旧 split は回帰確認用としてのみ残しています。また完全一致 F1 は厳格な指標で、`eval2` における最新版の残存エラーの大半は境界ズレであり、検出漏れではありません。

このベンチマークは依然小規模で、実運用精度を示すものではありません。最新版の f16 / q8 GGUF は [sumeshi/privacy-filter-jp-GGUF](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF) で公開しています。データセット設計と再現手順は [`docs/finetuning-jp.md`](docs/finetuning-jp.md) を参照してください。

## Fine-tuning

データセットの設計方針と再現手順（学習データ生成・ファインチューニング・評価・GGUF 変換・公開）は [`docs/finetuning-jp.md`](docs/finetuning-jp.md) にまとめています。日本語学習データは `datasets/jp-data` submodule で管理し、純合成の一部だけを同梱しています。

## License

本リポジトリは MIT License（[LICENSE](LICENSE)）です。

## Third-Party Licenses

- [json11](https://github.com/dropbox/json11/tree/2df9473fb3605980db55ecddf34392a2e832ad35) (CLI JSON, [MIT](third_party/json11/LICENSE.txt))
- フォーク元 [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp)（推論エンジン本体）: MIT License
- [ggml](https://github.com/ggml-org/ggml)（サブモジュール、推論エンジンの依存）: MIT License
- ベースモデル [OpenMed/privacy-filter-multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual)（[OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) のファインチューニング）: Apache License 2.0
- 学習データの一部に [Stockmark ner-wikipedia-dataset](https://github.com/stockmarkteam/ner-wikipedia-dataset)（CC-BY-SA 3.0）を利用
- 住所生成に[日本郵便の公開郵便番号データ](https://www.post.japanpost.jp/service/search/zipcode/download/)を利用
