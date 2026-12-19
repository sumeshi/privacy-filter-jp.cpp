# Privacy Filter JP

日本語の文章に含まれる氏名・住所・電話番号などを、手元の PC で `***` に置き換えます。
文書を外部に送信せず、モデルを取得した後はオフラインで使えます。Python や GPU は不要です。

```text
お問い合わせは taro@example.test までお願いします。
                    ↓
お問い合わせは *** までお願いします。
```

**元のファイルはそのまま残ります。** 見落としや誤検出があるので、共有前にはマスク後の内容を確認してください。

## ダウンロード

アプリは GitHub、モデルは Hugging Face で配布します。**このページはファイル選択に対応した開発版の手順です。**

| 必要なもの | 入手先 |
|---|---|
| Windows 64 ビット | [Actions の Packages](https://github.com/sumeshi/privacy-filter-jp.cpp/actions/workflows/release.yml?query=branch%3Adevelop) → `privacy-filter-jp-cli-windows-x86_64` |
| Linux x86-64 | [Actions の Packages](https://github.com/sumeshi/privacy-filter-jp.cpp/actions/workflows/release.yml?query=branch%3Adevelop) → `privacy-filter-jp-cli-linux-x86_64` |
| 日本語モデル Q8（共通、約 1.64 GB） | [推奨モデルをダウンロード](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true) |

GitHub にログインし、緑のチェックが付いた実行の **Artifacts** から OS に合うものを選びます。
ダウンロードした ZIP の中に、アプリの ZIP または `.tar.gz` と照合用の `.sha256` があります。
中のアーカイブも展開し、`START.txt` が見えるフォルダーを開きます。

[従来の安定版（コマンド操作）](https://github.com/sumeshi/privacy-filter-jp.cpp/releases/latest) は [安定版の使い方](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/20260703.5/README-ja.md) と [公開モデル](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/main) をご利用ください。

## Windows で使う

1. `privacy-filter-jp.exe` をダブルクリックします。DLL と `lib` も同じフォルダーに残してください。
2. 初回は「Q8 をブラウザーで取得」からモデルを保存し、「モデルを選択」で開きます。上のリンクから取得済みなら、そのファイルを選ぶだけです。元のファイル名で `.exe` の隣に置くと、次回から自動で見つかります。
3. 「ファイルを選んでマスク」で同梱の `sample.txt` を選びます。自分の文書を使うときは、画面に **UTF-8 の .txt** を 1 件ずつドロップすることもできます。
4. 同じフォルダーにできた `sample.masked.txt` を開きます。既存のファイルは上書きしません。

## Linux で使う

モデル `privacy-filter-jp-q8.gguf` を `pf-cli` と同じフォルダーに置き、そこで実行します。

```sh
./pf-cli mask sample.txt
cat sample.masked.txt
```

別の場所にあるモデルは `./pf-cli mask input.txt --model /path/to/model.gguf` で指定できます。
Windows のコマンド版も `.\pf-cli.exe mask sample.txt` で動きます。

## サンプル文書で試す

どちらも実行ファイルと同じフォルダーにあります。以前の配布物を使っている場合は、下のリンク先で **Download raw file** を選んで保存できます。

| 入力 | 試せる内容 | 出力 |
|---|---|---|
| [sample.txt](packaging/sample.txt) | メールアドレス 1 件を含む短文 | `sample.masked.txt` |
| [scan_doc_ja.txt](packaging/scan_doc_ja.txt) | 配送先変更・請求・問い合わせ履歴・ログを含む架空の業務文書（約 4,000 字） | `scan_doc_ja.masked.txt` |

長文では、同じ氏名や電話番号が繰り返し登場する箇所と、ログ内の認証情報を原稿と見比べてみてください。

## もっと詳しく

- [コマンドの使い方](docs/cli.md) — パイプ、ラベル置換、JSONL の一括処理、検出位置の取得
- [モデルの選び方](docs/models.md) — 推奨版、更新方法、バージョンの確認、評価結果
- [開発とビルド](CONTRIBUTING.md) · [学習と評価](docs/finetuning-jp.md) · [English](docs/english.md)

[privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp) をベースにした日本語向けのツールです。
アプリのライセンスは [MIT](LICENSE) です。モデルの利用条件は [Hugging Face](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF) で確認できます。
