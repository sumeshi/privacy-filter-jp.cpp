# コマンドで使う

[配布物とモデルの入手](../README.md) · [対応モデル](models.md)

以下は展開先での例です。Windows では `./pf-cli` を `.\pf-cli.exe` に置き換えてください。
日本語をパイプする場合は入力・出力ともに UTF-8 の環境を使います。文字化けする場合は `mask` で直接ファイルを処理できます。

## ファイルのマスク

```sh
./pf-cli mask input.txt
./pf-cli mask another.txt --model /path/to/model.gguf
```

`mask` は UTF-8 のテキストを 1 件読み、原稿と同じ場所に `input.masked.txt` を作ります。
出力先が存在する場合、入力が空の場合、バイナリや不正な UTF-8 を読み込んだ場合はエラーで停止します。
モデルの指定を省くと実行ファイルの隣の `privacy-filter-jp-q8.gguf` を読みます。
Windows の画面は推奨 Q8 のみ、CLI は互換 GGUF も扱えます。CLI のモデルは[ハッシュで確認](models.md)できます。

## 標準入力と標準出力

```sh
model=privacy-filter-jp-q8.gguf
./pf-cli redact "$model" --structured --label-threshold private_address=0.85 < input.txt
echo '宛先：taro@example.test' | ./pf-cli redact "$model" --structured --labels
./pf-cli classify "$model" --structured < input.txt
./pf-cli info "$model"
```

- `redact` は検出箇所を `***` に置き換えます。`--replacement '●'` で記号を変更できます。`--labels` を付けると `宛先：[EMAIL]` のように種類を出力します。
- **`classify` の出力には元の個人情報が含まれます。** 検出文字列、種類、スコア、開始・終了位置を JSON 配列で返します。位置は UTF-8 のバイト単位で、終了位置は含みません。
- `info` はモデルの構造、`--version` はアプリの版と推奨モデルを表示します。
- ファイルモードと同じ検出設定は `--structured --label-threshold private_address=0.85` です。従来の `redact` と `classify` は指定しなければルール補完なし、全ラベルのしきい値 0.5 で動きます。

## 複数の文書をまとめて処理する

```sh
printf '%s\n' '{"text":"宛先：taro@example.test"}' '{"text":"一行目\n二行目"}' |
  ./pf-cli redact "$model" --jsonl --structured --labels
```

`--jsonl` は 1 行 1 文書として処理し、モデルを一度だけ読み込みます。各行の `text` は文字列にします。
`redact` は処理後の `text` だけを返し、他の入力フィールドを転記しません。
空行や不正な JSON があると行番号を標準エラー出力に表示して停止します。処理済みの行は出力に残ります。

短文が大量にある場合は `--batch-tokens 256` でまとめて処理できます（1〜1024、最大 64 件先読み）。
上限を超える文書は単独で処理します。応答を 1 行ずつ待つ場合はこの指定を省きます。
バッチの大きさやウィンドウ幅による丸め誤差で、しきい値付近の結果が変わる場合があります。

## 検出の調整

| オプション | 動作 |
|---|---|
| `--threshold 0.5` | モデルのしきい値。高くすると見落としが増える場合があります |
| `--label-threshold private_email=0.4` | 特定のラベルのしきい値を上書き。複数指定可 |
| `--structured` | メール、URL、電話番号、会員番号、認証情報などの表記をルールで補完 |
| `--threads 4` | CPU スレッド数。省略時は自動 |
| `--window 4096` | 1 回の推論で処理するトークン数。`auto` はメモリに応じて調整 |
| `--device cpu` | 配布版は CPU。CUDA・Vulkan は[ソースからビルド](../CONTRIBUTING.md) |

しきい値を指定できる 8 種類は `private_person`、`private_address`、`private_email`、`private_phone`、
`private_date`、`private_url`、`account_number`、`secret` です。
ルールによる補完にはしきい値が適用されません。`classify` では `"source":"rule"` と固定スコア 1 で区別できます。

Linux / macOS の CPU では通常、モデルを読み取り専用でメモリマップします。
実行中のモデルファイルは上書きしないでください。`PF_NO_MMAP=1` を設定すると通常の読み込みに戻せます。
