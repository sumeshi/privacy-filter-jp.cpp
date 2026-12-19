# 日本語モデルの学習と評価

[コマンド一覧](../scripts/README.md) · [ビルド手順](../CONTRIBUTING.md) · [推奨モデルと評価結果](models.md)

以下は Linux でリポジトリのルートから実行する例です。既存の GGUF を評価するだけなら、推論 CLI をビルドして「評価」に進んでください。

## 1. 学習の準備

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --parallel 4
uv venv --python 3.13
uv pip install --torch-backend=auto -r scripts/requirements.txt
```

既存の `.venv` を使う場合は `uv venv` を省きます。学習用の依存関係はアプリの利用には不要です。

## 2. 学習する

```sh
uv run python scripts/train_jp.py --out runs/contact-records
```

`--out` は新しい作業フォルダーにします。名前は自由で、モデルの公開バージョンには影響しません。
[OpenMed/privacy-filter-multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual) から学習を始め、既存の学習結果は上書きしません。
生成データは `data/`、変換前の重みは `model-ft/`、配布候補は `privacy-filter-jp-f16.gguf` と `privacy-filter-jp-q8.gguf` に保存します。

- 既定は 3 エポック、学習率 `1e-4`、バッチサイズ 8、最大長 384。メモリが不足する場合は `--batch-size 4` を試します。
- 学習デバイスは Transformers が選びます。`--device cuda` は変換後の評価に使う指定で、CUDA 版 CLI が必要です。
- `--base-model DIR --ken-all FILE --stockmark FILE` で取得済みのデータを使えます。`--synthetic-only` は日本郵便と Stockmark の取得を省く動作確認用です。ベースモデルは必要です。
- `--sampling group_by_length` では近い長さをまとめて処理します。順序も変わるため、既定の `random` との比較では精度も確認します。

[データセット](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/develop) が合成例を生成します。
学習前に文字位置、重複、評価データとの重なりを検査します。個人情報をラベルに置き換え、数字列を正規化したときに評価文と同型になる行は除外します。
残った行を文型ごとに学習用と検証用に分けます。言い換えまで完全に分離できる保証はありません。

正解データの形式は [サンプル](../datasets/samples/jp_sample.jsonl) と [8 ラベルの定義](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/develop/labels.json) を参照してください。
JSONL の正解は Unicode 文字位置、CLI の検出結果は UTF-8 バイト位置です。採点時に変換して検出文字列と照合します。

## 3. 評価する

学習直後の自動評価は CLI の既定設定です。配布アプリの補完ルールと住所のしきい値を含めた評価は、次のように行います。

```sh
model=runs/contact-records/privacy-filter-jp-q8.gguf
uv run python scripts/eval_gguf.py --model "$model" --structured --label-threshold private_address=0.85
uv run python scripts/eval_gguf.py --model "$model" --structured --label-threshold private_address=0.85 \
  --gold datasets/benchmark/formats.jsonl
```

| データ | 使い方 |
|---|---|
| `eval2`（52 文書） | 通常の業務文書と境界の改善。評価コマンドの既定値 |
| `formats`（64 文書） | 表記ゆれや誤検出しやすい例の確認 |
| `challenge2`（54 文書） | 設定を確定した後の集計のみ。予測の個別保存や調整には使用しない |
| `eval` と `challenge` | 過去に学習用の文型と重複した旧データ。回帰確認用 |

完全一致 F1 に加え、個人情報を隠せた文字数、全体を隠せた範囲・文書、余分に隠した文字数を比較します。
`--out predictions.jsonl` の出力は元の文書を含むため、取り扱いに注意してください。
しきい値の検討には `uv run python scripts/eval_gguf.py --model "$model" --tune` を使えます。
既存の検出で隠せていた正解の文字が露出する設定は提案しません。

速度を比べるには `uv run python scripts/bench_candidate.py --model "$model" --baseline /path/to/old/pf-cli` を実行します。
同じ CPU 上で、旧 CLI、現在の CLI、現在の CLI の `--batch-tokens 256` を比較します。
旧 CLI にも JSONL、補完ルール、ラベルごとのしきい値のサポートが必要です。
`eval2` と `formats` の計 116 文書を予熱後に交互に 3 回測り、起動と JSON 処理を含む中央値を表示します。

## 4. 公開候補を検証する

```sh
uv run python scripts/publish_candidate.py runs/contact-records
```

この段階ではローカルで F16・Q8 の構造、分類器、量子化対象、SHA-256、評価結果を確認します。
ヘッダーに重複がある旧 Q8 は一時ファイルを作り、テンソルのバイト列が一致した場合だけ使います。
最後の集計を含める場合は `--challenge2` を付けます。

Hugging Face の **公開ブランチ `develop` に送るときだけ**、書き込み権限を持つアカウントで次を実行します。

```sh
uv run hf auth login
uv run python scripts/publish_candidate.py runs/contact-records --challenge2 --upload
```

モデル 2 点と評価表を含むモデルカードが 1 コミットで公開されます。
完了時の `Verified` の後に出る ID が Hugging Face のリビジョンです。
学習データや予測本文は送信しません。`main` とアプリの推奨版は変わりません。
切り替えの手順は [公開前の確認](../CONTRIBUTING.md#公開前の確認) にあります。

## 利用条件

ベースモデルは Apache License 2.0、[Stockmark](https://github.com/stockmarkteam/ner-wikipedia-dataset) のデータは CC BY-SA 3.0 です。
住所の生成には [日本郵便の郵便番号データ](https://www.post.japanpost.jp/service/search/zipcode/download/) を使います。
外部データや変換結果を再配布する前に各提供元の条件を確認してください。
