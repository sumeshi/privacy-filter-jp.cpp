# privacy-filter-jp.cpp

[English](README.md)

Privacy Filter JP は、日本語の文章から個人情報を検出してマスクするツールです。

マスキング用のモデル [sumeshi/privacy-filter-jp-GGUF](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF) は、[OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual) をベースに、日本語向けの追加学習を行ったものです。
学習データには、役職や敬称に隣接する氏名、建物名や部屋番号を含む住所、申込書や問い合わせログに現れる識別番号などを含めています。

## クイックスタート

ツールは [GitHub Releases](https://github.com/sumeshi/privacy-filter-jp.cpp/releases) から、推奨モデル（Q8、1.64 GB）は [Hugging Face](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/resolve/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/privacy-filter-jp-q8.gguf?download=true) から取得できます。

### GUI（Windows のみ）

1. `privacy-filter-jp.exe` をダブルクリックして起動します。
2. **Download recommended model (1.64 GB)** をクリックしてモデルを取得します。
3. **Select local Q8…** で取得したモデルを選択します。
4. **Select file…** で UTF-8 の `.txt` ファイルを選択します。
5. 処理結果は元のファイルと同じフォルダーに保存されます。同梱の [`sample.txt`](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/8b9fae444f7a94b08d8ae290f3da3e1c01dbcb51/samples/sample.txt) を選んだ場合のファイル名は `sample.masked.txt` です。

`privacy-filter-jp-q8.gguf` が実行ファイルと同じフォルダーにある場合は自動で読み込まれるため、手順2と3は省略できます。

### CLI

`privacy-filter-jp-q8.gguf` を `pf-cli` と同じディレクトリに置くか、`--model PATH` でパスを指定してください。

次のコマンドで `sample.txt` をマスクし、結果を `sample.masked.txt` に保存します。

```sh
./pf-cli mask sample.txt
```

`redact` はマスク後の本文を標準出力に書き出します。`--labels` を付けると、`***` の代わりに `[PERSON]` などの種類別のラベルに置き換えます。
`classify` は検出した文字列、種類、位置を JSON で返します。位置は UTF-8 のバイト単位です。

```sh
./pf-cli redact sample.txt --labels
./pf-cli classify sample.txt
```

その他のオプションは `./pf-cli --help` を参照してください。

## 評価

3つの Q8 モデルを同じ CLI で比較しました。全ラベルのしきい値を 0.5 に揃え、構造化データの補完ルールを無効にしています。

F1 は検出範囲と種類がともに一致した場合を正解とし、見落としや誤検出が少ないほど 1 に近づきます。右の2列は、各モデルの F1 に対する Privacy Filter JP の相対差です。

| 評価データ | [OpenAI Privacy Filter](https://huggingface.co/LocalAI-io/privacy-filter-GGUF/tree/935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a) | [OpenMed Multilingual](https://huggingface.co/LocalAI-io/privacy-filter-multilingual-GGUF/tree/97a8fa7afd35eee8578594cbb6d4c8662faaba06) | [Privacy Filter JP](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) | 対 OpenAI | 対 OpenMed |
| --- | ---: | ---: | ---: | ---: | ---: |
| JP v1 holdout | 0.536 | 0.451 | **0.869** | +62.2% | +92.9% |
| Sumi test | 0.470 | 0.318 | **0.602** | +28.3% | +89.4% |
| Sumi ood | **0.703** | 0.352 | 0.592 | -15.8% | +68.4% |

### Privacy Filter JP Datasets

[評価セット v1](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/14e8b1c0f62316b4aecc12345f7a9fb914046baf/benchmark/v1) は、氏名、住所、電話番号、メールアドレス、日付、URL、識別番号、認証情報の8種類を対象としています。開発には一般文書52件と表記ゆれの確認用64件を使いました。

モデル比較用の `holdout` は54件で、うち45件に計98か所のマスク対象があります。以下の「漏れのない文書」は、マスク対象を含む文書のうち、対象の文字をすべてマスクできた件数です。

| モデル（Q8） | F1（95% 信頼区間） | マスクできた対象文字 | 漏れのない文書 | 余分にマスクした文字 |
| --- | ---: | ---: | ---: | ---: |
| OpenAI | 0.536 (0.4095–0.6490) | 1,070 / 1,392 | 25 / 45 | 87 / 1,319 |
| OpenMed | 0.451 (0.3421–0.5492) | 860 / 1,392 | 17 / 45 | 59 / 1,319 |
| JP | 0.869 (0.7922–0.9348) | 1,369 / 1,392 | 39 / 45 | 25 / 1,319 |

### Sumi

[NagaYu の Sumi](https://huggingface.co/datasets/NagaYu/sumi-ja-pii-corpus/tree/c7cc4536f00d78d00504c33ea14cc74931764014) は、架空の個人情報を使った日本語の評価データです。業務文書（`test`、2,000件）と、法令や文学作品などに個人情報を挿入した文書（`ood`、520件）を別々に評価しました。

| 区分 | モデル（Q8） | F1（95% 信頼区間） | マスクできた対象文字 | 漏れのない文書 | 余分にマスクした文字 |
| --- | --- | ---: | ---: | ---: | ---: |
| test | OpenAI | 0.470 (0.4628–0.4764) | 144,178 / 179,365 | 72 / 2,000 | 57,943 / 723,107 |
| test | OpenMed | 0.318 (0.3123–0.3235) | 105,828 / 179,365 | 3 / 2,000 | 64,535 / 723,107 |
| test | JP | 0.602 (0.5967–0.6079) | 164,414 / 179,365 | 557 / 2,000 | 65,836 / 723,107 |
| ood | OpenAI | 0.703 (0.6825–0.7221) | 23,248 / 27,437 | 187 / 520 | 1,047 / 158,133 |
| ood | OpenMed | 0.352 (0.3299–0.3729) | 17,687 / 27,437 | 70 / 520 | 1,975 / 158,133 |
| ood | JP | 0.592 (0.5706–0.6124) | 23,911 / 27,437 | 237 / 520 | 4,312 / 158,133 |

マスク対象のない2,000件（`negatives`）のうち、1か所以上をマスクした文書は、OpenAI が992件、OpenMed が1,737件、JP が1,634件でした。

`ood` で JP が誤検出した1,362か所のうち、996か所は氏名として検出したものです。

### 日付を除いた場合の比較

[Sumi](https://huggingface.co/datasets/NagaYu/sumi-ja-pii-corpus/blob/c7cc4536f00d78d00504c33ea14cc74931764014/README.md#L77-L116) が日付として正解に含めるのは生年月日だけです。[Privacy Filter JP](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/14e8b1c0f62316b4aecc12345f7a9fb914046baf/labels.json#L26-L29) は個人にひもづく予約日や申込日も対象とします。[OpenAI の公式評価例](https://github.com/openai/privacy-filter/blob/f7f00ca7fb869683eb732c010299d901457f19c3/examples/data/sample_eval_five_examples.jsonl#L1-L4) でも、特定の人への連絡日や連絡期限に `private_date` が付いています。

同じ文書と推論結果を使い、正解と予測の両方から `private_date` を除いて F1 を再集計しました。

| 評価データ | OpenAI | OpenMed | JP | 対 OpenAI | 対 OpenMed |
| --- | ---: | ---: | ---: | ---: | ---: |
| JP v1 holdout | 0.558 | 0.390 | **0.852** | +52.7% | +118.6% |
| Sumi test | 0.498 | 0.349 | **0.642** | +28.9% | +83.9% |
| Sumi ood | **0.729** | 0.327 | 0.580 | -20.5% | +77.3% |

日付を除くと、マスク対象のない2,000件で誤検出があった文書は、OpenAI が654件、OpenMed が1,481件、JP が1,453件でした。

<details>
<summary>評価方法と適合率・再現率</summary>

[評価時のコード](https://github.com/sumeshi/privacy-filter-jp.cpp/tree/d01d753c97a0f23abcb392910c681de4b6b21eba) で `pf-cli classify --model-only --threshold 0.5` を CPU で実行しました。CLI の共通の境界処理を適用し、[モデルごとのラベル名](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/d01d753c97a0f23abcb392910c681de4b6b21eba/scripts/evaluation/labels.py) を揃えた後、文書ごとに開始位置・終了位置・種類を照合します。正解に対応しない予測はすべて誤検出に数えます。全種類の正解数、誤検出数、見落とし数を合計して micro F1 を算出します。相対差は丸める前の値から計算しています。文字単位の集計では種類を問いません。

[Sumi の10種類のラベル](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/14e8b1c0f62316b4aecc12345f7a9fb914046baf/scripts/convert_sumi.py) は、氏名、住所、電話番号、メールアドレス、日付、識別番号の6種類に対応付けました。注釈の範囲は変更していません。

| 評価データ | モデル | 適合率 | 再現率 | 正解数 | 誤検出数 | 見落とし数 |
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

95% 信頼区間は、文書単位で復元抽出を1万回繰り返したブートストラップ法によるものです。同じ文型の繰り返しや実文書との違いは反映されません。

同じモデルと設定で2回測定し、全項目と日付を除いた結果を同時に集計した2回目の値を掲載しています。1回目と2回目で、OpenMed の `holdout` の F1 は 0.448 から 0.451、JP の `negatives` の誤検出文書数は1,633件から1,634件に変わりました。

公開済みの `holdout` は複数のモデルの比較に使用しています。同梱の学習用9,818件と照合したところ、本文の一致はどちらのデータセットも0件でした。注釈をラベルに置き換え、数字や空白、全角・半角などを揃えると、同じ文型は `holdout` に1件、Sumi に0件ありました。

この照合には学習時に生成したデータが含まれていません。生成分も含めて[旧版の分割処理](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/0d9a517e3f2888adf051dd3863c9c9b87a2c98c7/scripts/training_data.py)を再現すると、`holdout` 54件中6件と同じ文型が学習側に残りました。公開モデルの学習時に実際に何件重複していたかは未確認です。

</details>

## ビルド

CMake 3.25 以上と C++17 対応コンパイラを使用します。リポジトリのルートで以下を実行すると、CLI のビルドと単体テストができます。

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --output-on-failure
```

### モデルの比較

[uv](https://docs.astral.sh/uv/) と curl を使用します。Sumi の評価データを取得し、3つのモデルを `runs/models` に保存します。データとモデルの SHA-256 を照合してから評価します。

```sh
uv run --directory datasets --group parquet scripts/convert_sumi.py
uv run scripts/bench_candidate.py --compare-models runs/models --holdout --external datasets/generated/sumi --exclude-label private_date
```

### 追加学習

OpenMed のモデルを追加学習し、検証損失が最も低かった時点の重みを F16 版と Q8 版に変換します。`--out` には新しいディレクトリを指定してください。

```sh
uv run --group train scripts/train_jp.py --out runs/japanese
uv run scripts/bench_candidate.py --candidate runs/japanese/privacy-filter-jp-q8.gguf
```

検証用の文書は文型ごとに学習用から分け、各文型から最大4件を使います。初回に [NVIDIA の合成業務文書246件とデジタル庁の条文24件](https://github.com/sumeshi/privacy-filter-jp-datasets/blob/develop/README-JP.md#追加学習時のモデル選択)を取得し、モデル選択にのみ使います。検証損失は各文書の全文で計算した損失の平均です。比較する際は、計算方法と検証データの SHA-256 が一致していることを確認してください。

学習せずにデータの内訳と重複を確認するには、次のコマンドを実行します。`--internal-validation` を付けると外部の270件を除外できます。

```sh
uv run --group validation scripts/train_jp.py --check-data --out runs/split
```

生成した学習用ファイルを再利用するには、`--reuse-data runs/split/data` と新しい出力先を指定します。同梱のデータは現在の `datasets` から読み込みます。`--records` は名簿や連絡記録など2,500件、`--context` は同じ日付・姓・番号を個人向けと一般向けの文で使い分けた1,200組を、分割後の学習用データに追加します。Sumi は外部評価にのみ使用します。

`--compare-epochs` を付けると、各エポックの重みと Q8 を保存し、学習終了後に開発用の180件で現行 Q8 と比較します。出力先直下のモデルは従来どおり検証損失が最小のものです。

`--candidate` は、現行 Q8 と候補を開発用の180件（一般文書52件、表記ゆれ64件、文脈の検証用64件）で比較します。これまでマスクできていた個人情報が1文字でも露出するとエラーを返します。

`--diagnose` を加えると、新たに漏れた文字と新たにマスクできた文字を種類別に集計します。漏れた文字のうち、しきい値を 0 に下げてマスクできる文字数も表示します。この診断は合否に影響しません。

CPU のみで学習する場合は `--group train-cpu` を使います。比較・学習のどちらも、CLI が `build/release/pf-cli` 以外にある場合は `--cli PATH` で指定できます。

## 注意事項

評価には架空の個人情報を使用しています。実際の文書では見落としや誤検出が起こり得ます。

## ライセンス

- [推論エンジン](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/LICENSE) — MIT
- [モデル](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) — Apache 2.0

このソフトウェアは以下のプロジェクトをもとに作成されています。開発者の皆さまに感謝いたします。

- [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp)
- [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter)
- [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual)
