# 日本語 fine-tuning 方針

`privacy-filter-jp.cpp` の目的は、元の `privacy-filter.cpp` が持つ 8 カテゴリの PII 検知能力を維持しつつ、日本語住所・日本語氏名・日本語業務文脈の span 境界を fine-tuning で強化することです。

## 一括実行（develop）

リポジトリのルートで実行します。Python 3.13 と CMake 3.25 以上を推奨します。既存の `.venv` があれば `uv venv` は省略してください。

```sh
git submodule update --init --recursive
cmake --preset release
cmake --build --preset release -j4
uv venv --python 3.13
uv pip install --torch-backend=auto -r scripts/requirements.txt
uv run python scripts/train_jp.py --out runs/jp-01
```

`train_jp.py` は同梱の合成データと benchmark/train に加えて日本郵便の CSV と Stockmark の ner.json を取得し、住所・人名・ログなどを生成します。出力先に既存のディレクトリは指定できません。データ検証後、OpenMed/privacy-filter-multilingual をベースに 3 エポック学習し、F16 と Q8 GGUF を出力してそれぞれ eval2 で評価します。外部へのアップロードは行いません。

- 取得済みのファイルを使う場合は `--base-model /path/to/base --ken-all /path/to/utf_ken_all.csv --stockmark /path/to/ner.json` を指定します。`--synthetic-only` は日本郵便・Stockmark の取得を省略し、文書に少数のサンプル住所を使う動作確認用です。ベースモデルは別途必要です。
- `--device cuda` は GGUF 評価用です。CUDA 対応ビルドには configure 時に `-DPF_CUDA=ON` を追加します。学習デバイスは Transformers が選択します。BF16 対応 CUDA では BF16、その他は FP32 を使います。
- `--sampling group_by_length` は近い長さの文書をまとめ、動的パディングを減らします。サンプル順やバッチ内の構成も変わるため、標準の `--sampling random` と同じ条件で精度を比較してください。小型モデルでの CPU 検証では高速化と同時に検証損失の増加が見られました。
- 分割前に全ファイルを通して同一テキストを一意化します。外側の空白差は吸収し、同一テキストへの矛盾するアノテーションはエラーになります。標準の `--split template` は PII の内容をラベルで、周囲の数字列を共通記号で置換して同じ形の文を同一グループに保持します。検証割合は概算です。生成元や言い換えまで分離する保証はありません。個別の `finetune_jp.py` で `--split text` を選ぶと一意化後に行単位で分割できます。

## 対象ラベル

- `private_person`
- `private_address`
- `private_email`
- `private_phone`
- `private_date`
- `account_number`
- `private_url`
- `secret`

強化の中心は `private_person` と `private_address`。その他 6 ラベルは、元モデルの能力維持と日本語文脈での回帰確認が目的です。

## 方針

- 実在 PII は使わない。
- 学習データ生成・外部データ変換スクリプトは `datasets/jp-data/` submodule で管理する。
- 純テンプレート生成・手書き架空ケースの JSONL は `datasets/jp-data/generated/` で再配布する。
- `private_email` 等 6 ラベルは、base model の既存 BIOES ラベル（`EMAIL`, `PHONE`, `URL`, `DATE`, `BANKACCOUNT`, `PASSWORD` など）に alias して既存 classifier row を再利用する。新規重複ラベルは追加しない（`scripts/finetune_jp.py`）。
- 日本特有の識別番号（マイナンバー・運転免許証番号・旅券番号・基礎年金番号・保険証記号番号・在留カード番号・口座番号）は新ラベルを作らず `account_number` に集約する。ラベル空間を変えないので、モデルサイズ・推論速度は変わらない。
- 住所・氏名だけに寄せすぎず、structured PII の合成データも混ぜる。
- 短文だけでなく、複数 PII が混在する長文ビジネス文書（メール署名・申込フォーム・議事録・対応ログ等、150〜600 文字）も学習させる。Runtime は halo-window で長文を処理するため、学習分布を実文書に近づける。
- PII を含まない負例（金額・型番・バージョン・エラーコード等の数値を含む業務文）を混ぜ、過検知を抑える。日付は base model の `DATE` 挙動と矛盾しないよう負例から除外する。
- 追加学習を重ねるのではなく、ベースモデルからフルミックスで 1 回だけ fine-tuning する（one-shot）。
- `challenge` split を見て調整した場合、その split は blind held-out score として扱わない。

## データソース

| 対象 | ソース | スクリプト |
|---|---|---|
| `private_person` | Stockmark `ner-wikipedia-dataset`（CC-BY-SA 3.0） | `datasets/jp-data/scripts/convert_stockmark_ner.py` |
| `private_person`（一般氏名・フリガナ・連名・ローマ字） | 純テンプレート生成（`pii_values.py` の氏名プール） | `datasets/jp-data/scripts/gen_synthetic_person_jp.py` |
| `private_address` | 日本郵便の郵便番号データ（実在地名）+ 架空の丁目・番地・建物名 | `datasets/jp-data/scripts/gen_synthetic_address_jp.py` |
| `private_date` / `account_number` | 純テンプレート生成 | `datasets/jp-data/scripts/gen_synthetic_date_id_jp.py` |
| `private_phone`（日本の全番号形式） / `account_number`（日本特有 ID） | 純テンプレート生成 | `datasets/jp-data/scripts/gen_synthetic_phone_id_jp.py` |
| structured PII | 純テンプレート生成 | `datasets/jp-data/scripts/gen_synthetic_structured_pii_jp.py` |
| 長文複合文書（メール・フォーム・議事録等、複数 PII） | テンプレート合成（住所は生成済み住所 JSONL を再利用） | `datasets/jp-data/scripts/gen_synthetic_docs_jp.py` |
| 負例（PII なし業務文） | 純テンプレート生成 | `datasets/jp-data/scripts/gen_synthetic_negative_jp.py` |
| ログ / .env / key=value 形式の PII | 純テンプレート生成 | `datasets/jp-data/scripts/gen_synthetic_log_pii_jp.py` |
| 名簿、折り返し連絡、受付記録、設定例、紛らわしい負例 | 合成データ各500件 | `datasets/jp-data/scripts/gen_synthetic_records_jp.py` |
| 境界回帰ケース | 純テンプレート生成 | `datasets/jp-data/scripts/gen_synthetic_boundary_jp.py` |

共有の架空 PII 値ライブラリは `datasets/jp-data/scripts/pii_values.py`（氏名 79×81 プール、電話番号は携帯/固定 2〜4 桁局番/050/0120/0570/+81/全角/括弧/区切りなし、日本特有 ID 8 種）。生成 JSONL の検証は `datasets/jp-data/scripts/validate_jsonl.py`（offset・ラベル・重複・ベンチマークへのリーク検査）。

Stockmark 由来の変換済み JSONL はこのリポジトリでも submodule でも再配布しない。必要な環境でスクリプトを実行して生成する。

## データ生成

```sh
git submodule update --init datasets/jp-data
mkdir -p datasets/jp-data/generated runs/pf-jp

python3 datasets/jp-data/scripts/gen_synthetic_address_jp.py \
  --out datasets/jp-data/generated/synthetic_address_jp.jsonl \
  -n 4000 --seed 3

python3 datasets/jp-data/scripts/gen_synthetic_date_id_jp.py \
  --out datasets/jp-data/generated/synthetic_date_id_jp.jsonl \
  -n 2000 --seed 1

python3 datasets/jp-data/scripts/gen_synthetic_structured_pii_jp.py \
  --out datasets/jp-data/generated/synthetic_structured_pii_jp.jsonl \
  --per-label 1200 --seed 2

python3 datasets/jp-data/scripts/gen_synthetic_boundary_jp.py \
  --out datasets/jp-data/generated/synthetic_boundary_jp.jsonl \
  -n 3000 --seed 4 \
  --exclude datasets/benchmark/train.jsonl datasets/benchmark/eval.jsonl \
    datasets/benchmark/challenge.jsonl datasets/benchmark/eval2.jsonl \
    datasets/benchmark/challenge2.jsonl

python3 datasets/jp-data/scripts/convert_stockmark_ner.py \
  --out datasets/jp-data/generated/stockmark_ner_jp.jsonl \
  --require-entity

python3 datasets/jp-data/scripts/gen_synthetic_phone_id_jp.py -n 4000 --seed 11
python3 datasets/jp-data/scripts/gen_synthetic_person_jp.py -n 4000 --seed 12
python3 datasets/jp-data/scripts/gen_synthetic_negative_jp.py -n 2000 --seed 13
python3 datasets/jp-data/scripts/gen_synthetic_docs_jp.py -n 3000 --seed 14 \
  --address-file datasets/jp-data/generated/synthetic_address_jp.jsonl
python3 datasets/jp-data/scripts/gen_synthetic_log_pii_jp.py -n 1500 --seed 15
python3 datasets/jp-data/scripts/gen_synthetic_records_jp.py -n 2500 --seed 16

# 生成後の検証（offset・ラベル・ベンチマークへのリーク）
python3 datasets/jp-data/scripts/validate_jsonl.py \
  datasets/jp-data/generated/*.jsonl \
  --against datasets/benchmark/eval2.jsonl datasets/benchmark/formats.jsonl datasets/benchmark/challenge2.jsonl
```

`gen_synthetic_docs_jp.py` は `--address-file` の住所プールを使うため、住所生成の後に実行する。ファイルを指定した場合、欠落や有効な住所がない場合はエラーになる（省略時のみ組み込みの架空住所を使う）。

純合成データは `datasets/jp-data/generated/` に同梱済みなので、fine-tuning の smoke run だけなら追加生成は不要です。住所データと Stockmark 変換データを使う場合だけ、上記スクリプトでローカル生成します。各生成スクリプトの `--out` は省略可能です。省略時は script 位置を基準に `datasets/jp-data/generated/` へ出力します。

## Fine-tuning

ベースモデルからフルミックスで 1 回だけ学習する（既存 fine-tune の継続学習はしない）。`synthetic_address_jp.jsonl` は 8000 版と重複クラスなので混ぜない。`--max-length 384` は長文複合文書（最大 ~470 文字 ≒ 0.6 token/文字）をカバーする値。

```sh
python3 scripts/finetune_jp.py --base-model <base-hf-checkpoint> \
  --data datasets/benchmark/train.jsonl \
    datasets/jp-data/generated/synthetic_address_jp.jsonl \
    datasets/jp-data/generated/synthetic_boundary_jp.jsonl \
    datasets/jp-data/generated/synthetic_date_id_jp.jsonl \
    datasets/jp-data/generated/synthetic_structured_pii_jp.jsonl \
    datasets/jp-data/generated/stockmark_ner_jp.jsonl \
    datasets/jp-data/generated/synthetic_person_jp.jsonl \
    datasets/jp-data/generated/synthetic_phone_id_jp.jsonl \
    datasets/jp-data/generated/synthetic_docs_jp.jsonl \
    datasets/jp-data/generated/synthetic_negative_jp.jsonl \
    datasets/jp-data/generated/synthetic_log_pii_jp.jsonl \
    datasets/jp-data/generated/synthetic_records_jp.jsonl \
  --exclude-templates datasets/benchmark/eval2.jsonl datasets/benchmark/formats.jsonl datasets/benchmark/challenge2.jsonl \
  --out runs/pf-jp/model-ft \
  --epochs 3 --lr 1e-4 --batch-size 8 --max-length 384
```

12GB VRAM で OOM する場合は `--batch-size 4` に下げる。

`train_jp.py` は上記の `--exclude-templates` を自動指定します。評価文との本文重複は検証時にエラーになります。さらに、PII をラベルに、数字列を共通記号に置き換えたときに評価文と同じ形になる行を、学習・検証の分割前に取り除きます。除外数のみを表示します。

## 開発版 Q8 の比較

公開した Q8 の重みを固定して比較できます。次のコマンドは `develop` のビルドと `uv` 環境を使用します。

```sh
uv run hf download sumeshi/privacy-filter-jp-GGUF privacy-filter-jp-q8.gguf \
  --revision 78475438e390e339d3f019b8295dd0870943d34f --local-dir runs/q8-7847543
model=runs/q8-7847543/privacy-filter-jp-q8.gguf
uv run python scripts/eval_gguf.py --model "$model" --structured \
  --label-threshold private_address=0.85 --batch-tokens 256 --gold datasets/benchmark/formats.jsonl
```

`formats.jsonl` は表記ゆれの確認用に別途作成した開発用64件（うち負例16件）です。`eval2` と同じく改善に使用します。新しい訓練データは次の学習から使われます。この Q8 は追加データの生成前に学習したものです。

`uv run python scripts/bench_candidate.py --model "$model" --baseline /path/to/old/pf-cli` は旧版、現行版、現行版の `--batch-tokens 256` を同じ CPU 設定で比較します。各版を予熱してから `eval2` と `formats` の116件を交互の順で3回測定し、起動と JSON 処理を含む中央値を表示します。従来隠せていた正解の PII 文字が露出すると失敗します。予測本文は保存しません。

GitHub Actions の `ci` で `develop` を選び `q8` を指定すると、モデルの SHA-256 を照合し、同一ランナー上で `7efb1ed` と比較します。`develop` への push 時は先頭コミットのメッセージに `[q8]` を含めても実行できます。最終評価時に限り `holdout`（push 時は `[holdout]` を併記）を指定すると `challenge2` の集計も実行します。

## GGUF の直接評価

`eval_gguf.py` は Python 標準ライブラリとビルド済み CLI だけで動きます。通常は 1 プロセスに JSONL を渡します。CLI が返す UTF-8 バイト範囲を元の文字列と照合し、Unicode 文字位置と正規化ラベルに変換します。対象外のラベルもマスクされるため、誤検出の集計から除外しません。

```sh
model=runs/jp-01/privacy-filter-jp-f16.gguf
python3 scripts/eval_gguf.py --model "$model"
python3 scripts/eval_gguf.py --model "$model" --structured
python3 scripts/eval_gguf.py --model "$model" --tune
python3 scripts/eval_gguf.py --model "$model" --label-threshold private_email=0.4
python3 scripts/eval_gguf.py --model "$model" --single --cli /path/to/old/pf-cli
```

デフォルトの評価対象は eval2 です。`--tune` は閾値 0 の予測を 0.05 刻みで再集計し、ラベルごとに完全一致 F1、同点時は再現率、次に現行閾値との近さで候補を選びます。現在の閾値で正解の PII を一部でも隠している予測を捨てる候補は除外します。さらに候補の組み合わせで CLI を再実行し、今まで隠せた正解の各文字をすべて隠せていて、micro F1 も低下しない場合だけ提案と比較表を表示します。実行には最大3回の推論を使います。`--out` に保存するのは元の閾値の結果です。少数例への過適合を避け、設定確定後に限り `--gold datasets/benchmark/challenge2.jsonl` で集計します。ブラインド評価には `--tune` と行別の予測保存を使いません。

- PII character recall は正解の PII 文字のうち隠れた割合です。
- fully masked spans と fully masked positive documents は正解の全範囲を隠せた割合を個々の span と PII を含む文書単位で集計します。
- non-PII character overmask rate は正解の PII 以外の文字のうちマスクされた割合です。
- 上記の指標は検出範囲の和集合を使い、ラベル違い・重複を区別しません。完全一致 F1 はラベルも照合します。未注釈の個人情報についての安全性は評価できません。

`--out FILE` にはマスク前の全文が残ります。通常は集計結果のみを出力してください。旧 CLI は文字列のエスケープが不完全な場合があるため、JSON が壊れていれば評価を停止します。

### HF チェックポイントの確認

HF の argmax とスパン統合、GGUF の制約付き Viterbi と閾値処理は異なります。配布物の指標には上記の GGUF 直接評価を使います。


```sh
python3 scripts/run_pf_hf.py --model runs/pf-jp/model-ft \
  --input datasets/benchmark/eval2.jsonl \
  --out runs/pf-jp/eval2.pred.jsonl

python3 scripts/eval_spans.py \
  --gold datasets/benchmark/eval2.jsonl \
  --pred runs/pf-jp/eval2.pred.jsonl
```

## 学習済みの GGUF を評価して develop に公開

手元の `runs/jp-01/` にある学習済みの2ファイルを使います。こちらの手順で再学習は行いません。

```sh
git pull --ff-only --recurse-submodules
cmake --build --preset release -j4
uv run python scripts/publish_candidate.py runs/jp-01
```

上のコマンドはローカル検証のみです。F16 と Q8 の構造・分類器・量子化形式を照合し、両方を CPU で `eval2` 評価します。使用する設定は `--structured --label-threshold private_address=0.85`、その他は既定の 0.5 です。住所閾値は eval2 に基づく候補で、CLI の既定値は変わりません。

旧 Q8 のヘッダーが重複している場合、元の F16 から一時ファイルを再生成します。テンソル領域が元の Q8 とバイト単位で一致した場合だけ一時ファイルを使います。元ファイルは保持されます。作業用に Q8 1個分の空き容量が必要です。

```sh
# 未ログインの場合のみ。モデルリポジトリへの書き込み権限が必要です。
uv run hf auth login
uv run python scripts/publish_candidate.py runs/jp-01 --upload
```

`--upload` は検証後、[モデルリポジトリの develop](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/develop) に GGUF 2点と実測値・SHA-256 を含む README だけを1コミットで送信し、リモートのハッシュを確認します。既存の main は変更しません。公開リポジトリでは develop も公開されます。評価用の本文、個別の予測、学習データは送信しません。設定を固定した後の最終評価に限り `--challenge2` を追加すると、集計結果もモデルカードに含めます。

このスクリプトは既定で HTTP（LFS）を使います。Xet を使う場合は `HF_HUB_DISABLE_XET=0` を指定します。
旧版などで `session.new_upload_commit` が `No such file or directory (os error 2)` で止まった場合は、同じ学習済みファイルで次のように再試行できます。元のコマンドに `--challenge2` があった場合は再度付けてください。最後に `Verified` とコミット ID が表示されれば、両ファイルの SHA-256 が一致しています。

```sh
env HF_HUB_DISABLE_XET=1 uv run python scripts/publish_candidate.py runs/jp-01 --upload
```

## リリース用 GGUF 変換と公開

```sh
python3 scripts/convert.py \
  --model runs/pf-jp/model-ft \
  --outfile runs/pf-jp/privacy-filter-jp-f16.gguf \
  --name privacy-filter-jp

python3 scripts/publish_hf.py \
  --model privacy-filter-jp \
  --gguf runs/pf-jp/privacy-filter-jp-f16.gguf \
  --repo <org-or-user>/privacy-filter-jp-GGUF \
  --upload
```

## サニティチェック

```sh
python3 -m json.tool label_space/jp-basic.json >/dev/null
python3 -m py_compile \
  scripts/finetune_jp.py scripts/run_pf_hf.py scripts/eval_spans.py \
  datasets/jp-data/scripts/pii_values.py \
  datasets/jp-data/scripts/gen_synthetic_address_jp.py \
  datasets/jp-data/scripts/gen_synthetic_date_id_jp.py \
  datasets/jp-data/scripts/gen_synthetic_structured_pii_jp.py \
  datasets/jp-data/scripts/gen_synthetic_boundary_jp.py \
  datasets/jp-data/scripts/gen_synthetic_person_jp.py \
  datasets/jp-data/scripts/gen_synthetic_phone_id_jp.py \
  datasets/jp-data/scripts/gen_synthetic_docs_jp.py \
  datasets/jp-data/scripts/gen_synthetic_negative_jp.py \
  datasets/jp-data/scripts/validate_jsonl.py \
  datasets/jp-data/scripts/make_benchmark_v2.py \
  datasets/jp-data/scripts/convert_stockmark_ner.py
```

## JSONL と offset

```jsonl
{"text":"山田太郎さんの住所は東京都千代田区丸の内1丁目99番99号です。","spans":[{"start":0,"end":4,"label":"private_person"},{"start":10,"end":29,"label":"private_address"}]}
```

- offset は Unicode 文字単位（`start` は含む、`end` は含まない）。UTF-8 byte offset ではない。
- Runtime の C API / CLI が返す offset は upstream と同じ UTF-8 byte offset なので、学習・評価データの offset と混同しない。

## Span 境界方針

- 住所 span には住所本体を含める。`住所：` 等のラベル文字列・郵便番号/建物名/部屋番号は自然な場合は含める。
- 氏名 span には氏名本体のみ含める。敬称・役職・会社名・部署名は含めない。

## 評価とベンチマーク split

`datasets/benchmark/{train,eval,challenge}.jsonl` の 3 split を使う。`challenge` は最終確認用で、学習や閾値調整には使わない。今回の初期版は例外的に `challenge` の誤りを boundary 改善の診断に使ったため、現行の結果は blind held-out score ではなく smoke/回帰確認値として扱う。数値・免責事項は [README.md](../README.md) と HF 上のモデルカードを参照。

なお、初期版の `synthetic_boundary_jp.jsonl` は旧 `eval`/`challenge` と同一テキストを含んでいた（train-test 汚染）ことが後から判明した。旧 split に対する公表値はこの点でも楽観的であり、smoke 値として扱う。現行の boundary 生成器は重複排除と `--exclude` によるベンチマーク除外を行う。

2026-07-03 版の手作りベンチマークとして `datasets/benchmark/{eval2,challenge2}.jsonl`（各 50 行超、全 8 ラベル・長文複合文書・電話フォーマット変種・日本特有 ID・フリガナ・負例・境界トラップを収録。ソースは `datasets/jp-data/scripts/make_benchmark_v2.py`）を追加した。調整・エラー分析には `eval2` を使い、`challenge2` は blind held-out として行単位の誤り確認をしない。旧 3 split は回帰確認用に残す。ベンチマークと学習データの重複は `validate_jsonl.py --against` で機械的に排除している。

## 注意事項

- 完全な匿名化を保証しない。
- 英語や一般 multilingual の精度はこのフォークではベンチマークしていない（base model 由来）。
