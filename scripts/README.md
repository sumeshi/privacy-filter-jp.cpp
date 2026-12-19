# モデル開発用コマンド

[マスクするだけなら配布アプリ](../README.md) を使います。以下はリポジトリのルートから `uv run python scripts/…` で実行します。

| 入口 | 用途 |
|---|---|
| [train_jp.py](train_jp.py) | データ生成、検証、学習、GGUF 変換、評価までをまとめて実行 |
| [eval_gguf.py](eval_gguf.py) | 既存の GGUF の精度とマスク漏れを測定 |
| [bench_candidate.py](bench_candidate.py) | 同じモデルで 2 つの CLI の速度と精度を比較 |
| [publish_candidate.py](publish_candidate.py) | F16 と Q8 を照合。`--upload` を付けたときだけ Hugging Face の `develop` に公開 |

[実行例と前提条件](../docs/finetuning-jp.md) · [Python 依存関係](requirements.txt)

- [training/](training/) にデータ分割、学習、形式変換、量子化の処理があります。
- [evaluation/](evaluation/) にラベル対応、採点、変換前のモデルの評価処理があります。
- 合成データの生成器は [データセット側](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/develop/scripts) にあります。
