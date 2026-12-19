# 開発ガイド

[アプリをダウンロードして使う](README.md) · [学習と評価](docs/finetuning-jp.md) · [モデルの版を確認する](docs/models.md)

## 変更する場所

| やりたいこと | 場所 |
|---|---|
| Windows 画面やコマンドを変更する | [app/](app/) の `windows.cpp`、`windows.rc`、`pf-cli.cpp` |
| マスク処理・ルールを調整する | [mask.cpp](app/mask.cpp) と [structured.cpp](app/structured.cpp) は画面と CLI で共通 |
| 推論処理を変更する、アプリに組み込む | [src/](src/) と [C API](include/pf.h) |
| 学習や評価を行う | [scripts/](scripts/) · [学習データの生成元](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/develop) |
| 回帰テストを追加する | [tests/](tests/) · [評価データ](datasets/benchmark/) |
| 推奨モデルや配布内容を更新する | [packaging/](packaging/) · [配布ワークフロー](.github/workflows/release.yml) |

## 最小ビルド

C++17 と CMake 3.25 以上を使用します。アプリだけならサブモジュールは ggml だけで十分です。

```sh
git clone -b develop https://github.com/sumeshi/privacy-filter-jp.cpp
cd privacy-filter-jp.cpp
git submodule update --init ggml
cmake --preset release
cmake --build --preset release --config Release --parallel 4
ctest --test-dir build/release -C Release -LE model --no-tests=error --output-on-failure
```

Linux では `build/release/pf-cli`、Visual Studio では `build/release/Release/` に実行ファイルができます。
GPU で使う場合は configure 時に `-DPF_CUDA=ON` か `-DPF_VULKAN=ON` を追加します。
ライブラリだけなら `-DPF_BUILD_TOOLS=OFF -DPF_BUILD_TESTS=OFF` を指定できます。

C API では `pf_load` で作成したコンテキストを使い回します。`pf_classify` の位置は UTF-8 バイト単位です。
結果を `pf_entities_free`、最後にコンテキストを `pf_free` で解放してください。CLI の `--structured` はアプリ側の機能です。

## テスト

```sh
git submodule update --init datasets/jp-data
uv run python -m unittest discover -s tests
uv run python -m unittest discover -s datasets/jp-data/tests
PF_TEST_GGUF=/path/to/model.gguf uv run python tests/test_cli.py
```

`PF_TEST_CLI` で別の実行ファイルを指定できます。`tests/reference/` はトークナイザーや中間出力の照合用、
`tests/performance/` は速度測定用、`tests/fuzz/` は異常入力のテスト用です。
`src/unicode_data.inc` を再生成するときは Python 3.13 で `uv run --python 3.13 python src/gen_unicode.py > src/unicode_data.inc` を実行します。

## 配布版の確認

```sh
cmake --preset release-portable
cmake --build --preset release-portable --config Release --parallel 4
cmake --install build/release-portable --config Release --component app --prefix build/package
uv run --python 3.13 python packaging/check.py build/package
```

配布用ビルドは x86-64 CPU ごとのライブラリを同梱し、起動時に選択します。
`develop` への push で **Packages** が Windows と Linux のアーカイブを作成し、展開した状態で検査します。
手動実行、リリース時、または先頭コミットのメッセージに `[q8]` がある push では、
推奨 Q8 の SHA-256 と実際のマスク結果も確認します。モデルはアーカイブに入りません。
通常の push と手動実行の成果物は Actions の Artifacts だけに残ります。

## 公開前の確認

1. [学習ガイド](docs/finetuning-jp.md) に従って候補を検証します。モデル変更時は Hugging Face の `develop` に同時に登録した Q8、F16、モデルカードを照合します。
2. [model.json](packaging/model.json) のリビジョンとハッシュを記録し、README と [モデル案内](docs/models.md) のリンク・評価値を更新します。`[q8]` を付けて両 OS の配布物を確認します。
3. モデルの公開時は Hugging Face の対象コミットを明示し、2 ファイルと正式版用の説明をまとめて `main` に反映します。公開後に両方のハッシュを確認します。旧版のコミット ID は復元用に残します。
4. 安定版の案内を新しいパッケージに合わせ、GitHub で検証済みのコードをリリースします。GitHub Release の公開イベントでのみ、両 OS の検査に合格したアーカイブと照合用ファイルを添付します。

GitHub のリリースと Hugging Face の `main` 更新は独立した操作です。既存の公開物は上書きしません。

## ライセンス

アプリとフォーク元の [privacy-filter.cpp](https://github.com/localai-org/privacy-filter.cpp) は [MIT](LICENSE) です。
[ggml](https://github.com/ggml-org/ggml) と [json11](third_party/json11/LICENSE.txt) のライセンスも配布物の `licenses/` に含めます。
モデルとデータの条件は [学習ガイド](docs/finetuning-jp.md) を参照してください。
