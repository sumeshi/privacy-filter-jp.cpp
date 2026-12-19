# どのモデルを使えばいい？

初めて使う場合は、アプリと一緒に届く **`START.txt` の Q8** をダウンロードしてください。
Windows アプリの「Q8 をブラウザーで取得」も同じファイルを開きます。
Q8 は約 1.64 GB、F16 は約 2.82 GB です。同じ学習結果を異なる精度で保存したもので、両方を取得する必要はありません。

## アプリの版とモデルの版を調べる

Windows ではウィンドウのタイトルにアプリの版と推奨 Q8 のコミット ID の先頭 8 桁を表示します。
コマンド版は `./pf-cli --version` で推奨ファイルの URL と SHA-256 を表示します。
手動で指定した別のファイルの版を調べるには、そのファイルのハッシュを確認します。

| 表示 | 意味 |
|---|---|
| GitHub のリリースタグ | アプリの版。開発用の配布物ではソースのコミット ID を表示 |
| Hugging Face の [main](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/main) | 公開中のモデル。版を指定しないダウンロードはこちら |
| Hugging Face の [develop](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/develop) | 次の公開候補。新しい候補を送ると指し先が変わる |
| Hugging Face のコミット ID | その時点のモデル一式を特定する値。[この開発版で検証したモデル](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/tree/f98bcea385221dfb8ce3019a5afb5a88f5e75dce) は `f98bcea3…` |
| SHA-256 | ダウンロードした 1 ファイルが配布元と一致するか確認するための値 |

アプリの更新とモデルの更新は別々です。ブランチが更新されても手元のモデルは変わりません。
`jp-01` や `jp-02` は学習時に付けたローカルのフォルダー名です。ダウンロードの際に指定する必要はありません。

## 更新するとき

新しいアプリは別のフォルダーに展開してください。新旧の `model.json` の `q8.sha256` が同じなら、以前の Q8 を引き続き使えます。
違う場合は新しい `START.txt` のリンクから取得します。ファイル名だけでは区別できません。
以前の組み合わせに戻すには、前のアプリとその `model.json` に記載されたモデルを使います。

Windows の画面では選んだファイルを自動照合します。CLI で自分の GGUF を使う場合は、次の結果と `model.json` の値を比較できます。

```powershell
Get-FileHash .\privacy-filter-jp-q8.gguf -Algorithm SHA256
```

```sh
sha256sum privacy-filter-jp-q8.gguf
```

## マスク精度の読み方

[推奨モデルの公開評価](https://huggingface.co/sumeshi/privacy-filter-jp-GGUF/blob/f98bcea385221dfb8ce3019a5afb5a88f5e75dce/README.md) は CPU で `--structured --label-threshold private_address=0.85` を指定した結果です。ファイル操作でもこの設定を使います。

| 評価セット | 完全一致 F1 | 隠せた個人情報の文字数 | 全箇所を隠せた文書 | 余分に隠した文字数 |
|---|---:|---:|---:|---:|
| eval2（調整用） | 0.979 | 1,353 / 1,353 | 44 / 44 | 12 / 1,184 |
| challenge2（最終確認用） | 0.885 | 1,375 / 1,392 | 40 / 45 | 25 / 1,319 |

完全一致 F1 は検出範囲と種類の両方を照合します。文字数は種類によらず実際に隠れる範囲を数えます。
文書の分母は個人情報を含むものだけです。最終確認では 45 文書のうち 5 文書に取りこぼしがありました。
少数の合成例での結果なので、利用する書式でも確認してください。
