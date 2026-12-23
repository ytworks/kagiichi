# kagiichi

[English](README.md) | **日本語**

## Enamine の化合物データ

[desalted.csv](data/enamine/desalted.csv) は Enamine の18ライブラリを統合し、
31,577個のZ番号を各1行にまとめた脱塩済みデータです。列は `z_id` と `smiles` です。
669件は立体情報を保持するために CXSMILES を使っています。CSV リーダーで読み取り、
空白以降も含めてフィールド全体を RDKit に渡してください。

CSV を再生成するには、元の ZIP ファイル18個を `../enamine-zips` に置いて実行します。

```bash
uv run scripts/desalt_enamine.py ../enamine-zips
```

入力ファイルの一覧、脱塩規則、検証方法は[データの説明](data/enamine/README.md)に記載しています。
元の ZIP ファイルはリポジトリに含めていません。

## 開発

Bash と [uv](https://docs.astral.sh/uv/) を用意し、リポジトリのルートで次のコマンドを実行します。

```bash
scripts/harness.sh
```

初回は必要に応じて uv が Python 3.12、Ruff 0.14.2、RDKit 2026.9.3 を取得します。
ハーネスは Python の静的検査と整形の確認を行い、`scripts/` と `src/` の各 Python
モジュールが 600 行以内か、日英 README の構成とコード例が揃っているかを調べます。
元の ZIP ファイルがなくても、変換コマンドのテストと統合 CSV の全件検査を実行できます。

コミット前にハーネスを実行してください。PR と `main` への push では GitHub Actions が
同じコマンドを実行します。開発とレビューの手順は [AGENTS.md](AGENTS.md) にあります。
