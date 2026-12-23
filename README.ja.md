# kagiichi

[English](README.md) | **日本語**

現在、このリポジトリには kagiichi の開発用ツールが入っています。

## 開発

Bash と [uv](https://docs.astral.sh/uv/) を用意し、リポジトリのルートで次のコマンドを実行します。

```bash
scripts/harness.sh
```

初回は必要に応じて uv が Python 3.12 と Ruff 0.14.2 を取得します。
ハーネスは Python の静的検査と整形の確認を行い、`scripts/` と `src/` の各 Python
モジュールが 600 行以内か、日英 README の構成とコード例が揃っているかを調べます。

コミット前にハーネスを実行してください。PR と `main` への push では GitHub Actions が
同じコマンドを実行します。開発とレビューの手順は [AGENTS.md](AGENTS.md) にあります。
