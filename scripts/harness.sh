#!/usr/bin/env bash
# ローカルと CI で同じ検査をすべて実行し、失敗をまとめて返す。
set -u
cd "$(dirname "$0")/.." || exit 1

status=0
run() {
    printf '== %s\n' "$1"
    shift
    "$@" || status=1
}

ruff=(uvx ruff@0.14.2)
python=(uv run --no-project --python 3.12 python)

run "Ruff lint" "${ruff[@]}" check .
run "Ruff format" "${ruff[@]}" format --check .
run "モジュールの行数" "${python[@]}" scripts/check_module_size.py
run "日英 README の対応" "${python[@]}" scripts/check_readme_pair.py
run "脱塩と統合 CSV のテスト" uv run --no-project --python 3.12 --with rdkit==2026.9.3 \
    python -m unittest discover -s tests
exit "$status"
