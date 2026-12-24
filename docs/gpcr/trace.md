# アロステリック部位を見失う段階の切り分け

[正式評価](../benchmark.md#cuda-全件評価の結果)の終了後に、2種類のリガンドがある
7TRP、7X2F、9EJZ を調べる。予測の各段階でフラグメント重心と正解リガンドの最近接重原子の
距離を測り、4 Å 以内を近傍とする。1ポーズが両方の近傍に入れば両方で数える。
この集計は部位の順位やボックスの的中率を表さない。正解を使って選んだ対照を含むため、
正式評価とは別の出力先に保存する。

## 標本の選び方

- `blind` は受容体によらず標準ライブラリからシード777で選んだ同じ64件。
  全異性体の各8ポーズを追う。3D化のシードに全件実行時の行番号を使うため、
  抽出後に行番号を振り直す `predict --limit 64` の再現には使えない。
- `control` は準備に成功した全異性体の1ポーズ目について初期位置を再現し、
  アロステリックリガンドの近傍から自然に始まるものをすべて選ぶ。
  8ポーズを通常どおり生成し、該当異性体の1ポーズ目だけを集計する。
  推論には両群をまとめて渡し、初期位置の上書きや正解リガンドの入力は行わない。

固定版 Matcha の[初期化処理](https://github.com/LigandPro/Matcha/blob/24f1578d5e5d56a5b81d0e9ca9a7563596fcfa7f/matcha/dataset/pdbbind.py#L105-L152)
は受容体の Cα の平均位置を原点に、各軸の標準偏差が5 Å の正規分布から初期並進を抽選する。
構造から決まる乱数シードを使い、拡張用の回転を元に戻して初期重心を得る。
2ポーズ目以降は回転可能結合数によって乱数の消費が変わるため、全件での再現対象を
1ポーズ目に限定した。追跡した各異性体では1ポーズ目の実測初期重心と照合し、
いずれかの軸の差が0.001 Å を超えたら集計を中止する。

## 再現手順

リポジトリ直下で、`benchmarks/gpcr` に受容体、正解、`batched/<PDB>/fragment_status.csv` を用意する。
出力先は新しいディレクトリを使う。次の例は [GPU イメージ](../../README.ja.md#gpu-1枚での実行)を使い、
初期位置の抽出と集計をホスト、追跡だけを CUDA で実行する。コンテナには正解をマウントしない。

```bash
GPU=0
TRACE=$(mktemp -d "$PWD/benchmarks/gpcr/trace.XXXXXXXX")
uv run --locked python scripts/trace_gpcr.py select --out "$TRACE"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --gpus "device=$GPU" --network none --entrypoint python \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/benchmarks/gpcr/receptors:/benchmark/receptors:ro" \
  -v "$PWD/scripts/trace_gpcr.py:/app/scripts/trace_gpcr.py:ro" \
  -v "$TRACE:/trace" kagiichi:0.1 \
  scripts/trace_gpcr.py trace --root /benchmark --out /trace
uv run --locked python scripts/trace_gpcr.py report --out "$TRACE"
```

`starts.csv` は初期位置の件数、`controls.csv` は追跡対象の ID。
`<PDB>.csv` は初期・各段終了時の重心と幾何検査4項目を記録する。初期と最終段では
重原子の座標平均、第1・第2段では次の段に渡す並進量（予測重心）を受容体座標系で使う。
`stages.csv` は段階ごとの近傍数と最短距離（Å）、`geometry.csv` は最終段の採用数と
各検査の不合格数。複数の検査に抵触したポーズは項目ごとに数える。
