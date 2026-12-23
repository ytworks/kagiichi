# GPCR の結合部位ベンチマーク

リガンド結合型構造から受容体だけを取り出し、元のリガンドの位置を予測できるか検証する。
開発用2構造でクラスタリング方法と設定を決めてから、固定した4構造を評価する。
同一受容体に2つのリガンドがある場合も、受容体の推論は1回で済む。

| 用途 | PDB | 受容体 | 鎖（auth / label） | 主部位 | アロステリック部位 |
| --- | --- | --- | --- | --- | --- |
| 開発 | [2RH1](https://www.rcsb.org/structure/2RH1) | β2AR | A / A | CAU・I | |
| 開発 | [7TRP](https://www.rcsb.org/structure/7TRP) | M4 | R / A | IXO・G | IUE・F |
| 評価 | [9M1H](https://www.rcsb.org/structure/9M1H) | EP1 | A / A | P2E・E | |
| 評価 | [9EBI](https://www.rcsb.org/structure/9EBI) | A3 | R / A | Q8L・F | |
| 評価 | [7X2F](https://www.rcsb.org/structure/7X2F) | D1 | F / A | LDP・I | G4C・G |
| 評価 | [9EJZ](https://www.rcsb.org/structure/9EJZ) | M5 | R / F | ACH・H | A1BKS・G |

リガンド欄は成分ID・`label_asym_id` の順。mmCIF のまま正解を分けるので、
5文字の成分IDも区別できる。2RH1 は同じA鎖に融合した T4 リゾチーム
（`label_seq_id` 238–397）も除外する。座標系と著者の残基番号を維持し、
タンパク質は PDB の小数点以下3桁、正解の重原子は MOL V3000 で保存する。
結合次数は各 mmCIF の化学成分辞書から取得し、形式電荷は
[IXO](https://files.rcsb.org/ligands/download/IXO.cif) の N02 と
[ACH](https://files.rcsb.org/ligands/download/ACH.cif) の N1 を +1 とする。

## 実行手順

リポジトリ直下で実行する。取得と評価は CPU で動作する。
`prepare` は `benchmarks/gpcr/raw` に未取得の構造だけを RCSB から取得する。
`references/<PDB>/source.json` に出典と原本・受容体の SHA-256 を記録する。
Docker イメージの作成とモデルの取得は [README](../README.ja.md) を参照。

```bash
uv run --locked python scripts/benchmark_gpcr.py prepare
mkdir -p benchmarks/gpcr/predictions
```

次の例はホストで指定した GPU 1台だけを公開し、コンテナ内では `cuda:0` を使う。
`GPU` には空いている GPU の番号を指定する。正解と原本はコンテナに渡さない。
開発後は `SPLIT=test` に替えて同じコマンドを実行する。

```bash
GPU=0
SPLIT=dev
docker run --rm --gpus "device=$GPU" --network none \
    -v "$PWD/models:/models:ro" \
    -v "$PWD/benchmarks/gpcr/receptors:/benchmark/receptors:ro" \
    -v "$PWD/benchmarks/gpcr/predictions:/benchmark/predictions" \
    --entrypoint python kagiichi:0.1 scripts/benchmark_gpcr.py predict \
    --root /benchmark --split "$SPLIT" --models /models --seed 777
uv run --locked python scripts/benchmark_gpcr.py evaluate --split "$SPLIT"
```

`predict` は上位5候補を求め、各構造を順番に処理する。中断した実行には同じ設定で
`--resume` を追加する。動作確認で `--limit` を使う場合は、`predict` と `evaluate` の
両方で `--predictions` に本評価とは別の出力先を指定する。複数のクラスタリング
手法を比較するときも、手法ごとに `<出力先>/<PDB>/` を用意して評価する。

## 読み方

`predictions/evaluation-<split>/metrics.csv` にはリガンドごとに Top-1、3、5 の結果を記録する。
`summary.json` の分母は各集合の主部位とアロステリック部位に分ける。

- [DCA](https://pmc.ncbi.nlm.nih.gov/articles/PMC6602436/) は予測中心から最も近い正解リガンド重原子までの距離。
  4 Å 以下を的中とし、各順位上限で予測と正解を1対1に割り当てる。的中数を最大化し、
  同数の場合は順位の和、次に DCA の和が小さい組を選ぶ。
- `hit=False` の場合は診断用に DCA が最小の候補を記録する。候補ゼロの場合は数値欄を空欄にし、未的中として数える。
- `centroid_error` は予測中心と正解の重原子座標平均との距離（Å）。
  `coverage` は `box.csv` の直方体に含まれる正解重原子の割合で、境界も含む。
  `all_inside` と箱の体積 `volume`（Å³）を併記する。
- 正解リガンドの RDKit BaseFeatures 各点から、同じ種類で最も近い予測点までの距離を計算する。
  `median_feature_distance` は対応がある点の中央値（Å）で、対応なしの場合は空欄。
  `matched_features` と `reference_features` を併せて確認する。

評価目標は主部位の Top-3 が4件中3件以上、アロステリック部位の Top-5 が2件中1件以上、
かつ的中した主部位の Top-3 の箱が全重原子を収容すること。
`evaluate --split test --gate` は正解と照合する前に、指定した全構造の
`run_manifest.json` で標準ライブラリ31,577件の処理完了、乱数シード777、
上位5件以上の出力設定、全構造でのクラスタリング手法の一致を確認する。
前提条件を満たさない場合は理由を表示し、目標未達の場合と同じく終了コード1を返す。
試走の結果も `--gate` を外せば集計できる。
この小規模試験では、アポ構造や未知の受容体に対する性能までは判断できない。
[Matcha の学習データ](https://arxiv.org/pdf/2510.14586) に類似ポケットが含まれる可能性もある。
