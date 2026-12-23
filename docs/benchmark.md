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

今回の CUDA 検証と同じ入力かどうかは、リポジトリ直下で
`shasum -a 256 -c docs/gpcr/inputs.sha256` を実行すると確認できる。
[入力の記録](gpcr/inputs.sha256)には標準 CSV、RCSB の原本6件、リガンドと不要な鎖を
取り除いた受容体6件を含めた。RCSB の更新で原本が変わった場合は、受容体座標や
正解リガンドへの影響を確認してから結果を比較する。

次の例はホストで指定した GPU 1台だけを公開し、コンテナ内では `cuda:0` を使う。
`GPU` には空いている GPU の番号を指定する。正解と原本はコンテナに渡さない。
開発後は `SPLIT=test` に替えて同じコマンドを実行する。

```bash
GPU=0
SPLIT=dev
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --gpus "device=$GPU" --network none \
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

ベンチマークの `predict` は本体に `--allow-geometry-miss` を渡す。少なくとも1異性体を
推論し、推論エラーがなく、全ポーズが幾何検査で除外された場合は次の受容体に進む。
一部の前処理失敗は許容し、診断評価の `summary.json` に `no_valid_poses` として
受容体別の内訳を残す。正式評価の `--gate` には完了したレポートが必要。
候補がゼロで推論エラーを含む場合は、診断でも正常な未的中に数えない。
全件が前処理に失敗した場合や、結果を判別するための記録が欠けている場合もエラーとする。
ある異性体で8ポーズすべての座標が非有限、または全検査の成否を判定できるポーズが
1つもない場合は、その異性体の推論失敗として記録する。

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
さらに、受容体、各出力、全バッチの SHA-256 を照合し、チェックポイントを1バッチずつ
読みながらフラグメント ID と順序、件数、採用ポーズ数を確認する。全構造がこの検査を
通過するまでは正解リガンドを読み込まない。実行記録自体は信頼できる場所に保管すること。
CPU 再解析を正式評価する場合は、`--predictions` に再解析した結果の親ディレクトリ、
`--source-predictions` に元の推論結果の親ディレクトリを指定する。
各 PDB の元の実行記録と再解析時に保存したハッシュが一致する必要がある。
前提条件を満たさない場合は理由を表示し、目標未達の場合と同じく終了コード1を返す。
試走の結果も `--gate` を外せば集計できる。
この小規模試験では、アポ構造や未知の受容体に対する性能までは判断できない。
[Matcha の学習データ](https://arxiv.org/pdf/2510.14586) に類似ポケットが含まれる可能性もある。

## CUDA 全件評価の条件

予測と採点には `63505d6` の Python コードを使用する。開発用、評価用ともに標準ライブラリの全31,577件を
入力し、乱数シード777、1バッチ256件、各立体異性体の最終段8ポーズ、重み付き KDE と
Watershed、最大5候補で固定する。前処理や推論の失敗は採用数と分けて報告する。
動作確認用の少数件の出力は別ディレクトリに保存し、全件の集計から除外する。

Linux amd64、Docker Engine 29.6.1 でビルドし、PyTorch 2.9.1+cu128、CUDA 12.8、
RDKit 2026.09.3、Gemmi 0.7.5 を使用した。実行環境は NVIDIA RTX PRO 6000 Blackwell
Server Edition 1枚、ドライバー 595.112.07。イメージの ID は
`sha256:d1a599da55d8e4ea1f557886f09cc1947fcfc7c99d0de68d28dfe582f18695b5`。
一般ユーザーでの起動を検査し、ネットワークを無効にした推論コンテナには
重み、受容体、予測の出力先だけをマウントした。

## 開発用2構造での Mac 予備試験

標準ライブラリからシード777で同じ64件を抽出した。立体異性体は計67件で、
受容体ごとに最終段536ポーズを評価した。予測には正解リガンドを渡していない。
Matcha の固定版と検証済み重みを使い、Mac 上の試験に限って PyTorch 2.15.0 の
MPS で推論できるようデバイス処理を変更した。バッチは32件、倍精度テンソルは
単精度に変換し、幾何検査は CPU で実行した。製品の CLI は CUDA 専用。

| 受容体 | 採用された構造数 | 採用ポーズ数 | 候補数 | 主部位 | アロステリック部位 |
| --- | --- | --- | --- | --- | --- |
| 2RH1 | 38 | 146 | 1 | 1位、DCA 1.29 Å | 評価対象外 |
| 7TRP | 0 | 0 | 0 | 未的中 | 未的中 |

2RH1 の中心は (−30.371, 9.150, 6.906) Å で、CAU の重原子重心との距離は
0.86 Å。各辺20 Å の箱に22重原子すべてが収まった。同じ種類の予測点までの
距離は正解の14特徴点で中央値2.26 Å。トップ候補の箱は ankyra の Vina と
Uni-Dock2 の `--dry-run` で中心・辺長が一致し、3点のクエリは kagiana の
`validate` を通過した。

同じポーズで再解析すると、2RH1 は重み付き KDE と DBSCAN で同じ箱になり、
HDBSCAN では支持数の条件を満たす候補がなかった。標準に KDE と Watershed を
選んだ理由は、骨格ごとの重みを密度に反映でき、隣り合う密度ピークを分けられるため。
この規模では手法間の精度差を判断できない。

7TRP は全件が幾何検査で除外された。別途4件で検査の内訳を記録したところ、
32ポーズすべてが原子間衝突と体積重複の両方に抵触した。
全件が `geometry_rejected` となると本体 CLI は既定で実行記録とステータスを残して
終了コード1を返す。診断用の `evaluate` ではこのケースも分母に含めた。
不完全な実行や推論失敗は集計で未的中扱いにしない。

追加の切り分けとして、重原子が7個以下の146件からシード777で64件を抽出し、
同じ条件で 7TRP を再試験した。8件から10ポーズが検査を通ったが、部位の採用条件
（20構造以上かつ5骨格以上）を満たす候補はなかった。上表の結果とこの試験は別に扱う。
