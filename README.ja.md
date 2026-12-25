# kagiichi

[English](README.md) | **日本語**

kagiichi はタンパク質全体から低分子の結合部位を探索します。[Matcha](https://github.com/LigandPro/Matcha) でフラグメントライブラリをドッキングし、多様な構造のフラグメントが集まる部位を順位付けします。[ankyra](https://github.com/ytworks/ankyra) 用のボックスと [kagiana](https://github.com/ytworks/kagiana) 用の3次元クエリを出力し、`viewer.html` を手元のブラウザで開いて結果を確認できます。

**非商用研究向けです。** Frolova らの Matcha のコードと[重み](https://huggingface.co/LigandPro/Matcha)には [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) が適用されます。Matcha の利用時は[論文](https://arxiv.org/abs/2510.14586)を引用してください。Apache-2.0 は kagiichi 自身のコードに適用されます。化合物ライブラリの再配布時には提供元の利用条件を確認してください。

**主部位を探すには** `--search` を省略してください。通常推論でも `--inference batched` でも、既定の全体探索（`global`）で8ポーズすべてを使います。最上位候補のドッキング用ボックスは出力先の `sites/01/box.csv` です。

**GPCR での精度検証。** 評価用4構造の[全体探索](docs/benchmark.md#cuda-全件評価の結果)では主部位4件すべてが1位で的中し、アロステリック部位2件を外しました。[領域探索](docs/gpcr/search.md#領域探索の全件評価)ではアロステリック部位は上位5件で2件中1件に的中しましたが、主部位は上位3件で4件中1件でした。両方式とも総合目標は未達です。この小規模試験から他の標的での性能までは判断できません。

## GPU 1枚での実行

Linux x86-64、NVIDIA Container Toolkit を利用できる Docker、CUDA 12.8 対応ドライバーを使用します。リポジトリのルートでイメージをビルドしてください。ホスト側で結果を読めるよう、実行時には自分のユーザー ID を渡します。最初のコンテナで、版を固定した Matcha と ESM2 の重みを別ディレクトリに取得して SHA-256 を検証します。

```bash
docker build -t kagiichi:0.1 .
mkdir -p models results
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/models" --entrypoint python \
  kagiichi:0.1 scripts/fetch_models.py --models /models
```

カレントディレクトリに `protein.pdb` を置き、空いている GPU を選びます。コンテナには選択した1枚が `cuda:0` として見えます。既定では同梱ライブラリの全件が対象です。所要時間の確認には `--limit 256`、次に `--limit 1024` を指定し、別々の出力先を使ってください。

```bash
GPU=0
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --gpus "device=$GPU" --network none \
  -v "$PWD/models:/models:ro" -v "$PWD/protein.pdb:/input/protein.pdb:ro" \
  -v "$PWD/results:/results" kagiichi:0.1 predict \
  --receptor /input/protein.pdb --out /results/run --device cuda:0 --top-k 5 --seed 777
```

PDB または mmCIF の第1モデルから Cα のある標準アミノ酸残基を元の座標系で抽出します。出力 PDB の残基番号欄は符号を含めて4文字のため、対象残基の著者指定番号は −999～9999 に限ります。融合ドメインや不要な相手鎖は事前に除いてください。`--chain` を繰り返すと著者指定の鎖 ID を選べます。外部ライブラリは CSV をマウントし `--library` で指定します。列は `z_id,smiles` または `ID,SMILES` とし、一意の ID と必要な電荷状態の脱塩済み分子を用意してください。

中断後は同じコマンドに `--resume` を追加します。既定の `--batch-size 256` ごとに結果を保存し、失敗したバッチは分割します。前処理や推論の失敗、一部の立体異性体の失敗、幾何検査での除外は `fragment_status.csv` に記録します。採用ポーズがない立体異性体では、`reason` に検査項目別の除外数を記録します。1ポーズが複数項目で除外される場合があります。チェックポイントには立体異性体ごとの結果を保存し、`run_manifest.json` の `counts` にフラグメント単位、`variant_counts` に異性体単位の件数を記録します。完了済みの結果も再開時に整合性を確認します。出力ファイルを削除・編集した場合や、`--resume` が旧版のフラグメント表記を検出した場合は、`analyze` で保存済みポーズから別の出力先にレポートを再生成してください。再ドッキングは不要です。条件や入力を変える場合は新しい出力先で再実行してください。

高速化には `--inference batched` を追加します。この [Matcha の改変版](src/kagiichi/batched.py)（CC BY-NC 4.0）は、結合の回転と座標転送を複数ポーズ分まとめて処理します。どちらの方式も3段階を各10ステップ実行し、幾何検査前に1立体異性体あたり8ポーズを生成します。既定の `--inference matcha` は公式のソルバーを使います。

`--gpu-batch-tokens 15000` で同時に計算するポーズ数を調整します。1ポーズのトークン数は、受容体の残基数と、チェックポイント単位のバッチ内で最も大きなリガンドの原子数の合計です。上限を上げると GPU メモリの使用量が増えます。精度評価では全受容体に同じ推論方式とバッチ設定を使います。変更すると丸め誤差が変わり得るため、別の出力先を指定してください。

## 実験用の領域探索

既定の `--search global` は8ポーズすべてでタンパク質全体を探索します。`--inference batched` と組み合わせて `--search seeded` を指定すると、最大6ポーズを表面の異なるくぼみから開始します。`--search regional` は同じ初期位置を使い、割り当てた各ポーズの重心を全ステップで領域中心の4 Å 以内に保ちます。最低2ポーズは全体を探索します。バッチ推論に `--trace-stages` を加えると、除外ポーズを含めて各段階の重心と幾何検査4項目を記録します。

重みを用意する前に、探索領域の中心を CPU で確認できます。この座標は探索の開始点を決めるために使います。部位の予測に使うのは幾何検査を通った最終ポーズだけです。[7TRP の全件比較](docs/gpcr/search.md#7trp-の全件比較)では、領域探索でアロステリック部位の近傍に473ポーズが残りましたが、対応する候補は6位で上位5件から外れました。

```bash
uv run --locked kagiichi regions --receptor protein.pdb --out results/regions.csv
```

## 結果の利用

| 出力 | 内容 |
| --- | --- |
| `sites.csv` | 候補順位、ボックス座標、スコア、支持構造数、骨格数、密度、安定性 |
| `sites/01/box.csv` | 中心と各辺の全長を Å で表した `X,Y,Z,DX,DY,DZ` のデータ1行 |
| `sites/01/pharmacophores.csv` | リガンド側の特徴種、中心、二乗平均平方根半径、支持数、4.5 Å 以内の残基 |
| `sites/01/kagiana.csv` | 同時に観測された3点または2点。支持不足のときは省略 |
| `sites/01/residues.csv`、`representative_poses.sdf` | 残基ごとの接触構造数と、異なる骨格から選んだ最大10ポーズ |
| `viewer.html` | ボックス、特徴点、接触残基、ポーズを表示するオフライン [3Dmol.js](https://3dmol.org/) ビューアー |
| `run_manifest.json`、`checkpoints/` | 入力ハッシュ、設定、各バッチの時間、警告、採用ポーズ |

最上位候補には `01` 以下のファイルを使用します。スクリーニング用の `ID,SMILES` 列の CSV を用意し、以下で両ツールへの受け渡しを確認できます。

```bash
ankyra dock --engine unidock2 --pdb results/run/receptor.pdb --libpath compounds.csv \
  --boxfile results/run/sites/01/box.csv --resultpath docking_results --dry-run --json
kagiana validate --library compounds.csv --pharmacophore results/run/sites/01/kagiana.csv --json
```

全バッチの推論を終えた結果は、モデルを読み込まずに CPU で再解析できます。開発時の比較には `--method dbscan` または `--method hdbscan` を使います。DBSCAN は最大20,000ポーズです。

```bash
uv run --locked --extra compare kagiichi analyze --run results/run --out results/replay --method kde
```

## 結合部位の順位付け

明示された各立体異性体について8回のブラインドドッキングを行い、最終段で4種類の高速幾何検査に合格したポーズを集計します。同一構造の別 ID、立体異性体、ポーズを合わせて元構造ごとに最大1票とし、採用構造中の同一骨格の出現数の平方根で重みを割ります。原子マップ番号と冗長な絶対配置の表記は同一構造として扱い、鏡像体や AND・OR の立体化学グループは区別します。重原子重心を1 Å グリッドで平滑化し（ガウス分布の σ = 2 Å）、密度の山を Watershed で分けます。接触残基が重なる近隣の山は統合します。1部位に20構造以上かつ5骨格以上を要求するため、候補が5件未満のこともあります。

スコアは補正済みの支持票の合計です。安定性は構造の80%を固定シードで10回抽出し、3 Å 以内にピークが再現する割合です。いずれも結合親和性を示しません。ボックスは重原子の重み付き2.5～97.5パーセンタイルの両側に4 Å を加え、各辺を最小20 Å とします。RDKit の特徴種ごとにクラスタリングし、5種類以上の親構造がそれぞれ同一ポーズで全ペアの距離条件を満たす点をクエリに選びます。CSV に出力する丸め後の中心間距離を d とすると、kagiana の既定の許容範囲は d − 0.5 から d + 1.5 Å です。3点で条件を満たせない場合は2点で試し、どちらも満たせない場合はクエリの出力を省略します。評価手順と限界は [GPCR ベンチマーク](docs/benchmark.md)を参照してください。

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
