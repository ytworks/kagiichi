# Enamine 脱塩済み化合物データ

[desalted.csv](desalted.csv) は、Enamine の18ライブラリに含まれる33,701件を
Z番号ごとにまとめた、ヘッダー付きの UTF-8 CSV です。データは31,577行あり、
Z番号の数値部分の昇順に並びます。構造が同じでもZ番号が異なるものは別の行に残します。

| 列 | 内容 |
|---|---|
| `z_id` | SDF の `Catalog ID` にあるZ番号。文字列として扱います。 |
| `smiles` | 脱塩後の単一成分の立体情報を含む canonical SMILES。立体化学の AND・OR グループを持つ669件には CXSMILES を使います。 |

CXSMILES の拡張部は空白の後に続き、カンマを含む場合があります。
CSV の引用符を解釈できるリーダーを使い、列全体を RDKit に渡してください。

```python
import csv

from rdkit import Chem

with open("data/enamine/desalted.csv", encoding="utf-8", newline="") as source:
    for row in csv.DictReader(source):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            raise ValueError(row["z_id"])
```

## 再生成

下表の ZIP を展開せずに1つのディレクトリに置き、リポジトリのルートで実行します。
以下では入力先を `../enamine-zips` としています。uv がスクリプトの指定に従って
Python 3.12 と RDKit 2026.9.3 を用意します。

```bash
uv run scripts/desalt_enamine.py ../enamine-zips
```

既定の出力先は `data/enamine/desalted.csv` です。再生成時は ZIP 内の SDF の
ファイル名と展開後の SHA-256 を [sources.sha256](sources.sha256) と照合します。
外側の ZIP 名は変更できます。異なる入力で試すときは `--output ../alternate.csv`
のように別の出力先を指定してください。

## 脱塩と検証

1. 複数成分を含む3,214件について、以下の14種類と構造全体が一致する成分を除きます。
   分子に共有結合したハロゲンなどは残します。
2. 同一の主成分が複数あれば1つにまとめ、残る構造が1種類であることを確認します。
   脱塩した主成分に RDKit の `Uncharger` を適用し、カルボン酸塩などを中和します。
   永久電荷は保持します。
3. 全件について、処理後の分子量と SDF の `MW (desalted)` の差が 0.05 Da 以内であることを確認します。
   同一Z番号に異なる構造が残る場合は生成を中止します。

| 除去対象 | 成分の SMILES |
|---|---|
| 塩化水素、臭化水素、ヨウ化水素 | `Cl`、`Br`、`I` |
| 臭化物イオン、ヨウ化物イオン | `[Br-]`、`[I-]` |
| リチウム、ナトリウム、カリウムの各イオン | `[Li+]`、`[Na+]`、`[K+]` |
| トリフラート、トリフルオロ酢酸 | `O=S(=O)([O-])C(F)(F)F`、`O=C(O)C(F)(F)F` |
| 酢酸、シュウ酸、硫酸、水 | `CC(=O)O`、`O=C(O)C(=O)O`、`O=S(=O)(O)O`、`O` |

## 入力ライブラリ

各 ZIP の SDF を1つずつ読み取ります。件数はZ番号の重複をまとめる前の値です。

| 配布 ZIP | 使用した SDF | 件数 |
|---|---|---:|
| `Enamine_3D-Shape_Diverse_Fragment_Library_plated.zip` | `Enamine_3D-Shape_Diverse_Fragment_Library_plated_1200cmpds_20261220.sdf` | 1,200 |
| `Enamine_CNS_Fragment_Library_plated.zip` | `Enamine_CNS_Fragment_Library_plated_1280cmpds_20261115.sdf` | 1,280 |
| `Enamine_Carboxylic_Acid_Fragment_Library_plated.zip` | `Enamine_Carboxylic_Acid_Fragment_Library_plated_4000cmpds_20261220.sdf` | 4,000 |
| `Enamine_Covalent_Enantiomeric_Pairs_Fragments_Library_plated.zip` | `Enamine_Covalent_Enantiomeric_Pairs_Fragments_Library_plated_960cmpds_20261220.sdf` | 960 |
| `Enamine_Covalent_Fragment_Library_plated.zip` | `Enamine_Covalent_Fragment_Library_plated_8480cmpds_20260830.sdf` | 8,480 |
| `Enamine_Covalent_MiniFrags_plated.zip` | `Enamine_Covalent_MiniFrags_plated_141cmpds_20261220.sdf` | 141 |
| `Enamine_DSi-Poised_Library_plated.zip` | `Enamine_DSi-Poised_Library_plated_860cmpds_20261220.sdf` | 860 |
| `Enamine_Electrophilic_Covalent_Probe_Library_plated.zip` | `Enamine_Electrophilic_Covalent_Probe_Library_plated_960cmpds_20261220.sdf` | 960 |
| `Enamine_Essential_Fragment_Library_plated.zip` | `Enamine_Essential_Fragment_Library_plated_320cmpds_20261220.sdf` | 320 |
| `Enamine_Fluorinated_Fragment_Library_plated.zip` | `Enamine_Fluorinated_Fragment_Library_plated_1280cmpds_20260309.sdf` | 1,280 |
| `Enamine_Fully_Functionalized_Probe_Library_plated.zip` | `Enamine_Fully_Functionalized_Probe_Library_plated_800cmpds_20261220.sdf` | 800 |
| `Enamine_Halogen-enriched_Fragment_Library_plated.zip` | `Enamine_Halogen-enriched_Fragment_Library_plated_1920cmpds_20261108.sdf` | 1,920 |
| `Enamine_High_Fidelity_Fragment_Library_plated.zip` | `Enamine_High_Fidelity_Fragment_Library_plated_1920cmpds_20261115.sdf` | 1,920 |
| `Enamine_Kinase_Covalent_Fragment_Library_plated.zip` | `Enamine_Kinase_Covalent_Fragment_Library_240cmpds_20260928.sdf` | 240 |
| `Enamine_MiniFragment_Library.zip` | `Enamine_MiniFragment_Library_80cmpds_20260205.sdf` | 80 |
| `Enamine_Natural_Product-like_Fragment_Library_plated.zip` | `Enamine_Natural_Product-like_Fragment_Library_plated_4160cmpds_20261220.sdf` | 4,160 |
| `Enamine_PPI_Fragment_Library_NMR (2).zip` | `Enamine_PPI_Fragment_Library_NMR_3600cmpds_20241021.sdf` | 3,600 |
| `Enamine_Single_Pharmacophore_Fragments_plated.zip` | `Enamine_Single_Pharmacophore_Fragments_plated_1500cmpds_20261115.sdf` | 1,500 |
