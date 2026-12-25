# kagiichi

**English** | [日本語](README.ja.md)

kagiichi searches an entire receptor for small-molecule binding sites. It docks a fragment library with [Matcha](https://github.com/LigandPro/Matcha), ranks regions supported by diverse fragments and exports boxes for [ankyra](https://github.com/ytworks/ankyra) and 3D queries for [kagiana](https://github.com/ytworks/kagiana). Open `viewer.html` locally to inspect the predictions.

**Noncommercial research.** Matcha code and [checkpoints](https://huggingface.co/LigandPro/Matcha) by Frolova et al. are licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cite the [paper](https://arxiv.org/abs/2510.14586) when using Matcha. The project's Apache-2.0 license applies to kagiichi's own code. Check the terms of any compound library before redistribution.

**To find the primary site**, omit `--search`. Both standard inference and `--inference batched` use global search by default, with all eight poses unrestricted. The docking box for the top-ranked candidate is in `sites/01/box.csv` under the output directory.

**GPCR benchmark.** On four test receptors, [global search](docs/benchmark.md#cuda-全件評価の結果) found all four orthosteric sites at rank 1 and missed both allosteric sites. [Regional search](docs/gpcr/search.md#領域探索の全件評価) found one of two allosteric sites in the top five, but only one of four orthosteric sites in the top three. Neither met the combined target. This small test does not establish performance on other targets.

## Running on one GPU

Use Linux x86-64, Docker with NVIDIA Container Toolkit and a driver compatible with CUDA 12.8. Build the image in the repository root. Running with your own user ID keeps the output files accessible on the host. The first container downloads the pinned Matcha and ESM2 weights into a separate directory and verifies SHA-256 checksums.

```bash
docker build -t kagiichi:0.1 .
mkdir -p models results
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/models" --entrypoint python \
  kagiichi:0.1 scripts/fetch_models.py --models /models
```

Place `protein.pdb` in the current directory and select an idle GPU. Only the selected device is visible inside the container as `cuda:0`. The default run attempts every entry in the included library. For timing trials, start with `--limit 256` and then `--limit 1024` in separate output directories.

```bash
GPU=0
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --gpus "device=$GPU" --network none \
  -v "$PWD/models:/models:ro" -v "$PWD/protein.pdb:/input/protein.pdb:ro" \
  -v "$PWD/results:/results" kagiichi:0.1 predict \
  --receptor /input/protein.pdb --out /results/run --device cuda:0 --top-k 5 --seed 777
```

The first model of a PDB or mmCIF is used. Standard protein residues with a Cα are kept in the original frame. Selected residues must have author numbers between −999 and 9999 so their numbers fit the four decimal columns in the prepared PDB. Remove fusion domains and unwanted partner chains before running or select author chains with repeated `--chain` options. An external `--library` must be a mounted CSV with unique `z_id,smiles` or `ID,SMILES` rows. Provide desalted molecules in the desired charge states.

Add `--resume` to the same invocation to continue. The default `--batch-size 256` controls checkpoint frequency. Failed batches are split. Check `fragment_status.csv` for preparation failures, inference failures, partial variants and rejected poses. For a variant with no retained pose, `reason` lists rejection counts by check. One pose may fail multiple checks. The checkpoints record the outcome of each stereo variant. `run_manifest.json` summarizes outcomes by fragment in `counts` and by variant in `variant_counts`. Completed runs also check report integrity on resume. If files are missing or changed, or if `--resume` flags legacy fragment labels, use `analyze` with a fresh output path. This rebuilds reports from saved poses without docking again. Changes to settings or input data require a new run.

For faster inference, add `--inference batched`. This [Matcha adaptation](src/kagiichi/batched.py) (CC BY-NC 4.0) batches torsion updates and coordinate transfers across poses. Both modes run three stages of ten steps and retain eight samples per stereo variant before geometry checks. The default `--inference matcha` uses the original solver.

`--gpu-batch-tokens 15000` controls how many poses run at once. Each pose costs the receptor residue count plus the largest ligand atom count in that checkpoint batch. A larger budget uses more GPU memory. Use the same inference mode and batch sizes for every receptor in an evaluation. Changing them can affect floating-point rounding and requires a new output directory.

## Experimental regional search

The default `--search global` keeps all eight poses unrestricted. With `--inference batched`, `--search seeded` starts up to six poses in distinct surface depressions. `--search regional` uses the same starts and keeps each assigned centroid within 4 Å of its center at every step. At least two poses still explore the whole protein. Use `--trace-stages` with batched inference to record all stage centroids and four geometry checks, including rejected poses.

Preview the centers on CPU without weights. These coordinates guide sampling. Only final poses passing the geometry checks contribute to predicted sites. In the [full-library 7TRP comparison](docs/gpcr/search.md#7trp-の全件比較), regional search retained 473 poses near the allosteric ligand. The corresponding site ranked sixth, outside the top five.

```bash
uv run --locked kagiichi regions --receptor protein.pdb --out results/regions.csv
```

## Using the results

| Output | Contents |
| --- | --- |
| `sites.csv` | Ranked sites, box coordinates, score, structure and scaffold counts, density and stability |
| `sites/01/box.csv` | One row of `X,Y,Z,DX,DY,DZ` in Å, with full edge lengths |
| `sites/01/pharmacophores.csv` | Ligand features, centers, RMS radii, support and residues within 4.5 Å |
| `sites/01/kagiana.csv` | Three or two co-occurring points, omitted if support is insufficient |
| `sites/01/residues.csv`, `representative_poses.sdf` | Contact counts and up to ten poses from distinct scaffolds per site |
| `viewer.html` | Self-contained [3Dmol.js](https://3dmol.org/) viewer with boxes, features, contacts and poses |
| `run_manifest.json`, `checkpoints/` | Input hashes, settings, per-batch timings, warnings and accepted poses |

Use the files under `01` for the top candidate. Supply a screening library with `ID,SMILES` columns. The following commands check both interfaces.

```bash
ankyra dock --engine unidock2 --pdb results/run/receptor.pdb --libpath compounds.csv \
  --boxfile results/run/sites/01/box.csv --resultpath docking_results --dry-run --json
kagiana validate --library compounds.csv --pharmacophore results/run/sites/01/kagiana.csv --json
```

Reanalyze a completed run on CPU without reloading the models. Use `--method dbscan` or `--method hdbscan` for development comparisons. DBSCAN is limited to 20,000 poses.

```bash
uv run --locked --extra compare kagiichi analyze --run results/run --out results/replay --method kde
```

## How sites are ranked

Each explicit stereo variant gets eight blind samples. Only final-stage poses passing all four fast geometric checks contribute. Each parent structure receives at most one vote across IDs, variants and poses. Atom map numbers and redundant absolute stereo labels do not create distinct parents. Enantiomers and AND/OR stereo groups remain distinct. We divide its weight by the square root of its scaffold frequency among represented structures. Density peaks of heavy-atom centroids on a 1 Å grid (Gaussian σ = 2 Å) seed watershed segmentation. Nearby peaks can merge when their contact residues overlap. A site requires 20 distinct structures and five scaffolds, so fewer than five sites may be returned.

Score is total weighted support. Stability measures peak recurrence within 3 Å across ten seeded 80% subsamples. Neither estimates affinity. Box edges span the weighted 2.5th–97.5th percentiles of heavy atoms plus 4 Å on each side, with a minimum length of 20 Å. RDKit features are clustered by family. A query requires at least five distinct parent structures, each with one pose satisfying all pairwise distances. For a distance d between the rounded CSV centers, kagiana’s default interval is d − 0.5 to d + 1.5 Å. If no three-point query qualifies, we try two points and omit the file when neither qualifies. See the [GPCR benchmark](docs/benchmark.md) for evaluation and limitations.

## Enamine compounds

[desalted.csv](data/enamine/desalted.csv) contains 31,577 unique Z numbers from
18 Enamine libraries. The columns are `z_id` and `smiles`. For 669 compounds,
the SMILES column uses CXSMILES to retain enhanced stereochemistry. Use a CSV
reader and pass the entire field to RDKit, including any text after a space.

To regenerate the CSV, put the 18 original ZIP files in `../enamine-zips` and run

```bash
uv run scripts/desalt_enamine.py ../enamine-zips
```

The [data notes](data/enamine/README.md) list the source files, desalting rules
and checks. The original ZIP files are excluded from the repository.

## Development

Install Bash and [uv](https://docs.astral.sh/uv/). From the repository root, run

```bash
scripts/harness.sh
```

On the first run, uv downloads Python 3.12, Ruff 0.14.2 and RDKit 2026.9.3 if needed. The harness
checks Python lint and formatting, enforces a 600-line limit per Python module
in `scripts/` and `src/`, and compares the structure and code examples of both READMEs.
It also tests the conversion command and the full CSV without requiring the source ZIP files.

Run the harness before committing. GitHub Actions runs the same command on pull
requests and pushes to `main`. See [AGENTS.md](AGENTS.md) for the development and
review guidelines in Japanese.
