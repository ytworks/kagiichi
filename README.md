# kagiichi

**English** | [日本語](README.ja.md)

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
