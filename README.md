# kagiichi

**English** | [日本語](README.ja.md)

This repository currently contains the development tooling for kagiichi.

## Development

Install Bash and [uv](https://docs.astral.sh/uv/). From the repository root, run

```bash
scripts/harness.sh
```

On the first run, uv downloads Python 3.12 and Ruff 0.14.2 if needed. The harness
checks Python lint and formatting, enforces a 600-line limit per Python module
in `scripts/` and `src/`, and compares the structure and code examples of both READMEs.

Run the harness before committing. GitHub Actions runs the same command on pull
requests and pushes to `main`. See [AGENTS.md](AGENTS.md) for the development and
review guidelines in Japanese.
