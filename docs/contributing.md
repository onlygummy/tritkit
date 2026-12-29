# Contributing

Clone the repository and use the locked Python development environment.

```sh
uv sync --locked
uv run python -m pytest -q
uv run ruff check
uv run ruff format --check
uv run ty check src
```

CI tests Ubuntu and Windows with Python 3.12 and 3.14. The Ubuntu 3.12
job runs the llama.cpp integration test with a checksum-pinned executable.
Local tests use `TRITKIT_LLAMA_COMPLETION` or a compatible binary on PATH.

The [repository benchmark notes](https://github.com/onlygummy/tritkit/blob/main/BENCHMARK.md)
describe the measured workload and options.

## Build documentation locally

The docs have a separate lightweight environment: mkdocstrings reads the
Python source rather than importing PyTorch or downloading a model.

```sh
uv venv .venv-docs --python 3.12
uv pip sync --python .venv-docs/bin/python requirements-docs.txt
.venv-docs/bin/zensical build --strict
.venv-docs/bin/python scripts/check_docs.py
.venv-docs/bin/zensical serve
```

On Windows, the virtual environment executables are in `.venv-docs/Scripts/`. Pull requests build
the docs in strict mode; pushes to `main` deploy the documentation through
GitHub Pages when Pages is configured to use GitHub Actions.

Update the API documentation alongside public API changes. The site is
development documentation, independent of package releases.
