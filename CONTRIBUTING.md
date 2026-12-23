# Contributing

## Set up

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Alisama20/chebhelmholtz
cd chebhelmholtz
uv sync --all-extras
```

## Checks

CI runs these on every pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

`uvx pre-commit install` runs the first two on each commit.

## Pull requests

- Open an issue first if the change is large or adds to the public interface.
- A new solver or option needs a test against a known result: a closed form, a conservation law or an order of convergence. Comparing with a previous run of the same code is not enough.
- Set the tolerance of a test from the error you expect, and say in a comment where it comes from if it is not obvious.
- Add a line to `CHANGELOG.md` if users will notice the change.

## Bugs

A short script that shows the problem is the most useful report. Please include the versions of Python, NumPy and SciPy.
