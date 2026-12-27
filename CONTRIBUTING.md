# Contributing

Thanks for your interest in improving peekguard!

## Setup

```bash
git clone https://github.com/Raghu3696/peekguard.git
cd peekguard
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,parquet]"
```

## Before opening a pull request

```bash
ruff check . && ruff format --check .
mypy
pytest --cov --cov-fail-under=95
```

All four must pass. CI runs them on Linux (Python 3.10–3.13), Windows and macOS.

## Guidelines

- **Statistical changes need evidence.** Any change to an estimator, test or decision
  rule must include a test that checks the guarantee it affects (coverage, type-I error,
  or agreement with a reference computation), in the style of `tests/test_sequential.py`.
- Keep the public exit codes and JSON field names stable. If they must change, document it
  in `CHANGELOG.md` under a new minor version.
- New configuration keys must be validated strictly, with an error message that names
  the offending key.
- Update `docs/methodology.md` whenever the maths changes.
- If you change the example generator, regenerate the data with
  `python examples/generate_demo_data.py` and check that the README output still matches.
