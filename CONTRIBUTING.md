# Contributing

## Setup

```bash
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
pre-commit install
```

## Before committing

- `make format`
- `make lint`
- `make test`
