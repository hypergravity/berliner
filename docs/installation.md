# Installation

## Requirements

- Python >= 3.10
- NumPy, Numba, SciPy, Astropy, joblib

The core runtime dependencies are pinned in `pyproject.toml`.

## Install from source

```bash
git clone https://github.com/hypergravity/berliner.git
cd berliner
pip install -e .
```

For tests and documentation:

```bash
pip install -e ".[test]"
pip install -e ".[docs]"
```

Optional extras:

```toml
sampling = ["emcee==3.1.6", "dynesty==2.1.5"]
plot = ["matplotlib==3.11.1"]
docs = [
  "sphinx==9.2.0",
  "myst-parser==5.2.1",
  "myst-nb==1.4.0",
  "furo==2025.12.19",
  "sphinx-autodoc-typehints==3.17.13",
  "sphinx-intl==2.4.0",
  "matplotlib==3.11.1",
]
```

## Build documentation locally

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser.

Tutorial pages are executable MyST Markdown notebooks; `myst-nb` runs their
code cells during the build and caches the outputs under `docs/_build/`.

## Build translated documentation

English is the source language. Simplified Chinese translations live in
`docs/locales/zh_CN/LC_MESSAGES/*.po`.

Build English and Chinese versions:

```bash
python -m sphinx -b html docs docs/_build/html/en
python -m sphinx -b html -D language=zh_CN docs docs/_build/html/zh_CN
```

Update translation catalogs after editing English docs:

```bash
python -m sphinx -b gettext docs docs/_build/gettext
python -m sphinx_intl update -p docs/_build/gettext -l zh_CN -d docs/locales
```

Then edit the `.po` files. Sphinx automatically compiles `.po` to `.mo` when
building with `-D language=zh_CN`.

## Test the package

```bash
pytest -q
```

The active test suite covers interpolation, EEP coordinates, model adapters,
isochrone synthesis, IMF, samplers, online downloaders, and the archived
legacy compatibility layer.
