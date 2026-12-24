# Installation

## Requirements

- Python >= 3.13
- NumPy, Numba, SciPy, Astropy, joblib

The core runtime dependencies are pinned in `pyproject.toml`.

## Install from PyPI

```bash
pip install berliner
```

Optional extras:

```bash
pip install "berliner[plot]"      # matplotlib
pip install "berliner[sampling]"  # emcee, dynesty
```

## Install from source

```bash
git clone https://github.com/hypergravity/berliner.git
cd berliner
pip install -e .
```

For development and documentation:

```bash
pip install -e ".[test]"
pip install -e ".[docs]"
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
