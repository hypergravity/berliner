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
  "furo==2025.12.19",
  "sphinx-autodoc-typehints==3.17.13",
]
```

## Build documentation locally

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser.

## Test the package

```bash
pytest -q
```

The active test suite covers interpolation, EEP coordinates, model adapters,
isochrone synthesis, IMF, samplers, and the archived legacy compatibility
layer.
