# berliner

Tools for stellar tracks & isochrones.

What is berliner? See below↓
![](berliner.png)
Picture from [https://restaurantguru.com/Oben2-Heidelberg](https://restaurantguru.com/Oben2-Heidelberg).

**berliner** is a stellar model interpolation and population-modeling toolkit.
It provides versioned EEP coordinates, fast multi-dimensional interpolators,
isochrone synthesis, bolometric-correction grids, IMF utilities, and
standardized samplers for MIST and PARSEC stellar models.

- **Documentation**: [English](https://berliner.readthedocs.io/en/stable/) · [简体中文](https://berliner-zh-cn.readthedocs.io/zh-cn/stable/)
- **Source code**: <https://github.com/hypergravity/berliner>
- **Package**: <https://pypi.org/project/berliner/>
- **Author**: Bo Zhang, <bozhang@nao.cas.cn>

## Installation

Requires Python 3.13 or newer.

```bash
pip install berliner
```

Optional extras:

```bash
pip install "berliner[plot]"      # matplotlib
pip install "berliner[sampling]"  # emcee, dynesty
```

From source:

```bash
git clone https://github.com/hypergravity/berliner.git
cd berliner
pip install -e .
```

For more detailed instructions, see the
[installation guide](https://berliner.readthedocs.io/en/stable/installation.html).

## Quick start

```python
import numpy as np
from berliner.interpolation import NumbaRegularGridInterpolator

age = np.linspace(8.0, 10.0, 11)
feh = np.linspace(-2.0, 0.5, 6)
interp = NumbaRegularGridInterpolator((age, feh), np.add.outer(age, feh))
print(interp(np.array([[9.0, -1.0], [9.5, 0.0]])))
```

See the [documentation](https://berliner.readthedocs.io/en/stable/) for
quickstart, tutorials, and API reference.

## Features

- multi-dimensional grid interpolators: linear, nearest, PCHIP, cubic Hermite, cubic spline, Akima, plus Numba-accelerated paths
- versioned EEP coordinates for MIST 1.2 / 2.5 and PARSEC 1.2s / 2.0
- MIST and PARSEC track adapters, including PARSEC TAB + HB stitching
- isochrone synthesis with Dotter (2016)-style `eep_contour` sampling
- bolometric-correction grids and interpolators for YBC and MIST
- IMF utilities and standardized samplers (`emcee`, `dynesty`, and built-in samplers)
- online downloaders for PARSEC CMD and MIST products, plus archived legacy v1 code under `berliner.legacy`

## License

MIT, see [LICENSE](LICENSE).
