"""Configurable locations for berliner data products.

The package keeps large model data outside the source tree, similar to
``dustmaps`` or ``astropy`` caches.  The data root is resolved with the
following precedence:

1. explicit ``root`` argument,
2. ``BERLINER_DATA_DIR`` environment variable,
3. ``[data] root`` in ``~/.config/berliner/config.toml``,
4. ``$XDG_DATA_HOME/berliner`` (defaults to ``~/.local/share/berliner``).

The cache root follows the same pattern with ``BERLINER_CACHE_DIR``,
``[cache] dir`` and ``$XDG_CACHE_HOME/berliner``.

Processed, unified data products live under ``<data_root>/jam``, next to
the official model archives under ``<data_root>/raw``: following the
berliner metaphor, the package code is the dough and the data are the jam.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_DATA_DIR = "BERLINER_DATA_DIR"
ENV_CACHE_DIR = "BERLINER_CACHE_DIR"
CONFIG_FILE = Path("~/.config/berliner/config.toml")

YBC_RELEASE = "20211014"


def _read_config(section: str, key: str) -> str | None:
    """Read ``[section] key`` from the optional user configuration file."""
    path = CONFIG_FILE.expanduser()
    if not path.is_file():
        return None
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
        return None
    try:
        with path.open("rb") as handle:
            config = tomllib.load(handle)
    except (OSError, ValueError):
        return None
    table = config.get(section)
    if not isinstance(table, dict):
        return None
    value = table.get(key)
    if isinstance(value, str) and value.strip():
        return value
    return None


def data_root(root: str | Path | None = None) -> Path:
    """Return the configured berliner data root.

    Parameters
    ----------
    root : str | Path | None, optional
        Explicit data root.  When omitted the environment, configuration
        file, and XDG default are checked in that order.

    Returns
    -------
    Path
        Expanded absolute-like path to the data root.
    """
    if root is not None:
        return Path(root).expanduser()
    env_value = os.environ.get(ENV_DATA_DIR)
    if env_value:
        return Path(env_value).expanduser()
    config_value = _read_config("data", "root")
    if config_value:
        return Path(config_value).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "berliner"


def cache_root(cache_dir: str | Path | None = None) -> Path:
    """Return the configured berliner cache root.

    Parameters
    ----------
    cache_dir : str | Path | None, optional
        Explicit cache directory.  When omitted the environment,
        configuration file, and XDG default are checked in that order.

    Returns
    -------
    Path
        Expanded path to the cache root.
    """
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_value = os.environ.get(ENV_CACHE_DIR)
    if env_value:
        return Path(env_value).expanduser()
    config_value = _read_config("cache", "dir")
    if config_value:
        return Path(config_value).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "berliner"


def jam_path(*parts: str, root: str | Path | None = None) -> Path:
    """Return a path under ``<data_root>/jam``.

    Parameters
    ----------
    *parts : str
        Relative path components below ``jam/``.
    root : str | Path | None, optional
        Explicit data root.

    Returns
    -------
    Path
        Path to the jam artifact, whether or not it exists.
    """
    return data_root(root).joinpath("jam", *parts)


def raw_path(*parts: str, root: str | Path | None = None) -> Path:
    """Return a path under ``<data_root>/raw``.

    Parameters
    ----------
    *parts : str
        Relative path components below ``raw/``.
    root : str | Path | None, optional
        Explicit data root.

    Returns
    -------
    Path
        Path to the raw artifact, whether or not it exists.
    """
    return data_root(root).joinpath("raw", *parts)


def ybc_jam_path(
    filter_set: str,
    *,
    release: str = YBC_RELEASE,
    root: str | Path | None = None,
) -> Path:
    """Return the jam YBC BC artifact path for one filter set.

    Parameters
    ----------
    filter_set : str
        YBC filter system name (for example ``"CSST"``).
    release : str, optional
        YBC release identifier used as the version directory.
    root : str | Path | None, optional
        Explicit data root.

    Returns
    -------
    Path
        ``<data_root>/jam/bc/ybc/<release>/<filter_set>.npz``.
    """
    return jam_path("bc", "ybc", release, f"{filter_set}.npz", root=root)


def model_grid_jam_path(
    spec: str,
    *parts: str,
    root: str | Path | None = None,
) -> Path:
    """Return a path under ``<data_root>/jam/model_grid/<spec>``.

    Parameters
    ----------
    spec : str
        EEP spec name, e.g. ``"mist_v2.5"`` or ``"parsec_v2.0_bln"``.
    *parts : str
        Further relative path components below the spec directory.
    root : str | Path | None, optional
        Explicit data root.

    Returns
    -------
    Path
        Path below ``<data_root>/jam/model_grid/<spec>/``.
    """
    return jam_path("model_grid", spec, *parts, root=root)


def mist_tracks_jam_path(
    version: str,
    name: str,
    *,
    root: str | Path | None = None,
) -> Path:
    """Return the jam MIST track artifact path for one grid composition.

    Parameters
    ----------
    version : str
        MIST version, e.g. ``"1.2"`` or ``"2.5"`` (leading ``"v"`` accepted).
    name : str
        Jam file stem or filename, e.g. ``"feh_p000_afe_p0_vvcrit0.4"``.
    root : str | Path | None, optional
        Explicit data root.

    Returns
    -------
    Path
        ``<data_root>/jam/model_grid/mist_v<version>/<name>.npz``.
    """
    spec_name = f"mist_v{str(version).lstrip('vV')}"
    filename = name if name.endswith(".npz") else f"{name}.npz"
    return model_grid_jam_path(spec_name, filename, root=root)


def mist_bc_jam_path(
    version: str,
    filter_set: str,
    *,
    root: str | Path | None = None,
) -> Path:
    """Return the jam MIST BC artifact path for one version/filter set.

    Parameters
    ----------
    version : str
        MIST BC version, e.g. ``"1.2"`` or ``"2.5"`` (leading ``"v"`` accepted).
    filter_set : str
        MIST filter system name (for example ``"LSST"``).
    root : str | Path | None, optional
        Explicit data root.

    Returns
    -------
    Path
        ``<data_root>/jam/bc/mist/v<version>/<filter_set>.npz``.
    """
    tag = f"v{str(version).lstrip('v')}"
    return jam_path("bc", "mist", tag, f"{filter_set}.npz", root=root)
