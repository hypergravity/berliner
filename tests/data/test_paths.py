"""Tests for configurable berliner data/cache roots."""

from __future__ import annotations

from pathlib import Path

import pytest

from berliner.data import (
    cache_root,
    data_root,
    jam_path,
    mist_bc_jam_path,
    mist_tracks_jam_path,
    model_grid_jam_path,
    raw_path,
    ybc_jam_path,
)


def test_data_root_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("BERLINER_DATA_DIR", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)

    assert data_root() == home / ".local" / "share" / "berliner"

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    assert data_root() == tmp_path / "xdg_data" / "berliner"

    config = home / ".config" / "berliner" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[data]\nroot = "/tmp/config-data"\n')
    assert data_root() == Path("/tmp/config-data")

    monkeypatch.setenv("BERLINER_DATA_DIR", str(tmp_path / "env-data"))
    assert data_root() == tmp_path / "env-data"

    explicit = tmp_path / "explicit"
    assert data_root(explicit) == explicit


def test_cache_root_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("BERLINER_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert cache_root() == home / ".cache" / "berliner"

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    assert cache_root() == tmp_path / "xdg_cache" / "berliner"

    config = home / ".config" / "berliner" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[cache]\ndir = "/tmp/config-cache"\n')
    assert cache_root() == Path("/tmp/config-cache")

    monkeypatch.setenv("BERLINER_CACHE_DIR", str(tmp_path / "env-cache"))
    assert cache_root() == tmp_path / "env-cache"
    assert cache_root(tmp_path / "explicit") == tmp_path / "explicit"


def test_jam_path_helpers(tmp_path: Path) -> None:
    assert jam_path("bc", "x", root=tmp_path) == (
        tmp_path / "jam" / "bc" / "x"
    )
    assert raw_path("mist", root=tmp_path) == tmp_path / "raw" / "mist"
    assert ybc_jam_path("CSST", root=tmp_path) == (
        tmp_path / "jam" / "bc" / "ybc" / "20211014" / "CSST.npz"
    )
    assert ybc_jam_path("CSST", release="2026", root=tmp_path) == (
        tmp_path / "jam" / "bc" / "ybc" / "2026" / "CSST.npz"
    )
    assert mist_bc_jam_path("2.5", "LSST", root=tmp_path) == (
        tmp_path / "jam" / "bc" / "mist" / "v2.5" / "LSST.npz"
    )
    assert mist_bc_jam_path("v1.2", "LSST", root=tmp_path) == (
        tmp_path / "jam" / "bc" / "mist" / "v1.2" / "LSST.npz"
    )
    assert model_grid_jam_path(
        "mist_v2.5", "feh_p000.npz", root=tmp_path
    ) == (
        tmp_path
        / "jam"
        / "model_grid"
        / "mist_v2.5"
        / "feh_p000.npz"
    )
    assert mist_tracks_jam_path(
        "2.5", "feh_p000_afe_p0_vvcrit0.4", root=tmp_path
    ) == (
        tmp_path
        / "jam"
        / "model_grid"
        / "mist_v2.5"
        / "feh_p000_afe_p0_vvcrit0.4.npz"
    )
    assert mist_tracks_jam_path(
        "v1.2", "feh_p0.00_afe_p0.0_vvcrit0.4.npz", root=tmp_path
    ) == (
        tmp_path
        / "jam"
        / "model_grid"
        / "mist_v1.2"
        / "feh_p0.00_afe_p0.0_vvcrit0.4.npz"
    )
