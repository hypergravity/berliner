"""Tests for YBC multi-patch interpolator, loader and weight policy."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from astropy.io import fits

from berliner.observables.bc import (
    YBC_COORDINATES,
    YBC_DEFAULT_LIST,
    YBCTableInfo,
    build_ybc_policy,
    load_ybc,
    load_ybc_jam,
    save_ybc_jam,
)
from berliner.observables.bc.ybc import (
    AV_INDEX,
    LABEL_ATLAS9,
    LABEL_COMARCS_C,
    LABEL_COMARCS_M,
    LABEL_KOESTER,
    LABEL_PHOENIX,
    LABEL_POWR_WC,
    LABEL_POWR_WN,
    LABEL_WM_1E5,
    LABEL_WM_1E6,
    LABEL_WM_1E7,
    LOG_G_INDEX,
    LOG_MDOT_INDEX,
    LOG_RT_INDEX,
    LOG_TEFF_INDEX,
    LOG_Z_INDEX,
    X_INDEX,
    XC_INDEX,
    XN_INDEX,
    XO_INDEX,
    Y_INDEX,
)

TEFF_PK_SUB = 5500.0
TEFF_PK_UP = 6500.0
LOG_PK_SUB = float(np.log10(TEFF_PK_SUB))
LOG_PK_UP = float(np.log10(TEFF_PK_UP))


def _make_info(
    patch_id: int,
    block_id: int,
    label: int,
    params: tuple[float, ...],
    filename: str,
) -> YBCTableInfo:
    return YBCTableInfo(
        patch_id=patch_id,
        block_id=block_id,
        label=label,
        filename=filename,
        tstep=0.05,
        gstep=0.5,
        params=params,
    )


def _synthetic_infos() -> list[YBCTableInfo]:
    """Metadata-only table list covering all YBC library labels."""
    infos: list[YBCTableInfo] = []
    # C-star groups: Z=0.01 (2 Cex) and Z=0.02 (2 Cex).
    for z in (0.01, 0.02):
        for cex in (7.0, 7.5):
            infos.append(
                _make_info(
                    len(infos),
                    0,
                    LABEL_COMARCS_C,
                    (z, 0.0, 1.5, cex),
                    f"cstar_{z}_{cex}.fits",
                )
            )
    # COMARCS M: Z = 0.01, 0.02.
    for z in (0.01, 0.02):
        infos.append(
            _make_info(len(infos), 1, LABEL_COMARCS_M, (z, 0.0, 0.0), "m.fits")
        )
    # Phoenix: Z = 0.01, 0.02.
    for z in (0.01, 0.02):
        infos.append(
            _make_info(len(infos), 2, LABEL_PHOENIX, (z, 0.0, 0.0), "phoenix.fits")
        )
    # ATLAS9: Z = 0.01, 0.02.
    for z in (0.01, 0.02):
        infos.append(
            _make_info(len(infos), 3, LABEL_ATLAS9, (z, 0.0, 0.0), "atlas9.fits")
        )
    # WM-basic: one table each at Z=0.015.
    for label in (LABEL_WM_1E7, LABEL_WM_1E6, LABEL_WM_1E5):
        infos.append(_make_info(len(infos), 4, label, (0.015, 0.0, 0.0), "wm.fits"))
    # Koester: one table.
    infos.append(
        _make_info(len(infos), 5, LABEL_KOESTER, (0.02, 0.0, 0.0), "koester.fits")
    )
    # PoWR WN: four Z blocks, two X_H tables each.
    for block_id in range(4):
        for x_h in (0.2, 0.4):
            infos.append(
                _make_info(
                    len(infos),
                    6 + block_id,
                    LABEL_POWR_WN,
                    (x_h, 0.8 - x_h, 0.0, 0.0, 0.0, 0.0, 0.0),
                    f"wn_{block_id}_{x_h}.fits",
                )
            )
    # PoWR WC: one table.
    infos.append(
        _make_info(
            len(infos),
            10,
            LABEL_POWR_WC,
            (0.0, 0.55, 0.4, 0.0, 0.05, 0.0, 0.0),
            "sol-wcgrid.BC.fits",
        )
    )
    return infos


def _make_point(
    log_teff: float,
    log_g: float,
    *,
    log_rt: float = np.nan,
    av: float = 0.0,
    log_z: float = np.log10(0.015),
    log_mdot: float = -np.inf,
    x: float = 0.72,
    y: float = 0.28,
    xc: float = 1e-4,
    xo: float = 0.004,
    xn: float = 1e-4,
) -> np.ndarray:
    values = np.array(
        [
            log_teff,
            log_g,
            log_rt,
            av,
            log_z,
            log_mdot,
            x,
            y,
            xc,
            xo,
            xn,
        ],
        dtype=float,
    )
    return values.reshape(1, -1)


def _aggregated_label_weights(
    ids: np.ndarray,
    weights: np.ndarray,
    infos: list[YBCTableInfo],
) -> dict[int, float]:
    label_by_id = {info.patch_id: info.label for info in infos}
    out: dict[int, float] = {}
    for pid, w in zip(ids, weights):
        if w <= 0:
            continue
        label = label_by_id[int(pid)]
        out[label] = out.get(label, 0.0) + float(w)
    return out


def test_weight_policy_phoenix_atlas9_blend() -> None:
    infos = _synthetic_infos()
    policy = build_ybc_policy(
        infos, mode="default", teff_pk_sub=TEFF_PK_SUB, teff_pk_up=TEFF_PK_UP
    )
    point = _make_point(np.log10(6000.0), 4.0, log_z=np.log10(0.015))
    ids, weights = policy.select(point)
    assert np.isclose(weights.sum(), 1.0)
    label_w = _aggregated_label_weights(ids[0], weights[0], infos)
    w_ph = (LOG_PK_UP - np.log10(6000.0)) / (LOG_PK_UP - LOG_PK_SUB)
    assert np.isclose(label_w[LABEL_PHOENIX], w_ph)
    assert np.isclose(label_w[LABEL_ATLAS9], 1.0 - w_ph)


def test_weight_policy_comarcs_blend_and_boundaries() -> None:
    infos = _synthetic_infos()
    policy = build_ybc_policy(infos, mode="default")
    # 2-D blend box: w_M = min((2-logg)/0.5, (4850-T)/(4850-4550)).
    point = _make_point(np.log10(4700.0), 1.8)
    ids, weights = policy.select(point)
    label_w = _aggregated_label_weights(ids[0], weights[0], infos)
    w_g = (2.0 - 1.8) / 0.5
    w_t = (np.log10(4850.0) - np.log10(4700.0)) / (np.log10(4850.0) - np.log10(4550.0))
    assert np.isclose(label_w[LABEL_COMARCS_M], min(w_g, w_t))
    assert np.isclose(label_w[LABEL_PHOENIX], 1.0 - min(w_g, w_t))

    point = _make_point(np.log10(4300.0), 1.0)
    ids, weights = policy.select(point)
    label_w = _aggregated_label_weights(ids[0], weights[0], infos)
    assert np.isclose(label_w[LABEL_COMARCS_M], 1.0)
    assert set(label_w) == {LABEL_COMARCS_M}


def test_weight_policy_wm_mdot_ramps() -> None:
    infos = _synthetic_infos()
    policy = build_ybc_policy(infos, mode="default")
    log_teff = np.log10(30000.0)
    cases = [
        (-6.9, LABEL_WM_1E7, 0.9, LABEL_WM_1E6, 0.1),
        (-6.1, LABEL_WM_1E7, 0.1, LABEL_WM_1E6, 0.9),
        (-5.9, LABEL_WM_1E6, 0.9, LABEL_WM_1E5, 0.1),
        (-5.1, LABEL_WM_1E6, 0.1, LABEL_WM_1E5, 0.9),
    ]
    for lm, la, wa, lb, wb in cases:
        point = _make_point(log_teff, 4.0, log_mdot=lm)
        ids, weights = policy.select(point)
        label_w = _aggregated_label_weights(ids[0], weights[0], infos)
        assert np.isclose(label_w[la], wa)
        assert np.isclose(label_w[lb], wb)
    # ATLAS9 -> WM7 ramp at logMdot in [-8, -7] for logTeff in [4.3, 4.4].
    point = _make_point(np.log10(25000.0), 4.0, log_mdot=-7.5)
    ids, weights = policy.select(point)
    label_w = _aggregated_label_weights(ids[0], weights[0], infos)
    assert np.isclose(label_w[LABEL_ATLAS9], 0.5)
    assert np.isclose(label_w[LABEL_WM_1E7], 0.5)
    # Very small Mdot at Teff > 25000 K goes to WM7.
    point = _make_point(np.log10(30000.0), 4.0, log_mdot=-np.inf)
    ids, weights = policy.select(point)
    label_w = _aggregated_label_weights(ids[0], weights[0], infos)
    assert np.isclose(label_w[LABEL_WM_1E7], 1.0)


def test_weight_policy_wd_cstar_and_powr() -> None:
    infos = _synthetic_infos()
    policy = build_ybc_policy(infos, mode="default")
    # Koester WD blend.
    point = _make_point(3.75, 8.0, log_z=np.log10(0.015))
    ids, weights = policy.select(point)
    label_w = _aggregated_label_weights(ids[0], weights[0], infos)
    assert np.isclose(label_w[LABEL_KOESTER], 0.5)
    assert np.isclose(label_w[LABEL_PHOENIX], 0.5)

    # Carbon star: C/O >= 1, cool and low gravity.
    point = _make_point(np.log10(3500.0), 0.5, xc=0.02, xo=0.005)
    ids, weights = policy.select(point)
    assert np.isclose(weights.sum(), 1.0)
    assert ids[0, 0] in {i.patch_id for i in infos if i.label == LABEL_COMARCS_C}

    # PoWR WN: Z=0.015 lies between groups 2 and 3; X_H=0.3 between 0.2/0.4.
    point = _make_point(
        np.log10(120000.0),
        4.0,
        log_rt=0.3,
        log_z=np.log10(0.015),
        x=0.5,
        xc=1e-5,
        xn=1e-3,
    )
    ids, weights = policy.select(point)
    assert np.isclose(weights.sum(), 1.0)
    labels = _aggregated_label_weights(ids[0], weights[0], infos)
    assert set(labels) == {LABEL_POWR_WN}

    # PoWR WC branch.
    point = _make_point(
        np.log10(120000.0),
        4.0,
        log_rt=0.3,
        log_z=np.log10(0.015),
        x=0.5,
        xc=0.2,
        xn=1e-4,
    )
    ids, weights = policy.select(point)
    label_w = _aggregated_label_weights(ids[0], weights[0], infos)
    assert set(label_w) == {LABEL_POWR_WC}
    assert np.isclose(label_w[LABEL_POWR_WC], 1.0)


def test_weight_policy_single_library_modes() -> None:
    infos = _synthetic_infos()
    point = _make_point(np.log10(6000.0), 4.0)
    for mode, label in (("phoenix_only", LABEL_PHOENIX), ("atlas9_only", LABEL_ATLAS9)):
        policy = build_ybc_policy(infos, mode=mode)
        ids, weights = policy.select(point)
        label_w = _aggregated_label_weights(ids[0], weights[0], infos)
        assert set(label_w) == {label}
        assert np.isclose(label_w[label], 1.0)


# ---------------------------------------------------------------------------
# Synthetic FITS data and loader tests
# ---------------------------------------------------------------------------


def _synthetic_table_values(
    label: int,
    params: tuple[float, ...],
    teff: np.ndarray,
    second: np.ndarray,
    av_nodes: np.ndarray,
    n_filters: int,
) -> np.ndarray:
    """Affine synthetic BC values with deterministic label/chemistry offsets."""
    if label == LABEL_POWR_WC:
        z_term = 0.0
    else:
        z_term = 0.5 * np.log10(max(params[0], 1e-12))
    lt = teff[:, None, None, None]
    gs = second[None, :, None, None]
    av = av_nodes[None, None, :, None]
    fi = np.arange(n_filters, dtype=float)[None, None, None, :]
    return (
        (lt - 3.5)
        + 0.05 * gs
        + 0.2 * av
        + z_term
        + 2.0 * float(label)
        + fi
        + np.zeros_like(lt)
    )


def _write_ybc_fits(
    path: Path,
    values: np.ndarray,
    teff_axis: np.ndarray,
    second_axis_values: np.ndarray,
    second_name: str,
    av_nodes: np.ndarray,
    filter_names: tuple[str, ...],
) -> None:
    n_t, n_g, n_av, n_f = values.shape
    teff_rows = np.repeat(teff_axis, n_g)
    second_rows = np.tile(second_axis_values, n_t)
    cols = [
        fits.Column(name="logTeff", format="E", array=teff_rows.astype("f4")),
        fits.Column(name=second_name, format="E", array=second_rows.astype("f4")),
    ]
    for av_idx, av in enumerate(av_nodes):
        suffix = "" if av == 0.0 else f"_Av{av:g}"
        for f_idx, fname in enumerate(filter_names):
            col_values = values[:, :, av_idx, f_idx].reshape(-1).astype("f4")
            cols.append(
                fits.Column(name=f"{fname}{suffix}", format="E", array=col_values)
            )
    hdu = fits.BinTableHDU.from_columns(cols)
    hdu.header["NFILTERS"] = n_f
    hdu.header["NAVS"] = n_av
    hdu.header["AVS"] = " ".join(f"{v:g}" for v in av_nodes)
    hdu.header["MBOL_SUN"] = 4.74
    hdu.header["LUM_SUN"] = 3.828e33
    hdu.header["VERSION"] = "synthetic"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _build_synthetic_ybc_tree(root: Path) -> Path:
    """Create a minimal YBC-like directory tree with all label families."""
    ybc_dir = root / "YBC"
    filter_dir = ybc_dir / "TEST"
    regrid = filter_dir / "regrid"
    regrid.mkdir(parents=True)

    filters = ("U", "V")
    av_nodes = np.array([0.0, 0.5, 1.0])
    blocks: list[tuple[int, list[tuple[str, tuple[float, ...]]]]] = []

    def add_block(label: int, entries: list[tuple[str, tuple[float, ...]]]) -> None:
        blocks.append((label, entries))

    specs = []
    # C-star groups.
    cstar_entries = []
    for z in (0.01, 0.02):
        for cex in (7.0, 7.5):
            fname = f"cstar_{z}_{cex}.fits"
            cstar_entries.append((fname, (z, 0.0, 1.5, cex)))
            specs.append(
                (
                    fname,
                    LABEL_COMARCS_C,
                    (z, 0.0, 1.5, cex),
                    np.array([3.4, 3.5, 3.6]),
                    "logg",
                    np.array([0.0, 0.5, 1.0, 2.0]),
                )
            )
    add_block(LABEL_COMARCS_C, cstar_entries)

    mstar_entries = []
    for z in (0.01, 0.02):
        fname = f"mstar_{z}.fits"
        mstar_entries.append((fname, (z, 0.0, 0.0)))
        specs.append(
            (
                fname,
                LABEL_COMARCS_M,
                (z, 0.0, 0.0),
                np.array([3.55, 3.60, 3.64, 3.68, 3.72]),
                "logg",
                np.array([0.5, 1.0, 1.5, 2.0]),
            )
        )
    add_block(LABEL_COMARCS_M, mstar_entries)

    phoenix_entries = []
    for z in (0.01, 0.02):
        fname = f"phoenix_{z}.fits"
        phoenix_entries.append((fname, (z, 0.0, 0.0)))
        specs.append(
            (
                fname,
                LABEL_PHOENIX,
                (z, 0.0, 0.0),
                np.array([3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1]),
                "logg",
                np.array([2.0, 4.0, 6.0]),
            )
        )
    add_block(LABEL_PHOENIX, phoenix_entries)

    atlas_entries = []
    for z in (0.01, 0.02):
        fname = f"atlas9_{z}.fits"
        atlas_entries.append((fname, (z, 0.0, 0.0)))
        specs.append(
            (
                fname,
                LABEL_ATLAS9,
                (z, 0.0, 0.0),
                np.array([3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1]),
                "logg",
                np.array([0.0, 2.0, 4.0, 6.0]),
            )
        )
    add_block(LABEL_ATLAS9, atlas_entries)

    for label in (LABEL_WM_1E7, LABEL_WM_1E6, LABEL_WM_1E5):
        fname = f"wm_{label}.fits"
        add_block(label, [(fname, (0.015, 0.0, 0.0))])
        specs.append(
            (
                fname,
                label,
                (0.015, 0.0, 0.0),
                np.array([4.3, 4.4, 4.5, 4.6]),
                "logg",
                np.array([2.0, 4.0, 6.0]),
            )
        )

    add_block(LABEL_KOESTER, [("koester.fits", (0.02, 0.0, 0.0))])
    specs.append(
        (
            "koester.fits",
            LABEL_KOESTER,
            (0.02, 0.0, 0.0),
            np.array([3.8, 3.9, 4.0, 4.1]),
            "logg",
            np.array([6.5, 7.0, 8.0, 9.0]),
        )
    )

    for block_name in ("subsmc", "smc", "lmc", "sol"):
        entries = []
        for x_h in (0.2, 0.4):
            fname = f"{block_name}_wn_{x_h}.fits"
            params = (x_h, 0.8 - x_h, 0.0, 0.0, 0.0, 0.0, 0.0)
            entries.append((fname, params))
            specs.append(
                (
                    fname,
                    LABEL_POWR_WN,
                    params,
                    np.array([4.5, 4.7, 4.9, 5.1]),
                    "logRt",
                    np.array([-0.2, 0.0, 0.2, 0.4]),
                )
            )
        add_block(LABEL_POWR_WN, entries)

    wc_params = (0.0, 0.55, 0.4, 0.0, 0.05, 0.0, 0.0)
    add_block(LABEL_POWR_WC, [("sol-wcgrid.BC.fits", wc_params)])
    specs.append(
        (
            "sol-wcgrid.BC.fits",
            LABEL_POWR_WC,
            wc_params,
            np.array([4.5, 4.7, 4.9, 5.1]),
            "logRt",
            np.array([-0.2, 0.0, 0.2, 0.4]),
        )
    )

    # Write list and FITS files.
    list_lines = [str(len(blocks))]
    for label, entries in blocks:
        list_lines.append(f"{len(entries)} {label} 0.05 0.5")
        for fname, params in entries:
            list_lines.append(f"{fname} " + " ".join(f"{v:g}" for v in params))
    (ybc_dir / YBC_DEFAULT_LIST).write_text("\n".join(list_lines) + "\n")

    for fname, label, params, teff, second_name, second in specs:
        values = _synthetic_table_values(
            label, params, teff, second, av_nodes, len(filters)
        )
        _write_ybc_fits(
            regrid / fname,
            values,
            teff,
            second,
            second_name,
            av_nodes,
            filters,
        )
    return ybc_dir


def _expected_syn_bc(
    label: int,
    log_teff: float,
    second: float,
    av: float,
    z: float,
    filter_idx: int,
) -> float:
    z_term = 0.5 * np.log10(z) if label != LABEL_POWR_WC else 0.0
    return (
        (log_teff - 3.5) + 0.05 * second + 0.2 * av + z_term + 2.0 * label + filter_idx
    )


def test_load_ybc_and_evaluate_synthetic(tmp_path: Path) -> None:
    _build_synthetic_ybc_tree(tmp_path)
    ybc = load_ybc(tmp_path, "TEST")
    assert ybc.filter_names == ("U", "V")
    assert ybc.mbol_sun == 4.74
    assert ybc.version == "synthetic"
    assert ybc.n_filters == 2
    np.testing.assert_allclose(ybc.av_nodes, [0.0, 0.5, 1.0])

    # Phoenix-only cool star at an interpolated Z and Av.
    log_teff = np.log10(4000.0)
    av = 0.25
    z = 0.015
    bc = ybc.bc(log_teff, 4.0, z, av)
    assert bc.shape == (2,)
    expected = np.array(
        [_expected_syn_bc(LABEL_PHOENIX, log_teff, 4.0, av, z, idx) for idx in range(2)]
    )
    np.testing.assert_allclose(bc, expected, atol=1.0e-6)

    # Phoenix/ATLAS9 transition.
    log_teff = np.log10(6000.0)
    bc = ybc.bc(log_teff, 4.0, z, 0.0)
    w_ph = (LOG_PK_UP - log_teff) / (LOG_PK_UP - LOG_PK_SUB)
    expected = np.array(
        [
            w_ph * _expected_syn_bc(LABEL_PHOENIX, log_teff, 4.0, 0.0, z, idx)
            + (1.0 - w_ph) * _expected_syn_bc(LABEL_ATLAS9, log_teff, 4.0, 0.0, z, idx)
            for idx in range(2)
        ]
    )
    np.testing.assert_allclose(bc, expected, atol=1.0e-6)

    # Shape broadcasting.
    bc = ybc.bc(
        np.log10(np.array([[4000.0, 6000.0], [10000.0, 3500.0]])),
        4.0,
        0.015,
        0.0,
    )
    assert bc.shape == (2, 2, 2)


def test_ybc_av_clipping_and_invalid_inputs(tmp_path: Path) -> None:
    _build_synthetic_ybc_tree(tmp_path)
    ybc = load_ybc(tmp_path, "TEST")
    log_teff = np.log10(4000.0)
    with pytest.warns(UserWarning):
        clipped = ybc.bc(log_teff, 4.0, 0.015, 2.0)
    np.testing.assert_allclose(clipped, ybc.bc(log_teff, 4.0, 0.015, 1.0))
    with pytest.raises(ValueError):
        ybc.bc(np.nan, 4.0, 0.015, 0.0)
    with pytest.raises(ValueError):
        ybc.bc(log_teff, np.nan, 0.015, 0.0)
    with pytest.raises(ValueError):
        ybc.bc(log_teff, 4.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        ybc.bc(log_teff, 4.0, 0.015, 0.0, mdot=-1.0)
    with pytest.raises(ValueError):
        ybc.bc(
            np.log10(120000.0), 4.0, 0.015, 0.0, x=0.5, xc=1e-5, xn=1e-3
        )


def test_ybc_joblib_roundtrip(tmp_path: Path) -> None:
    _build_synthetic_ybc_tree(tmp_path)
    ybc = load_ybc(tmp_path, "TEST")
    path = tmp_path / "ybc.joblib"
    joblib.dump(ybc, path)
    loaded = joblib.load(path)
    pts = np.array([[4000.0, 6000.0, 10000.0], [4.0, 4.0, 4.0]])
    log_teff = np.log10(pts[0])
    np.testing.assert_allclose(
        loaded.bc(log_teff, pts[1], 0.015, 0.0),
        ybc.bc(log_teff, pts[1], 0.015, 0.0),
    )
    assert loaded.filter_names == ybc.filter_names


def test_rotating_and_unsupported_lists_rejected(tmp_path: Path) -> None:
    list_path = tmp_path / "rot.list"
    list_path.write_text("r1\n1 0 0.1 0.5\nfile.fits 0.01 0.0 0.0\n")
    infos_root = tmp_path / "YBC"
    (infos_root / "TEST" / "regrid").mkdir(parents=True)
    (infos_root / list_path.name).write_text(list_path.read_text())
    with pytest.raises(ValueError, match="rotating"):
        load_ybc(tmp_path, "TEST", list_name=list_path.name)

    bad = tmp_path / "bad.list"
    bad.write_text("1\n1 11 0.05 0.5\nfile.fits 1.0 0.5 0.0\n")
    (infos_root / bad.name).write_text(bad.read_text())
    with pytest.raises(ValueError, match="unsupported YBC label"):
        load_ybc(tmp_path, "TEST", list_name=bad.name)


def test_ybc_coordinates_constant() -> None:
    assert len(YBC_COORDINATES) == 11
    assert YBC_COORDINATES[LOG_TEFF_INDEX] == "log_teff"
    assert YBC_COORDINATES[LOG_G_INDEX] == "log_g"
    assert YBC_COORDINATES[LOG_RT_INDEX] == "log_rt"
    assert YBC_COORDINATES[AV_INDEX] == "av"
    assert YBC_COORDINATES[LOG_Z_INDEX] == "log_z"
    assert YBC_COORDINATES[LOG_MDOT_INDEX] == "log_mdot"
    assert YBC_COORDINATES[X_INDEX] == "x"
    assert YBC_COORDINATES[Y_INDEX] == "y"
    assert YBC_COORDINATES[XC_INDEX] == "xc"
    assert YBC_COORDINATES[XO_INDEX] == "xo"
    assert YBC_COORDINATES[XN_INDEX] == "xn"


def test_ybc_jam_roundtrip(tmp_path: Path) -> None:
    _build_synthetic_ybc_tree(tmp_path)
    raw = load_ybc(tmp_path, "TEST")
    jam = tmp_path / "jam" / "bc" / "ybc" / "20211014" / "TEST.npz"
    written = save_ybc_jam(tmp_path, "TEST", jam, release="20211014")
    assert written == jam
    assert jam.is_file()
    loaded = load_ybc_jam(jam)
    assert loaded.filter_names == raw.filter_names
    assert loaded.version == raw.version
    log_teff = np.log10(np.array([4000.0, 6000.0, 10000.0, 3500.0]))
    log_g = np.array([4.0, 4.0, 4.0, 4.5])
    np.testing.assert_allclose(
        loaded.bc(log_teff, log_g, 0.015, 0.25),
        raw.bc(log_teff, log_g, 0.015, 0.25),
        atol=1.0e-6,
    )
    with pytest.raises(FileNotFoundError):
        load_ybc_jam(tmp_path / "missing.npz")
