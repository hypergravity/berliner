"""PARSEC v1.2s/v2.0 track readers and MIST-style EEP grid construction.

The v2.0 implementation follows the PARSEC v2.0 convention described in
Nguyen et al. (2022): low-mass He-burning evolution is computed from a separate
ZAHB sequence, rotation is switched off beyond the ZAHB, and post-ZAHB models
are selected by the RGB-tip mass M_TRGB.  The non-rotating HB grid is therefore
shared by all rotation rates.

PARSEC v1.2s (Chen et al. 2014, 2015; Bressan et al. 2012) uses ``.DAT`` files
with 24 columns (no ``LOG_TC``/``LOG_RHC``) and provides low-mass HB tracks as
separate ``.HB.DAT`` files.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

import numpy as np

from berliner.coordinates.eep import (
    HB_GLOBAL_EEP_OFFSET,
    PARSEC_V12S_SPEC,
    PARSEC_V20_SPEC,
    EEPMetricConfig,
    EEPSpec,
    detect_hb_events,
    detect_primary_events,
    resample_to_eep,
)

HB_LOCAL_ANCHOR_INDEX = {"ZACHeB": 1, "TACHeB": 77, "TPAGB": 178}

_PARSEC_V20_NAME_RE = re.compile(
    r"^(?P<prefix>Z(?P<z>[0-9.]+)Y(?P<y>[0-9.]+)O_IN(?P<rot>[0-9.]+)OUT.*)"
    r"_M(?P<mass>[0-9.]+)\.TAB(?P<hb>\.HB)?$"
)
_PARSEC_V12S_NAME_RE = re.compile(
    r"^(?P<prefix>Z(?P<z>[0-9.]+)Y(?P<y>[0-9.]+)OUT.*?)"
    r"_M(?P<mass>[0-9.]+)(?P<hb>\.HB)?\.DAT$"
)


@dataclass(frozen=True)
class ParsecFileInfo:
    name: str
    metallicity: float
    helium: float
    rotation: float
    initial_mass: float
    family: str
    is_hb: bool
    format_version: str = "v2.0"

    @property
    def key(self) -> float:
        return self.initial_mass


def parse_parsec_filename(name: str) -> ParsecFileInfo | None:
    base = Path(name).name
    # PARSEC v1.2s distributes ADD files used only to merge sections; ignore.
    if "ADD" in base:
        return None
    match = _PARSEC_V20_NAME_RE.match(base)
    if match is not None:
        return ParsecFileInfo(
            name=base,
            metallicity=float(match.group("z")),
            helium=float(match.group("y")),
            rotation=float(match.group("rot")),
            initial_mass=float(match.group("mass")),
            family=match.group("prefix"),
            is_hb=match.group("hb") is not None,
            format_version="v2.0",
        )
    match = _PARSEC_V12S_NAME_RE.match(base)
    if match is not None:
        return ParsecFileInfo(
            name=base,
            metallicity=float(match.group("z")),
            helium=float(match.group("y")),
            rotation=0.0,
            initial_mass=float(match.group("mass")),
            family=match.group("prefix"),
            is_hb=match.group("hb") is not None,
            format_version="v1.2s",
        )
    return None


def parsec_spec_from_version(version: str) -> EEPSpec:
    key = version.lower()
    if key == "v2.0":
        return PARSEC_V20_SPEC
    if key == "v1.2s":
        return PARSEC_V12S_SPEC
    raise ValueError(f"unknown PARSEC format version {version!r}")


def read_parsec_columns(source: str | Path | io.TextIOBase | io.BytesIO) -> dict[str, np.ndarray]:
    """Read a PARSEC TAB/HB/DAT file into a dict of column arrays."""
    if isinstance(source, (str, Path)):
        with open(source, "r") as f:
            header = f.readline().split()
            data = np.loadtxt(f)
    else:
        raw = source.read()
        if isinstance(raw, bytes):
            raw = raw.decode()
        text = io.StringIO(raw)
        header = text.readline().split()
        data = np.loadtxt(text)

    data = np.atleast_2d(data)
    if data.shape[1] != len(header):
        raise ValueError(
            f"PARSEC table has {data.shape[1]} columns but header has {len(header)}"
        )
    return {name: data[:, i] for i, name in enumerate(header)}


def read_parsec_table_file(path: Path) -> dict[str, np.ndarray]:
    with path.open("r") as f:
        return read_parsec_columns(f)


def load_parsec_rotation_grid(
    source: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load TAB and HB columns from a directory or a PARSEC zip file.

    Returns ``(tab_tracks, hb_tracks)`` keyed by filename.
    """
    source = Path(source)
    tabs: dict[str, np.ndarray] = {}
    hbs: dict[str, np.ndarray] = {}

    if source.is_dir():
        for path in sorted(source.iterdir()):
            info = parse_parsec_filename(path.name)
            if info is None:
                continue
            cols = read_parsec_table_file(path)
            if info.is_hb:
                hbs[path.name] = cols
            else:
                tabs[path.name] = cols
        return tabs, hbs

    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            for name in sorted(zf.namelist()):
                info = parse_parsec_filename(name)
                if info is None:
                    continue
                with zf.open(name) as f:
                    cols = read_parsec_columns(io.BytesIO(f.read()))
                if info.is_hb:
                    hbs[Path(name).name] = cols
                else:
                    tabs[Path(name).name] = cols
        return tabs, hbs

    raise FileNotFoundError(f"unsupported PARSEC source: {source}")


class ParsecHBGrid:
    """Non-rotating PARSEC HB grid resampled onto an HB-local EEP grid."""

    def __init__(
        self,
        hb_tracks: Mapping[str, Mapping[str, np.ndarray]],
        *,
        spec: EEPSpec = PARSEC_V20_SPEC,
    ) -> None:
        if not hb_tracks:
            raise ValueError("no PARSEC HB tracks supplied")
        hb_anchors = spec.hb_local_anchors
        if hb_anchors is None:
            raise ValueError(f"EEP spec {spec.name!r} has no HB anchors")

        prepared: list[tuple[float, dict[str, np.ndarray]]] = []
        for name, cols in hb_tracks.items():
            info = parse_parsec_filename(name)
            if info is None:
                continue
            if len(next(iter(cols.values()))) < 30:
                continue
            if spec.metric.tc_scale != 0.0 and "LOG_TC" not in cols:
                continue
            events = detect_hb_events(cols, spec=spec)
            if events["TACHeB"] < 0:
                continue
            if events["TPAGB"] < 0:
                events["TPAGB"] = len(next(iter(cols.values()))) - 1
            resampled = resample_to_eep(
                cols,
                events,
                anchor_index=hb_anchors,
                metric=spec.metric,
                spec=spec,
            )
            mass_key = "MASS" if "MASS" in cols else "star_mass"
            zahb_mass = float(np.asarray(cols[mass_key])[0])
            prepared.append((zahb_mass, resampled))

        if len(prepared) < 2:
            raise ValueError("need at least two valid HB tracks")

        prepared.sort(key=lambda item: item[0])
        self.spec = spec
        self.mass = np.array([item[0] for item in prepared], dtype=float)
        self.columns = tuple(prepared[0][1].keys())
        self.n_eep = len(prepared[0][1]["eep"])
        self.eep_local = np.asarray(prepared[0][1]["eep"], dtype=float)
        self.grid: dict[str, np.ndarray] = {}
        for key in self.columns:
            self.grid[key] = np.stack(
                [np.asarray(item[1][key], dtype=float) for item in prepared],
                axis=0,
            )

    def interpolate_at_mass(self, mass: float) -> dict[str, np.ndarray]:
        mass = float(mass)
        lo = float(self.mass[0])
        hi = float(self.mass[-1])
        tol = 0.05
        if mass < lo - tol or mass > hi + tol:
            raise ValueError(
                f"M_TRGB={mass:.6f} outside HB ZAHB mass range [{lo:.6f}, {hi:.6f}]"
            )
        if mass < lo:
            print(f"warning: clamping M_TRGB={mass:.6f} to HB ZAHB min {lo:.6f}")
            mass = lo
        elif mass > hi:
            print(f"warning: clamping M_TRGB={mass:.6f} to HB ZAHB max {hi:.6f}")
            mass = hi
        out = {}
        for key in self.columns:
            vals = np.empty(self.n_eep, dtype=float)
            for j in range(self.n_eep):
                vals[j] = np.interp(mass, self.mass, self.grid[key][:, j])
            out[key] = vals
        return out


def _is_standard_v20(cols: Mapping[str, np.ndarray]) -> bool:
    return "LOG_TC" in cols and "LOG_RHC" in cols


def _has_standard_columns(cols: Mapping[str, np.ndarray], spec: EEPSpec) -> bool:
    if spec.family == "parsec" and spec.version == "2.0":
        return _is_standard_v20(cols)
    required = ("MASS", "AGE", "LOG_L", "LOG_TE", "LOG_R")
    if spec.version == "1.2s":
        required += ("H_CEN", "HE_CEN", "M_CORE_HE", "M_CORE_C")
    return all(key in cols for key in required)


def _eep_resample_tab_until(
    cols: Mapping[str, np.ndarray],
    events: Mapping[str, int],
    stop_event: str,
    metric: EEPMetricConfig,
    spec: EEPSpec,
) -> dict[str, np.ndarray]:
    from berliner.coordinates.eep import STRICT_ORDER

    stop_index = STRICT_ORDER.index(stop_event)
    allowed = set(STRICT_ORDER[: stop_index + 1])
    subset = {name: idx for name, idx in events.items() if name in allowed}
    return resample_to_eep(
        cols,
        subset,
        anchor_index=spec.anchors,
        metric=metric,
        spec=spec,
    )


def build_eep_track(
    tab_cols: Mapping[str, np.ndarray],
    hb_grid: ParsecHBGrid | None,
    *,
    spec: EEPSpec = PARSEC_V20_SPEC,
    metric: EEPMetricConfig | None = None,
) -> dict[str, np.ndarray]:
    """Build one MIST-style EEP track from a PARSEC TAB track.

    Current output runs from EEP 1 through the TPAGB anchor (808).  For
    low-mass tracks ending at RGBTip, the shared non-rotating HB track is
    interpolated at M_TRGB and attached; the 26-EEP RGBTip->ZACHeB interval is
    linearly bridged because PARSEC interrupts the track during the helium
    flash.
    """
    metric = metric or spec.metric
    events = detect_primary_events(tab_cols, spec=spec)
    if events["ZAMS"] < 0 or events["TAMS"] < 0 or events["RGBTip"] < 0:
        raise ValueError("failed to detect ZAMS/TAMS/RGBTip on PARSEC track")

    has_he_burning = events["TACHeB"] >= 0
    if not has_he_burning:
        if hb_grid is None:
            raise ValueError("low-mass PARSEC track requires an HB grid")
        tab_eep = _eep_resample_tab_until(
            tab_cols, events, "RGBTip", metric, spec
        )
        rgb_idx = events["RGBTip"]
        mass_trgb = float(np.asarray(tab_cols["MASS"])[rgb_idx])
        hb_cols = hb_grid.interpolate_at_mass(mass_trgb)

        tab_age_end = float(tab_eep["AGE"][-1])
        hb_age = np.asarray(hb_cols["AGE"], dtype=float)
        hb_cols = dict(hb_cols)
        hb_cols["AGE"] = hb_age - hb_age[0] + tab_age_end

        eep_rgbtip = int(spec.anchors["RGBTip"])
        eep_zacheb = int(spec.anchors["ZACHeB"])
        bridge_eep = np.arange(
            eep_rgbtip + 1,
            eep_zacheb,
            dtype=float,
        )
        result: dict[str, np.ndarray] = {}
        for key, tab_vals in tab_eep.items():
            if key == "eep":
                continue
            hb_vals = np.asarray(hb_cols[key], dtype=float)
            bridge = np.interp(
                bridge_eep,
                [eep_rgbtip, eep_zacheb],
                [tab_vals[-1], hb_vals[0]],
            )
            result[key] = np.concatenate((tab_vals, bridge, hb_vals))

        offset = spec.hb_global_offset
        if offset is None:
            offset = HB_GLOBAL_EEP_OFFSET
        hb_eep = hb_grid.eep_local + offset
        result["eep"] = np.concatenate(
            (
                np.asarray(tab_eep["eep"], dtype=float),
                bridge_eep,
                hb_eep,
            )
        )
        return result

    if events["TPAGB"] < 0:
        events = dict(events)
        events["TPAGB"] = len(next(iter(tab_cols.values()))) - 1
    return resample_to_eep(
        tab_cols,
        events,
        anchor_index=spec.anchors,
        metric=metric,
        spec=spec,
    )


def write_eep_tracks_fits(
    path: str | Path,
    tracks: list[tuple[float, Mapping[str, np.ndarray]]],
    metadata: Mapping[str, object],
) -> None:
    """Write flattened EEP tracks to a compact FITS binary table."""
    from astropy.io import fits

    if not tracks:
        raise ValueError("no tracks to write")
    tracks = sorted(tracks, key=lambda item: item[0])
    n_mass = len(tracks)
    n_eep = len(tracks[0][1]["eep"])
    if any(len(track["eep"]) != n_eep for _, track in tracks):
        raise ValueError("all tracks must share the same EEP length")

    keys = [key for key in tracks[0][1].keys() if key != "eep"]
    initial_mass = np.repeat(
        np.array([mass for mass, _ in tracks], dtype=float), n_eep
    )
    eep = np.concatenate([np.asarray(track["eep"], dtype=np.int32) for _, track in tracks])

    columns = [
        fits.Column(name="INITIAL_MASS", format="D", array=initial_mass),
        fits.Column(name="EEP", format="J", array=eep),
    ]
    for key in keys:
        values = np.concatenate(
            [np.asarray(track[key], dtype=float).reshape(-1) for _, track in tracks]
        )
        columns.append(fits.Column(name=key, format="D", array=values))

    hdu = fits.BinTableHDU.from_columns(columns, name="EEP_TRACKS")
    hdu.header["N_MASS"] = int(n_mass)
    hdu.header["N_EEP"] = int(n_eep)
    for key, value in metadata.items():
        hdu.header[str(key)] = value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def write_raw_tracks_fits(
    path: str | Path,
    tracks: list[tuple[float, Mapping[str, np.ndarray]]],
    metadata: Mapping[str, object],
) -> None:
    """Write raw PARSEC (e.g. VLMS) tracks as a flattened FITS binary table."""
    from astropy.io import fits

    if not tracks:
        return
    tracks = sorted(tracks, key=lambda item: item[0])
    keys = list(tracks[0][1].keys())
    lengths = [len(track[keys[0]]) for _, track in tracks]
    initial_mass = np.concatenate(
        [
            np.full(length, float(mass), dtype=float)
            for (mass, _), length in zip(tracks, lengths)
        ]
    )
    columns = [fits.Column(name="INITIAL_MASS", format="D", array=initial_mass)]
    for key in keys:
        values = np.concatenate(
            [np.asarray(track[key], dtype=float).reshape(-1) for _, track in tracks]
        )
        columns.append(fits.Column(name=key, format="D", array=values))

    hdu = fits.BinTableHDU.from_columns(columns, name="RAW_TRACKS")
    hdu.header["N_MASS"] = int(len(tracks))
    for key, value in metadata.items():
        hdu.header[str(key)] = value
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _metric_label(metric: EEPMetricConfig) -> str:
    return (
        f"Teff{metric.teff_scale:g}_logL{metric.logl_scale:g}_"
        f"age{metric.age_scale:g}_Tc{metric.tc_scale:g}_Rhoc{metric.rhoc_scale:g}"
    )


def _infer_parsec_spec(tabs: Mapping[str, Mapping[str, np.ndarray]]) -> EEPSpec:
    for name in tabs:
        info = parse_parsec_filename(name)
        if info is None:
            continue
        return parsec_spec_from_version(info.format_version)
    raise ValueError("no recognizable PARSEC TAB/DAT tracks found")


def process_parsec_z_grid(
    parsec_dir: str | Path,
    out_dir: str | Path,
    *,
    metric: EEPMetricConfig | None = None,
) -> dict[str, object]:
    """Process PARSEC grids for one metallicity.

    ``parsec_dir`` may be a directory of ``VAR_ROT*.zip``/extracted rotation
    grids (PARSEC v2.0), or a single grid directory/zip (PARSEC v1.2s).
    """
    source = Path(parsec_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_rot: dict[float, Path] = {}
    if source.is_dir():
        for path in source.iterdir():
            match = re.search(r"VAR_ROT([0-9.]+)_SH", path.name)
            if match is None:
                continue
            if not (path.is_dir() or path.suffix == ".zip"):
                continue
            rot = float(match.group(1))
            if path.is_dir() or rot not in by_rot:
                by_rot[rot] = path

    multi_rot = bool(by_rot)
    if multi_rot:
        sources = [by_rot[rot] for rot in sorted(by_rot)]
        nonrot_source = by_rot.get(0.0)
        if nonrot_source is None:
            raise FileNotFoundError("non-rotating PARSEC source not found")
    else:
        sources = [source]

    shared_hb_grid: ParsecHBGrid | None = None
    shared_spec: EEPSpec | None = None
    manifest: dict[str, object] = {
        "parsec_dir": str(parsec_dir),
        "out_dir": str(out_dir),
        "hb_zahb_mass_min": None,
        "hb_zahb_mass_max": None,
        "rotations": {},
    }

    if multi_rot:
        nonrot_tabs, nonrot_hbs = load_parsec_rotation_grid(nonrot_source)
        shared_spec = _infer_parsec_spec(nonrot_tabs)
        if metric is not None:
            shared_spec = replace(shared_spec, metric=metric)
        shared_hb_grid = ParsecHBGrid(nonrot_hbs, spec=shared_spec)
        manifest["spec"] = shared_spec.name
        manifest["hb_zahb_mass_min"] = float(shared_hb_grid.mass[0])
        manifest["hb_zahb_mass_max"] = float(shared_hb_grid.mass[-1])

    for grid_source in sources:
        tabs, hbs = load_parsec_rotation_grid(grid_source)
        if not tabs:
            if multi_rot:
                continue
            raise FileNotFoundError(f"no PARSEC tracks found in {grid_source}")

        info0 = next(
            info
            for info in (parse_parsec_filename(name) for name in tabs)
            if info is not None
        )
        if multi_rot and shared_spec is not None:
            spec = shared_spec
            hb_grid = shared_hb_grid
        else:
            spec = _infer_parsec_spec(tabs)
            if metric is not None:
                spec = replace(spec, metric=metric)
            hb_grid = ParsecHBGrid(hbs, spec=spec) if hbs else None
            manifest["spec"] = spec.name
            if hb_grid is not None:
                manifest["hb_zahb_mass_min"] = float(hb_grid.mass[0])
                manifest["hb_zahb_mass_max"] = float(hb_grid.mass[-1])

        rot = info0.rotation
        eep_tracks: list[tuple[float, dict[str, np.ndarray]]] = []
        raw_tracks: list[tuple[float, dict[str, np.ndarray]]] = []

        for name, cols in sorted(
            tabs.items(),
            key=lambda item: parse_parsec_filename(item[0]).initial_mass,
        ):
            info = parse_parsec_filename(name)
            if info is None:
                continue
            if not _has_standard_columns(cols, spec):
                raw_tracks.append((info.initial_mass, dict(cols)))
                continue
            try:
                eep = build_eep_track(cols, hb_grid, spec=spec, metric=spec.metric)
            except ValueError as exc:
                if "failed to detect" in str(exc):
                    raw_tracks.append((info.initial_mass, dict(cols)))
                    continue
                raise
            eep_tracks.append((info.initial_mass, eep))

        stem = f"VAR_ROT{rot:.2f}_SH_Z{info0.metallicity:g}_Y{info0.helium:g}"
        fits_path = out_dir / f"{stem}.fits"
        metadata = {
            "MODEL": f"PARSECv{spec.version}",
            "Z": float(info0.metallicity),
            "Y": float(info0.helium),
            "ROT": float(rot),
            "EEDEF": spec.name,
            "EEMETRIC": _metric_label(spec.metric),
            "HBSRC": "ROT0.00",
        }
        write_eep_tracks_fits(fits_path, eep_tracks, metadata)

        vlms_path = None
        if raw_tracks:
            vlms_path = out_dir / f"VLMS_ROT{rot:.2f}_SH_Z{info0.metallicity:g}_Y{info0.helium:g}.fits"
            write_raw_tracks_fits(
                vlms_path,
                raw_tracks,
                {
                    "MODEL": f"PARSECv{spec.version}",
                    "Z": float(info0.metallicity),
                    "Y": float(info0.helium),
                    "ROT": float(rot),
                    "NOTE": "VLMS/legacy tracks; no MIST EEP defined",
                },
            )

        manifest["rotations"][f"{rot:.2f}"] = {
            "source": str(grid_source),
            "n_eep_tracks": len(eep_tracks),
            "n_vlms_tracks": len(raw_tracks),
            "fits": str(fits_path),
            "vlms_fits": str(vlms_path) if vlms_path else None,
        }
        print(
            f"ROT {rot:.2f}: eep_tracks={len(eep_tracks)}, "
            f"vlms_tracks={len(raw_tracks)} -> {fits_path}"
        )

    return manifest
