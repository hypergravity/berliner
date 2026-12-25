"""Download single MIST isochrones and evolutionary tracks from mist.science."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from typing import Any
from urllib.parse import urljoin

import numpy as np
from astropy.table import Table

from ._http import WebDownloadError, extract_links, fetch_url

__all__ = [
    "MIST_ISO_ENDPOINT",
    "MIST_ISO_URL",
    "MIST_TRACK_ENDPOINT",
    "MIST_TRACK_URL",
    "get_mist_isochrone",
    "get_mist_track",
]

MIST_ISO_URL = "https://mist.science/interp_isos.html"
MIST_ISO_ENDPOINT = "https://mist.science/iso_form.php"
MIST_TRACK_URL = "https://mist.science/interp_tracks.html"
MIST_TRACK_ENDPOINT = "https://mist.science/track_form.php"

_ALPHA_CODES = {
    -0.2: "m2",
    0.0: "p0",
    0.2: "p2",
    0.4: "p4",
    0.6: "p6",
}


def _normalize_version(version: str | float) -> str:
    key = str(version).strip().lower()
    if key in {"mist1", "1.2", "v1.2"}:
        return "MIST1"
    if key in {"mist2", "2.5", "v2.5"}:
        return "MIST2"
    raise ValueError(
        f"unsupported MIST version {version!r}; use MIST1/1.2 or MIST2/2.5"
    )


def _normalize_vvcrit(vvcrit: float | str) -> str:
    if isinstance(vvcrit, str):
        key = vvcrit.strip().lower()
        if key in {"vvcrit0.4", "vvcrit0.0"}:
            return key
        try:
            value = float(key)
        except ValueError as exc:
            raise ValueError(f"unsupported vvcrit {vvcrit!r}; use 0.4 or 0.0") from exc
    else:
        value = float(vvcrit)

    if np.isclose(value, 0.4):
        return "vvcrit0.4"
    if np.isclose(value, 0.0):
        return "vvcrit0.0"
    raise ValueError(f"unsupported vvcrit {vvcrit!r}; use 0.4 or 0.0")


def _normalize_alpha(afe: float | str) -> str:
    if isinstance(afe, str):
        key = afe.strip().lower()
        if key in {"m2", "p0", "p2", "p4", "p6"}:
            return key
        try:
            afe = float(key)
        except ValueError as exc:
            raise ValueError(
                f"unsupported [alpha/Fe] {afe!r}; use -0.2, 0.0, 0.2, 0.4, or 0.6"
            ) from exc

    for value, code in _ALPHA_CODES.items():
        if np.isclose(float(afe), value):
            return code
    raise ValueError(f"unsupported [alpha/Fe] {afe!r}; use -0.2, 0.0, 0.2, 0.4, or 0.6")


def _validate_output_option(output_option: str) -> str:
    key = output_option.strip().lower()
    if key not in {"theory", "photometry"}:
        raise ValueError(
            f"unsupported output_option {output_option!r}; use 'theory' or 'photometry'"
        )
    return key


def _field_value(value: float | str) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.10g}"
    return str(value)


def _extract_zip_link(html: str, base_url: str) -> str:
    for href in extract_links(html):
        if "output" in href and href.endswith(".zip"):
            return urljoin(base_url, href)
    raise WebDownloadError("MIST response did not contain a ZIP output link")


def _read_zip_member(
    payload: bytes,
    *,
    preferred_suffix: str,
) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
            if not names:
                raise WebDownloadError("MIST ZIP archive is empty")
            matches = [
                name
                for name in names
                if name.lower().endswith(preferred_suffix.lower())
            ]
            member = matches[0] if matches else names[0]
            return archive.read(member).decode("utf-8", errors="replace")
    except zipfile.BadZipFile as exc:
        raise WebDownloadError(f"invalid MIST ZIP archive: {exc}") from exc


def _parse_mist_metadata(lines: Sequence[str]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for index, line in enumerate(lines[:40]):
        if "MIST version number" in line:
            meta["mist_version"] = line.split("=", 1)[1].strip()
        elif "MESA revision number" in line:
            meta["mesa_revision"] = line.split("=", 1)[1].strip()
        elif "Yinit" in line and "Zinit" in line and index + 1 < len(lines):
            tokens = lines[index + 1].lstrip("#").split()
            if len(tokens) >= 5:
                try:
                    values = [float(token) for token in tokens[:5]]
                except ValueError:
                    continue
                meta.update(
                    {
                        "yinit": values[0],
                        "zinit": values[1],
                        "feh": values[2],
                        "alpha_feh": values[3],
                        "vvcrit": values[4],
                    }
                )
        elif line.startswith("#") and "initial_mass" in line and "N_pts" in line:
            if index + 1 >= len(lines):
                continue
            tokens = lines[index + 1].lstrip("#").split()
            if len(tokens) >= 6:
                meta.update(
                    {
                        "initial_mass": float(tokens[0]),
                        "n_pts": int(tokens[1]),
                        "n_eep": int(tokens[2]),
                        "n_col": int(tokens[3]),
                        "phase_flag": tokens[4],
                        "track_type": tokens[5],
                    }
                )
        elif line.startswith("# EEPs:"):
            meta["eeps"] = tuple(int(token) for token in line.split(":", 1)[1].split())
    return meta


def _parse_mist_table(
    text: str,
    *,
    column_marker: str,
) -> Table:
    lines = text.splitlines()
    column_line = None
    column_names: list[str] = []
    for index, line in enumerate(lines[:40]):
        if not line.startswith("#"):
            continue
        tokens = line.lstrip("#").split()
        if tokens and tokens[0] == column_marker:
            column_names = tokens
            column_line = index
            break
    if column_line is None:
        raise WebDownloadError(
            f"MIST output has no column header starting with {column_marker!r}"
        )

    data_lines = [
        line
        for line in lines[column_line + 1 :]
        if line.strip() and not line.lstrip().startswith("#")
    ]
    try:
        data = np.loadtxt(data_lines)
    except ValueError as exc:
        raise WebDownloadError(f"failed to read MIST table: {exc}") from exc
    data = np.atleast_2d(data)
    if data.shape[1] != len(column_names):
        raise WebDownloadError(
            f"MIST table has {data.shape[1]} columns but header has {len(column_names)}"
        )
    table = Table(data, names=column_names)
    table.meta.update(_parse_mist_metadata(lines))
    return table


def _parse_mist_isochrone_text(text: str) -> Table:
    return _parse_mist_table(text, column_marker="EEP")


def _parse_mist_track_text(text: str) -> Table:
    lines = text.splitlines()
    column_line = None
    column_names: list[str] = []
    for index, line in enumerate(lines[:40]):
        if line.startswith("#") and "star_age" in line and "star_mass" in line:
            column_names = line.lstrip("#").split()
            column_line = index
            break
    if column_line is None:
        raise WebDownloadError("MIST track output has no column header")

    data_lines = [
        line
        for line in lines[column_line + 1 :]
        if line.strip() and not line.lstrip().startswith("#")
    ]
    try:
        data = np.loadtxt(data_lines)
    except ValueError as exc:
        raise WebDownloadError(f"failed to read MIST track table: {exc}") from exc
    data = np.atleast_2d(data)
    if data.shape[1] != len(column_names):
        raise WebDownloadError(
            f"MIST track has {data.shape[1]} columns but header has {len(column_names)}"
        )
    table = Table(data, names=column_names)
    table.meta.update(_parse_mist_metadata(lines))
    return table


def _build_mist_common_fields(
    *,
    version: str | float,
    vvcrit: float | str,
    alpha_feh: float | str,
    output_option: str,
    phot: str,
    av: float,
) -> list[tuple[str, str]]:
    return [
        ("version", _normalize_version(version)),
        ("v_div_vcrit", _normalize_vvcrit(vvcrit)),
        ("alpha_value", _normalize_alpha(alpha_feh)),
        ("output_option", _validate_output_option(output_option)),
        ("output", str(phot)),
        ("Av_value", _field_value(av)),
    ]


def get_mist_isochrone(
    log_age: float = 9.0,
    *,
    metallicity: float = 0.0,
    alpha_feh: float = 0.0,
    vvcrit: float = 0.4,
    av: float = 0.0,
    version: str = "MIST2",
    output_option: str = "theory",
    phot: str = "UBVRIplus",
    timeout: float = 300.0,
    ssl_verify: bool = True,
) -> Table:
    """Download one MIST isochrone table from mist.science.

    Parameters
    ----------
    log_age : float, optional
        Logarithmic age in years (``log10(age/yr)``).
    metallicity : float, optional
        Initial ``[Fe/H]``.
    alpha_feh : float or str, optional
        Initial ``[alpha/Fe]``; allowed values are ``-0.2``, ``0.0``,
        ``0.2``, ``0.4``, and ``0.6`` (or codes ``m2``/``p0``/...).
    vvcrit : float or str, optional
        Initial rotation ``v/vcrit``; use ``0.4`` or ``0.0`` (or
        ``vvcrit0.4``/``vvcrit0.0``).
    av : float, optional
        Extinction ``Av`` applied by the MIST interpolator.
    version : str, optional
        MIST version: ``MIST1``/``1.2`` or ``MIST2``/``2.5``.
    output_option : str, optional
        ``"theory"`` for theoretical quantities or ``"photometry"`` for
        synthetic photometry.
    phot : str, optional
        Photometric system option used when ``output_option="photometry"``.
    timeout : float, optional
        HTTP timeout in seconds.
    ssl_verify : bool, optional
        Whether to verify TLS certificates.

    Returns
    -------
    astropy.table.Table
        Parsed MIST isochrone with header metadata in ``table.meta``.

    Raises
    ------
    WebDownloadError
        If the request or ZIP/table parsing fails.
    ValueError
        If a requested MIST option is unsupported.
    """
    fields = _build_mist_common_fields(
        version=version,
        vvcrit=vvcrit,
        alpha_feh=alpha_feh,
        output_option=output_option,
        phot=phot,
        av=av,
    )
    fields.extend(
        [
            ("age_scale", "log10"),
            ("age_type", "single"),
            ("age_value", _field_value(log_age)),
            ("FeH_value", _field_value(metallicity)),
        ]
    )

    response = fetch_url(
        MIST_ISO_ENDPOINT,
        data=fields,
        timeout=timeout,
        ssl_verify=ssl_verify,
    ).decode("utf-8", errors="replace")
    zip_url = _extract_zip_link(response, MIST_ISO_ENDPOINT)
    payload = fetch_url(zip_url, timeout=timeout, ssl_verify=ssl_verify)
    text = _read_zip_member(payload, preferred_suffix=".iso")
    table = _parse_mist_isochrone_text(text)
    table.meta["source_url"] = zip_url
    table.meta["mist_page"] = MIST_ISO_URL
    return table


def get_mist_track(
    initial_mass: float = 1.0,
    *,
    metallicity: float = 0.0,
    alpha_feh: float = 0.0,
    vvcrit: float = 0.4,
    av: float = 0.0,
    version: str = "MIST2",
    output_option: str = "theory",
    phot: str = "UBVRIplus",
    timeout: float = 300.0,
    ssl_verify: bool = True,
) -> Table:
    """Download one MIST EEP evolutionary track from mist.science.

    Parameters
    ----------
    initial_mass : float, optional
        Initial mass in solar masses.
    metallicity : float, optional
        Initial ``[Fe/H]``.
    alpha_feh : float or str, optional
        Initial ``[alpha/Fe]``; allowed values are ``-0.2``, ``0.0``,
        ``0.2``, ``0.4``, and ``0.6`` (or codes ``m2``/``p0``/...).
    vvcrit : float or str, optional
        Initial rotation ``v/vcrit``; use ``0.4`` or ``0.0``.
    av : float, optional
        Extinction ``Av`` applied when requesting synthetic photometry.
    version : str, optional
        MIST version: ``MIST1``/``1.2`` or ``MIST2``/``2.5``.
    output_option : str, optional
        ``"theory"`` or ``"photometry"``.
    phot : str, optional
        Photometric system option used when ``output_option="photometry"``.
    timeout : float, optional
        HTTP timeout in seconds.
    ssl_verify : bool, optional
        Whether to verify TLS certificates.

    Returns
    -------
    astropy.table.Table
        Parsed MIST EEP track with header metadata in ``table.meta``.

    Raises
    ------
    WebDownloadError
        If the request or ZIP/table parsing fails.
    ValueError
        If a requested MIST option is unsupported.
    """
    fields = _build_mist_common_fields(
        version=version,
        vvcrit=vvcrit,
        alpha_feh=alpha_feh,
        output_option=output_option,
        phot=phot,
        av=av,
    )
    fields.extend(
        [
            ("mass_type", "single"),
            ("mass_value", _field_value(initial_mass)),
            ("new_met_value", _field_value(metallicity)),
        ]
    )

    response = fetch_url(
        MIST_TRACK_ENDPOINT,
        data=fields,
        timeout=timeout,
        ssl_verify=ssl_verify,
    ).decode("utf-8", errors="replace")
    zip_url = _extract_zip_link(response, MIST_TRACK_ENDPOINT)
    payload = fetch_url(zip_url, timeout=timeout, ssl_verify=ssl_verify)
    text = _read_zip_member(payload, preferred_suffix=".track.eep")
    table = _parse_mist_track_text(text)
    table.meta["source_url"] = zip_url
    table.meta["mist_page"] = MIST_TRACK_URL
    return table
