"""Download single PARSEC isochrones from the CMD web interface."""

from __future__ import annotations

import gzip
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import urljoin

from astropy.table import Table, vstack

from ._http import WebDownloadError, extract_links, fetch_url

__all__ = [
    "CMD_URL",
    "get_parsec_isochrone",
]

CMD_URL = "https://stev.oapd.inaf.it/cgi-bin/cmd"


@dataclass
class _CmdForm:
    """Parsed controls of the CMD input form."""

    action: str | None = None
    base_href: str | None = None
    defaults: list[tuple[str, str]] = field(default_factory=list)
    select_options: dict[str, list[str]] = field(default_factory=dict)
    select_defaults: dict[str, str] = field(default_factory=dict)
    radio_values: dict[str, list[str]] = field(default_factory=dict)
    radio_defaults: dict[str, str] = field(default_factory=dict)


class _CmdFormParser(HTMLParser):
    """Extract form defaults and select options from the CMD page."""

    def __init__(self) -> None:
        super().__init__()
        self.form = _CmdForm()
        self._select_name: str | None = None
        self._option_value: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        attr_dict = dict(attrs)

        if tag_lower == "form" and self.form.action is None:
            self.form.action = attr_dict.get("action")
            return
        if tag_lower == "base" and self.form.base_href is None:
            self.form.base_href = attr_dict.get("href")
            return
        if tag_lower == "input":
            self._handle_input(attr_dict)
            return
        if tag_lower == "select":
            self._select_name = attr_dict.get("name")
            if self._select_name:
                self.form.select_options.setdefault(self._select_name, [])
            return
        if tag_lower == "option" and self._select_name:
            value = attr_dict.get("value") or ""
            self._option_value = value
            self.form.select_options[self._select_name].append(value)
            if "selected" in attr_dict:
                self.form.select_defaults[self._select_name] = value

    def _handle_input(self, attr_dict: dict[str, str | None]) -> None:
        input_type = (attr_dict.get("type") or "text").lower()
        name = attr_dict.get("name")
        if not name:
            return
        value = attr_dict.get("value") or ""

        if input_type == "hidden":
            self.form.defaults.append((name, value))
        elif input_type == "radio":
            self.form.radio_values.setdefault(name, []).append(value)
            if "checked" in attr_dict:
                self.form.radio_defaults[name] = value
        elif input_type == "checkbox":
            if "checked" in attr_dict:
                self.form.defaults.append((name, value))
        elif input_type in {"submit", "reset", "button", "image", "file"}:
            return
        else:
            self.form.defaults.append((name, value))

    def finalize(self) -> _CmdForm:
        fields = list(self.form.defaults)
        for name, value in self.form.radio_defaults.items():
            fields.append((name, value))
        for name, options in self.form.select_options.items():
            if not options:
                continue
            default = self.form.select_defaults.get(name, options[0])
            fields.append((name, default))
        self.form.defaults = fields
        return self.form


def _parse_cmd_form(html: str) -> _CmdForm:
    parser = _CmdFormParser()
    parser.feed(html)
    return parser.finalize()


def _set_field(
    fields: Sequence[tuple[str, str]], name: str, value: str
) -> list[tuple[str, str]]:
    result = [(key, val) for key, val in fields if key != name]
    result.append((name, value))
    return result


def _resolve_select_option(
    requested: str,
    options: Sequence[str],
    *,
    prefix: str,
    default: str | None = None,
) -> str:
    if requested in options:
        return requested

    filename = requested.rsplit("/", 1)[-1]
    if not filename.endswith(".dat"):
        filename = f"{prefix}{filename}.dat"

    matches = [opt for opt in options if opt.rsplit("/", 1)[-1] == filename]
    if not matches:
        available = ", ".join(options[:10])
        raise ValueError(
            f"unknown option {requested!r}; available examples: {available}"
        )

    if default and "/" in default:
        default_dir = default.rsplit("/", 1)[0]
        preferred = [opt for opt in matches if opt.startswith(default_dir + "/")]
        if preferred:
            return preferred[0]
    return matches[0]


def _build_parsec_form(
    form: _CmdForm,
    *,
    log_age: float,
    metallicity: float,
    metallicity_kind: Literal["z", "mh"],
    photsys_file: str,
    imf_file: str,
    track_parsec: str,
    track_colibri: str,
    form_overrides: Mapping[str, str] | None = None,
) -> list[tuple[str, str]]:
    fields = list(form.defaults)

    radio_parsec = form.radio_values.get("track_parsec", [])
    if radio_parsec and track_parsec not in radio_parsec:
        raise ValueError(
            f"unknown track_parsec {track_parsec!r}; choose one of {radio_parsec}"
        )
    fields = _set_field(fields, "track_parsec", track_parsec)
    fields = _set_field(fields, "track_colibri", track_colibri)

    phot_options = form.select_options.get("photsys_file", [])
    phot_value = _resolve_select_option(
        photsys_file,
        phot_options,
        prefix="tab_mag_",
        default=form.select_defaults.get("photsys_file"),
    )
    fields = _set_field(fields, "photsys_file", phot_value)

    imf_options = form.select_options.get("imf_file", [])
    imf_value = _resolve_select_option(
        imf_file,
        imf_options,
        prefix="imf_",
        default=form.select_defaults.get("imf_file"),
    )
    fields = _set_field(fields, "imf_file", imf_value)

    fields = _set_field(fields, "isoc_isagelog", "1")
    fields = _set_field(fields, "isoc_lagelow", str(log_age))
    fields = _set_field(fields, "isoc_lageupp", str(log_age))
    fields = _set_field(fields, "isoc_dlage", "0.0")

    if metallicity_kind == "mh":
        fields = _set_field(fields, "isoc_ismetlog", "1")
        fields = _set_field(fields, "isoc_metlow", str(metallicity))
        fields = _set_field(fields, "isoc_metupp", str(metallicity))
        fields = _set_field(fields, "isoc_dmet", "0.0")
    else:
        fields = _set_field(fields, "isoc_ismetlog", "0")
        fields = _set_field(fields, "isoc_zlow", str(metallicity))
        fields = _set_field(fields, "isoc_zupp", str(metallicity))
        fields = _set_field(fields, "isoc_dz", "0.0")

    fields = _set_field(fields, "output_kind", "0")
    fields = _set_field(fields, "output_evstage", "1")
    fields = _set_field(fields, "output_gzip", "0")
    fields = _set_field(fields, "submit_form", "Submit")

    if form_overrides:
        for name, value in form_overrides.items():
            fields = _set_field(fields, name, str(value))
    return fields


def _extract_output_url(html: str, base_url: str) -> str:
    for href in extract_links(html):
        if "output" not in href:
            continue
        if not href.endswith((".dat", ".gz", ".gzip")):
            continue
        return urljoin(base_url, href)
    raise WebDownloadError("CMD response did not contain an output link")


def _parse_parsec_isochrone_text(text: str) -> Table:
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.lstrip().startswith("# Zini")]
    ends = [i for i, line in enumerate(lines) if "isochrone terminated" in line.lower()]
    if not starts:
        raise WebDownloadError("CMD output did not contain an isochrone header")

    blocks: list[list[str]] = []
    for start in starts:
        end_candidates = [i for i in ends if i > start]
        if not end_candidates:
            raise WebDownloadError("CMD output is missing isochrone terminator")
        blocks.append(lines[start : end_candidates[0]])

    tables: list[Table] = []
    for block in blocks:
        try:
            tables.append(Table.read(block, format="ascii.commented_header"))
        except Exception as exc:
            raise WebDownloadError(
                f"failed to parse CMD isochrone table: {exc}"
            ) from exc

    header = "\n".join(lines[: starts[0]])
    meta: dict[str, object] = {
        "source": "PARSEC CMD",
        "n_isochrones": len(tables),
    }
    version_match = re.search(r"PARSEC release\s+(\S+)", header)
    if version_match:
        meta["parsec_version"] = version_match.group(1)
    phot_match = re.search(r"Photometric system:\s*(.+)", header)
    if phot_match:
        meta["photometric_system"] = phot_match.group(1).strip()
    imf_match = re.search(r"IMF:\s*(.+)", header)
    if imf_match:
        meta["imf"] = imf_match.group(1).strip()

    if len(tables) == 1:
        table = tables[0]
    else:
        table = vstack(tables)
    table.meta.update(meta)
    return table


def get_parsec_isochrone(
    log_age: float = 9.0,
    *,
    metallicity: float = 0.0152,
    metallicity_kind: Literal["z", "mh"] = "z",
    photsys_file: str = "2mass_spitzer",
    imf_file: str = "salpeter",
    track_parsec: str = "parsec_CAF09_v2.0",
    track_colibri: str = "no",
    timeout: float = 300.0,
    ssl_verify: bool = True,
    form_overrides: Mapping[str, str] | None = None,
) -> Table:
    """Download one isochrone table from the PARSEC CMD web interface.

    Parameters
    ----------
    log_age : float, optional
        Logarithmic age in years.
    metallicity : float, optional
        Metallicity value; interpreted as ``Z`` or ``[M/H]`` according to
        ``metallicity_kind``.
    metallicity_kind : {"z", "mh"}, optional
        Convention of ``metallicity``: total ``Z`` (default) or ``[M/H]``.
    photsys_file : str, optional
        Photometric system shorthand (for example ``"2mass_spitzer"``) or a
        full option value from the CMD form.
    imf_file : str, optional
        IMF shorthand (for example ``"salpeter"``) or a full option value.
    track_parsec : str, optional
        PARSEC track set option, defaulting to ``"parsec_CAF09_v2.0"``.
    track_colibri : str, optional
        COLIBRI option; ``"no"`` keeps pure PARSEC tracks.
    timeout : float, optional
        HTTP timeout in seconds. CMD jobs can take more than a minute.
    ssl_verify : bool, optional
        Whether to verify TLS certificates. Set to ``False`` if the CMD
        server's certificate chain cannot be verified by the local CA store.
    form_overrides : Mapping[str, str], optional
        Additional raw CMD form fields to override.

    Returns
    -------
    astropy.table.Table
        Parsed isochrone table with CMD metadata in ``table.meta``.

    Raises
    ------
    WebDownloadError
        If the request, response, or table parsing fails.
    ValueError
        If a requested option is not present in the CMD form.
    """
    if metallicity_kind not in ("z", "mh"):
        raise ValueError("metallicity_kind must be 'z' or 'mh'")
    if not math.isfinite(metallicity):
        raise ValueError("metallicity must be finite")
    if metallicity_kind == "z" and metallicity <= 0.0:
        raise ValueError("metallicity Z must be positive")
    page = fetch_url(CMD_URL, timeout=timeout, ssl_verify=ssl_verify).decode(
        "utf-8", errors="replace"
    )
    form = _parse_cmd_form(page)
    action = urljoin(CMD_URL, form.action or CMD_URL)
    fields = _build_parsec_form(
        form,
        log_age=log_age,
        metallicity=metallicity,
        metallicity_kind=metallicity_kind,
        photsys_file=photsys_file,
        imf_file=imf_file,
        track_parsec=track_parsec,
        track_colibri=track_colibri,
        form_overrides=form_overrides,
    )
    response = fetch_url(
        action,
        data=fields,
        timeout=timeout,
        ssl_verify=ssl_verify,
    ).decode("utf-8", errors="replace")
    output_url = _extract_output_url(response, action)
    payload = fetch_url(output_url, timeout=timeout, ssl_verify=ssl_verify)
    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)
    table = _parse_parsec_isochrone_text(payload.decode("utf-8", errors="replace"))
    table.meta["source_url"] = output_url
    table.meta["cmd_url"] = CMD_URL
    return table
