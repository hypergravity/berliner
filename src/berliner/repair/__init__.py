"""Track and isochrone repair toolkit.

This package contains corrective track/isochrone processing:

- model-agnostic repair primitives;
- PARSEC TAB/HB stitching and EEP resampling;
- structured ``RepairReport`` objects and provenance metadata.

Adapters parse native model files, ``coordinates`` computes EEP geometry, and
``diagnostics`` performs read-only audits; repair lives here so corrective
transformations stay explicit and auditable.
"""

from .parsec import (
    PARSEC_GRID_NPZ_SCHEMA,
    ParsecGridArchive,
    ParsecGridCoverage,
    ParsecHBGrid,
    ParsecRepairError,
    ParsecRepairResult,
    ParsecRotationCoverage,
    ParsecRotationRepairResult,
    ParsecTrackRepair,
    build_parsec_rosenfield2016_native_grid,
    compare_parsec_isochrone,
    inspect_parsec_grid,
    load_parsec_grid_npz,
    parse_parsec_cmd_isochrone,
    repair_parsec_grid,
    repair_parsec_rosenfield2016_grid,
    repair_parsec_track,
    write_eep_tracks_fits,
    write_parsec_grid_npz,
    write_raw_tracks_fits,
)
from .report import RepairIssue, RepairReport

__all__ = [
    "PARSEC_GRID_NPZ_SCHEMA",
    "ParsecGridArchive",
    "ParsecGridCoverage",
    "ParsecHBGrid",
    "ParsecRepairError",
    "ParsecRepairResult",
    "ParsecRotationCoverage",
    "ParsecRotationRepairResult",
    "ParsecTrackRepair",
    "RepairIssue",
    "RepairReport",
    "build_parsec_rosenfield2016_native_grid",
    "compare_parsec_isochrone",
    "inspect_parsec_grid",
    "load_parsec_grid_npz",
    "parse_parsec_cmd_isochrone",
    "repair_parsec_grid",
    "repair_parsec_rosenfield2016_grid",
    "repair_parsec_track",
    "write_eep_tracks_fits",
    "write_parsec_grid_npz",
    "write_raw_tracks_fits",
]
