# EEP coordinate auditing and data repair

## The scenario

EEP coordinates are the contract between stellar evolution tracks and
everything built on top of them. Public grids are heterogeneous: files have
different column sets, evolutionary phases, age conventions, and missing
values. The scenario is to audit those inputs and apply explicit, traceable
repairs before resampling onto versioned EEP coordinates:

```text
native tracks / isochrones
    -> audit assumptions and data integrity
    -> apply explicit, traceable repairs
    -> resample onto versioned EEP coordinates
    -> canonical tracks / isochrones with provenance
```

Versioned EEP definitions (`MIST 1.2`, `MIST 2.5`, `PARSEC 1.2s`,
`PARSEC 2.0`), configurable spacing metrics, and PARSEC TAB/HB stitching are
already part of this contract; see {doc}`../concepts/eep-coordinates` and
{doc}`../development/data-pipeline`.

## Current status

Versioned EEP definitions and resampling (`berliner.coordinates`) and native
readers (`berliner.adapters`) are implemented; PARSEC TAB/HB stitching lives
in `berliner.adapters.parsec` and is planned to migrate into
`berliner.repair.parsec`. `berliner.repair` and `berliner.diagnostics` are
placeholders. Module boundaries follow {doc}`../development/architecture`:
adapters parse native files, `coordinates` computes EEP geometry, and repair
operations stay explicit, traceable, and never modify inputs silently.

## Near-term repair work

- model-agnostic track repairs: duplicate points, NaNs, monotonicity, and age
  resets;
- model-agnostic isochrone repairs;
- model-specific repair rules for MIST and PARSEC;
- structured `RepairReport` objects and provenance metadata.

## Related pages

- {doc}`../concepts/eep-coordinates`: EEP conventions and known limitations
- {doc}`../development/data-pipeline`: PARSEC and MIST processing pipeline
- {doc}`../api/coordinates`: EEP API reference
- {doc}`../api/repair`: repair module API (planned)
