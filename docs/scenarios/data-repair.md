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

## What is covered

- model- and version-specific EEP definitions (`MIST 1.2`, `MIST 2.5`,
  `PARSEC 1.2s`, `PARSEC 2.0`);
- configurable spacing metrics and explicit validation when data does not
  match assumptions;
- PARSEC TAB/HB stitching into a MIST-like single grid;
- track and isochrone repairs with structured reports and provenance metadata.

## What is implemented today

| Component | Module | Status |
| --- | --- | --- |
| EEP definitions and resampling | `berliner.coordinates` | implemented, versioned |
| Native track readers | `berliner.adapters` | implemented for MIST and PARSEC |
| PARSEC TAB/HB stitching | `berliner.adapters.parsec` | implemented; planned to migrate into `berliner.repair.parsec` |
| Read-only diagnostics | `berliner.diagnostics` | planned placeholder |
| Repair framework and reports | `berliner.repair` | placeholder, planned |

```{note}
`berliner.repair` is reserved for corrective track and isochrone processing.
Adapters only parse native model files, `coordinates` computes EEP geometry,
and `diagnostics` performs read-only audits. Repair operations live in
`berliner.repair` so that corrective transformations stay explicit, traceable,
and never modify inputs silently.
```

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
