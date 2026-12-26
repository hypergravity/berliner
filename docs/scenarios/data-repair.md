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
`PARSEC 2.0`, and `PARSEC 1.2s + COLIBRI PR16`), configurable spacing metrics,
and PARSEC TAB/HB stitching are already part of this contract; see
{doc}`../concepts/eep-coordinates` and {doc}`../development/data-pipeline`.

## Current status

Versioned EEP definitions and resampling (`berliner.coordinates`), native
readers (`berliner.adapters`), and PARSEC grid repair (`berliner.repair`) are
implemented. `repair_parsec_grid` stitches PARSEC TAB/HB tracks, resamples them
onto the versioned PARSEC EEP specs, and writes canonical FITS products plus
jam `.npz` products under `jam/model_grid/<eep_spec>/`;
`repair_parsec_rosenfield2016_grid` recalibrates the Rosenfield et al. (2016)
PARSEC v1.2s + COLIBRI PR16 tracks onto `parsec_v1.2s_r16_bln` (EEP `1..808`
plus the COLIBRI TP-AGB `PostAGB = 1409`), while
`build_parsec_rosenfield2016_native_grid` keeps the released rows unchanged
under `parsec_v1.2s_r16`. `berliner.diagnostics` is a placeholder. Module
boundaries follow {doc}`../development/architecture`: adapters parse native
files, `coordinates` computes EEP geometry, and repair operations stay
explicit, traceable, and never modify inputs silently.

## Remaining repair work

- model-agnostic track repairs: duplicate points, NaNs, monotonicity, and age
  resets;
- model-agnostic isochrone repairs;
- model-specific repair rules for MIST;
- `berliner.diagnostics` read-only audits.

## Related pages

- {doc}`../concepts/eep-coordinates`: EEP conventions and known limitations
- {doc}`../development/data-pipeline`: PARSEC and MIST processing pipeline
- {doc}`../api/coordinates`: EEP API reference
- {doc}`../api/repair`: repair module API reference
