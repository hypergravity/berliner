# berliner

Next-generation stellar model interpolation toolkit.

This repository is a fresh restart of `berliner`. The previous codebase has been
preserved as a reference at:

- `../berliner-v1`

Current goals:

- build a clean core for stellar-track and isochrone interpolation
- support modern `MIST` and `PARSEC` model families
- separate model adapters, coordinate transforms, interpolation kernels, and diagnostics
- keep room for high-throughput and HPC-oriented execution

Planned top-level layout:

- `src/berliner/adapters/`
- `src/berliner/coordinates/`
- `src/berliner/interpolation/`
- `src/berliner/diagnostics/`
- `src/berliner/observables/`
- `tests/`
