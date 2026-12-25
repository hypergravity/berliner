# `berliner.download`

`berliner.download` provides independent online downloaders for PARSEC and
MIST models. It does not import or modify the offline track, EEP, or isochrone
stages; each function returns an `astropy.table.Table` for direct use or saving.

```python
from berliner.download import (
    get_mist_isochrone,
    get_mist_track,
    get_parsec_isochrone,
)

parsec = get_parsec_isochrone(
    log_age=9.0,
    metallicity=0.0152,
    metallicity_kind="z",
    photsys_file="2mass_spitzer",
    imf_file="salpeter",
)

mist_iso = get_mist_isochrone(log_age=9.0, metallicity=0.0, alpha_feh=0.0)
mist_track = get_mist_track(initial_mass=1.0, metallicity=0.0, alpha_feh=0.0)
```

Notes:

- PARSEC downloads use the CMD form at
  `https://stev.oapd.inaf.it/cgi-bin/cmd`; the CMD server can take over a
  minute per single isochrone request.
- If the CMD TLS certificate chain cannot be verified by the local CA store,
  pass `ssl_verify=False` explicitly.
- MIST downloads post to the official interpolator forms at
  `https://mist.science/interp_isos.html` and
  `https://mist.science/interp_tracks.html`.

```{eval-rst}
.. automodule:: berliner.download
   :members:
   :undoc-members:
   :show-inheritance:
```
