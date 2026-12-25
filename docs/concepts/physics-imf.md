# IMF and population ingredients

## Initial mass function

`berliner.physics` provides a small IMF toolkit:

- `imf(mass, kind=...)`: differential number density;
- `imf_pdf(mass, kind=...)`: probability density;
- `imf_cdf(mass, kind=...)`: cumulative distribution;
- `integrate_imf(mmin, mmax, kind=...)`: number or mass fraction;
- `sample_imf(n, mmin, mmax, kind=..., seed=...)`: draw masses;
- `available_imfs()`: list supported names.

Supported forms:

| Name | Form |
| --- | --- |
| `salpeter1955` (`salpeter55`) | single power law, slope -2.35 |
| `kroupa2001` | broken power law, canonical 0.1 / 0.5 / 1.0 Msun breaks |
| `chabrier2003` | log-normal below 1 Msun, power law above |
| `broken_power_law` | user-specified slopes and breaks |
| `lognormal` | single log-normal |

Each function accepts `normalize=True` by default so that units are explicit:
the density is normalized over the integration interval.

## Sampling masses

```python
from berliner.physics import sample_imf

masses = sample_imf(10_000, mmin=0.1, mmax=100.0, kind="kroupa2001", seed=42)
```

Sampling uses an inverse-CDF construction on a fine grid, which is fast and
deterministic given `seed`. For distributions where the CDF is expensive, the
generic `InverseCDFSampler` in `berliner.sampling` provides the same interface
for arbitrary densities.

## Role in the wider framework

The IMF is the bridge between a population and its stellar content:

- in resolved population simulation, it supplies the initial mass draws;
- in isochrone weighting, it supplies the weight per isochrone point;
- in inference, its parameters can be part of the fitted parameter vector.

Bolometric corrections, photometric systems and synthetic magnitudes are
implemented in the `berliner.observables` layer ({doc}`observables`); a
batch population generator that maps IMF draws through `forward_star` is the
remaining photometric step for resolved populations.
