# Sampler Benchmark Report
Single-process CPU timing; median of `3` repeats. Generated on alpha / Python 3.14.6.
## Benchmark problems
- **Gaussian 4D**: standard normal `N(0, I_4)`; target includes the normalisation constant; exact mean `0`, exact covariance `I_4`.
- **Eggbox 2D**: standard Multinest/nestle eggbox on `[0, 1]^2`, `logL = (2 + cos((10*pi*x0 - 5*pi)/2) * cos((10*pi*x1 - 5*pi)/2))^5`; uniform prior on the unit box; 13 equal-height modes. Reference mode masses and mode centres are from the exact grid/evaluation.
- Requested returned samples: Gaussian `5000`, eggbox `2000`. For weighted samplers, ESS is Kish ESS; for dynesty the raw nested ESS is reported.
## Sampler configurations
| Sampler | Gaussian configuration | Eggbox configuration |
|---|---|---|
| rejection | matched wider Gaussian q(σ=1.2), exact log-envelope, batch 4096 | uniform q on unit box, log-envelope 243, batch 65536 |
| importance | matched wider Gaussian q(σ=1.2), n proposal draws = n samples | uniform q on unit box, n proposal draws = n samples |
| metropolis_hastings | x0=(0.5,-0.4,0.3,-0.2), burn=1000, adaptive scale | x0=(0.5,0.5), proposal scale=0.05, burn=1000, adaptive scale |
| emcee | 16 walkers, burn=500, stretch move | 32 walkers (uniform init), burn=500, stretch move |
| dynesty | bounds [-8,8]^4, nlive=100, dlogz=1, rwalk | uniform [0,1]^2, nlive=200, dlogz=1, rwalk |
## Metrics definitions
- `us/sample`: median wall time divided by requested samples.
- `ESS`: effective sample size (Kish for weighted; equal-weight samplers return their returned sample count; dynesty uses raw nested ESS).
- Gaussian accuracy: `mean_err_rms`, relative covariance error `||Σ_hat-Σ||_F/||Σ||_F`, and 2D marginal TV distance.
- Eggbox accuracy: number of 13 equal modes with >1% posterior mass within radius 0.05 of each mode centre, and TV distance of mode-mass distribution vs 1/13 each (plus any outside-mode mass).
## Gaussian 4D results
| Sampler | n | median time (s) | us/sample | n_eval | ESS | acceptance | mean err | cov err | TV_2D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rejection | 5000 | 0.0019 | 0.371 | 8192 | 5000 | 0.699 | 0.0110 | 0.0284 | 0.1105 |
| importance | 5000 | 0.0010 | 0.206 | 5000 | 4733 | — | 0.0159 | 0.0318 | 0.1093 |
| metropolis_hastings | 5000 | 0.1010 | 20.202 | 6001 | 5000 | 0.241 | 0.0566 | 0.0714 | 0.2794 |
| emcee | 5000 | 0.2683 | 53.663 | 13008 | 5000 | 0.593 | 0.0516 | 0.1530 | 0.1925 |
| dynesty | 5000 | 0.8040 | 160.805 | 12981 | 317 | — | 0.0567 | 0.1154 | 0.3677 |

![Gaussian posterior](sampler_gaussian_posterior.png)
## Eggbox 2D results
| Sampler | n | median time (s) | us/sample | n_eval | ESS | acceptance | modes found | TV mode mass | max logL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rejection | 2000 | 0.3159 | 157.959 | 2424832 | 2000 | 0.001 | 13/13 | 0.0350 | 243.0 |
| importance | 2000 | 0.0004 | 0.224 | 2000 | 2 | — | 4/13 | 0.7392 | 241.2 |
| metropolis_hastings | 2000 | 0.0818 | 40.885 | 3001 | 2000 | 0.051 | 1/13 | 0.9231 | 243.0 |
| emcee | 2000 | 0.2117 | 105.853 | 18016 | 2000 | 0.073 | 13/13 | 0.1630 | 243.0 |
| dynesty | 2000 | 2.0461 | 1023.054 | 23656 | 447 | — | 11/13 | 0.3058 | 243.0 |

![Eggbox posterior](sampler_eggbox_posterior.png)

Interpretation caveat for emcee: its eggbox score benefits from the 32 walkers being initialised uniformly over `[0,1]^2`, which seeds several of the 13 equal-height modes. emcee's stretch move can hop between equal modes when walkers are present in different modes, but it is not a dedicated multimodal sampler: if all walkers start in a single mode, the chain stays in that one mode (verified separately: 1/13 modes found). Use dynesty or explicit mode-jumping methods when mode structure/weights are not known and symmetric.
## Supplementary: 1D prior/generative sampler
| Sampler | n | median time (s) | us/sample | mean err | std |
|---|---:|---:|---:|---:|---:|
| inverse_cdf | 20000 | 0.0021 | 0.105 | 0.0123 | 1.0008 |
| rejection | 20000 | 0.0014 | 0.069 | 0.0060 | 1.0002 |
## Summary and recommendation
Composite score (0--1):

- Gaussian: `0.50*accuracy + 0.25*speed + 0.25*eval_efficiency`; accuracy = `1 - (0.45*mean_err + 0.35*cov_err + 0.20*TV_2D)`, speed = `max(0, 1 - 0.25*log10(t/t_min))`, eval_efficiency = `max(0, 1 - 0.25*log10(n_eval/n_samples))`.
- Eggbox: `0.70*accuracy + 0.15*speed + 0.15*eval_efficiency`; accuracy = `0.5*(modes_found/13) + 0.5*(1-TV_mode_mass)`.
- Overall: `0.40*Gaussian + 0.40*Eggbox + 0.20*robustness`; robustness penalizes proposal/envelope tuning or single-chain limitations (fixed robustness scores: rejection 0.45, importance 0.25, MH 0.70, emcee 0.85, dynesty 0.95).
- Stars: ≥0.80 ⭐️⭐️⭐️⭐️⭐️, ≥0.65 four, ≥0.50 three, ≥0.30 two, else one.
| Rank | Sampler | Gaussian score | Eggbox score | Robustness | Overall | Rating | Note |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | emcee | 0.765 | 0.807 | 0.85 | 0.799 | ⭐️⭐️⭐️⭐️ | solid default for non-differentiable multi-D posteriors; here benefits from broad walker initialisation, not a general multimodal guarantee |
| 2 | rejection | 0.952 | 0.765 | 0.45 | 0.777 | ⭐️⭐️⭐️⭐️ | exact independent; needs proposal/envelope; poor in high-D / tiny-volume posteriors |
| 3 | dynesty | 0.724 | 0.662 | 0.95 | 0.744 | ⭐️⭐️⭐️⭐️ | handles multimodal posteriors and returns evidence; needs enough live points and more likelihood calls |
| 4 | importance | 0.980 | 0.499 | 0.25 | 0.642 | ⭐️⭐️⭐️ | fast and exact in low-D; ESS collapses for sharp multimodal eggbox |
| 5 | metropolis_hastings | 0.817 | 0.262 | 0.70 | 0.572 | ⭐️⭐️⭐️ | cheap per step; single-chain random walk misses multimodal eggbox |
