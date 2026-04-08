# hawkesSAEM

Stochastic approximation EM (SAEM) for exponential-kernel Hawkes processes with missing events, implemented in R + Rcpp (+ RcppParallel).

## Installation

```r
# install.packages("devtools")
devtools::install_github("yu-jingtian/hawkesSAEM")
```

## Quickstart

```r
library(hawkesSAEM)

sim <- simulate_hawkes_missing(
  mu = 1.0, alpha = 0.8, beta = 1.2,
  horizon = 10, p_miss = 0.2, seed = 1
)

mle <- fit_mle_obs_comp(sim$t_obs, horizon = 10, t_comp = sim$t_comp)
mle$mle_obs
mle$mle_comp

fit_seq <- run_saem(
  sim$t_obs, horizon = 10, p_miss = 0.2,
  proposal = "sequential",
  N_base = 2000, maxit = 20, seed = 1, verbose = TRUE
)

fit_unif <- run_saem(
  sim$t_obs, horizon = 10, p_miss = 0.2,
  proposal = "uniform",
  N_base = 2000, maxit = 20, seed = 1, verbose = TRUE
)

fit_seq$est
fit_unif$est
tail(fit_seq$df_est, 3)
```

## Notes

- `HawkesEM()` runs the sequential-proposal SAEM algorithm.
- `HawkesEM_unif()` runs the uniform-proposal SAEM baseline.
- `run_saem()` is the main compact wrapper for a single fit.
