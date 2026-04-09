#' Simulate Hawkes event times with Bernoulli missingness
#'
#' @description
#' Simulates a complete Hawkes event sequence on \eqn{(0,T]} using
#' \code{simulateHawkes()} (from the \pkg{hawkes} package) and then
#' generates an observed subsequence by independently retaining each event with
#' probability \eqn{1 - p_{miss}}.
#'
#' This is a lightweight helper intended for reproducible examples and
#' simulation studies.
#'
#' @param mu Baseline intensity \eqn{\mu > 0}.
#' @param alpha Excitation parameter \eqn{\alpha \ge 0}.
#' @param beta Decay parameter \eqn{\beta > 0}.
#' @param horizon Observation horizon \eqn{T > 0}.
#' @param p_miss Missingness probability in \eqn{(0,1)}.
#' @param seed Integer seed for reproducibility.
#'
#' @return A list with elements:
#' \itemize{
#'   \item \code{t_comp}: complete event times (numeric vector).
#'   \item \code{t_obs}: observed event times after missingness (numeric vector).
#'   \item \code{obs_ind}: 0/1 indicator for whether each complete event was observed.
#'   \item \code{seed}: the seed used.
#' }
#'
#' @examples
#' \dontrun{
#' sim <- simulate_hawkes_missing(mu=1, alpha=0.8, beta=1.2, horizon=2, p_miss=0.2, seed=1)
#' length(sim$t_comp); length(sim$t_obs)
#' }
#'
#' @export
simulate_hawkes_missing <- function(mu, alpha, beta, horizon, p_miss, seed = 1L) {
  stopifnot(is.numeric(mu), length(mu) == 1L, is.finite(mu), mu > 0)
  stopifnot(is.numeric(alpha), length(alpha) == 1L, is.finite(alpha), alpha >= 0)
  stopifnot(is.numeric(beta), length(beta) == 1L, is.finite(beta), beta > 0)
  stopifnot(is.numeric(horizon), length(horizon) == 1L, is.finite(horizon), horizon > 0)
  stopifnot(is.numeric(p_miss), length(p_miss) == 1L, is.finite(p_miss), p_miss > 0, p_miss < 1)

  seed <- as.integer(seed)
  set.seed(seed)

  h <- hawkes::simulateHawkes(mu, alpha, beta, horizon)
  t_comp <- as.numeric(h[[1]])

  n <- length(t_comp)
  obs_ind <- stats::rbinom(n, size = 1L, prob = 1 - p_miss)
  t_obs <- t_comp[obs_ind == 1L]

  list(t_comp = t_comp, t_obs = t_obs, obs_ind = obs_ind, seed = seed)
}


#' Fit Hawkes model by observed-data MLE and (optional) complete-data MLE
#'
#' @description
#' Convenience helper for simulations: computes MLE on observed event times, and,
#' if \code{t_comp} is provided, also computes the complete-data MLE as a reference.
#'
#' @param t_obs Observed event times.
#' @param horizon Observation horizon.
#' @param t_comp Optional complete event times (for benchmarking).
#' @param ... Additional arguments forwarded to \code{hawkesMLE()} (e.g. \code{max_it}).
#'
#' @return A list with elements \code{mle_obs} and (if available) \code{mle_comp}.
#' Each is a numeric vector \code{c(mu, alpha, beta)} with attribute \code{fmin}.
#'
#' @export
fit_mle_obs_comp <- function(t_obs, horizon, t_comp = NULL, ...) {
  stopifnot(is.numeric(t_obs))
  stopifnot(is.numeric(horizon), length(horizon) == 1L, is.finite(horizon), horizon > 0)

  mle_obs <- hawkesMLE(t_obs = t_obs, horizon = horizon, ...)

  if (!is.null(t_comp)) {
    stopifnot(is.numeric(t_comp))
    mle_comp <- hawkesMLE(t_obs = t_comp, horizon = horizon, ...)
    return(list(mle_obs = mle_obs, mle_comp = mle_comp))
  }

  list(mle_obs = mle_obs)
}


#' Run a single SAEM fit and collect a compact summary
#'
#' @description
#' Runs either \code{HawkesEM()} (sequential proposal) or \code{HawkesEM_unif()}
#' (uniform proposal) and returns a compact summary plus the full iteration trace.
#'
#' Initialization defaults to the observed-data MLE when \code{mu_ini},
#' \code{alpha_ini}, and \code{beta_ini} are not supplied.
#'
#' @param t_obs Observed event times.
#' @param horizon Observation horizon.
#' @param p_miss Missingness probability.
#' @param proposal Proposal type: \code{"sequential"} (SAEM-style banked update) or \code{"uniform"} (uniform-proposal SAEM baseline).
#' @param mu_ini,alpha_ini,beta_ini Optional initial values. If any are \code{NULL},
#'   the missing entries are filled from \code{hawkesMLE(t_obs, horizon)}.
#' @param epsilon,N_base,maxit,delta,seed,verbose Passed to the underlying SAEM routine.
#' @param n_threads Optional positive integer. If supplied, sets the number of
#'   RcppParallel worker threads used by the internal C++ parallel code for this fit.
#' @param bank_size,gamma_burnin,gamma_alpha,gamma_c,mcse_tol,enable_N_bump,N_max,N_mult,
#'   bump_streak,enable_convergence,conv_streak Additional controls passed to the SAEM wrappers.
#'
#' @return A list with:
#' \itemize{
#'   \item \code{est}: named numeric vector \code{c(mu, alpha, beta)}
#'   \item \code{iternum}, \code{target_value}
#'   \item \code{df_est}: full iteration trace
#'   \item \code{proposal}: proposal used
#' }
#'
#' @export
run_saem <- function(t_obs, horizon, p_miss,
                     proposal = c("sequential", "uniform"),
                     mu_ini = NULL, alpha_ini = NULL, beta_ini = NULL,
                     epsilon = 1e-2,
                     N_base = NULL,
                     N0 = 100L,
                     N_pmiss_coeff = 1,
                     N_eta_coeff = 1,
                     maxit = 20L,
                     delta = 1e-2,
                     seed = 1L,
                     n_threads = NULL,
                     bank_size = 10L,
                     gamma_burnin = 3L,
                     gamma_alpha = 2/3,
                     gamma_c = 1,
                     mcse_tol = 0.02,
                     enable_N_bump = TRUE,
                     N_max = 20000L,
                     N_mult = 2,
                     bump_streak = 3L,
                     enable_convergence = TRUE,
                     conv_streak = 3L,
                     verbose = TRUE) {

  proposal <- match.arg(proposal)

  # Preserve the original behavior: initialize from observed-data MLE
  # whenever initials are not explicitly supplied.
  if (is.null(mu_ini) || is.null(alpha_ini) || is.null(beta_ini)) {
    mle_obs <- hawkesMLE(t_obs = t_obs, horizon = horizon)
    if (is.null(mu_ini))    mu_ini    <- unname(mle_obs[1])
    if (is.null(alpha_ini)) alpha_ini <- unname(mle_obs[2])
    if (is.null(beta_ini))  beta_ini  <- unname(mle_obs[3])
  }

  if (proposal == "sequential") {
    fit <- HawkesEM(
      t_obs = t_obs, horizon = horizon, p_miss = p_miss,
      mu_ini = mu_ini, alpha_ini = alpha_ini, beta_ini = beta_ini,
      epsilon = epsilon, N_base = N_base, N0 = N0,
      N_pmiss_coeff = N_pmiss_coeff, N_eta_coeff = N_eta_coeff,
      maxit = maxit, delta = delta, seed = seed,
      n_threads = n_threads,
      bank_size = bank_size,
      gamma_burnin = gamma_burnin,
      gamma_alpha = gamma_alpha,
      gamma_c = gamma_c,
      mcse_tol = mcse_tol,
      enable_N_bump = enable_N_bump,
      N_max = N_max,
      N_mult = N_mult,
      bump_streak = bump_streak,
      enable_convergence = enable_convergence,
      conv_streak = conv_streak,
      verbose = verbose
    )
  } else {
    fit <- HawkesEM_unif(
      t_obs = t_obs, horizon = horizon, p_miss = p_miss,
      mu_ini = mu_ini, alpha_ini = alpha_ini, beta_ini = beta_ini,
      epsilon = epsilon, N_base = N_base, N0 = N0,
      N_pmiss_coeff = N_pmiss_coeff, N_eta_coeff = N_eta_coeff,
      maxit = maxit, delta = delta, seed = seed,
      n_threads = n_threads,
      bank_size = bank_size,
      gamma_burnin = gamma_burnin,
      gamma_alpha = gamma_alpha,
      gamma_c = gamma_c,
      mcse_tol = mcse_tol,
      enable_N_bump = enable_N_bump,
      N_max = N_max,
      N_mult = N_mult,
      bump_streak = bump_streak,
      enable_convergence = enable_convergence,
      conv_streak = conv_streak,
      verbose = verbose
    )
  }

  est <- c(mu = fit$mu, alpha = fit$alpha, beta = fit$beta)

  list(
    est = est,
    iternum = fit$iternum,
    target_value = fit$target_value,
    df_est = fit$df_est,
    proposal = proposal
  )
}


#' End-to-end simulation + fitting pipeline (single replicate)
#'
#' @description
#' One-call pipeline for a single replicate:
#' simulate data with missingness, compute observed/complete MLE, run SAEM with the
#' chosen proposal, and return all results in a single list.
#'
#' @param mu,alpha,beta True parameters used for simulation.
#' @param horizon Observation horizon.
#' @param p_miss Missingness probability.
#' @param seed Seed for simulation and for SAEM (\code{seed} and \code{seed+1} used).
#' @param proposal Proposal for SAEM: \code{"sequential"} or \code{"uniform"}.
#' @param ... Additional arguments forwarded to \code{run_saem()}.
#'
#' @return A list containing simulation data, MLE fits, and SAEM fit.
#'
#' @export
simulate_and_fit <- function(mu, alpha, beta, horizon, p_miss,
                             seed = 1L,
                             proposal = c("sequential", "uniform"),
                             ...) {

  proposal <- match.arg(proposal)

  sim <- simulate_hawkes_missing(mu = mu, alpha = alpha, beta = beta,
                                 horizon = horizon, p_miss = p_miss,
                                 seed = seed)

  mle <- fit_mle_obs_comp(t_obs = sim$t_obs, horizon = horizon, t_comp = sim$t_comp)

  ini <- mle$mle_obs
  fit <- run_saem(
    t_obs = sim$t_obs, horizon = horizon, p_miss = p_miss,
    proposal = proposal,
    mu_ini = ini[1], alpha_ini = ini[2], beta_ini = ini[3],
    seed = seed + 1L,
    ...
  )

  list(
    true = c(mu = mu, alpha = alpha, beta = beta),
    sim = sim,
    mle_obs = mle$mle_obs,
    mle_comp = mle$mle_comp,
    saem = fit
  )
}
