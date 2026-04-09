#' Run stochastic-approximation EM for Hawkes process with missing events (sequential proposal)
#'
#' @description
#' SAEM-style algorithm for an exponential-kernel Hawkes process with Bernoulli missingness.
#' Each iteration draws a Monte Carlo batch of imputations, computes IS diagnostics (ESS/MCSE),
#' updates a bounded-size sample bank representing \eqn{\bar Q_k}, and maximizes the banked
#' objective via \code{optimize_Q()}. The stochastic-approximation step size follows a
#' power-law decay after a short burn-in period.
#'
#' This function is designed to be stable inside the **hawkesSAEM** package:
#' it does **not** call \code{library()} and does **not** \code{sourceCpp()}.
#'
#' @inheritParams HawkesEM_unif
#'
#' @param epsilon Convergence tolerance (relative max-norm change). Requires \code{conv_streak}
#'   consecutive iterations below \code{epsilon}.
#' @param N_base Baseline Monte Carlo batch size per iteration.
#' @param bank_size Number of recent Monte Carlo batches retained in the sample bank.
#' @param gamma_burnin Number of initial iterations using \eqn{\gamma_k = 1}.
#' @param gamma_alpha Power-law decay exponent in \eqn{\gamma_k = c / (k + 1)^\alpha} after burn-in.
#'   Should satisfy \code{gamma_alpha > 0.5} for standard stochastic approximation theory.
#' @param gamma_c Multiplicative constant \eqn{c} in the post-burn-in power-law schedule.
#' @param mcse_tol Target MCSE threshold for \eqn{Q}; if exceeded for \code{bump_streak}
#'   consecutive iterations, \code{N_base} is increased.
#' @param N_max Maximum allowed Monte Carlo batch size.
#' @param N_mult Multiplicative bump factor for \code{N_base}.
#' @param bump_streak Number of consecutive iterations with \code{mcse_Q > mcse_tol}
#'   required to trigger an \code{N_base} bump.
#' @param conv_streak Number of consecutive iterations satisfying the convergence criterion
#'   required to stop.
#'
#' @return A list with elements:
#' \itemize{
#'   \item \code{mu, alpha, beta}: final parameter estimates
#'   \item \code{iternum}: number of iterations performed
#'   \item \code{target_value}: final objective value returned by \code{optimize_Q()}
#'   \item \code{df_est}: a data.frame tracking the estimates across iterations
#' }
#'
#' @export

# ---- Internal helpers ----
.hawkes_is_diagnostics <- function(t_imp_list, logw, mu, alpha, beta, horizon,
                                   k_idx = NULL, logw_time = NULL, pi_k = NULL) {
  stopifnot(length(t_imp_list) == length(logw), length(logw) >= 1L)

  out <- list(
    ESS = NA_real_,
    mcse_Q = NA_real_
  )

  if (is.null(k_idx) || is.null(logw_time) || is.null(pi_k)) {
    lw <- logw - max(logw)
    w  <- exp(lw)
    w  <- w / sum(w)
    out$ESS <- as.numeric(1 / sum(w^2))

    ll <- vapply(
      t_imp_list, hawkes_llh,
      FUN.VALUE = numeric(1),
      mu = mu, alpha = alpha, T = horizon, beta = beta
    )
    Qhat <- sum(w * ll)
    mcse_raw <- sqrt(sum((w^2) * (ll - Qhat)^2))
    out$mcse_Q <- as.numeric(mcse_raw / horizon)
    return(out)
  }

  k_idx <- as.integer(k_idx)
  stopifnot(length(k_idx) == length(logw), length(logw_time) == length(logw))
  K <- length(pi_k)
  stopifnot(all(k_idx >= 1L), all(k_idx <= K))

  ess_k <- rep(0, K)
  for (kk in seq_len(K)) {
    ik <- which(k_idx == kk)
    if (length(ik) == 0L) next
    lwt <- logw_time[ik] - max(logw_time[ik])
    wt  <- exp(lwt)
    wt  <- wt / sum(wt)
    ess_k[kk] <- 1 / sum(wt^2)
  }

  denom <- sum((pi_k^2) / pmax(ess_k, 1e-12))
  out$ESS <- as.numeric(1 / denom)

  ll <- vapply(
    t_imp_list, hawkes_llh,
    FUN.VALUE = numeric(1),
    mu = mu, alpha = alpha, T = horizon, beta = beta
  )

  mcse_k <- rep(0, K)
  for (kk in seq_len(K)) {
    ik <- which(k_idx == kk)
    if (length(ik) == 0L) next
    lwt <- logw_time[ik] - max(logw_time[ik])
    wt  <- exp(lwt)
    wt  <- wt / sum(wt)

    llk <- ll[ik]
    Qk  <- sum(wt * llk)
    mcse_k[kk] <- sqrt(sum((wt^2) * (llk - Qk)^2))
  }

  mcse_raw <- sqrt(sum((pi_k^2) * (mcse_k^2)))
  out$mcse_Q <- as.numeric(mcse_raw / horizon)
  out
}

.hawkes_gamma_schedule <- function(iternum, gamma_burnin = 3L,
                                   gamma_alpha = 2 / 3,
                                   gamma_c = 1) {
  iternum <- as.integer(iternum)
  gamma_burnin <- as.integer(gamma_burnin)
  if (iternum <= gamma_burnin) {
    return(1)
  }
  k_sa <- iternum - gamma_burnin
  min(1, gamma_c / ((k_sa + 1)^gamma_alpha))
}

.hawkes_hash32 <- function(...) {
  vals <- as.integer(unlist(list(...), recursive = TRUE, use.names = FALSE))
  vals[is.na(vals)] <- 0L

  mod <- 2147483647
  x <- 1

  for (v in vals) {
    v <- as.integer(v) %% mod
    if (v < 0L) v <- v + mod

    x <- bitwXor(as.integer(x), as.integer(v))
    x <- (as.double(x) * 1664525 + 1013904223) %% mod

    if (!is.finite(x) || x == 0) x <- 1
  }

  as.integer(x)
}



.hawkes_set_num_threads <- function(n_threads = NULL) {
  if (is.null(n_threads)) {
    return(invisible(NULL))
  }
  if (!is.numeric(n_threads) || length(n_threads) != 1L || !is.finite(n_threads)) {
    stop("n_threads must be NULL or one positive integer.")
  }
  n_threads <- as.integer(n_threads)
  if (n_threads < 1L) {
    stop("n_threads must be at least 1.")
  }
  RcppParallel::setThreadOptions(numThreads = n_threads)
  invisible(n_threads)
}


.hawkes_default_N_base <- function(p_miss, alpha_hat, beta_hat,
                                   N0 = 100L, c1 = 1, c2 = 1,
                                   eta_cap = 0.95) {
  stopifnot(is.numeric(p_miss), length(p_miss) == 1L, is.finite(p_miss), p_miss > 0, p_miss < 1)
  stopifnot(is.numeric(alpha_hat), length(alpha_hat) == 1L)
  stopifnot(is.numeric(beta_hat), length(beta_hat) == 1L)
  stopifnot(is.numeric(N0), length(N0) == 1L, is.finite(N0), N0 >= 1)
  stopifnot(is.numeric(c1), length(c1) == 1L, is.finite(c1), c1 >= 0)
  stopifnot(is.numeric(c2), length(c2) == 1L, is.finite(c2), c2 >= 0)

  eta_hat <- if (is.finite(alpha_hat) && is.finite(beta_hat) && beta_hat > 0) alpha_hat / beta_hat else 0
  eta_hat <- max(0, min(eta_hat, eta_cap))

  N_init <- N0 * (1 + c1 * p_miss / (1 - p_miss)) * (1 + c2 * eta_hat / (1 - eta_hat))
  max(1L, as.integer(ceiling(N_init)))
}


.hawkes_build_trace0 <- function(mu0, alpha0, beta0, N_base, q_update) {
  data.frame(
    mu = mu0, alpha = alpha0, beta = beta0,
    iternum = 0L, target_value = NA_real_,
    N_base = as.integer(N_base),
    gamma = NA_real_,
    bank_batches = 0L,
    ESS = NA_real_,
    mcse_tol = NA_real_, mcse_Q = NA_real_,
    q_update = as.character(q_update),
    target_type = "banked",
    rel_change = NA_real_,
    stringsAsFactors = FALSE
  )
}

.hawkes_estep_stratified <- function(t_obs, horizon, p_miss,
                                     mu0, alpha0, beta0,
                                     delta, N_in, seed_master,
                                     iter_id, imputer) {
  N_in <- as.integer(N_in)
  n_obs_int <- length(t_obs)
  pmf_rslt  <- computeConditionalPmf_cpp(mu0, alpha0, beta0, n_obs_int, p_miss, horizon)
  n_tot_vec <- as.integer(pmf_rslt[[1]])
  pmf_vec   <- as.numeric(pmf_rslt[[2]])
  pmf_vec   <- pmf_vec / sum(pmf_vec)
  m_vec     <- n_tot_vec - n_obs_int

  K_max <- 10L
  M_min <- 15L
  K <- min(K_max, max(1L, as.integer(floor(N_in / M_min))))

  cdf   <- cumsum(pmf_vec)
  qprob <- seq(0.05, 0.95, length.out = K)
  idx_k <- vapply(qprob, function(q) which(cdf >= q)[1L], integer(1L))
  idx_k <- unique(idx_k)

  m_k  <- m_vec[idx_k]
  pi_k <- pmf_vec[idx_k]
  pi_k <- pi_k / sum(pi_k)
  K_eff <- length(m_k)

  Mk_raw <- floor(N_in * pi_k)
  Mk <- pmax(M_min, as.integer(Mk_raw))
  while (sum(Mk) > N_in) {
    k_trim <- which.max(Mk)
    if (Mk[k_trim] > M_min) Mk[k_trim] <- Mk[k_trim] - 1L else break
  }
  while (sum(Mk) < N_in) {
    k_add <- which.max(pi_k)
    Mk[k_add] <- Mk[k_add] + 1L
  }
  a_k <- Mk / sum(Mk)

  t.imp.list <- vector("list", sum(Mk))
  logw.list  <- numeric(sum(Mk))
  logw_time  <- numeric(sum(Mk))
  k_idx      <- integer(sum(Mk))

  offset <- 0L
  for (kk in seq_len(K_eff)) {
    Mk_kk <- Mk[kk]
    if (Mk_kk <= 0L) next

    rslt_kk <- imputer(
      t_obs = t_obs,
      N = as.integer(Mk_kk),
      mu = mu0, alpha = alpha0, beta = beta0,
      horizon = horizon, p_miss = p_miss,
      delta = delta,
      n_tot_fixed = as.integer(n_obs_int + m_k[kk]),
      seed = .hawkes_hash32(seed_master, iter_id, kk)
    )

    t_kk         <- rslt_kk[[1]]
    logw_time_kk <- as.numeric(rslt_kk[[2]])
    logw_kk      <- logw_time_kk + log(pi_k[kk]) - log(a_k[kk])

    idx <- (offset + 1L):(offset + Mk_kk)
    t.imp.list[idx] <- t_kk
    logw.list[idx]  <- logw_kk
    logw_time[idx]  <- logw_time_kk
    k_idx[idx]      <- kk
    offset <- offset + Mk_kk
  }

  list(t_imp_list = t.imp.list, logw = logw.list,
       logw_time = logw_time, k_idx = k_idx, pi_k = pi_k)
}

.hawkes_em_core <- function(t_obs, horizon, p_miss,
                            mu_ini = NULL, alpha_ini = NULL, beta_ini = NULL,
                            epsilon = 1e-2,
                            N_base = NULL,
                            N0 = 100L,
                            N_pmiss_coeff = 1,
                            N_eta_coeff = 1,
                            maxit = 50L,
                            delta = 1e-2,
                            seed = 123L,
                            q_update = "saem",
                            bank_size = 10L,
                            gamma_burnin = 3L,
                            gamma_alpha = 2 / 3,
                            gamma_c = 1,
                            mcse_tol = 0.02,
                            enable_N_bump = TRUE,
                            N_max = 20000L,
                            N_mult = 2,
                            bump_streak = 3L,
                            enable_convergence = TRUE,
                            conv_streak = 3L,
                            verbose = TRUE,
                            imputer) {

  stopifnot(is.numeric(t_obs), length(t_obs) >= 0)
  stopifnot(is.numeric(horizon), length(horizon) == 1L, is.finite(horizon), horizon > 0)
  stopifnot(is.numeric(p_miss), length(p_miss) == 1L, is.finite(p_miss), p_miss > 0, p_miss < 1)
  stopifnot(is.numeric(epsilon), length(epsilon) == 1L, is.finite(epsilon), epsilon > 0)
  stopifnot(is.numeric(delta), length(delta) == 1L, is.finite(delta), delta > 0)

  q_update <- "saem"
  maxit  <- as.integer(maxit)
  seed   <- as.integer(seed)
  bank_size <- as.integer(bank_size)
  gamma_burnin <- as.integer(gamma_burnin)
  bump_streak <- as.integer(bump_streak)
  conv_streak <- as.integer(conv_streak)
  N_max  <- as.integer(N_max)
  N_mult <- as.numeric(N_mult)

  stopifnot(maxit >= 1L)
  stopifnot(bank_size >= 1L)
  stopifnot(gamma_burnin >= 0L, is.finite(gamma_alpha), gamma_alpha > 0.5)
  stopifnot(is.finite(gamma_c), gamma_c > 0)
  stopifnot(is.finite(mcse_tol), mcse_tol > 0)
  stopifnot(N_max >= 1L, N_mult >= 1)
  stopifnot(is.numeric(N0), length(N0) == 1L, is.finite(N0), N0 >= 1)
  stopifnot(is.numeric(N_pmiss_coeff), length(N_pmiss_coeff) == 1L, is.finite(N_pmiss_coeff), N_pmiss_coeff >= 0)
  stopifnot(is.numeric(N_eta_coeff), length(N_eta_coeff) == 1L, is.finite(N_eta_coeff), N_eta_coeff >= 0)
  stopifnot(bump_streak >= 1L, conv_streak >= 1L)

  if (is.null(mu_ini) || is.null(alpha_ini) || is.null(beta_ini)) {
    mle.rslt <- tryCatch(hawkesMLE(t_obs, horizon), error = function(e) c(NA_real_, NA_real_, NA_real_))
    if (is.null(mu_ini))    mu_ini    <- mle.rslt[[1]]
    if (is.null(alpha_ini)) alpha_ini <- mle.rslt[[2]]
    if (is.null(beta_ini))  beta_ini  <- mle.rslt[[3]]
  }

  mu0    <- as.numeric(mu_ini)
  alpha0 <- as.numeric(alpha_ini)
  beta0  <- as.numeric(beta_ini)

  if (any(!is.finite(c(mu0, alpha0, beta0)))) {
    q  <- max(1 - p_miss, 1e-6)
    mu0    <- (length(t_obs) / horizon) / q
    alpha0 <- 0.5
    beta0  <- max(1.0, alpha0 + 1e-3)
  }

  mu0    <- max(mu0, 1e-8)
  alpha0 <- max(alpha0, 0)
  beta0  <- max(beta0, alpha0 + 1e-3)

  if (is.null(N_base)) {
    N_base <- .hawkes_default_N_base(
      p_miss = p_miss,
      alpha_hat = alpha0,
      beta_hat = beta0,
      N0 = N0,
      c1 = N_pmiss_coeff,
      c2 = N_eta_coeff
    )
  } else {
    N_base <- as.integer(N_base)
  }
  stopifnot(N_base >= 1L)

  mu <- mu0; alpha <- alpha0; beta <- beta0
  iternum <- 0L
  conv_ctr <- 0L
  target_value <- NA_real_
  bank_batches <- list()
  mcse_high_ctr <- 0L

  df_est <- .hawkes_build_trace0(mu0, alpha0, beta0, N_base, q_update)

  while (iternum < maxit) {
    iternum <- iternum + 1L

    if (isTRUE(verbose)) {
      message(sprintf("iternum=%d, (old) mu=%.6g alpha=%.6g beta=%.6g, N_base=%d",
                      iternum, mu0, alpha0, beta0, N_base))
    }

    estep <- .hawkes_estep_stratified(
      t_obs = t_obs, horizon = horizon, p_miss = p_miss,
      mu0 = mu0, alpha0 = alpha0, beta0 = beta0,
      delta = delta, N_in = N_base,
      seed_master = seed,
      iter_id = iternum, imputer = imputer
    )

    diag <- .hawkes_is_diagnostics(
      t_imp_list = estep$t_imp_list,
      logw       = estep$logw,
      mu = mu0, alpha = alpha0, beta = beta0, horizon = horizon,
      k_idx = estep$k_idx,
      logw_time = estep$logw_time,
      pi_k = estep$pi_k
    )

    gamma_k <- .hawkes_gamma_schedule(
      iternum = iternum,
      gamma_burnin = gamma_burnin,
      gamma_alpha = gamma_alpha,
      gamma_c = gamma_c
    )

    if (isTRUE(enable_N_bump) && is.finite(diag$mcse_Q) && diag$mcse_Q > mcse_tol) {
      mcse_high_ctr <- mcse_high_ctr + 1L
    } else {
      mcse_high_ctr <- 0L
    }

    if (isTRUE(enable_N_bump) && mcse_high_ctr >= bump_streak && N_base < N_max) {
      N_new <- min(as.integer(ceiling(N_base * N_mult)), N_max)
      if (N_new > N_base && isTRUE(verbose)) {
        message(sprintf("  bump N_base: %d -> %d (mcse_Q=%.4g)",
                        N_base, N_new, diag$mcse_Q))
      }
      N_base <- N_new
      mcse_high_ctr <- 0L
    }

    if (length(bank_batches) > 0L) {
      for (jj in seq_along(bank_batches)) {
        bank_batches[[jj]]$weight <- bank_batches[[jj]]$weight * (1 - gamma_k)
      }
    }
    bank_batches[[length(bank_batches) + 1L]] <- list(
      t_imp_list = estep$t_imp_list,
      logw_time  = estep$logw_time,
      k_idx      = estep$k_idx,
      pi_k       = estep$pi_k,
      weight     = gamma_k
    )
    if (length(bank_batches) > bank_size) {
      bank_batches <- bank_batches[(length(bank_batches) - bank_size + 1L):length(bank_batches)]
    }

    batch_weights <- vapply(bank_batches, function(b) as.numeric(b$weight), numeric(1))
    bw_sum <- sum(batch_weights)
    if (!is.finite(bw_sum) || bw_sum <= 0) {
      stop("Invalid SAEM bank weights after truncation/decay.")
    }
    batch_weights <- batch_weights / bw_sum
    rslt <- optimize_Q_bank(
      mu0, alpha0, beta0,
      lapply(bank_batches, function(b) b$t_imp_list),
      lapply(bank_batches, function(b) b$logw_time),
      lapply(bank_batches, function(b) b$k_idx),
      lapply(bank_batches, function(b) b$pi_k),
      batch_weights,
      horizon
    )
    current_bank_batches <- length(bank_batches)

    theta_new    <- as.numeric(rslt[[1]])
    target_value <- rslt[[2]]

    mu    <- max(theta_new[1], 1e-8)
    alpha <- max(theta_new[2], 0)
    beta  <- max(theta_new[3], alpha + 1e-3)

    cond <- max(abs(c(mu, alpha, beta) - c(mu0, alpha0, beta0)) / (abs(c(mu0, alpha0, beta0)) + 1e-3))
    if (isTRUE(enable_convergence)) {
      if (cond < epsilon) conv_ctr <- conv_ctr + 1L else conv_ctr <- 0L
    } else {
      conv_ctr <- 0L
    }

    if (isTRUE(verbose)) {
      message(sprintf("target: %.6g", target_value))
      message(sprintf("(new) mu/alpha/beta: %.6g %.6g %.6g (gamma=%s, bank=%d)",
                      mu, alpha, beta,
                      if (is.finite(gamma_k)) sprintf("%.3g", gamma_k) else "NA",
                      current_bank_batches))
    }

    df_est <- rbind(
      data.frame(mu = mu, alpha = alpha, beta = beta,
                 iternum = iternum, target_value = target_value,
                 N_base = as.integer(N_base),
                 gamma = as.numeric(gamma_k),
                 bank_batches = as.integer(current_bank_batches),
                 ESS = as.numeric(diag$ESS),
                 mcse_tol = as.numeric(mcse_tol),
                 mcse_Q = as.numeric(diag$mcse_Q),
                 q_update = as.character(q_update),
                 target_type = "banked",
                 rel_change = as.numeric(cond),
                 stringsAsFactors = FALSE),
      df_est
    )

    mu0 <- mu
    alpha0 <- alpha
    beta0 <- beta

    if (isTRUE(enable_convergence) && conv_ctr >= conv_streak) {
      break
    }
  }

  list(mu = mu, alpha = alpha, beta = beta,
       iternum = iternum, target_value = target_value, df_est = df_est)
}

#' Run SAEM for Hawkes process with missing events (sequential proposal)
#'
#' @description
#' SAEM-style algorithm for an exponential-kernel Hawkes process with Bernoulli missingness.
#' Each iteration draws a Monte Carlo batch of imputations, computes stratified IS diagnostics,
#' updates a bounded-size sample bank representing the current stochastic approximation to the
#' Q-function, and maximizes the banked objective via \code{optimize_Q_bank()}.
#'
#' @param t_obs Observed event times.
#' @param horizon Observation horizon.
#' @param p_miss Missingness probability.
#' @param mu_ini,alpha_ini,beta_ini Optional initial values. If any are \code{NULL}, the
#'   missing entries are filled from \code{hawkesMLE(t_obs, horizon)}.
#' @param epsilon Convergence tolerance (relative max-norm change). Requires \code{conv_streak}
#'   consecutive iterations below \code{epsilon}.
#' @param N_base Baseline Monte Carlo batch size per iteration.
#' @param N0,N_pmiss_coeff,N_eta_coeff Controls for default initialization of \code{N_base}
#'   when \code{N_base = NULL}.
#' @param maxit Maximum number of iterations.
#' @param delta Sequential proposal tuning parameter.
#' @param seed Integer RNG seed.
#' @param n_threads Optional positive integer. If supplied, sets the number of
#'   RcppParallel worker threads used by the internal C++ parallel code for this call.
#' @param bank_size Number of recent Monte Carlo batches retained in the sample bank.
#' @param gamma_burnin Number of initial iterations using \eqn{\gamma_k = 1}.
#' @param gamma_alpha Power-law decay exponent after burn-in.
#' @param gamma_c Multiplicative constant in the power-law schedule.
#' @param mcse_tol Target MCSE threshold for the normalized Q estimate.
#' @param enable_N_bump Logical; if \code{TRUE}, increase \code{N_base} after repeated MCSE exceedances.
#' @param N_max Maximum allowed Monte Carlo batch size.
#' @param N_mult Multiplicative bump factor for \code{N_base}.
#' @param bump_streak Number of consecutive iterations with \code{mcse_Q > mcse_tol} required to bump \code{N_base}.
#' @param enable_convergence Logical; if \code{TRUE}, stop after \code{conv_streak} consecutive relative changes below \code{epsilon}.
#' @param conv_streak Number of consecutive convergence hits required to stop.
#' @param verbose Logical; print iteration progress if \code{TRUE}.
#'
#' @return A list with elements \code{mu}, \code{alpha}, \code{beta}, \code{iternum},
#'   \code{target_value}, and \code{df_est}.
#'
#' @export
HawkesEM <- function(t_obs, horizon, p_miss,
                     mu_ini = NULL, alpha_ini = NULL, beta_ini = NULL,
                     epsilon = 1e-2,
                     N_base = NULL,
                     N0 = 100L,
                     N_pmiss_coeff = 1,
                     N_eta_coeff = 1,
                     maxit = 50L,
                     delta = 1e-2,
                     seed = 123L,
                     n_threads = NULL,
                     bank_size = 10L,
                     gamma_burnin = 3L,
                     gamma_alpha = 2 / 3,
                     gamma_c = 1,
                     mcse_tol = 0.02,
                     enable_N_bump = TRUE,
                     N_max = 20000L,
                     N_mult = 2,
                     bump_streak = 3L,
                     enable_convergence = TRUE,
                     conv_streak = 3L,
                     verbose = TRUE) {
  .hawkes_set_num_threads(n_threads)
  .hawkes_em_core(
    t_obs = t_obs, horizon = horizon, p_miss = p_miss,
    mu_ini = mu_ini, alpha_ini = alpha_ini, beta_ini = beta_ini,
    epsilon = epsilon, N_base = N_base, N0 = N0,
    N_pmiss_coeff = N_pmiss_coeff, N_eta_coeff = N_eta_coeff,
    maxit = maxit, delta = delta, seed = seed,
    q_update = "saem", bank_size = bank_size,
    gamma_burnin = gamma_burnin, gamma_alpha = gamma_alpha, gamma_c = gamma_c,
    mcse_tol = mcse_tol, enable_N_bump = enable_N_bump, N_max = N_max, N_mult = N_mult,
    bump_streak = bump_streak, enable_convergence = enable_convergence, conv_streak = conv_streak,
    verbose = verbose, imputer = imputeSequence
  )
}



#' Run Monte Carlo EM for Hawkes process with missing events (uniform proposal)
#'
#' @description
#' Same as \code{HawkesEM()}, but uses the baseline **uniform** imputation proposal
#' via \code{imputeSequence_unif()}.
#'
#' @inheritParams HawkesEM
#'
#' @return A list with the same structure as \code{HawkesEM()}.
#'
#' @examples
#' \dontrun{
#' t_obs <- c(0.2, 0.7, 1.1)
#' fit <- HawkesEM_unif(t_obs, horizon = 2, p_miss = 0.2, N_base = 2000, maxit = 20, seed = 1)
#' fit$alpha
#' }
#'
#' @export
HawkesEM_unif <- function(t_obs, horizon, p_miss,
                          mu_ini = NULL, alpha_ini = NULL, beta_ini = NULL,
                          epsilon = 1e-2,
                          N_base = NULL,
                          N0 = 100L,
                          N_pmiss_coeff = 1,
                          N_eta_coeff = 1,
                          maxit = 50L,
                          delta = 1e-2,
                          seed = 123L,
                          n_threads = NULL,
                          bank_size = 10L,
                          gamma_burnin = 3L,
                          gamma_alpha = 2 / 3,
                          gamma_c = 1,
                          mcse_tol = 0.02,
                          enable_N_bump = TRUE,
                          N_max = 20000L,
                          N_mult = 2,
                          bump_streak = 3L,
                          enable_convergence = TRUE,
                          conv_streak = 3L,
                          verbose = TRUE) {
  .hawkes_set_num_threads(n_threads)
  .hawkes_em_core(
    t_obs = t_obs, horizon = horizon, p_miss = p_miss,
    mu_ini = mu_ini, alpha_ini = alpha_ini, beta_ini = beta_ini,
    epsilon = epsilon, N_base = N_base, N0 = N0,
    N_pmiss_coeff = N_pmiss_coeff, N_eta_coeff = N_eta_coeff,
    maxit = maxit, delta = delta, seed = seed,
    q_update = "saem", bank_size = bank_size,
    gamma_burnin = gamma_burnin, gamma_alpha = gamma_alpha, gamma_c = gamma_c,
    mcse_tol = mcse_tol, enable_N_bump = enable_N_bump, N_max = N_max, N_mult = N_mult,
    bump_streak = bump_streak, enable_convergence = enable_convergence, conv_streak = conv_streak,
    verbose = verbose, imputer = imputeSequence_unif
  )
}
