#include <Rcpp.h>
#include <RcppParallel.h>
#include <cmath>
#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <functional>
#include <cstdlib>
#include <ctime>
#include <random>
#include <limits>
#include <cstdint>


using namespace std;
using namespace Rcpp;
using namespace RcppParallel;


inline std::uint32_t hawkes_hash32(std::uint32_t a, std::uint32_t b) {
    std::uint32_t x = a ^ 0x9e3779b9u;
    x ^= b + 0x9e3779b9u + (x << 6) + (x >> 2);
    if (x == 0u) x = 1u;
    return x;
}

// [[Rcpp::export]]
std::vector<double> llh_recursive(const std::vector<double>& y, double beta) {
  std::vector<double> r_array(y.size(), 0.0); // Initialize r_array with zeros
  
  for (size_t i = 1; i < y.size(); ++i) {
    r_array[i] = std::exp(-beta * (y[i] - y[i - 1])) * (1.0 + r_array[i - 1]);
  }
  
  return r_array;
}

// [[Rcpp::export]]
std::vector<double> llh_grad_recursive(const std::vector<double>& y, double beta) {

  std::vector<double> A_array(y.size(), 0.0); // Initialize A_array with zeros
  std::vector<double> B_array(y.size(), 0.0); // Initialize B_array with zeros
  
  for(size_t i = 1; i < y.size(); i++) {
    double diff = y[i] - y[i - 1];
    double exp_term = std::exp(-beta * diff);
    A_array[i] = exp_term * (1.0 + A_array[i - 1]);
    B_array[i] = -diff * exp_term * (1 + A_array[i - 1]) + exp_term * B_array[i - 1];
  }

  return B_array;
}


// [[Rcpp::export]]
NumericVector hawkes_llh_grad(const std::vector<double>& y, double mu, double alpha, double T, double beta) {
  std::vector<double> A = llh_recursive(y, beta);
  std::vector<double> B = llh_grad_recursive(y, beta);
  
  double grad_mu = 0.0, grad_alpha = 0.0, grad_beta = 0.0;
  for (size_t i = 0; i < A.size(); i++) {
    grad_mu += 1 / (mu + alpha * A[i]);
    grad_alpha += A[i] / (mu + alpha * A[i]);
    grad_beta += alpha * B[i] / (mu + alpha * A[i]);
  }
  grad_mu -= T;
  
  double sum_exp_term = 0.0, sum_T_y_exp = 0.0, sum_exp_minus_1 = 0.0;
  for (size_t i = 0; i < y.size(); i++) {
    double exp_term = std::exp(-beta * (T - y[i]));
    sum_exp_term += (1 - exp_term);
    sum_T_y_exp += (T - y[i]) * exp_term;
    sum_exp_minus_1 += (exp_term - 1);
  }
  grad_alpha -= (1 / beta) * sum_exp_term;
  grad_beta -= (alpha / beta) * sum_T_y_exp;
  grad_beta -= (alpha / (beta * beta)) * sum_exp_minus_1;
  
  return NumericVector::create(grad_mu, grad_alpha, grad_beta);
}

// [[Rcpp::export]]
double hawkes_llh(const std::vector<double>& y, double mu, double alpha, double T, double beta) {
  // Calculate the recursive terms
  std::vector<double> r = llh_recursive(y, beta);
  
  // Compute the first term: -T * mu
  double term1 = -T * mu;
  
  // Compute the second term: (alpha / beta) * sum(exp(-beta * (T - y)) - 1)
  double term2 = 0.0;
  for (double yi : y) {
    term2 += std::exp(-beta * (T - yi)) - 1;
  }
  term2 *= (alpha / beta);
  
  // Compute the third term: sum(log(mu + alpha * r))
  double term3 = 0.0;
  for (double ri : r) {
    term3 += std::log(mu + alpha * ri);
  }
  
  // Combine terms to calculate the log-likelihood
  return term1 + term2 + term3;
}


// ------------------------------------------------------------
// helper: draw n ordered Uniform(0, T) using std::mt19937
// ------------------------------------------------------------

static inline std::vector<double> rordered_unif(int n, double T, std::mt19937& rng) {
  std::vector<double> t(n);
  std::uniform_real_distribution<double> unif(0.0, T);
  for (int i = 0; i < n; ++i) {
    t[i] = unif(rng);
  }
  std::sort(t.begin(), t.end());
  return t;
}


// [[Rcpp::export]]
double logZ(int n,
            double mu,
            double alpha,
            double beta,
            double horizon,
            int M = 10000,
            unsigned int seed = 123) {
  Rcpp::RNGScope scope;

  std::mt19937 rng(seed);

  std::vector<double> ll(M);
  double a = -std::numeric_limits<double>::infinity();

  for (int k = 0; k < M; ++k) {
    std::vector<double> y = rordered_unif(n, horizon, rng);
    double llik = hawkes_llh(y, mu, alpha, horizon, beta);
    ll[k] = llik;
    if (llik > a) a = llik;
  }

  long double acc = 0.0L;
  for (int k = 0; k < M; ++k) {
    acc += std::exp((long double)(ll[k] - a));
  }
  long double log_mean = std::log(acc / (long double)M);

  // log of proposal density for ordered uniforms: n*log(T) - log(n!)
  // add log-mean-exp Monte Carlo estimate of E[exp(llik)]
  double out = n * std::log(horizon) - std::lgamma(n + 1.0) + (a + (double)log_mean);
  return out;
}


// [[Rcpp::export]]
double EN(double t, double a, double b, double c) {
  double delta = a - b;
  return -b * c * t / delta + a * c / (delta * delta) * (std::exp(delta * t) - 1);
}

// [[Rcpp::export]]
double varN(double t, double alpha, double beta, double mu) {
  double delta = beta - alpha;
  double Delta_1 = std::exp(-delta * t);
  double Delta_2 = std::exp(-2 * delta * t);
  
  double term1 = (beta * mu * (beta * beta + 2 * alpha * alpha * Delta_1) * t) / (delta * delta * delta);
  double term2 = (alpha * beta * mu * (alpha - 6 * beta)) / (2 * std::pow(delta, 4));
  double term3 = -(alpha * mu * (alpha * alpha - 3 * beta * beta)) / std::pow(delta, 4) * Delta_1;
  double term4 = (alpha * alpha * mu * (2 * alpha - beta)) / (2 * std::pow(delta, 4)) * Delta_2;
  
  return term1 + term2 + term3 + term4;
}


double logNegBinomProb(int k, double size, double prob) {
  return std::lgamma(size + k) - std::lgamma(size) - std::lgamma(k + 1) + size * std::log(prob) + k * std::log(1 - prob);
}

// [[Rcpp::export]]
double p_tot_func(int k, double mu, double alpha, double beta, double horizon) {
  // Compute mean and variance
  double mean = EN(horizon, alpha, beta, mu);
  double variance = varN(horizon, alpha, beta, mu);
  
  // Validate inputs
  if (variance <= mean || variance <= 0 || mean <= 0) return 1e-10;
  double size = floor(mean * mean / (variance - mean));
  if (size <= 0) return 1e-10;
  double prob = mean / variance;
  if (prob < 0 || prob > 1) return 1e-10;
  
  // Compute probability in logarithmic space
  double log_prob = logNegBinomProb(k, size, prob);
  return std::exp(log_prob);
}

//####################################
//
// Proposal for total
//
//####################################

// [[Rcpp::export]]
double distBinom(int x, int size, double prob) {
  if (x < 0 || x > size || prob < 0.0 || prob > 1.0) {
    return 0.0; // Return 0 for invalid inputs
  }
  
  // Compute the log of the binomial coefficient
  double log_binom_coeff = std::lgamma(size + 1) - std::lgamma(x + 1) - std::lgamma(size - x + 1);
  
  // Compute the log probability
  double log_prob = log_binom_coeff + x * std::log(prob) + (size - x) * std::log(1 - prob);
  
  // Return the probability in regular scale by exponentiating
  return std::exp(log_prob);
}


std::pair<std::vector<int>, std::vector<double>> computeConditionalPmf(
    double mu, 
    double alpha, 
    double beta, 
    int n_obs, 
    double p_miss, 
    double horizon
) {
  // Compute upper limit
  int upper_limit = static_cast<int>(5 * n_obs / (1 - p_miss));
  
  // Generate n_tot
  std::vector<int> n_tot;
  for (int k = n_obs; k <= upper_limit; ++k) {
    n_tot.push_back(k);
  }
  
  // Compute numer and denom
  std::vector<double> numer(n_tot.size());
  for (size_t i = 0; i < n_tot.size(); ++i) {
    double p_tot = p_tot_func(n_tot[i], mu, alpha, beta, horizon);
    numer[i] = distBinom(n_obs, n_tot[i], 1 - p_miss) * p_tot;
  }
  double denom = std::accumulate(numer.begin(), numer.end(), 0.0);
  
  // Compute conditional PMF for n_tot
  std::vector<double> n_tot_condPmf(n_tot.size());
  for (size_t i = 0; i < n_tot.size(); ++i) {
    n_tot_condPmf[i] = numer[i] / denom;
  }
  
  return {n_tot, n_tot_condPmf};
}


// [[Rcpp::export]]
Rcpp::List computeConditionalPmf_cpp(double mu,
                                     double alpha,
                                     double beta,
                                     int n_obs,
                                     double p_miss,
                                     double horizon) {
  // Call the existing C++ function
  auto res = computeConditionalPmf(mu, alpha, beta, n_obs, p_miss, horizon);

  // Wrap into an R list
  return Rcpp::List::create(
    Rcpp::Named("n_tot")         = res.first,
    Rcpp::Named("n_tot_condPmf") = res.second
  );
}


// ---------------------------------------------------------------------
// Draw ONE n_tot from conditional PMF.
// Also return log P(N = n_tot_imp) via log_pN (normalized).
// ---------------------------------------------------------------------
inline int sampleFromConditionalPmf_safe_one(
    const std::vector<int>& n_tot,
    const std::vector<double>& n_tot_condPmf,
    std::mt19937& rng,
    double& log_pN          // <- output: log probability of the chosen n_tot
) {
  if (n_tot.empty() || n_tot_condPmf.empty() || n_tot.size() != n_tot_condPmf.size()) {
    throw std::invalid_argument("n_tot / n_tot_condPmf mismatch in sampleFromConditionalPmf_safe_one");
  }

  // Build CDF (no need to normalize first)
  std::vector<double> cumulative_prob(n_tot_condPmf.size());
  std::partial_sum(n_tot_condPmf.begin(), n_tot_condPmf.end(), cumulative_prob.begin());

  double total = cumulative_prob.back();
  if (total <= 0.0) {
    throw std::runtime_error("n_tot_condPmf sum <= 0 in sampleFromConditionalPmf_safe_one");
  }

  // Sample u ~ U(0, total)
  std::uniform_real_distribution<double> unif(0.0, total);
  double r = unif(rng);

  // Find smallest index with CDF >= r
  auto it = std::lower_bound(cumulative_prob.begin(), cumulative_prob.end(), r);
  std::size_t idx = (it == cumulative_prob.end())
    ? (cumulative_prob.size() - 1)
    : static_cast<std::size_t>(std::distance(cumulative_prob.begin(), it));

  // Normalized probability mass for this n_tot
  double pN_norm = n_tot_condPmf[idx] / total;
  log_pN = std::log(pN_norm);

  return n_tot[idx];
}


// [[Rcpp::export]]
std::vector<int> sampleFromConditionalPmf(
    int num_samples,
    const std::vector<int>& n_tot,
    const std::vector<double>& n_tot_condPmf,
    unsigned int seed = 0  // 0 means "random", non-zero means "fixed"
) {
  Rcpp::RNGScope scope;

  std::mt19937 rng;
  if (seed == 0) {
    std::random_device rd;
    rng.seed(rd());       // non-deterministic (as much as OS allows)
  } else {
    rng.seed(seed);       // reproducible
  }

  std::vector<int> samples(num_samples);
  double log_pN_dummy;

  for (int i = 0; i < num_samples; ++i) {
    samples[i] = sampleFromConditionalPmf_safe_one(
      n_tot, n_tot_condPmf, rng, log_pN_dummy
    );
  }

  return samples;
}


//####################################
//
// Sequential imputation for position
//
//####################################


double log_sum(const std::vector<double>& v) {
  return std::accumulate(v.begin(), v.end(), 0.0, [](double acc, double x) {
    return acc + std::log(x);
  });
}


// [[Rcpp::export]]
double dloglikAddOne(const std::vector<double>& y, double tau, double alpha, double beta, 
                     double lambda0, double horizon) {
  if (y.empty()) throw std::invalid_argument("Input vector y cannot be empty.");
  
  std::vector<double> A = llh_recursive(y, beta);
  
  double part_I = 0.0, part_II = 0.0, part_III = 0.0;
  
  if (tau < y[0]) {
    size_t pos = 0;
    std::vector<double> y_after(y.begin() + pos, y.end());
    std::vector<double> A_after(A.begin() + pos, A.end());
    
    // Part I
    std::vector<double> temp(y_after.size());
    for (size_t i = 0; i < y_after.size(); ++i) {
      temp[i] = 1 + alpha * std::exp(-beta * (y_after[i] - tau)) / (lambda0 + alpha * A_after[i]);
    }
    part_I = log_sum(temp);
    
    // Part II
    part_II = std::log(lambda0);
    
    // Part III
    part_III = -(alpha / beta) * (1 - std::exp(-beta * (horizon - tau)));
    
  } else if (tau > y.back()) {
    // Part I
    part_I = 0.0;
    
    // Part II
    part_II = std::log(lambda0 + alpha * std::exp(-beta * (tau - y.back())) * (1 + A.back()));
    
    // Part III
    part_III = -(alpha / beta) * (1 - std::exp(-beta * (horizon - tau)));
    
  } else {
    // Locate the position of tau in y sequence
    auto it = std::upper_bound(y.begin(), y.end(), tau);
    size_t pos = std::distance(y.begin(), it);
    
    std::vector<double> y_after(y.begin() + pos, y.end());
    std::vector<double> A_after(A.begin() + pos, A.end());
    
    // Part I
    std::vector<double> temp(y_after.size());
    for (size_t i = 0; i < y_after.size(); ++i) {
      temp[i] = 1 + alpha * std::exp(-beta * (y_after[i] - tau)) / (lambda0 + alpha * A_after[i]);
    }
    part_I = log_sum(temp);
    
    // Part II
    part_II = std::log(lambda0 + alpha * std::exp(-beta * (tau - y[pos - 1])) * (1 + A[pos - 1]));
    
    // Part III
    part_III = -(alpha / beta) * (1 - std::exp(-beta * (horizon - tau)));
  }
  
  return part_I + part_II + part_III;
}



std::vector<double> dlikGridFun(const std::vector<double>& y, double lambda0, double alpha, 
                                double beta, double horizon, const std::vector<double>& G) {
  std::vector<double> dlikGrid(G.size(), 0.0);
  
  for (size_t j = 0; j < G.size(); ++j) {
    dlikGrid[j] = std::exp(dloglikAddOne(y, G[j], alpha, beta, lambda0, horizon));
  }
  
  return dlikGrid;
}


std::vector<double> update_A(const std::vector<double>& A, double tau, const std::vector<double>& y, double beta) {
  std::vector<double> B;
  
  if (tau > y.front() && tau < y.back()) {
    size_t s = 0;
    while (s < y.size() && y[s] <= tau) ++s;
    --s; // Adjust s to the largest index such that y[s] <= tau
    
    B = A;
    for (size_t i = s + 1; i < A.size(); ++i) {
      B[i] = A[i] + std::exp(-beta * (y[i] - tau));
    }
    double Bs = std::exp(-beta * (tau - y[s])) * (1 + A[s]);
    
    std::vector<double> result(B.begin(), B.end());
    result.insert(result.begin() + s + 1, Bs);
    return result;
  }
  
  if (tau <= y.front()) {
    B.resize(A.size());
    for (size_t i = 0; i < A.size(); ++i) {
      B[i] = A[i] + std::exp(-beta * (y[i] - tau));
    }
    B.insert(B.begin(), 0.0);
    return B;
  }
  
  if (tau >= y.back()) {
    B = A;
    B.push_back(std::exp(-beta * (tau - y.back())) * (1 + A.back()));
    return B;
  }
  
  // Default return (should not be reached if inputs are valid)
  return {};
}

double diff_formula_below(
    const std::vector<double>& y_prev,
    const std::vector<double>& y_curr,
    double tau, double t_imp,
    double alpha, double beta, double lambda0,
    double horizon,
    const std::vector<double>& A,
    const std::vector<double>& B
) {
  double linear = 0.0, error = 0.0;
  if (t_imp > y_prev.front() && t_imp < y_prev.back()) {
    auto pos_A = std::distance(y_prev.begin(), std::upper_bound(y_prev.begin(), y_prev.end(), t_imp));
    auto pos_B = pos_A + 1;
    
    std::vector<double> y_prev_after(y_prev.begin() + pos_A, y_prev.end());
    std::vector<double> A_after(A.begin() + pos_A, A.end());
    std::vector<double> y_curr_after(y_curr.begin() + pos_B, y_curr.end());
    std::vector<double> B_after(B.begin() + pos_B, B.end());
    
    linear = std::log(1 + alpha * std::exp(-beta * (y_curr[pos_B - 1] - tau)) / (lambda0 + alpha * B[pos_B - 1]));
    
    auto log_term = [&](double y, double a) {
      return std::log(1 + alpha * std::exp(-beta * (y - tau)) / (lambda0 + alpha * a));
    };
    
    for (size_t i = 0; i < y_prev_after.size(); ++i) {
      error -= log_term(y_prev_after[i], A_after[i]);
    }
    for (size_t i = 0; i < y_curr_after.size(); ++i) {
      error += log_term(y_curr_after[i], B_after[i]);
    }
    return linear + error;
  } else if (t_imp <= y_prev.front()) {
    linear = std::log(1 + alpha * std::exp(-beta * (t_imp - tau)) / lambda0);
    
    auto log_term = [&](double y, double a) {
      return std::log(1 + alpha * std::exp(-beta * (y - tau)) / (lambda0 + alpha * a));
    };
    
    for (size_t i = 0; i < y_prev.size(); ++i) {
      error -= log_term(y_prev[i], A[i]);
    }
    for (size_t i = 1; i < y_curr.size(); ++i) {
      error += log_term(y_curr[i], B[i]);
    }
    return linear + error;
  } else if (t_imp >= y_prev.back()) {
    return std::log(1 + alpha * std::exp(-beta * (t_imp - tau)) / (lambda0 + alpha * B.back()));
  }
  return 0.0;
}


double diff_formula_above(
    const std::vector<double>& y_prev,
    const std::vector<double>& y_curr,
    double tau, double t_imp,
    double alpha, double beta, double lambda0,
    double horizon,
    const std::vector<double>& A,
    const std::vector<double>& B
) {
  if (t_imp > y_prev.front() && t_imp < y_prev.back()) {
    if (tau < y_prev.back()) {
      auto pos_A = std::distance(y_prev.begin(), std::upper_bound(y_prev.begin(), y_prev.end(), tau));
      auto pos_B = pos_A + 1;
      
      std::vector<double> y_prev_after(y_prev.begin() + pos_A, y_prev.end());
      std::vector<double> A_after(A.begin() + pos_A, A.end());
      std::vector<double> y_curr_after(y_curr.begin() + pos_B, y_curr.end());
      std::vector<double> B_after(B.begin() + pos_B, B.end());
      
      double error = 0.0;
      auto log_term = [&](double y, double a) {
        return std::log(1 + alpha * std::exp(-beta * (y - tau)) / (lambda0 + alpha * a));
      };
      
      for (size_t i = 0; i < y_prev_after.size(); ++i) {
        error -= log_term(y_prev_after[i], A_after[i]);
      }
      for (size_t i = 0; i < y_curr_after.size(); ++i) {
        error += log_term(y_curr_after[i], B_after[i]);
      }
      
      double diff = std::log(1 + alpha * std::exp(-beta * (tau - t_imp)) /
                             (lambda0 + alpha * std::exp(-beta * (tau - y_prev[pos_A - 1])) * (1 + A[pos_A - 1])));
      return error + diff;
    } else {
      return std::log(1 + alpha * std::exp(-beta * (tau - t_imp)) /
                      (lambda0 + alpha * std::exp(-beta * (tau - y_prev.back())) * (1 + A.back())));
    }
  } else if (t_imp <= y_prev.front()) {
    double error = 0.0;
    auto log_term = [&](double y, double a) {
      return std::log(1 + alpha * std::exp(-beta * (y - tau)) / (lambda0 + alpha * a));
    };
    
    for (size_t i = 0; i < y_prev.size(); ++i) {
      error -= log_term(y_prev[i], A[i]);
    }
    for (size_t i = 1; i < y_curr.size(); ++i) {
      error += log_term(y_curr[i], B[i]);
    }
    
    return error + std::log(1 + alpha * std::exp(-beta * (tau - t_imp)) / lambda0);
  } else if (t_imp >= y_prev.back()) {
    return std::log(1 + alpha * std::exp(-beta * (tau - t_imp)) /
                    (lambda0 + alpha * std::exp(-beta * (tau - y_prev.back())) * (1 + A.back())));
  }
  return 0.0;
}


std::vector<double> sorted_union(const std::vector<double>& y, double t_imp) {
  // Create a new vector with elements from y and t_imp
  std::vector<double> result = y;
  result.push_back(t_imp);
  
  // Sort the vector
  std::sort(result.begin(), result.end());
  
  return result;
}

// [[Rcpp::export]]
std::vector<double> updatedlikGrid(
    const std::vector<double>& G, 
    const std::vector<double>& y, 
    double t_imp, 
    const std::vector<double>& A, 
    const std::vector<double>& B, 
    double lambda0, 
    double alpha, 
    double beta, 
    double horizon, 
    const std::vector<double>& d_vec
) {
  std::vector<double> diff_l2_l1(G.size(), 0.0);
  
  // Find indices below and above t_imp
  size_t index_below = 0;
  for (size_t i = 0; i < G.size(); ++i) {
    if (G[i] < t_imp) index_below = i;
    else break;
  }
  size_t index_above = index_below + 1;
  
  // Handle the below range
  if (index_below > 1) {
    diff_l2_l1[index_below] = diff_formula_below(
      y, 
      sorted_union(y, t_imp), 
      G[index_below], 
       t_imp, 
       alpha, 
       beta, 
       lambda0, 
       horizon, 
       A, 
       B
    );
    
    diff_l2_l1[index_below - 1] = diff_formula_below(
      y, 
      sorted_union(y, t_imp), 
      G[index_below - 1], 
       t_imp, 
       alpha, 
       beta, 
       lambda0, 
       horizon, 
       A, 
       B
    );
    
    double slope = (std::log(diff_l2_l1[index_below]) - std::log(diff_l2_l1[index_below - 1])) 
      / (G[index_below] - G[index_below - 1]);
    
    while ((std::abs(slope - beta) >= 1e-4) && (index_below > 1)) {
      --index_below;
      
      diff_l2_l1[index_below - 1] = diff_formula_below(
        y, 
        sorted_union(y, t_imp), 
        G[index_below - 1], 
         t_imp, 
         alpha, 
         beta, 
         lambda0, 
         horizon, 
         A, 
         B
      );
      
      slope = (std::log(diff_l2_l1[index_below]) - std::log(diff_l2_l1[index_below - 1])) 
        / (G[index_below] - G[index_below - 1]);
    }
  }
  
  // Handle the above range
  if (index_above < G.size()) {
    diff_l2_l1[index_above] = diff_formula_above(
      y, 
      sorted_union(y, t_imp), 
      G[index_above], 
       t_imp, 
       alpha, 
       beta, 
       lambda0, 
       horizon, 
       A, 
       B
    );
    
    while ((std::abs(diff_l2_l1[index_above]) >= 1e-4) && 
           (index_above < G.size() - 1) && 
           !std::isnan(diff_l2_l1[index_above])) 
    {
      ++index_above;
      
      diff_l2_l1[index_above] = diff_formula_above(
        y, 
        sorted_union(y, t_imp), 
        G[index_above], 
         t_imp, 
         alpha, 
         beta, 
         lambda0, 
         horizon, 
         A, 
         B
      );
    }
    
    // Propagate the last value
    std::fill(diff_l2_l1.begin() + index_above, diff_l2_l1.end(), diff_l2_l1[index_above - 1]);
  }
  
  // Back-propagate the below range
  if (index_below > 0) {
    for (size_t i = 0; i < index_below; ++i) {
      diff_l2_l1[i] = std::exp(
        std::log(diff_l2_l1[index_below]) - beta * (G[index_below] - G[i])
      );
    }
  }
  
  // Compute l2
  std::vector<double> l2(G.size(), 0.0);
  for (size_t i = 0; i < G.size(); ++i) {
    l2[i] = std::log(d_vec[i]) + diff_l2_l1[i];
  }
  
  // Compute d_update
  std::vector<double> d_update(G.size(), 0.0);
  for (size_t i = 0; i < G.size(); ++i) {
    d_update[i] = std::exp(l2[i]);
  }
  
  return d_update;
}


inline double sample_tau_safe(const std::vector<double>& addCDF_j,
                              const std::vector<double>& tauEdges,
                              std::mt19937& rng,
                              std::size_t& ind_j  // output: chosen cell index
) {
  // addCDF_j has length = number of cells, tauEdges has length = number of cells + 1
  if (addCDF_j.empty() || tauEdges.size() < 2) {
    throw std::invalid_argument("Input vectors cannot be empty in sample_tau_safe.");
  }
  if (tauEdges.size() != addCDF_j.size() + 1) {
    throw std::invalid_argument("tauEdges size must equal addCDF_j size + 1 in sample_tau_safe.");
  }

  std::uniform_real_distribution<double> unif01(0.0, 1.0);
  double u_j = unif01(rng);

  // Find first index with CDF >= u_j
  auto it = std::lower_bound(addCDF_j.begin(), addCDF_j.end(), u_j);
  ind_j = (it == addCDF_j.end())
    ? (addCDF_j.size() - 1)
    : static_cast<std::size_t>(std::distance(addCDF_j.begin(), it));

  const double left  = tauEdges[ind_j];
  const double right = tauEdges[ind_j + 1];
  if (!(right > left)) {
    throw std::runtime_error("Non-positive cell width in sample_tau_safe.");
  }

  std::uniform_real_distribution<double> unifCell(left, right);
  return unifCell(rng);
}



std::vector<double> grid_create(double horizon, double delta) {
  // Create *cell edges* on [0, horizon]. We do NOT override the user-supplied delta.
  // If horizon is not an exact multiple of delta, the last cell is shorter.
  if (horizon <= 0.0) {
    throw std::invalid_argument("horizon must be positive in grid_create.");
  }
  if (delta <= 0.0) {
    throw std::invalid_argument("delta must be positive in grid_create.");
  }

  std::vector<double> edges;
  edges.reserve(static_cast<std::size_t>(std::ceil(horizon / delta)) + 2);

  edges.push_back(0.0);

  // Add interior edges: delta, 2*delta, ... strictly less than horizon
  for (double value = delta; value < horizon; value += delta) {
    edges.push_back(value);
  }

  // Ensure the last edge is exactly horizon (avoid duplicates if horizon is on-grid)
  if (std::abs(edges.back() - horizon) > 1e-12) {
    edges.push_back(horizon);
  } else {
    edges.back() = horizon;
  }

  return edges;
}


//######################################################
//
// Sequential imputation
//
//######################################################


// ---------------------------------------------------------------------
// Sequential imputation, RNG-safe, with log proposal of part 2:
//
// We approximate the *continuous* proposal density for each new point
// using a centered finite-difference of the discrete CDF on an
// equally spaced grid (step size = delta):
//
//   f_hat(tau_j) ~= (addCDF_j[ind_j] - addCDF_j[ind_j-1]) / delta
//
// At the boundaries we fall back to a one-sided difference.
// The cumulative log proposal is:
//
//   log_seq_prob = sum_{j=1}^{nAdd} log f_hat(tau_j | history)
// ---------------------------------------------------------------------
std::vector<double> addEvents(std::vector<double> y,
                              int nAdd,
                              double lambda0,
                              double alpha,
                              double beta,
                              double horizon,
                              double delta,
                              std::mt19937& rng,
                              double& log_seq_prob
) {
  log_seq_prob = 0.0;

  // Create *cell edges* on [0, horizon]
  const std::vector<double> tauEdges = grid_create(horizon, delta);
  const std::size_t nCells = tauEdges.size() - 1;

  // Cell widths and midpoints (use midpoints to evaluate dloglikAddOne)
  std::vector<double> cellWidth(nCells, 0.0);
  std::vector<double> tauMid(nCells, 0.0);
  for (std::size_t i = 0; i < nCells; ++i) {
    cellWidth[i] = tauEdges[i + 1] - tauEdges[i];
    if (!(cellWidth[i] > 0.0)) {
      throw std::runtime_error("Non-positive cell width in addEvents.");
    }
    tauMid[i] = 0.5 * (tauEdges[i] + tauEdges[i + 1]);
  }

  // Initial dlik grid (evaluated at midpoints) and A recursion
  std::vector<double> dlikGrid = dlikGridFun(y, lambda0, alpha, beta, horizon, tauMid);
  std::vector<double> A        = llh_recursive(y, beta);

  for (int j = 1; j <= nAdd; ++j) {

    // Build normalized CDF over *cells* with unequal widths allowed:
    //   p(cell i) ∝ dlikGrid[i] * width_i
    std::vector<double> cellMass(nCells, 0.0);
    double massSum = 0.0;
    for (std::size_t i = 0; i < nCells; ++i) {
      const double m = dlikGrid[i] * cellWidth[i];
      if (!std::isfinite(m) || m < 0.0) {
        throw std::runtime_error("Non-finite or negative cell mass in addEvents.");
      }
      cellMass[i] = m;
      massSum += m;
    }
    if (!(massSum > 0.0) || !std::isfinite(massSum)) {
      throw std::runtime_error("massSum <= 0 or non-finite in addEvents");
    }

    std::vector<double> addCDF_j(nCells, 0.0);
    std::partial_sum(cellMass.begin(), cellMass.end(), addCDF_j.begin());
    for (double &v : addCDF_j) v /= massSum;

    // Sample a cell and then sample uniformly within that cell
    std::size_t ind_j = 0;
    const double tau_new = sample_tau_safe(addCDF_j, tauEdges, rng, ind_j);

    // --------------------------------------------------------------
    // Proposal density (piecewise-constant on each cell):
    //     q(tau_new | history) = p_cell / width_cell
    // where p_cell is the normalized cell probability.
    // --------------------------------------------------------------
    const double p_cell = cellMass[ind_j] / massSum;
    if (!(p_cell > 0.0) || !std::isfinite(p_cell)) {
      throw std::runtime_error("Non-positive or non-finite p_cell in addEvents");
    }
    const double f_step = p_cell / cellWidth[ind_j];
    if (!(f_step > 0.0) || !std::isfinite(f_step)) {
      throw std::runtime_error("Non-positive or non-finite density in addEvents");
    }
    log_seq_prob += std::log(f_step);

    // Update A and grids
    std::vector<double> A_update = update_A(A, tau_new, y, beta);

    dlikGrid = updatedlikGrid(tauMid, y, tau_new,
                              A, A_update,
                              lambda0, alpha, beta, horizon,
                              dlikGrid);

    // Update y and A
    y.push_back(tau_new);
    std::sort(y.begin(), y.end());
    A = A_update;
  }

  return y;
}





// ---------------------------------------------------------------------
// Worker: parallel imputation + log-weight calculation
// ---------------------------------------------------------------------
struct ImputeSequenceWorker : public Worker {

  const std::vector<double>& t_obs;
  const int                  n_tot_imp;   // fixed within this E-step batch
  const int                  n_miss_imp;  // fixed within this E-step batch
  double mu, alpha, beta, horizon, delta;
  unsigned int seed;

  std::vector< std::vector<double> >& t_imp_list;
  std::vector<double>&                logw_list;
  std::vector<double>&                log_seq_prob_list; // log f_seq()

  ImputeSequenceWorker(
    const std::vector<double>& t_obs_,
    int n_tot_imp_,
    int n_miss_imp_,
    double mu_, double alpha_, double beta_,
    double horizon_, double delta_,
    unsigned int seed_,
    std::vector< std::vector<double> >& t_imp_list_,
    std::vector<double>& logw_list_,
    std::vector<double>& log_seq_prob_list_
  )
    : t_obs(t_obs_),
      n_tot_imp(n_tot_imp_),
      n_miss_imp(n_miss_imp_),
      mu(mu_), alpha(alpha_), beta(beta_),
      horizon(horizon_), delta(delta_),
      seed(seed_),
      t_imp_list(t_imp_list_), logw_list(logw_list_),
      log_seq_prob_list(log_seq_prob_list_)
  {}

  void operator()(std::size_t begin, std::size_t end) {
    for (std::size_t j = begin; j < end; ++j) {

      std::uint32_t path_seed =
      hawkes_hash32(static_cast<std::uint32_t>(seed),
                    static_cast<std::uint32_t>(j + 1));
      std::mt19937 rng(path_seed);

      // --- sequential proposal for missing times (path-dependent)
      double log_seq_prob = 0.0;

      if (n_miss_imp > 0) {
        t_imp_list[j] = addEvents(
          t_obs, n_miss_imp,
          mu, alpha, beta, horizon, delta,
          rng, log_seq_prob
        );
      } else {
        t_imp_list[j] = t_obs;
      }

      log_seq_prob_list[j] = log_seq_prob;   // log f_seq()

      // --- Hawkes log-likelihood of the completed path
      const double log_lik = hawkes_llh(t_imp_list[j], mu, alpha, horizon, beta);

      // With n_tot (hence n_miss) fixed across samples in this EM iteration,
      // all n_tot-dependent terms in the full IS weight are constants across j
      // and cancel after self-normalization.
      //
      // Simplified unnormalized log-weights:
      //   logw_j = log L_complete(t_imp_j | theta_old) - log f_seq(t_imp_j)
      logw_list[j] = log_lik - log_seq_prob;
    }
  }
};



// ---------------------------------------------------------------------
// FINAL parallel imputeSequence
// RETURNS ONLY:
//    - t_imp_keep
//    - logw_keep
// ---------------------------------------------------------------------

// [[Rcpp::export]]
Rcpp::List imputeSequence(
    const std::vector<double>& t_obs,
    int N,
    double mu,
    double alpha,
    double horizon,
    double p_miss,
    double beta,
    double delta = 1e-2,
    int n_tot_fixed = -1,
    unsigned int seed = 0                 // 0 -> non-deterministic seeding
) {
  Rcpp::RNGScope scope;

  using namespace Rcpp;

  
const int n_obs_int = (int)t_obs.size();

// proposal PMF: returns (n_tot, n_tot_condPmf)
auto result = computeConditionalPmf(
    mu, alpha, beta,
    n_obs_int, p_miss, horizon
);
const auto& n_tot         = result.first;
const auto& n_tot_condPmf = result.second;

// --------------------------------------------------
  // RNG seeding
  // --------------------------------------------------
  unsigned int effective_seed;
  if (seed == 0) {
    std::random_device rd;
    effective_seed = rd();       // non-deterministic
  } else {
    effective_seed = seed;       // reproducible
  }


// --------------------------------------------------
// Draw n_tot ONCE for this E-step batch:
// all N imputations share the same n_miss.
// If n_tot_fixed >= 0, use it (useful for stratified / fixed-count E-steps).
// --------------------------------------------------
int n_tot_imp;
if (n_tot_fixed >= 0) {
  n_tot_imp = n_tot_fixed;
} else {
  std::mt19937 rng_count(effective_seed);
  std::discrete_distribution<int> dist_count(n_tot_condPmf.begin(),
                                             n_tot_condPmf.end());
  const int idx0 = dist_count(rng_count);
  n_tot_imp = n_tot[idx0];
}
const int n_miss_imp = n_tot_imp - n_obs_int;
if (n_miss_imp < 0) {
  throw std::runtime_error("n_tot_fixed < n_obs in imputeSequence.");
}


  // allocate full lists
  std::vector< std::vector<double> > t_imp_list(N);
  std::vector<double> logw_list(N);
  std::vector<double> log_seq_prob_list(N);

  // worker

ImputeSequenceWorker worker(
  t_obs,
  n_tot_imp,
  n_miss_imp,
  mu, alpha, beta,
  horizon, delta,
  effective_seed,
  t_imp_list, logw_list,
  log_seq_prob_list
);

  RcppParallel::parallelFor(0, (size_t)N, worker);

  // --------------------------------------------------
  // Return ALL samples with no filtering
  // --------------------------------------------------
  
return Rcpp::List::create(
  _["t_imp_list"] = t_imp_list,
  _["logw_list"]  = logw_list,
  _["n_tot"]      = n_tot_imp,
  _["n_miss"]     = n_miss_imp
);
}




//######################################################
//
// Uniform imputation
//
//######################################################

// ---------- thread-safe uniform imputer (per-call PRNG passed in) ----------
static inline std::vector<double> addEvents_unif(
    const std::vector<double>& t_obs,
    int n_miss_imp,
    double horizon,
    std::mt19937& gen)
{
  std::uniform_real_distribution<double> runif(0.0, horizon);
  std::vector<double> t_impute(n_miss_imp);
  for (int i = 0; i < n_miss_imp; ++i) t_impute[i] = runif(gen);

  std::vector<double> t_new;
  t_new.reserve(t_obs.size() + t_impute.size());
  t_new.insert(t_new.end(), t_obs.begin(), t_obs.end());
  t_new.insert(t_new.end(), t_impute.begin(), t_impute.end());
  std::sort(t_new.begin(), t_new.end());
  return t_new;
}

// ---------- Parallel worker: impute one path + compute its log-weight ----------
// ---------- Parallel worker: impute one path + compute its log-weight ----------
struct ImputeSequenceWorker_unif : public Worker {
  const std::vector<double>& t_obs;
  const int                  n_miss_imp;   // fixed within this E-step batch
  const double               mu, alpha, beta, horizon;

  std::vector<std::vector<double>>& t_imp_list;
  std::vector<double>&              logw_list;
  unsigned int seed;

  ImputeSequenceWorker_unif(const std::vector<double>& t_obs_,
                            int n_miss_imp_,
                            double mu_, double alpha_, double beta_, double horizon_,
                            std::vector<std::vector<double>>& t_imp_list_,
                            std::vector<double>& logw_list_,
                            unsigned int seed_)
    : t_obs(t_obs_),
      n_miss_imp(n_miss_imp_),
      mu(mu_), alpha(alpha_), beta(beta_), horizon(horizon_),
      t_imp_list(t_imp_list_), logw_list(logw_list_),
      seed(seed_) {}

  void operator()(std::size_t begin, std::size_t end) {
    for (std::size_t j = begin; j < end; ++j) {
      std::mt19937 gen(seed + static_cast<unsigned int>(j));

      if (n_miss_imp > 0) {
        t_imp_list[j] = addEvents_unif(t_obs, n_miss_imp, horizon, gen);
      } else {
        t_imp_list[j] = t_obs;
      }

      // With n_miss fixed, uniform proposal density is constant across samples,
      // so the normalized IS weights are proportional to the complete-data log-likelihood.
      logw_list[j] = hawkes_llh(t_imp_list[j], mu, alpha, horizon, beta);
    }
  }
};




// =====================================================================
// ======================== Main exported function =====================
// =====================================================================

// [[Rcpp::export]]
Rcpp::List imputeSequence_unif(
  const std::vector<double>& t_obs,
  int N,
  double mu,
  double alpha,
  double horizon,
  double p_miss,
  double beta,
  double delta = 1e-2,
  int n_tot_fixed = -1,
  unsigned int seed = 0)
{
  Rcpp::RNGScope scope;

  const std::size_t n_obs = t_obs.size();

  // ---- total-count conditional PMF ----
  auto result = computeConditionalPmf(mu, alpha, beta, n_obs, p_miss, horizon);
  const auto& n_tot         = result.first;
  const auto& n_tot_condPmf = result.second;

  
  // ---- storage for all IS samples ----
  std::vector<std::vector<double>> t_imp_list(N);
  std::vector<double>              logw_list(N);

  // --------------------------------------------------
  // Draw n_tot ONCE for this E-step batch:
  // all N imputations share the same n_miss.
  // --------------------------------------------------
  std::discrete_distribution<int> dist_count(n_tot_condPmf.begin(),
                                             n_tot_condPmf.end());

  // seed a local engine from R's RNG for reproducibility under set.seed()
  unsigned int base_seed = (seed != 0)
    ? seed
    : static_cast<unsigned int>(std::floor(R::runif(0.0, 1.0) * 4.0e9));
  std::mt19937 rng_count(base_seed);

  int n_tot_imp;
  if (n_tot_fixed >= 0) {
    n_tot_imp = n_tot_fixed;
  } else {
    const int idx0 = dist_count(rng_count);
    n_tot_imp = n_tot[idx0];
  }

  const int n_miss_imp = (n_tot_imp > static_cast<int>(n_obs))
    ? (n_tot_imp - static_cast<int>(n_obs))
    : 0;

  // ---- parallel imputation + simplified weight computation ----
  ImputeSequenceWorker_unif worker(
    t_obs, n_miss_imp,
    mu, alpha, beta, horizon,
    t_imp_list, logw_list,
    base_seed + 12345U
  );
  parallelFor(0, static_cast<std::size_t>(N), worker, 1024);

  // ---- return ALL samples (no length filtering) ----
  return Rcpp::List::create(
    Rcpp::Named("t_imp_list") = t_imp_list,
    Rcpp::Named("logw_list")  = logw_list,
    Rcpp::Named("n_tot")      = n_tot_imp,
    Rcpp::Named("n_miss")     = n_miss_imp
  );
}
// Helper: normalize within-stratum time weights and aggregate with pi_k
static inline std::vector<double> stratified_effective_weights(
    const std::vector<double>& logw_time,
    const std::vector<int>& k_idx,
    const std::vector<double>& pi_k) {
  const std::size_t N = logw_time.size();
  const std::size_t K = pi_k.size();
  if (k_idx.size() != N) Rcpp::stop("k_idx must have same length as logw_time");
  std::vector<double> w_eff(N, 0.0);
  if (N == 0) return w_eff;

  std::vector<std::vector<std::size_t>> by_k(K);
  for (std::size_t i = 0; i < N; ++i) {
    int kk = k_idx[i];
    if (kk < 1 || static_cast<std::size_t>(kk) > K) Rcpp::stop("k_idx out of range");
    by_k[kk - 1].push_back(i);
  }

  for (std::size_t kk = 0; kk < K; ++kk) {
    const auto& idx = by_k[kk];
    if (idx.empty()) continue;
    double max_logw = -std::numeric_limits<double>::infinity();
    for (std::size_t pos : idx) max_logw = std::max(max_logw, logw_time[pos]);
    long double denom = 0.0L;
    for (std::size_t pos : idx) denom += std::exp(logw_time[pos] - max_logw);
    if (!(denom > 0.0L) || !std::isfinite(static_cast<double>(denom))) {
      double uniform_w = pi_k[kk] / static_cast<double>(idx.size());
      for (std::size_t pos : idx) w_eff[pos] = uniform_w;
      continue;
    }
    for (std::size_t pos : idx) {
      double w_norm = std::exp(logw_time[pos] - max_logw) / static_cast<double>(denom);
      w_eff[pos] = pi_k[kk] * w_norm;
    }
  }
  return w_eff;
}

struct StratifiedBatch {
  std::vector<std::vector<double>> t_imp;
  std::vector<double> w_eff;
};

static inline StratifiedBatch make_stratified_batch(
    const std::vector<std::vector<double>>& t_imp_list,
    const std::vector<double>& logw_time,
    const std::vector<int>& k_idx,
    const std::vector<double>& pi_k,
    double batch_weight = 1.0) {
  if (t_imp_list.size() != logw_time.size()) Rcpp::stop("t_imp_list and logw_time length mismatch");
  if (logw_time.size() != k_idx.size()) Rcpp::stop("logw_time and k_idx length mismatch");
  if (pi_k.empty()) Rcpp::stop("pi_k must be non-empty");
  StratifiedBatch batch;
  batch.t_imp = t_imp_list;
  batch.w_eff = stratified_effective_weights(logw_time, k_idx, pi_k);
  if (batch_weight != 1.0) {
    for (double &w : batch.w_eff) w *= batch_weight;
  }
  return batch;
}

// [[Rcpp::export]]
double Q_Estep(double mu, double alpha, double beta,
               const std::vector<std::vector<double>>& t_imp_list,
               const std::vector<double>& logw_time,
               const std::vector<int>& k_idx,
               const std::vector<double>& pi_k,
               double horizon) {
  Rcpp::RNGScope scope;
  StratifiedBatch batch = make_stratified_batch(t_imp_list, logw_time, k_idx, pi_k, 1.0);
  double E_Q = 0.0;
  for (std::size_t i = 0; i < batch.t_imp.size(); ++i) {
    double ll = hawkes_llh(batch.t_imp[i], mu, alpha, horizon, beta);
    E_Q += batch.w_eff[i] * ll;
  }
  return E_Q;
}

// [[Rcpp::export]]
double Q_Estep_n_factorial(double mu, double alpha, double beta,
               const std::vector<std::vector<double>>& t_imp_list,
               const std::vector<double>& logw_time,
               const std::vector<int>& k_idx,
               const std::vector<double>& pi_k,
               double horizon) {
  Rcpp::RNGScope scope;
  StratifiedBatch batch = make_stratified_batch(t_imp_list, logw_time, k_idx, pi_k, 1.0);
  double E_Q = 0.0;
  for (std::size_t i = 0; i < batch.t_imp.size(); ++i) {
    double ll = hawkes_llh(batch.t_imp[i], mu, alpha, horizon, beta);
    size_t n_tot = batch.t_imp[i].size();
    double log_n_factorial = std::lgamma(n_tot + 1.0);
    E_Q += batch.w_eff[i] * (ll - log_n_factorial);
  }
  return E_Q;
}

// [[Rcpp::export]]
NumericVector Q_grad_Estep(double mu, double alpha, double beta,
                           const std::vector<std::vector<double>>& t_imp_list,
                           const std::vector<double>& logw_time,
                           const std::vector<int>& k_idx,
                           const std::vector<double>& pi_k,
                           double horizon) {
  Rcpp::RNGScope scope;
  StratifiedBatch batch = make_stratified_batch(t_imp_list, logw_time, k_idx, pi_k, 1.0);
  NumericVector E_grad = NumericVector::create(0.0, 0.0, 0.0);
  for (std::size_t i = 0; i < batch.t_imp.size(); ++i) {
    NumericVector grad = hawkes_llh_grad(batch.t_imp[i], mu, alpha, horizon, beta);
    E_grad[0] += batch.w_eff[i] * grad[0];
    E_grad[1] += batch.w_eff[i] * grad[1];
    E_grad[2] += batch.w_eff[i] * grad[2];
  }
  return E_grad;
}

// ------------------------------------------------------------
// optimizer: for both hawkes mle and Q function
// ------------------------------------------------------------


// ========================== Shared helpers ============================
// 3D vector/matrix tiny ops
static inline double dot3(const double* a, const double* b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static inline void  copy3(double* dst, const double* src)  { dst[0]=src[0]; dst[1]=src[1]; dst[2]=src[2]; }
static inline void  scale3(double* a, double s)            { a[0]*=s; a[1]*=s; a[2]*=s; }

static inline void I3(double* H){
  H[0]=1.0; H[1]=0.0; H[2]=0.0;
  H[3]=0.0; H[4]=1.0; H[5]=0.0;
  H[6]=0.0; H[7]=0.0; H[8]=1.0;
}
static inline void matvec3(const double* H, const double* v, double* out){
  out[0]=H[0]*v[0]+H[1]*v[1]+H[2]*v[2];
  out[1]=H[3]*v[0]+H[4]*v[1]+H[5]*v[2];
  out[2]=H[6]*v[0]+H[7]*v[1]+H[8]*v[2];
}
static inline void matmul3(const double* A, const double* B, double* C){
  C[0]=A[0]*B[0]+A[1]*B[3]+A[2]*B[6];
  C[1]=A[0]*B[1]+A[1]*B[4]+A[2]*B[7];
  C[2]=A[0]*B[2]+A[1]*B[5]+A[2]*B[8];
  C[3]=A[3]*B[0]+A[4]*B[3]+A[5]*B[6];
  C[4]=A[3]*B[1]+A[4]*B[4]+A[5]*B[7];
  C[5]=A[3]*B[2]+A[4]*B[5]+A[5]*B[8];
  C[6]=A[6]*B[0]+A[7]*B[3]+A[8]*B[6];
  C[7]=A[6]*B[1]+A[7]*B[4]+A[8]*B[7];
  C[8]=A[6]*B[2]+A[7]*B[5]+A[8]*B[8];
}
static inline void outerAdd3(double* M, const double* a, const double* b, double scale){
  M[0] += scale * a[0]*b[0]; M[1] += scale * a[0]*b[1]; M[2] += scale * a[0]*b[2];
  M[3] += scale * a[1]*b[0]; M[4] += scale * a[1]*b[1]; M[5] += scale * a[1]*b[2];
  M[6] += scale * a[2]*b[0]; M[7] += scale * a[2]*b[1]; M[8] += scale * a[2]*b[2];
}

// theta -> (mu, alpha, beta) with beta = alpha + exp(theta3)
struct Params { double mu, alpha, beta; };
static inline Params map_theta(const double* th){
  Params p;
  p.mu    = std::exp(th[0]);
  p.alpha = std::exp(th[1]);
  p.beta  = std::exp(th[1]) + std::exp(th[2]); // alpha + exp(theta3)
  return p;
}

// Map gradient wrt (mu, alpha, beta) to gradient wrt theta, with minus for minimization
static inline void map_grad_to_theta_neg(const Params& p, const double g_mu, const double g_alpha, const double g_beta, double* grad_theta){
  grad_theta[0] = -(p.mu    * g_mu);
  grad_theta[1] = -(p.alpha * (g_alpha + g_beta));     // beta depends on alpha via beta = alpha + exp(theta3)
  grad_theta[2] = -((p.beta - p.alpha) * g_beta);      // d beta / d theta3 = beta - alpha
}

// Generic L-BFGS-B (limited-memory BFGS with simple bound handling)
// eval(theta, grad) -> f, where theta is length-3.
// This is a small-n implementation tailored for this package (n=3), using:
//  - two-loop recursion with m correction pairs
//  - projected (bound-respecting) steps
//  - Armijo backtracking line search on the projected step
template <class Eval>
static double lbfgsb_minimize(Eval& eval, double* theta,
                              const double* lower, const double* upper,
                              int max_it=1000, double tol=1e-8,
                              double c1=1e-4, double shrink=0.5,
                              int m_hist=10){

  auto project = [&](double* th){
    for (int i=0;i<3;++i){
      if (th[i] < lower[i]) th[i] = lower[i];
      if (th[i] > upper[i]) th[i] = upper[i];
    }
  };

  auto proj_grad = [&](const double* th, const double* g_in, double* g_out){
    // Projected gradient for box constraints (minimization):
    // If at lower bound and gradient points to decreasing th (g>0 would decrease f by moving -g),
    // but movement is blocked toward < lower; similarly for upper bound.
    for (int i=0;i<3;++i){
      double gi = g_in[i];
      if (th[i] <= lower[i] + 1e-12 && gi > 0.0) gi = 0.0;
      if (th[i] >= upper[i] - 1e-12 && gi < 0.0) gi = 0.0;
      g_out[i] = gi;
    }
  };

  // history buffers (ring)
  std::vector<std::array<double,3>> S, Y;
  std::vector<double> rho;
  S.reserve(m_hist); Y.reserve(m_hist); rho.reserve(m_hist);

  // init
  project(theta);

  double g[3], gproj[3], p[3], theta_new[3], g_new[3], gproj_new[3];
  double f = eval(theta, g);
  proj_grad(theta, g, gproj);

  for (int it=0; it<max_it; ++it){
    // stopping on projected gradient norm
    if (std::sqrt(dot3(gproj,gproj)) < tol) break;

    // ---- two-loop recursion to get search direction p = -H_k * gproj ----
    // Start with q = gproj
    double q[3] = { gproj[0], gproj[1], gproj[2] };

    const int k = (int)S.size();
    std::vector<double> alpha(k);

    for (int i=k-1; i>=0; --i){
      alpha[i] = rho[i] * dot3(S[i].data(), q);
      q[0] -= alpha[i] * Y[i][0];
      q[1] -= alpha[i] * Y[i][1];
      q[2] -= alpha[i] * Y[i][2];
    }

    // scaling of initial Hessian approximation
    double gamma = 1.0;
    if (k > 0){
      const double ys = dot3(Y[k-1].data(), S[k-1].data());
      const double yy = dot3(Y[k-1].data(), Y[k-1].data());
      if (yy > 1e-20) gamma = ys / yy;
    }

    double r[3] = { gamma*q[0], gamma*q[1], gamma*q[2] };

    for (int i=0; i<k; ++i){
      const double beta = rho[i] * dot3(Y[i].data(), r);
      const double coeff = alpha[i] - beta;
      r[0] += coeff * S[i][0];
      r[1] += coeff * S[i][1];
      r[2] += coeff * S[i][2];
    }

    // p = -r
    p[0] = -r[0]; p[1] = -r[1]; p[2] = -r[2];

    // If not a descent direction, fall back to steepest descent on projected gradient
    if (dot3(gproj, p) >= 0.0){
      p[0] = -gproj[0]; p[1] = -gproj[1]; p[2] = -gproj[2];
    }

    // ---- Armijo backtracking with projection ----
    double t = 1.0;
    // propose + project
    theta_new[0] = theta[0] + t*p[0];
    theta_new[1] = theta[1] + t*p[1];
    theta_new[2] = theta[2] + t*p[2];
    project(theta_new);

    double f_new = eval(theta_new, g_new);
    proj_grad(theta_new, g_new, gproj_new);

    // Use the *projected step* s = theta_new - theta in Armijo condition
    double s_step[3] = { theta_new[0]-theta[0], theta_new[1]-theta[1], theta_new[2]-theta[2] };
    double rhs = f + c1 * dot3(g, s_step);

    int ls = 0;
    while (f_new > rhs && ls < 25){
      t *= shrink;
      theta_new[0] = theta[0] + t*p[0];
      theta_new[1] = theta[1] + t*p[1];
      theta_new[2] = theta[2] + t*p[2];
      project(theta_new);

      f_new = eval(theta_new, g_new);
      proj_grad(theta_new, g_new, gproj_new);

      s_step[0] = theta_new[0]-theta[0];
      s_step[1] = theta_new[1]-theta[1];
      s_step[2] = theta_new[2]-theta[2];
      rhs = f + c1 * dot3(g, s_step);
      ++ls;
    }

    // ---- update history ----
    double yk[3] = { g_new[0]-g[0], g_new[1]-g[1], g_new[2]-g[2] };
    const double sty = dot3(s_step, yk);

    if (sty > 1e-10){
      const double inv_sty = 1.0 / sty;

      if ((int)S.size() == m_hist){
        // drop oldest
        S.erase(S.begin());
        Y.erase(Y.begin());
        rho.erase(rho.begin());
      }

      S.push_back({s_step[0], s_step[1], s_step[2]});
      Y.push_back({yk[0], yk[1], yk[2]});
      rho.push_back(inv_sty);
    }

    // ---- commit ----
    copy3(theta, theta_new);
    copy3(g, g_new);
    copy3(gproj, gproj_new);
    f = f_new;
  }

  return f;
}


// =================== Thread-safe per-path evaluator ===================
// Computes Q, and gradients wrt (mu, alpha, beta) for exponential kernel.
// NO Rcpp allocations here; thread-safe.
static inline void hawkes_llh_and_grad_one_path(
    const std::vector<double>& times, const double mu, const double alpha, const double beta, const double T_end,
    double& Q, double& g_mu, double& g_alpha, double& g_beta
) {
  const int n = static_cast<int>(times.size());
  if (n == 0) {
    Q      = -mu * T_end;
    g_mu   = -T_end;
    g_alpha= 0.0;
    g_beta = 0.0;
    return;
  }

  // Event part via recursion: r_i = sum_{k<i} exp(-beta (t_i - t_k))
  double r_prev = 0.0, dr_prev = 0.0;
  double log_event = 0.0;
  double gmu_event = 0.0, galpha_event = 0.0, gbeta_event = 0.0;

  // i = 0
  {
    const double lam = (mu > 1e-12) ? mu : 1e-12;
    log_event += std::log(lam);
    gmu_event += 1.0 / lam;
    // r=0 => no alpha/beta event contributions
  }

  for (int i = 1; i < n; ++i){
    const double dt   = times[i] - times[i-1];
    const double ebdt = std::exp(-beta * dt);

    const double r_i  = ebdt * (1.0 + r_prev);
    const double dr_i = (-dt) * ebdt * (1.0 + r_prev) + ebdt * dr_prev;

    const double lam  = mu + alpha * r_i;
    const double lam_s = (lam > 1e-12) ? lam : 1e-12;

    log_event   += std::log(lam_s);
    gmu_event   += 1.0 / lam_s;
    galpha_event+= r_i / lam_s;
    gbeta_event += (alpha * dr_i) / lam_s;

    r_prev = r_i;
    dr_prev = dr_i;
  }

  // Integral part
  double S = 0.0, dS_dbeta = 0.0;
  for (int j = 0; j < n; ++j){
    const double dT   = T_end - times[j];
    const double ebdT = std::exp(-beta * dT);
    S       += (1.0 - ebdT) / beta;
    dS_dbeta+= (dT * ebdT) / beta - (1.0 - ebdT) / (beta * beta);
  }

  Q        = log_event - mu * T_end - alpha * S;
  g_mu     = gmu_event - T_end;
  g_alpha  = galpha_event - S;
  g_beta   = gbeta_event - alpha * dS_dbeta;
}

// =================== Evaluators using shared helpers ==================

// 1) hawkes MLE evaluator (UNCHANGED, SERIAL)
struct HawkesMLEEval {
  const std::vector<double>& y;
  const double T;
  HawkesMLEEval(const std::vector<double>& y_, double T_) : y(y_), T(T_) {}

  double operator()(const double* theta, double* grad_theta){
    Params p = map_theta(theta);
    double llh = hawkes_llh(y, p.mu, p.alpha, T, p.beta);
    NumericVector g = hawkes_llh_grad(y, p.mu, p.alpha, T, p.beta);
    // map to -grad for minimization
    grad_theta[0] = -(p.mu    * g[0]);
    grad_theta[1] = -(p.alpha * (g[1] + g[2]));
    grad_theta[2] = -((p.beta - p.alpha) * g[2]);
    return -llh;
  }
};

// ---------- Parallel worker: reduce Q and grad across samples ----------
struct WeightedQGradWorker : public Worker {
  const std::vector<std::vector<double>> &t_imp;
  const std::vector<double>             &w_eff;
  const double horizon;
  const double mu, alpha, beta;

  double Qsum;
  double g_mu, g_alpha, g_beta;

  WeightedQGradWorker(const std::vector<std::vector<double>>& t_imp_,
                      const std::vector<double>& w_eff_,
                      double horizon_, double mu_, double alpha_, double beta_)
    : t_imp(t_imp_), w_eff(w_eff_), horizon(horizon_),
      mu(mu_), alpha(alpha_), beta(beta_),
      Qsum(0.0), g_mu(0.0), g_alpha(0.0), g_beta(0.0) {}

  WeightedQGradWorker(const WeightedQGradWorker& rhs, Split)
    : t_imp(rhs.t_imp), w_eff(rhs.w_eff), horizon(rhs.horizon),
      mu(rhs.mu), alpha(rhs.alpha), beta(rhs.beta),
      Qsum(0.0), g_mu(0.0), g_alpha(0.0), g_beta(0.0) {}

  void operator()(std::size_t begin, std::size_t end){
    for (std::size_t s = begin; s < end; ++s){
      const std::vector<double>& times = t_imp[s];
      const double w = w_eff[s];

      double Qs, dmu, dalpha, dbeta;
      hawkes_llh_and_grad_one_path(times, mu, alpha, beta, horizon, Qs, dmu, dalpha, dbeta);

      Qsum   += w * Qs;
      g_mu   += w * dmu;
      g_alpha+= w * dalpha;
      g_beta += w * dbeta;
    }
  }

  void join(const WeightedQGradWorker& rhs){
    Qsum   += rhs.Qsum;
    g_mu   += rhs.g_mu;
    g_alpha+= rhs.g_alpha;
    g_beta += rhs.g_beta;
  }
};

struct StratifiedQStepEval {
  const std::vector<StratifiedBatch>& batches;
  const double horizon;

  StratifiedQStepEval(const std::vector<StratifiedBatch>& batches_, double horizon_)
    : batches(batches_), horizon(horizon_) {}

  double operator()(const double* theta, double* grad_theta){
    Params p = map_theta(theta);
    double Qsum = 0.0;
    double g_mu = 0.0, g_alpha = 0.0, g_beta = 0.0;

    for (const auto& batch : batches) {
      if (batch.t_imp.empty()) continue;
      WeightedQGradWorker worker(batch.t_imp, batch.w_eff, horizon, p.mu, p.alpha, p.beta);
      parallelReduce(0, static_cast<std::size_t>(batch.w_eff.size()), worker);
      Qsum += worker.Qsum;
      g_mu += worker.g_mu;
      g_alpha += worker.g_alpha;
      g_beta += worker.g_beta;
    }

    map_grad_to_theta_neg(p, g_mu, g_alpha, g_beta, grad_theta);
    return -Qsum;
  }
};

// ============================ Exports ================================

// [[Rcpp::export]]
NumericVector hawkesMLE(NumericVector t_obs, double horizon,
                            int max_it = 1000, double grad_tol = 1e-8,
                            double c1 = 1e-4, double backtrack = 0.5){
  Rcpp::RNGScope scope;

  std::vector<double> y(t_obs.begin(), t_obs.end());
  double theta[3] = { std::log(0.5), std::log(0.5), std::log(0.5) };

  HawkesMLEEval eval(y, horizon);
  const double lower[3] = { -10.0, -10.0, -10.0 };
  const double upper[3] = {   5.0,   5.0,   5.0 };

  double fmin = lbfgsb_minimize(eval, theta, lower, upper, max_it, grad_tol, c1, backtrack);

  Params p = map_theta(theta);
  NumericVector par = NumericVector::create(p.mu, p.alpha, p.beta);
  par.attr("fmin") = fmin;
  return par;
}

// [[Rcpp::export]]
Rcpp::List optimize_Q(double mu, double alpha, double beta,
                      Rcpp::List t_imp_list_R,
                      Rcpp::NumericVector logw_time_R,
                      Rcpp::IntegerVector k_idx_R,
                      Rcpp::NumericVector pi_k_R,
                      double horizon,
                      int max_it = 50, double grad_tol = 1e-3,
                      double c1 = 1e-4, double backtrack = 0.5){
  Rcpp::RNGScope scope;

  std::vector<std::vector<double>> t_imp_cpp;
  t_imp_cpp.reserve(t_imp_list_R.size());
  for (int i = 0; i < t_imp_list_R.size(); ++i){
    NumericVector vi = t_imp_list_R[i];
    t_imp_cpp.emplace_back(vi.begin(), vi.end());
  }
  std::vector<double> logw_time_cpp(logw_time_R.begin(), logw_time_R.end());
  std::vector<int> k_idx_cpp(k_idx_R.begin(), k_idx_R.end());
  std::vector<double> pi_k_cpp(pi_k_R.begin(), pi_k_R.end());

  double theta[3] = { std::log(mu), std::log(alpha), std::log(std::max(beta - alpha, 1e-12)) };

  std::vector<StratifiedBatch> batches;
  batches.push_back(make_stratified_batch(t_imp_cpp, logw_time_cpp, k_idx_cpp, pi_k_cpp, 1.0));

  StratifiedQStepEval eval(batches, horizon);
  const double lower[3] = { -10.0, -10.0, -10.0 };
  const double upper[3] = {   5.0,   5.0,   5.0 };

  double fmin = lbfgsb_minimize(eval, theta, lower, upper, max_it, grad_tol, c1, backtrack);

  Params p = map_theta(theta);
  NumericVector par = NumericVector::create(p.mu, p.alpha, p.beta);
  return Rcpp::List::create(par, fmin);
}

// [[Rcpp::export]]
Rcpp::List optimize_Q_bank(double mu, double alpha, double beta,
                           Rcpp::List t_imp_list_list_R,
                           Rcpp::List logw_time_list_R,
                           Rcpp::List k_idx_list_R,
                           Rcpp::List pi_k_list_R,
                           Rcpp::NumericVector batch_weight_R,
                           double horizon,
                           int max_it = 50, double grad_tol = 1e-3,
                           double c1 = 1e-4, double backtrack = 0.5){
  Rcpp::RNGScope scope;

  int B = t_imp_list_list_R.size();
  if (logw_time_list_R.size() != B || k_idx_list_R.size() != B || pi_k_list_R.size() != B || batch_weight_R.size() != B) {
    Rcpp::stop("bank inputs must have the same number of batches");
  }

  std::vector<StratifiedBatch> batches;
  batches.reserve(B);
  for (int b = 0; b < B; ++b) {
    Rcpp::List t_imp_list_R_b = t_imp_list_list_R[b];
    std::vector<std::vector<double>> t_imp_cpp;
    t_imp_cpp.reserve(t_imp_list_R_b.size());
    for (int i = 0; i < t_imp_list_R_b.size(); ++i){
      NumericVector vi = t_imp_list_R_b[i];
      t_imp_cpp.emplace_back(vi.begin(), vi.end());
    }
    NumericVector logw_time_b = logw_time_list_R[b];
    IntegerVector k_idx_b = k_idx_list_R[b];
    NumericVector pi_k_b = pi_k_list_R[b];

    std::vector<double> logw_time_cpp(logw_time_b.begin(), logw_time_b.end());
    std::vector<int> k_idx_cpp(k_idx_b.begin(), k_idx_b.end());
    std::vector<double> pi_k_cpp(pi_k_b.begin(), pi_k_b.end());

    batches.push_back(make_stratified_batch(t_imp_cpp, logw_time_cpp, k_idx_cpp, pi_k_cpp, batch_weight_R[b]));
  }

  double theta[3] = { std::log(mu), std::log(alpha), std::log(std::max(beta - alpha, 1e-12)) };
  StratifiedQStepEval eval(batches, horizon);
  const double lower[3] = { -10.0, -10.0, -10.0 };
  const double upper[3] = {   5.0,   5.0,   5.0 };

  double fmin = lbfgsb_minimize(eval, theta, lower, upper, max_it, grad_tol, c1, backtrack);

  Params p = map_theta(theta);
  NumericVector par = NumericVector::create(p.mu, p.alpha, p.beta);
  return Rcpp::List::create(par, fmin);
}
