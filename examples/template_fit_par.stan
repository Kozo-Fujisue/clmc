// L_par with one weight u_j per parent, sampled: L_par^m (Bayesian bootstrap over the parents).
// Template fit: lambda = sum_k a_k sum_j u_j S_j, one stratum per template.
// S = mc.parent_histograms(w).toarray() with w = 1/(N_k m) for the children of stratum k.
data {
  int<lower=1> B;
  int<lower=1> J;
  int<lower=1> P;                                // parents with a selected child
  array[B] int<lower=0> n;
  matrix[P, B] S;
  array[P] int<lower=1, upper=J> stratum;        // mc.stratum + 1
  vector<lower=0>[J] N;                          // mc.n_parents
  vector<lower=0>[J] n_empty;                    // mc.n_empty
  vector<lower=0>[J] a_max;                      // flat prior on 0 < a < a_max
}
parameters {
  vector<lower=0, upper=a_max>[J] a;
  vector<lower=0>[P] g;                          // u = N g / sum(g) is N x Dirichlet(1, ..., 1)
  vector<lower=0>[J] g_empty;                    // sum over the parents without selected child
}
model {
  vector[J] total = rep_vector(0, J);
  g ~ exponential(1);
  for (k in 1:J) {
    if (n_empty[k] > 0) {
      g_empty[k] ~ gamma(n_empty[k], 1);
      total[k] = g_empty[k];
    } else {
      g_empty[k] ~ exponential(1);               // not used
    }
  }
  for (j in 1:P) total[stratum[j]] += g[j];
  n ~ poisson(S' * (a[stratum] .* N[stratum] .* g ./ total[stratum]));
}
