// L_Gauss (Poisson data, Gaussian MC fluctuation), with z sampled: L_Gauss^m.
// Template fit: lambda = sum_k a_k (t_k + G_k z_k), one stratum per template.
// t_k, K_k = mc.predict(w) with w = 1/(N_k m) for the children of stratum k and 0 otherwise.
// Merge or drop bins in which t is not well above its MC uncertainty sqrt(diag K): there the
// Gaussian fluctuation reaches lambda <= 0, and the sampler reports divergent transitions.
data {
  int<lower=1> B;
  int<lower=1> J;
  array[B] int<lower=0> n;
  array[J] vector[B] t;
  array[J] matrix[B, B] G;       // G_k G_k' = K_k, e.g. from an eigendecomposition
  vector<lower=0>[J] a_max;      // flat prior on 0 < a < a_max
}
parameters {
  vector<lower=0, upper=a_max>[J] a;
  array[J] vector[B] z;
}
model {
  vector[B] lambda = rep_vector(0, B);
  for (k in 1:J) {
    z[k] ~ std_normal();
    lambda += a[k] * (t[k] + G[k] * z[k]);
  }
  if (min(lambda) <= 0) reject("lambda <= 0");
  n ~ poisson(lambda);
}
