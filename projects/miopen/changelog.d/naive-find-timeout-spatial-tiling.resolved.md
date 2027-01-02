* [Conv] Fixed a GPU TDR during convolution Find on large 3D shapes by capping the naive solver
  timeout budget (`MIOPEN_NAIVE_TIMEOUT_MAX_MS`), skipping unguarded re-launches when the naive
  warmup already exceeds the best solver skip threshold, and enabling spatial tiling when
  per-thread spatial work is large.
