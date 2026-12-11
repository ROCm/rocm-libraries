* [Pooling] Fixed 2D forward and backward pooling rejecting some large tensors at kernel launch.
  Configurations whose launch exceeds HIP's 32-bit global work-size limit are now skipped during
  solver selection and tuning so a legal configuration can be used when available.
