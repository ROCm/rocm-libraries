* [Pooling] Fixed 2D, ND, and naive pooling rejecting or misindexing some large tensors at kernel
  launch. Configurations whose launch exceeds HIP's 32-bit global work-size limit or 32-bit kernel
  indexing bounds are now skipped during solver selection and tuning so a legal configuration can
  be used when available.
