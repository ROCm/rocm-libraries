* [Conv] Fixed a convolution failing with `HIP runtime error: out of memory` when device memory was
  full during Find: a scratch buffer served from host memory no longer leaves the failed device
  allocation's error for the next kernel launch to report.
