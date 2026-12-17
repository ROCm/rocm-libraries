* [Convolution, Pooling] Fixed incorrect results for transposed Winograd convolution and backward pooling with padded channels-last strides.
  Explicit compilation prepares the fallback for padded Winograd before first use, and Find 2.0 saves it when attaching binaries.
