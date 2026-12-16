* [Pooling][BatchNorm] Fixed wrong results on gfx12 from 2D pooling (forward and backward) and
  BatchNorm forward inference when a launch exceeds the device's Y or Z workgroup limit (65536 on
  gfx120X, 65535 on gfx125X; [#15001](https://github.com/ROCm/rocm-libraries/issues/15001)).
