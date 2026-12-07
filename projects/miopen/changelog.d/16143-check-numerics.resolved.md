* [Numerics] Fixed missing CheckNumerics statistics and incorrect minimum and maximum values
  for same-sign, zero, infinity, and BF16 subnormal inputs. Limited GPU blocks per compute
  unit to reduce contention when collecting statistics. Empty tensors now skip allocation
  and GPU launch, and large element counts are no longer narrowed to `int`.
