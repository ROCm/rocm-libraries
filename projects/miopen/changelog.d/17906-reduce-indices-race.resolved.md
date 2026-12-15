* [Reduce] Fixed a race in blockwise reductions with indices (`MIN`, `MAX` and `AMAX` with
  `MIOPEN_REDUCE_TENSOR_FLATTENED_INDICES`) that occasionally returned a wrong value or index when
  more than 512 elements were reduced into each output.
