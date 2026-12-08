* [Reduce] `miopenReduceTensor` accepts unaligned device workspace slices, including for
  multiblock reductions that return indices. `miopenGetReductionWorkspaceSize` includes 63 bytes
  of alignment slack, so callers do not need to add padding or align the slice themselves.
