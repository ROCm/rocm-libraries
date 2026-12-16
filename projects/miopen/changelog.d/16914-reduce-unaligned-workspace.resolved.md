* [Reduce] `miopenReduceTensor` now accepts unaligned device workspace slices, and
  `miopenGetReductionWorkspaceSize` includes 63 bytes of alignment slack. Query the workspace size
  before execution rather than reusing cached pre-change values.
