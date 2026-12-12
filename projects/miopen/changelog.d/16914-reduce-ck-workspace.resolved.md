* [Reduce] Fixed multiblock `miopenReduceTensor` returning stale values or indices when compiled
  without AMD buffer addressing. The first pass now writes partial results to writable workspace.
