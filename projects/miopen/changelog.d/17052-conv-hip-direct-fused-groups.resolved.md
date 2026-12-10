* [Conv] Fixed `ConvHipDirectFwdFused` returning wrong values for a grouped convolution: its kernel
  ignored the group count. The solver is no longer applicable to grouped problems.
