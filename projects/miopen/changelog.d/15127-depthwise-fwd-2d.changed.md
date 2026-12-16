* [Conv] Enabled `ConvDirectDepthwiseFwd2D` on `gfx101X`, `gfx103X` and `gfx117X`.
  The solver now also accepts undilated filters up to 9x9 with horizontal stride up to 4
  and 1xK filters with a dilated width up to 31.
