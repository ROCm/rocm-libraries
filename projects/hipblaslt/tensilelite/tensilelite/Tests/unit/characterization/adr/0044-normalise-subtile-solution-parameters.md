# ADR 0044: Normalise subtile solution parameters

Status: Accepted

## Context
gfx950 subtile kernels read global memory straight into LDS and always run on two LDS
buffers (PGR 0, 1 and 2), so `DirectToLds` and `DtlPlusLdsBuf` do nothing for them. Both are
still part of the solution name, so requests that differ only in these parameters minted
distinct kernel names for identical code. The kernel name is hashed into the `basename`
recorded by the codegen goldens.

`PrefetchAcrossPersistent` gives wrong results for subtile kernels on gfx950. The root cause
is not pinned down; the next-tile prefetch has no checkpoint/restore of the SRDs, the local
write base and LDS bank 0 that the tail loop still uses.

## Decision
`Solution.py` forces `DirectToLds = 1` for gfx950 `UseSubtileImpl` kernels, resets
`DtlPlusLdsBuf` to 0 for every `UseSubtileImpl` kernel, and rejects
`PrefetchAcrossPersistent` for every `UseSubtileImpl` kernel (replacing the three
gfx950-only conditions). `sk_mxf4gemm_pap.yaml` pins `PrefetchAcrossPersistent: [0]`.

Only the `basename` fields of these goldens change, because the name of each kernel changes
(`DirectToLds` becomes 1):

- `test_r4_fp8mx_char.ambr` (`test_r4_fp8mx_gfx950_golden`)
- `test_subtile_localsplitu_char.ambr` (`test_subtile_localsplitu_golden[0]`, `[1]`)

`test_setcover_streamk_char.py` is not a snapshot: its `sk_mxf4gemm_pap.yaml` entry takes the
new problem fingerprint and emit-status count of the pinned file.

## Consequences
- A subtile kernel that requested `DirectToLds` 0, 2 or 3 is renamed to the `DirectToLds=1`
  name, and `DtlPlusLdsBuf=1` requests drop out of the name. The generated code is unchanged
  except where the request had changed it.
- Of the 3282 shipped gfx950 subtile solutions, 864 (those with `DirectToLds: 0`) are renamed;
  the names are recomputed at build time, so no logic file changes.
- Logic files that name a subtile solution with `PrefetchAcrossPersistent: 1` no longer
  instantiate; none of the shipped gfx950 solutions does.
- Only the `basename` lines of the two goldens above are updated; no instruction text changes.
