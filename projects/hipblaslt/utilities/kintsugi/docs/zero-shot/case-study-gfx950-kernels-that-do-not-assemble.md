# The gfx950 kernels that do not assemble

This page belongs to the [gfx950 case study](case-study-gfx950.md). It lists each of the 244 kernels of
the frozen zero-shot library for which the assembler rejects the code that TensileLite generates. They
were removed from the published logic files, and each is recorded here as a known issue of TensileLite.
Read it when you work on the generator, or when you want to know why a kernel of the search is not in
a published library.

TensileLite's generator derived each of these kernels as legal, and its logic check keeps them. The
[known issues page](case-study-gfx950-known-issues.md#kernels-that-do-not-assemble) says how they were
found, how many libraries they come from and what their removal changes.

## How to read the tables

There is one table per kind of assembler error, and one line per kernel. The SolutionUID identifies the
kernel in the frozen logic file of its library. The data type combination names the types of A and B,
the output type and the compute type. The case is the transpose and, for an MX library, its scale form
and the layouts of A and B. The LDS column is the LdsNumBytes that the solution states.
[kernels-that-do-not-assemble.tsv](case-study-gfx950/data/kernels-that-do-not-assemble.tsv) holds the
same kernels with the logic file, the solution index, the full kernel name and the first error line.

## A local read with an offset above the 16-bit range

194 kernels in 56 libraries. The assembler reports `expected a 16-bit unsigned offset`. The
generated code holds a local read (`ds_read_b128` or `ds_read_b64_tr_b4`) with a constant offset of
65,536 or more. The assembler takes an unsigned offset of 16 bits there. Every one of these kernels
has an fp4 input and states more than 65,536 bytes of LDS.

| SolutionUID | Data type combination | Case | Macro tile | DepthU | MatrixInstruction | Wave tile | LDS bytes | First rejected instruction |
|---|---|---|---|---:|---|---|---:|---|
| `0ucxroZq8v8Z` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxroZqHQaB` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 256x96 | 512 | 16x16x1 | 4x6 | 163,840 | `ds_read_b128 v[20:23], v3 offset:65536` |
| `0ucxroZqN5HY` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 512x96 | 256 | 16x16x1 | 8x6 | 151,552 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxrn859NB2` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x64 | 256 | 16x16x1 | 8x4 | 147,456 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxrn85U6Z2` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxrn85wbKb` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 256x96 | 512 | 16x16x1 | 4x6 | 163,840 | `ds_read_b128 v[20:23], v3 offset:65536` |
| `0ucxrn86ARnV` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxllZ7iTSb` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxllZ8N7Kt` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxllZ8k61h` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x96 | 256 | 16x16x1 | 8x6 | 151,552 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxlk6w44CI` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxlk6welzt` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x96 | 256 | 16x16x1 | 8x6 | 151,552 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxlk6whTeF` | f8xfp4->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxlxvIn2kk` | f8xfp4->bf16/f32 | TN, none+none column/swizzled | 288x64 | 256 | 16x16x1 | 18x1 | 163,840 | `ds_read_b128 v[124:127], v2 offset:65536` |
| `0ucxlw7QF7QJ` | f8xfp4->bf16/f32 | TN, none+none swizzled/column | 448x16 | 256 | 16x16x1 | 7x1 | 118,784 | `ds_read_b128 v[100:103], v3 offset:65536` |
| `0ucxcQUi6lio` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 576x16 | 256 | 16x16x1 | 18x1 | 149,504 | `ds_read_b128 v[84:87], v3 offset:73728` |
| `0ucxcQUi7tIj` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 384x192 | 256 | 16x16x1 | 12x6 | 122,880 | `ds_read_b128 v[108:111], v2 offset:65536` |
| `0ucxcQUi8AYN` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 352x192 | 256 | 16x16x1 | 11x6 | 114,688 | `ds_read_b128 v[188:191], v2 offset:65536` |
| `0ucxcQUiDjNE` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 352x64 | 256 | 16x16x1 | 11x2 | 98,304 | `ds_read_b128 v[180:183], v2 offset:65536` |
| `0ucxcQUiLMPD` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 352x96 | 256 | 16x16x1 | 11x3 | 102,400 | `ds_read_b128 v[180:183], v2 offset:65536` |
| `0ucxcQUiYhGZ` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 272x32 | 256 | 16x16x1 | 17x1 | 73,728 | `ds_read_b128 v[132:135], v2 offset:65536` |
| `0ucxcQUibZUv` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 416x32 | 256 | 16x16x1 | 13x1 | 110,592 | `ds_read_b128 v[164:167], v2 offset:65536` |
| `0ucxcQUie5Fe` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 384x160 | 256 | 16x16x1 | 12x5 | 118,784 | `ds_read_b128 v[172:175], v2 offset:65536` |
| `0ucxcQUj1CTD` | f8xfp4->bf16/f32 | TN, none+none swizzled/swizzled | 608x16 | 256 | 16x16x1 | 19x1 | 157,696 | `ds_read_b128 v[92:95], v3 offset:77824` |
| `0ucxozy6r7Ff` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxovwvWLJS` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x64 | 256 | 16x16x1 | 8x4 | 147,456 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxovwvZVfJ` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxovwvtOjU` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxp9RrE34X` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x64 | 256 | 16x16x1 | 8x2 | 155,648 | `ds_read_b128 v[84:87], v2 offset:65536` |
| `0ucxp9RreKzY` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxpB31DWCU` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x64 | 256 | 16x16x1 | 8x2 | 155,648 | `ds_read_b128 v[84:87], v2 offset:65536` |
| `0ucxpB31ELNg` | f8xfp4->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxlqHPIZ3T` | f8xfp4->f16/f32 | TN, none+none swizzled/column | 448x32 | 256 | 16x16x1 | 7x2 | 118,784 | `ds_read_b128 v[100:103], v3 offset:65536` |
| `0ucxlqHPLqFd` | f8xfp4->f16/f32 | TN, none+none swizzled/column | 448x144 | 256 | 16x16x1 | 7x9 | 135,168 | `ds_read_b128 v[100:103], v3 offset:65536` |
| `0ucxlocIeUif` | f8xfp4->f16/f32 | TN, none+none swizzled/swizzled | 416x192 | 256 | 16x16x1 | 13x6 | 131,072 | `ds_read_b128 v[172:175], v2 offset:65536` |
| `0ucxlocInK8d` | f8xfp4->f16/f32 | TN, none+none swizzled/swizzled | 448x32 | 256 | 16x16x1 | 7x2 | 118,784 | `ds_read_b128 v[100:103], v3 offset:65536` |
| `0ucxlocJFUwS` | f8xfp4->f16/f32 | TN, none+none swizzled/swizzled | 608x16 | 256 | 16x16x1 | 19x1 | 157,696 | `ds_read_b128 v[92:95], v3 offset:77824` |
| `0ucxlocJKEZ2` | f8xfp4->f16/f32 | TN, none+none swizzled/swizzled | 352x96 | 256 | 16x16x1 | 11x3 | 102,400 | `ds_read_b128 v[180:183], v2 offset:65536` |
| `0ucxlocJSGwi` | f8xfp4->f16/f32 | TN, none+none swizzled/swizzled | 576x32 | 256 | 16x16x1 | 9x2 | 151,552 | `ds_read_b128 v[84:87], v3 offset:73728` |
| `0ucxlocJXd4Q` | f8xfp4->f16/f32 | TN, none+none swizzled/swizzled | 416x160 | 256 | 16x16x1 | 13x5 | 126,976 | `ds_read_b128 v[120:123], v2 offset:65536` |
| `0ucxrozkjDEh` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxrozkuyGC` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxrozkz6lW` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxrozlUTyl` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 512x96 | 256 | 16x16x1 | 8x6 | 151,552 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdt8FXmoT` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdt8GBYyR` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x64 | 256 | 16x16x1 | 8x4 | 147,456 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdt8GGXmH` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x96 | 256 | 16x16x1 | 8x6 | 151,552 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdt8GJrOu` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdreTmHlf` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x64 | 256 | 16x16x1 | 8x4 | 147,456 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdreUGqF7` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x96 | 256 | 16x16x1 | 8x6 | 151,552 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdreUIolh` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdreUaMK9` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdreUgyrh` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdrUfESKX` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x128 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdrUfFM8N` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x64 | 256 | 16x16x1 | 8x4 | 147,456 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdrUfVJ5N` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x96 | 256 | 16x16x1 | 8x6 | 151,552 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdrUftwNE` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxdrUfueQZ` | f8xfp4->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 143,360 | `ds_read_b128 v[84:87], v3 offset:65536` |
| `0ucxlwsRrvRn` | f8xfp4->f32/f32 | TN, none+none swizzled/column | 288x32 | 256 | 16x16x1 | 18x1 | 77,824 | `ds_read_b128 v[124:127], v2 offset:65536` |
| `0ucxlwsS0i9K` | f8xfp4->f32/f32 | TN, none+none swizzled/column | 352x160 | 256 | 16x16x1 | 11x5 | 110,592 | `ds_read_b128 v[180:183], v2 offset:65536` |
| `0ucxlwsSTYOz` | f8xfp4->f32/f32 | TN, none+none swizzled/column | 448x16 | 256 | 16x16x1 | 7x1 | 118,784 | `ds_read_b128 v[100:103], v3 offset:65536` |
| `0ucxlulFWxls` | f8xfp4->f32/f32 | TN, none+none swizzled/swizzled | 352x256 | 256 | 16x16x1 | 11x8 | 122,880 | `ds_read_b128 v[180:183], v2 offset:65536` |
| `0ucxlulH4G3b` | f8xfp4->f32/f32 | TN, none+none swizzled/swizzled | 512x32 | 256 | 16x16x1 | 8x2 | 135,168 | `ds_read_b128 v[76:79], v3 offset:65536` |
| `0ucxlulH7hpf` | f8xfp4->f32/f32 | TN, none+none swizzled/swizzled | 352x192 | 256 | 16x16x1 | 11x6 | 114,688 | `ds_read_b128 v[188:191], v2 offset:65536` |
| `0ucxlulHAJ19` | f8xfp4->f32/f32 | TN, none+none swizzled/swizzled | 352x224 | 256 | 16x16x1 | 11x7 | 118,784 | `ds_read_b128 v[144:147], v2 offset:65536` |
| `0ucxrcpxn2F9` | fp4->bf16/f32 | NN | 1024x64 | 256 | 16x16x1 | 16x4 | 140,288 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxrcpxwjRU` | fp4->bf16/f32 | NN | 1024x32 | 256 | 16x16x1 | 16x2 | 136,192 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxrcpyBmKg` | fp4->bf16/f32 | NN | 1024x16 | 256 | 16x16x1 | 16x1 | 136,192 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxk1JLet7E` | fp4->bf16/f32 | NT | 32x1024 | 256 | 16x16x1 | 2x16 | 136,448 | `ds_read_b64_tr_b4 v[104:105], v20 offset:66016` |
| `0ucxk1JMW6jb` | fp4->bf16/f32 | NT | 1024x32 | 256 | 16x16x1 | 16x2 | 136,448 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxs8erH2Xe` | fp4->bf16/f32 | NT, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 64x1024 | 256 | 16x16x1 | 4x8 | 156,928 | `ds_read_b64_tr_b4 v[84:85], v12 offset:66016` |
| `0ucxs8erdvpZ` | fp4->bf16/f32 | NT, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 1024x64 | 256 | 16x16x1 | 8x4 | 156,928 | `ds_read_b64_tr_b4 v[52:53], v9 offset:66016` |
| `0ucxrjyWWntS` | fp4->f16/f32 | NN | 1024x48 | 256 | 16x16x1 | 16x3 | 140,288 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxrjyWz3rE` | fp4->f16/f32 | NN | 1024x16 | 256 | 16x16x1 | 16x1 | 136,192 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxrlqYJrIf` | fp4->f16/f32 | NT | 96x1024 | 256 | 16x16x1 | 6x16 | 148,736 | `ds_read_b64_tr_b4 v[228:229], v21 offset:66016` |
| `0ucxrlqZWqnm` | fp4->f16/f32 | NT | 768x32 | 384 | 16x16x1 | 12x2 | 154,880 | `ds_read_b64_tr_b4 v[12:13], v5 offset:98880` |
| `0ucxrlqZgSMz` | fp4->f16/f32 | NT | 1152x32 | 256 | 16x16x1 | 18x2 | 152,576 | `ds_read_b64_tr_b4 v[80:81], v3 offset:74016` |
| `0ucxrlqZoGLp` | fp4->f16/f32 | NT | 1024x32 | 256 | 16x16x1 | 16x2 | 136,448 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxrlqaF9cE` | fp4->f16/f32 | NT | 1024x96 | 256 | 16x16x1 | 16x6 | 148,736 | `ds_read_b64_tr_b4 v[180:181], v17 offset:66016` |
| `0ucxjo8JZz5D` | fp4->f16/f32 | NT, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 1024x64 | 256 | 16x16x1 | 8x4 | 156,928 | `ds_read_b64_tr_b4 v[52:53], v9 offset:66016` |
| `0ucxjzNz1BUJ` | fp4->f16/f32 | TT | 560x64 | 256 | 16x16x1 | 35x2 | 160,256 | `ds_read_b128 v[92:95], v2 offset:65536` |
| `0ucxjzNzwy5T` | fp4->f16/f32 | TT | 32x1024 | 256 | 16x16x1 | 2x16 | 136,192 | `ds_read_b64_tr_b4 v[104:105], v22 offset:66016` |
| `0ucxjzO0mGBO` | fp4->f16/f32 | TT | 528x64 | 256 | 16x16x1 | 33x1 | 156,160 | `ds_read_b128 v[72:75], v2 offset:65536` |
| `0ucxrjQrpett` | fp4->f16/f32 | TT, none+none swizzled/column | 272x32 | 512 | 16x16x1 | 17x1 | 156,160 | `ds_read_b128 v[72:75], v2 offset:65536` |
| `0ucxrjQs66Xp` | fp4->f16/f32 | TT, none+none swizzled/column | 272x32 | 512 | 16x16x1 | 17x1 | 78,080 | `ds_read_b128 v[72:75], v2 offset:65536` |
| `0ucxrjQsCKk7` | fp4->f16/f32 | TT, none+none swizzled/column | 32x1024 | 256 | 16x16x1 | 2x16 | 136,192 | `ds_read_b64_tr_b4 v[104:105], v22 offset:66016` |
| `0ucxrjQsJ1Cn` | fp4->f16/f32 | TT, none+none swizzled/column | 560x32 | 256 | 16x16x1 | 35x1 | 152,064 | `ds_read_b128 v[68:71], v2 offset:65536` |
| `0ucxrmifG5Yo` | fp4->f32/f32 | NN | 1024x16 | 256 | 16x16x1 | 16x1 | 136,192 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxrmig9UxR` | fp4->f32/f32 | NN | 64x528 | 256 | 16x16x1 | 1x33 | 156,160 | `ds_read_b128 v[80:83], v5 offset:65536` |
| `0ucxrj6gHqTK` | fp4->f32/f32 | NT | 32x1024 | 256 | 16x16x1 | 2x16 | 136,448 | `ds_read_b64_tr_b4 v[104:105], v20 offset:66016` |
| `0ucxrj6gvIkB` | fp4->f32/f32 | NT | 1024x96 | 256 | 16x16x1 | 16x6 | 148,736 | `ds_read_b64_tr_b4 v[180:181], v17 offset:66016` |
| `0ucxrdxS9zCS` | fp4->f32/f32 | NT, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 1024x64 | 256 | 16x16x1 | 8x4 | 156,928 | `ds_read_b64_tr_b4 v[52:53], v9 offset:66016` |
| `0ucxrkZ4HDY9` | fp4->f32/f32 | TT | 16x1024 | 256 | 16x16x1 | 1x16 | 136,192 | `ds_read_b64_tr_b4 v[96:97], v22 offset:66016` |
| `0ucxrlZWrNMd` | fp4->f32/f32 | TT, none+none swizzled/column | 16x1024 | 256 | 16x16x1 | 1x32 | 134,144 | `ds_read_b64_tr_b4 v[96:97], v22 offset:66016` |
| `0ucxreglfBy8` | fp4->f8/f32 | NN | 64x1120 | 256 | 16x16x1 | 2x35 | 151,808 | `ds_read_b128 v[108:111], v5 offset:65536` |
| `0ucxregluXeK` | fp4->f8/f32 | NN | 32x176 | 768 | 16x16x1 | 1x11 | 160,256 | `ds_read_b128 v[60:63], v5 offset:65536` |
| `0ucxregmNU5A` | fp4->f8/f32 | NN | 1024x48 | 256 | 16x16x1 | 16x3 | 140,288 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxregmcu8o` | fp4->f8/f32 | NN | 1024x32 | 256 | 16x16x1 | 16x2 | 136,192 | `ds_read_b64_tr_b4 v[88:89], v17 offset:66016` |
| `0ucxr8Cc5FjD` | fp4->f8/f32 | NT | 32x1024 | 256 | 16x16x1 | 2x16 | 136,448 | `ds_read_b64_tr_b4 v[104:105], v20 offset:66016` |
| `0ucxrdhF35Bq` | fp4->f8/f32 | TT, none+none swizzled/column | 576x32 | 512 | 16x16x1 | 18x1 | 155,904 | `ds_read_b128 v[12:15], v2 offset:73728` |
| `0ucxrdhGLMhe` | fp4->f8/f32 | TT, none+none swizzled/column | 272x32 | 512 | 16x16x1 | 17x1 | 156,160 | `ds_read_b128 v[72:75], v2 offset:65536` |
| `0ucxrdhGdlVv` | fp4->f8/f32 | TT, none+none swizzled/column | 272x32 | 512 | 16x16x1 | 17x1 | 78,080 | `ds_read_b128 v[72:75], v2 offset:65536` |
| `0ucxlqj87sBo` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 96x512 | 256 | 16x16x1 | 6x8 | 151,552 | `ds_read_b128 v[132:135], v8 offset:65536` |
| `0ucxlqj8D9Yq` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxlqj8tocd` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 64x512 | 256 | 16x16x1 | 2x8 | 155,648 | `ds_read_b128 v[100:103], v7 offset:65536` |
| `0ucxlqj8uaHG` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxrqE73sVT` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrqE77Si4` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrqE7TFwa` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxrsKolGvX` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrsKovOWr` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxrsKp1w4e` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 96x256 | 512 | 16x16x1 | 6x4 | 163,840 | `ds_read_b128 v[68:71], v8 offset:65536` |
| `0ucxrsKp4K8P` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 96x512 | 256 | 16x16x1 | 6x8 | 151,552 | `ds_read_b128 v[132:135], v8 offset:65536` |
| `0ucxrsKpXRr4` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrn1tilPP` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrn1u7MeL` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrn1uFanB` | fp4xf8->bf16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxcWx1oS8n` | fp4xf8->bf16/f32 | TN, none+none column/swizzled | 64x448 | 256 | 16x16x1 | 4x7 | 122,880 | `ds_read_b128 v[132:135], v8 offset:65536` |
| `0ucxcWx1pztO` | fp4xf8->bf16/f32 | TN, none+none column/swizzled | 192x352 | 256 | 16x16x1 | 6x11 | 114,688 | `ds_read_b128 v[236:239], v7 offset:65536` |
| `0ucxcWx1syuO` | fp4xf8->bf16/f32 | TN, none+none column/swizzled | 32x448 | 256 | 16x16x1 | 2x7 | 118,784 | `ds_read_b128 v[116:119], v8 offset:65536` |
| `0ucxcWx2Gstd` | fp4xf8->bf16/f32 | TN, none+none column/swizzled | 224x384 | 256 | 16x16x1 | 7x12 | 126,976 | `ds_read_b128 v[212:215], v7 offset:65536` |
| `0ucxcWx2as5U` | fp4xf8->bf16/f32 | TN, none+none column/swizzled | 160x352 | 256 | 16x16x1 | 5x11 | 110,592 | `ds_read_b128 v[220:223], v7 offset:65536` |
| `0ucxcWx2xYxA` | fp4xf8->bf16/f32 | TN, none+none column/swizzled | 256x352 | 256 | 16x16x1 | 8x11 | 122,880 | `ds_read_b128 v[244:247], v7 offset:65536` |
| `0ucxcTAi3QDs` | fp4xf8->bf16/f32 | TN, none+none swizzled/column | 16x288 | 256 | 16x16x1 | 1x18 | 151,552 | `ds_read_b128 v[136:139], v9 offset:65536` |
| `0ucxcTAiB3rZ` | fp4xf8->bf16/f32 | TN, none+none swizzled/column | 160x448 | 256 | 16x16x1 | 5x14 | 135,168 | `ds_read_b128 v[164:167], v7 offset:65536` |
| `0ucxcTAiCMFt` | fp4xf8->bf16/f32 | TN, none+none swizzled/column | 32x384 | 256 | 16x16x1 | 1x12 | 102,400 | `ds_read_b128 v[180:183], v7 offset:65536` |
| `0ucxcTAiHY5a` | fp4xf8->bf16/f32 | TN, none+none swizzled/column | 16x352 | 256 | 16x16x1 | 1x22 | 92,160 | `ds_read_b128 v[192:195], v9 offset:65536` |
| `0ucxlziojIga` | fp4xf8->bf16/f32 | TN, none+none swizzled/swizzled | 128x352 | 256 | 16x16x1 | 4x11 | 106,496 | `ds_read_b128 v[212:215], v7 offset:65536` |
| `0ucxlziowCup` | fp4xf8->bf16/f32 | TN, none+none swizzled/swizzled | 160x352 | 256 | 16x16x1 | 5x11 | 110,592 | `ds_read_b128 v[220:223], v7 offset:65536` |
| `0ucxlzip4fHH` | fp4xf8->bf16/f32 | TN, none+none swizzled/swizzled | 224x416 | 256 | 16x16x1 | 7x13 | 135,168 | `ds_read_b128 v[224:227], v7 offset:65536` |
| `0ucxlzipAFkZ` | fp4xf8->bf16/f32 | TN, none+none swizzled/swizzled | 192x416 | 256 | 16x16x1 | 6x13 | 131,072 | `ds_read_b128 v[220:223], v7 offset:65536` |
| `0ucxlzipB8Zw` | fp4xf8->bf16/f32 | TN, none+none swizzled/swizzled | 192x352 | 256 | 16x16x1 | 6x11 | 114,688 | `ds_read_b128 v[236:239], v7 offset:65536` |
| `0ucxlzipEGNF` | fp4xf8->bf16/f32 | TN, none+none swizzled/swizzled | 224x352 | 256 | 16x16x1 | 7x11 | 118,784 | `ds_read_b128 v[200:203], v7 offset:65536` |
| `0ucxlzipEot2` | fp4xf8->bf16/f32 | TN, none+none swizzled/swizzled | 256x352 | 256 | 16x16x1 | 8x11 | 122,880 | `ds_read_b128 v[244:247], v7 offset:65536` |
| `0ucxrXkIxJiB` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrXkJIqf7` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxrXkK7nR1` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 64x512 | 256 | 16x16x1 | 4x8 | 147,456 | `ds_read_b128 v[116:119], v8 offset:65536` |
| `0ucxn32pxzaK` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxn32q672p` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxrX6kFnbi` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 96x512 | 256 | 16x16x1 | 6x8 | 151,552 | `ds_read_b128 v[132:135], v8 offset:65536` |
| `0ucxrX6kb2Ko` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxrX6l3GnT` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxn3hdYPEp` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxn3hdpfxN` | fp4xf8->f16/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxrdKdZSCx` | fp4xf8->f16/f32 | TN, none+none column/swizzled | 16x512 | 256 | 16x16x1 | 1x8 | 135,168 | `ds_read_b128 v[84:87], v8 offset:65536` |
| `0ucxrdKdduZ4` | fp4xf8->f16/f32 | TN, none+none column/swizzled | 528x128 | 256 | 16x16x1 | 33x2 | 102,400 | `ds_read_b128 v[80:83], v2 offset:65536` |
| `0ucxrdKdjaga` | fp4xf8->f16/f32 | TN, none+none column/swizzled | 544x128 | 256 | 16x16x1 | 34x2 | 102,400 | `ds_read_b128 v[88:91], v2 offset:65536` |
| `0ucxrdKeX4CN` | fp4xf8->f16/f32 | TN, none+none column/swizzled | 192x448 | 256 | 16x16x1 | 6x14 | 139,264 | `ds_read_b128 v[228:231], v7 offset:65536` |
| `0ucxrXitUKpB` | fp4xf8->f16/f32 | TN, none+none swizzled/column | 256x352 | 256 | 16x16x1 | 8x11 | 122,880 | `ds_read_b128 v[244:247], v7 offset:65536` |
| `0ucxrXiuLAVn` | fp4xf8->f16/f32 | TN, none+none swizzled/column | 32x272 | 256 | 16x16x1 | 1x17 | 73,728 | `ds_read_b128 v[140:143], v8 offset:65536` |
| `0ucxrXiuUCiR` | fp4xf8->f16/f32 | TN, none+none swizzled/column | 224x352 | 256 | 16x16x1 | 7x11 | 118,784 | `ds_read_b128 v[200:203], v7 offset:65536` |
| `0ucxrXiuW7MH` | fp4xf8->f16/f32 | TN, none+none swizzled/column | 16x512 | 256 | 16x16x1 | 1x16 | 133,120 | `ds_read_b128 v[84:87], v8 offset:65536` |
| `0ucxrXiugUpB` | fp4xf8->f16/f32 | TN, none+none swizzled/column | 192x448 | 256 | 16x16x1 | 12x7 | 139,264 | `ds_read_b128 v[228:231], v8 offset:65536` |
| `0ucxrXiv5u5F` | fp4xf8->f16/f32 | TN, none+none swizzled/column | 160x352 | 256 | 16x16x1 | 5x11 | 110,592 | `ds_read_b128 v[220:223], v7 offset:65536` |
| `0ucxrXivCtky` | fp4xf8->f16/f32 | TN, none+none swizzled/column | 160x512 | 256 | 16x16x1 | 10x8 | 151,552 | `ds_read_b128 v[180:183], v8 offset:65536` |
| `0ucxrfZ85Wjg` | fp4xf8->f16/f32 | TN, none+none swizzled/swizzled | 160x448 | 256 | 16x16x1 | 10x7 | 135,168 | `ds_read_b128 v[204:207], v8 offset:65536` |
| `0ucxrfZ8oRx6` | fp4xf8->f16/f32 | TN, none+none swizzled/swizzled | 16x480 | 256 | 16x16x1 | 1x15 | 124,928 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxrfZ8vaYG` | fp4xf8->f16/f32 | TN, none+none swizzled/swizzled | 192x416 | 256 | 16x16x1 | 6x13 | 131,072 | `ds_read_b128 v[220:223], v7 offset:65536` |
| `0ucxrfZ96cSo` | fp4xf8->f16/f32 | TN, none+none swizzled/swizzled | 32x448 | 256 | 16x16x1 | 2x7 | 118,784 | `ds_read_b128 v[116:119], v8 offset:65536` |
| `0ucxrfZ9DUqn` | fp4xf8->f16/f32 | TN, none+none swizzled/swizzled | 256x352 | 256 | 16x16x1 | 8x11 | 122,880 | `ds_read_b128 v[244:247], v7 offset:65536` |
| `0ucxrfZ9YGOO` | fp4xf8->f16/f32 | TN, none+none swizzled/swizzled | 224x352 | 256 | 16x16x1 | 7x11 | 118,784 | `ds_read_b128 v[200:203], v7 offset:65536` |
| `0ucxqFTGMUyM` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxqFTGeME9` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 96x512 | 256 | 16x16x1 | 6x8 | 151,552 | `ds_read_b128 v[132:135], v8 offset:65536` |
| `0ucxqFTHjAR2` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxp4KSAPeG` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxp4KSMDav` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxp4KSohZW` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 96x512 | 256 | 16x16x1 | 6x8 | 151,552 | `ds_read_b128 v[132:135], v8 offset:65536` |
| `0ucxpz44KqwD` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxpz44bDBg` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxp396uex0` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 128x512 | 256 | 16x16x1 | 8x8 | 155,648 | `ds_read_b128 v[148:151], v8 offset:65536` |
| `0ucxp397LCva` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 32x512 | 256 | 16x16x1 | 2x8 | 143,360 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxp397OkVC` | fp4xf8->f32/f32 | TN, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 96x512 | 256 | 16x16x1 | 6x8 | 151,552 | `ds_read_b128 v[132:135], v8 offset:65536` |
| `0ucxlmr5Qle4` | fp4xf8->f32/f32 | TN, none+none column/swizzled | 640x128 | 256 | 16x16x1 | 40x2 | 114,688 | `ds_read_b128 v[116:119], v2 offset:65536` |
| `0ucxlmr6Z2dq` | fp4xf8->f32/f32 | TN, none+none column/swizzled | 256x352 | 256 | 16x16x1 | 8x11 | 122,880 | `ds_read_b128 v[244:247], v7 offset:65536` |
| `0ucxlmr6k5Wi` | fp4xf8->f32/f32 | TN, none+none column/swizzled | 576x128 | 256 | 16x16x1 | 36x2 | 106,496 | `ds_read_b128 v[100:103], v2 offset:65536` |
| `0ucxlmr6xvck` | fp4xf8->f32/f32 | TN, none+none column/swizzled | 224x352 | 256 | 16x16x1 | 7x11 | 118,784 | `ds_read_b128 v[200:203], v7 offset:65536` |
| `0ucxlmr707p4` | fp4xf8->f32/f32 | TN, none+none column/swizzled | 16x512 | 256 | 16x16x1 | 1x8 | 135,168 | `ds_read_b128 v[84:87], v8 offset:65536` |
| `0ucxlmr76rCl` | fp4xf8->f32/f32 | TN, none+none column/swizzled | 224x416 | 256 | 16x16x1 | 7x13 | 135,168 | `ds_read_b128 v[224:227], v7 offset:65536` |
| `0ucxlmr77qUT` | fp4xf8->f32/f32 | TN, none+none column/swizzled | 192x416 | 256 | 16x16x1 | 6x13 | 131,072 | `ds_read_b128 v[220:223], v7 offset:65536` |
| `0ucxdu0v6PqH` | fp4xf8->f32/f32 | TN, none+none swizzled/column | 16x448 | 256 | 16x16x1 | 1x14 | 116,736 | `ds_read_b128 v[164:167], v8 offset:65536` |
| `0ucxdu0vDcYM` | fp4xf8->f32/f32 | TN, none+none swizzled/column | 224x352 | 256 | 16x16x1 | 7x11 | 118,784 | `ds_read_b128 v[200:203], v7 offset:65536` |
| `0ucxdu0vF77P` | fp4xf8->f32/f32 | TN, none+none swizzled/column | 192x352 | 256 | 16x16x1 | 6x11 | 114,688 | `ds_read_b128 v[236:239], v7 offset:65536` |
| `0ucxdu0vUZ96` | fp4xf8->f32/f32 | TN, none+none swizzled/column | 16x512 | 256 | 16x16x1 | 1x16 | 133,120 | `ds_read_b128 v[84:87], v8 offset:65536` |
| `0ucxlrkSQZI9` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 16x576 | 256 | 16x16x1 | 1x18 | 149,504 | `ds_read_b128 v[92:95], v8 offset:73728` |
| `0ucxlrkSl3lr` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 16x480 | 256 | 16x16x1 | 1x15 | 124,928 | `ds_read_b128 v[100:103], v8 offset:65536` |
| `0ucxlrkT4Q3e` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 256x352 | 256 | 16x16x1 | 8x11 | 122,880 | `ds_read_b128 v[244:247], v7 offset:65536` |
| `0ucxlrkTEXR1` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 192x352 | 256 | 16x16x1 | 6x11 | 114,688 | `ds_read_b128 v[236:239], v7 offset:65536` |
| `0ucxlrkTLYpt` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 224x352 | 256 | 16x16x1 | 7x11 | 118,784 | `ds_read_b128 v[200:203], v7 offset:65536` |
| `0ucxlrkTYGt4` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 224x416 | 256 | 16x16x1 | 7x13 | 135,168 | `ds_read_b128 v[224:227], v7 offset:65536` |
| `0ucxlrkTYk4F` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 16x384 | 256 | 16x16x1 | 1x12 | 100,352 | `ds_read_b128 v[180:183], v8 offset:65536` |
| `0ucxlrkTZFUq` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 32x272 | 256 | 16x16x1 | 1x17 | 147,456 | `ds_read_b128 v[140:143], v8 offset:65536` |
| `0ucxlrkTfo9I` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 192x448 | 256 | 16x16x1 | 12x7 | 139,264 | `ds_read_b128 v[228:231], v8 offset:65536` |
| `0ucxlrkTqjwq` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 192x384 | 256 | 16x16x1 | 6x12 | 122,880 | `ds_read_b128 v[156:159], v7 offset:65536` |
| `0ucxlrkUD1UE` | fp4xf8->f32/f32 | TN, none+none swizzled/swizzled | 192x416 | 256 | 16x16x1 | 6x13 | 131,072 | `ds_read_b128 v[220:223], v7 offset:65536` |

## A permute that names a register the assembler cannot evaluate

36 kernels in 3 libraries. The assembler reports `expected absolute expression`. The generated code
holds `v_perm_b32` with the register name `sgprPackKForV0`, which is not defined as a value the
assembler can evaluate. All of these kernels are TT kernels with fp4 as A and fp8 as B.

| SolutionUID | Data type combination | Case | Macro tile | DepthU | MatrixInstruction | Wave tile | LDS bytes | First rejected instruction |
|---|---|---|---|---:|---|---|---:|---|
| `0ucxltrU1KRS` | fp4xf8->bf16/f32 | TT | 16x512 | 128 | 16x16x1 | 1x8 | 67,072 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrU4dzs` | fp4xf8->bf16/f32 | TT | 80x256 | 128 | 16x16x1 | 5x4 | 39,936 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUCeIH` | fp4xf8->bf16/f32 | TT | 448x64 | 128 | 16x16x1 | 7x4 | 44,544 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUDXGc` | fp4xf8->bf16/f32 | TT | 96x256 | 128 | 16x16x1 | 6x4 | 40,960 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUG3hD` | fp4xf8->bf16/f32 | TT | 16x1024 | 128 | 16x16x1 | 1x8 | 132,608 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUWOnu` | fp4xf8->bf16/f32 | TT | 112x128 | 256 | 16x16x1 | 7x2 | 116,736 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUZbVK` | fp4xf8->bf16/f32 | TT | 256x256 | 128 | 16x16x1 | 16x4 | 115,712 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUe0Fx` | fp4xf8->bf16/f32 | TT | 64x256 | 256 | 16x16x1 | 2x4 | 151,552 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUee4k` | fp4xf8->bf16/f32 | TT | 512x32 | 256 | 16x16x1 | 8x2 | 152,576 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUfbNG` | fp4xf8->bf16/f32 | TT | 128x64 | 128 | 16x16x1 | 2x4 | 51,712 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUkuV9` | fp4xf8->bf16/f32 | TT | 256x64 | 128 | 16x16x1 | 4x4 | 59,904 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUqKSP` | fp4xf8->bf16/f32 | TT | 16x512 | 128 | 16x16x1 | 1x8 | 134,144 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxltrUt4nH` | fp4xf8->bf16/f32 | TT | 48x256 | 128 | 16x16x1 | 3x4 | 37,376 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc7uzLH` | fp4xf8->f16/f32 | TT | 512x128 | 128 | 16x16x1 | 8x8 | 116,736 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc88gB6` | fp4xf8->f16/f32 | TT | 64x128 | 384 | 16x16x1 | 2x4 | 129,536 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc89lbe` | fp4xf8->f16/f32 | TT | 128x256 | 128 | 16x16x1 | 2x8 | 108,544 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8FYhM` | fp4xf8->f16/f32 | TT | 64x256 | 128 | 16x16x1 | 4x4 | 37,888 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8G5YA` | fp4xf8->f16/f32 | TT | 64x128 | 128 | 16x16x1 | 1x4 | 54,784 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8GP7W` | fp4xf8->f16/f32 | TT | 16x512 | 128 | 16x16x1 | 1x8 | 67,072 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8HwOn` | fp4xf8->f16/f32 | TT | 32x256 | 128 | 16x16x1 | 2x4 | 35,840 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8W2M3` | fp4xf8->f16/f32 | TT | 256x128 | 256 | 16x16x1 | 4x4 | 137,216 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8WbTF` | fp4xf8->f16/f32 | TT | 112x128 | 128 | 16x16x1 | 7x2 | 58,624 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8Wtu1` | fp4xf8->f16/f32 | TT | 224x128 | 256 | 16x16x1 | 7x4 | 139,264 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8bzan` | fp4xf8->f16/f32 | TT | 16x256 | 128 | 16x16x1 | 1x4 | 34,816 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8eHmq` | fp4xf8->f16/f32 | TT | 64x64 | 256 | 16x16x1 | 1x4 | 60,416 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8s7RD` | fp4xf8->f16/f32 | TT | 64x64 | 128 | 16x16x1 | 1x4 | 30,208 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8uoSq` | fp4xf8->f16/f32 | TT | 144x128 | 256 | 16x16x1 | 9x2 | 121,856 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrdc8ys4G` | fp4xf8->f16/f32 | TT | 224x128 | 128 | 16x16x1 | 7x4 | 34,816 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUBIR0O` | fp4xf8->f32/f32 | TT | 128x64 | 256 | 16x16x1 | 2x4 | 101,376 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUBKmis` | fp4xf8->f32/f32 | TT | 64x512 | 128 | 16x16x1 | 2x8 | 141,312 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUBm21Z` | fp4xf8->f32/f32 | TT | 256x128 | 256 | 16x16x1 | 4x4 | 137,216 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUCAn3M` | fp4xf8->f32/f32 | TT | 16x256 | 256 | 16x16x1 | 1x4 | 138,240 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUCCQx6` | fp4xf8->f32/f32 | TT | 256x64 | 256 | 16x16x1 | 4x4 | 117,760 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUCHSjk` | fp4xf8->f32/f32 | TT | 144x128 | 256 | 16x16x1 | 9x2 | 121,856 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUCSY0P` | fp4xf8->f32/f32 | TT | 384x64 | 128 | 16x16x1 | 6x4 | 39,424 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |
| `0ucxrjUCZ6r7` | fp4xf8->f32/f32 | TT | 64x128 | 192 | 16x16x1 | 4x2 | 64,384 | `v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0],...` |

## A store of a register pair that is not 64 bit aligned

12 kernels in 6 libraries. The assembler reports `vgpr tuples must be 64 bit aligned`. The generated
code holds `buffer_store_dwordx2` with the register pair `v[5:6]`. The assembler requires that such
a pair is 64 bit aligned. All of these kernels have fp32 inputs with bf16 math.

| SolutionUID | Data type combination | Case | Macro tile | DepthU | MatrixInstruction | Wave tile | LDS bytes | First rejected instruction |
|---|---|---|---|---:|---|---|---:|---|
| `0ucxrurLtLa0` | bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | NN | 64x16 | 192 | 16x16x1 | 2x1 | 65,536 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrtTfokbV` | bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 64x96 | 96 | 16x16x1 | 2x3 | 64,640 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrtTfyfuY` | bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 128x48 | 64 | 16x16x1 | 2x3 | 56,064 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrtTg9Xfs` | bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 128x32 | 96 | 16x16x1 | 2x1 | 64,640 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrtTgTtHN` | bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 128x128 | 128 | 32x32x1 | 2x2 | 131,072 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxs2RCkmPD` | bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | TN | 64x32 | 192 | 16x16x1 | 2x2 | 103,936 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrzVwYSlb` | bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | NN | 64x16 | 192 | 16x16x1 | 2x1 | 65,536 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrvpllyHg` | bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 128x128 | 128 | 32x32x1 | 2x2 | 131,072 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrvpluXEu` | bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 64x96 | 96 | 16x16x1 | 2x3 | 64,640 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrvpmdORd` | bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 128x48 | 64 | 16x16x1 | 2x3 | 56,064 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxrvpnIhr0` | bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | NT | 128x32 | 96 | 16x16x1 | 2x1 | 64,640 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |
| `0ucxs0Iw7sZi` | bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | TN | 64x32 | 192 | 16x16x1 | 2x2 | 103,936 | `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], ...` |

## A compare with a literal operand

2 kernels in 2 libraries. The assembler reports `literal operands are not supported`. The generated
code holds `v_cmp_eq_u32 vcc, v15, 0x41`. The assembler takes no literal operand there.

| SolutionUID | Data type combination | Case | Macro tile | DepthU | MatrixInstruction | Wave tile | LDS bytes | First rejected instruction |
|---|---|---|---|---:|---|---|---:|---|
| `0ucxpoyh8KDh` | b8->f8/f32 | NT | 32x1280 | 32 | 32x32x1 | 1x5 | 107,520 | `v_cmp_eq_u32 vcc, v15, 0x41` |
| `0ucxpg44NWFm` | f8->b8/f32 | NT | 32x1280 | 32 | 32x32x1 | 1x5 | 107,520 | `v_cmp_eq_u32 vcc, v15, 0x41` |

## Related pages

- [TensileLite known issues found by the gfx950 evaluation](case-study-gfx950-known-issues.md) has the
  kernels that return a wrong result or fault, and the summary of the kernels on this page.
- [Case study of zero-shot libraries for gfx950](case-study-gfx950.md) says what was built and what
  was published.
- [The search for the gfx950 libraries](case-study-gfx950-search.md) describes how the kernels were
  selected.
