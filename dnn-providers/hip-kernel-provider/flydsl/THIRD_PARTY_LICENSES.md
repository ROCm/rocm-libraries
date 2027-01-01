# Third-Party Licenses

The FlyDSL kernels in hip-kernel-provider are compiled from source code vendored
from the following third-party projects.

---

## FlyDSL

- **Version:** commit `89ad52fbbb9e252396829a8a44b12e18b7acd970` (`v0.3.4.1-19-g89ad52f`)
- **License:** Apache-2.0
- **Project:** https://github.com/ROCm/FlyDSL
- **Use:** The kernel sources under `flydsl/kernels_src/kernels/` in `common/`, `norm/`
  and `attention_cdna/` are vendored from FlyDSL at that commit. The modified ones carry
  a provenance header naming the upstream, commit and path, and list their
  modifications there or in their directory's `README.md`: `norm/rmsnorm_kernel.py` and
  `norm/rmsnorm_bwd_kernel.py`, and the three `attention_cdna/` kernels, whose
  modifications `attention_cdna/README.md` lists. The rest match upstream up to `black`
  formatting. The FlyDSL code objects the provider ships
  (`src/engines/kernel_ingestor_engine/descriptors/FlyDSL/`, packed into the
  installed `.kpack` archives) are compiled from these sources and from the AITER and
  AOTriton ones below. Each vendored file carries its upstream SPDX identifier and
  copyright line.

FlyDSL's `LICENSE` file:

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   Copyright 2025 FlyDSL Project Contributors

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

The License it refers to:

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS
```

---

## AITER

- **Versions:** commits `8253efc4059516f492df597b80ce5311e9fda8bd` (RDNA source)
  and `88f8a553860199ee1194e6d92a5fb547417ab861` (gfx1250 prefill source)
- **License:** MIT (the repository and gfx1250 compute/managers); the RDNA
  source and gfx1250 `buffer_ops.py` carry Apache-2.0 FlyDSL contributor
  notices, covered by the License above
- **Project:** https://github.com/ROCm/aiter
- **Use:** `flydsl/kernels_src/kernels/attention_rdna/flash_attn_func_rdna.py` is
  vendored from AITER's `aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py`, with the
  modifications its header lists. `flash_attn_decode_rdna.py` beside it is written for
  this provider and reuses its operand layouts, masking and online softmax. The
  `hipkernel:flydsl_sdpa_rdna` and `hipkernel:flydsl_sdpa_rdna_decode` code objects are
  compiled from them.
- **gfx1250 use:** `attention_gfx1250_prefill/` derives its compute,
  buffer managers and utilities from
  [`aiter/ops/flydsl/kernels/fmha_gfx1250/`](https://github.com/ROCm/aiter/tree/88f8a553860199ee1194e6d92a5fb547417ab861/aiter/ops/flydsl/kernels/fmha_gfx1250).
  Its isolated `buffer_ops.py` comes from AITER's FlyDSL kernel helpers;
  `kernels_common.py` extracts the required pointer helpers from
  `kernels_common.py` and `tensor_shim.py`. Per-file headers record the source
  paths, immutable revision and local adaptations. No framework wrappers
  or paged gather shim are included.
- **gfx1250 general use:** `attention_gfx1250/flash_attn_func_gfx1250.py`
  derives from this provider's Apache-2.0 RDNA forward source at the first
  AITER revision above. Its header records that provider source's SHA256,
  the gfx1250 WMMA fragment authorities and the retained forward semantics.
- **gfx1250 backward use:** `attention_bwd_gfx1250/` derives its FP16/BF16
  and FP32 backward kernels from this provider's Apache-2.0 RDNA forward
  source at the first AITER revision above and the provider's gfx950/gfx1201
  backward schedules (following AOTriton's backward loop dataflow as
  referenced in per-file headers). Provider-authored helpers (`prep`,
  `dbias_reduce`, `tailzero`, `decode`, `c2_merge`) carry MIT or
  not-vendored notices in their headers.

```
Copyright © Advanced Micro Devices, Inc. All rights reserved.

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## AOTriton

- **Version:** commit b5e8cfb909e554c62081f56055b11d6ba3fd6bfa
- **License:** MIT (the repository); the vendored files carry their own Apache-2.0
  headers (FlyDSL Project Contributors), covered by the License above
- **Project:** https://github.com/ROCm/aotriton
- **Use:** The gfx12 attention kernel sources under
  `flydsl/kernels_src/kernels/attention_rdna4/` are vendored from AOTriton's
  `modules/flash/flyc/`, with the modifications that directory's `README.md` lists. The
  `hipkernel:flydsl_sdpa_aiw` code objects are compiled from them. Two modules there,
  `fmha_common_gfx1201.py` and `fmha_abi_gfx1201.py`, are also copied into
  `flydsl/kernels_src/kernels/attention_bwd_cdna/`, and `fmha_common_gfx1201.py` a third
  time into `attention_bwd_rdna/` (differences in those directories' `README.md`); the
  `hipkernel:flydsl_sdpa_bwd_*` code objects are compiled from the copies. The gfx950
  backward kernels `fmha_bwd_prep_gfx950.py`, `fmha_bwd_dkdv_gfx950.py`,
  `fmha_bwd_dq_gfx950.py` and `fmha_bwd_merged_gfx950.py` in `attention_bwd_cdna/` are
  ports of AOTriton's `bwd_preprocess`, `bwd_kernel_dk_dv`, `bwd_kernel_dq` and
  `bwd_kernel_fuse`. The gfx11 kernels in `attention_bwd_rdna/` follow AOTriton too: the
  dK/dV kernel and its tuning module its gfx1201 dK/dV kernel and tuning for the transposed loop, the dQ kernel and its
  tuning module its `bwd_kernel_dq`, and the fp32 dK/dV and dQ kernels and their tuning
  modules AOTriton's fp32 `bwd_kernel_dk_dv` and `bwd_kernel_dq`; each header says so.

```
Copyright (C) 2024-2025 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files
(the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
