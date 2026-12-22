# Third-Party Licenses

The ASM SDPA engine in hip-kernel-provider ships kernels and uses code from the
following third-party project.

---

## AITER

- **Version:** see [`aiter_pins.json`](https://github.com/ROCm/rocm-libraries/blob/develop/dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/asm/asm_kernels/aiter_pins.json) and the `SOURCE.md` in each
  per-architecture directory of [`asm_kernels/`](https://github.com/ROCm/rocm-libraries/tree/develop/dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/asm/asm_kernels)
- **License:** MIT
- **Project:** https://github.com/ROCm/aiter
- **Use:** The prebuilt fmha_v3 forward and backward code objects (`.co`) under this
  directory are copied byte for byte from AITER and packed into the installed `.kpack`
  archives. The CSV tables hold AITER's rows, filtered to the supported kernels and with
  comments removed. `codegen.py` is derived from AITER's `hsa/codegen.py`. The engine's
  host code is ported from AITER's `mha_fwd.cu`, `mha_fwd.h`, `mha_bwd.cu`,
  `mha_bwd.h`, `aiter_hip_common.h` and `aiter/ops/mha.py`.

AITER's `LICENSE` file:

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
