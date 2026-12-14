# Third-Party Licenses

The SHA-256 implementation in hip-kernel-provider derives from the following
third-party project.

---

## LekKit SHA-256

- **Version:** commit `c6cf8e509a713ef28c0b1b2f12578735b6402323`
- **License:** MIT
- **Project:** https://github.com/LekKit/sha256
- **Use:** `src/utilities/sha256.{hpp,cpp}` derive from it and are compiled into the
  provider library to verify kernel code-object digests.

LekKit's `LICENSE` file:

```
MIT License

Copyright (c) 2020 LekKit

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

The FlyDSL kernels and the ASM SDPA kernels carry their own notices:
[`flydsl/THIRD_PARTY_LICENSES.md`](flydsl/THIRD_PARTY_LICENSES.md) and
[`asm_sdpa/THIRD_PARTY_LICENSES.md`](https://github.com/ROCm/rocm-libraries/blob/develop/dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/asm/asm_kernels/THIRD_PARTY_LICENSES.md).
