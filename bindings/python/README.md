# ROCm Python bindings

Each directory is an independently buildable Python package using installed
ROCm libraries. Native components build without these packages.

See [RFC0019: Custom Python Bindings Layering](https://github.com/ROCm/TheRock/blob/main/docs/rfcs/RFC0019-Custom-Python-Bindings-Layering.md)
for build, loading, validation, and release requirements.

- [hipdnn-frontend](hipdnn-frontend): Python bindings for the hipDNN frontend library.
- [rocm-origami](rocm-origami): Origami analytical GEMM selection bindings.
