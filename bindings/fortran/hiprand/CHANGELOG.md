# Changelog for the hipRAND Fortran binding

## Unreleased

### Added

* Generated Fortran bindings, as a single `hiprand` module: `use hiprand`, link
  `hip::hiprand_fortran`. Controlled by `BUILD_FORTRAN_BINDINGS` (`ON` on Linux, `OFF` on
  Windows), `BUILD_FORTRAN_CLIENTS` and
  `FORTRAN_ARRAY_INTERFACES` (`assumed-shape` by default; `none` or `assumed-rank`). Found with
  `find_package(hiprand-fortran)`; the archive and the `.mod` files install per compiler, under
  `<libdir>/fortran/<compiler>` and `<includedir>/fortran/<compiler>`.
  The archive has one section per procedure: link with `-Wl,--gc-sections` to keep only the wrappers
  you call.
  The package sets `hiprand_Fortran_LIBRARIES`, the target to link (`hip::hiprand_fortran`), and
  `hiprand_Fortran_INCLUDE_DIRS`, the directory of its `.mod` files.
  `hiprand_Fortran_FOUND` replaces the `hiprand_FORTRAN_FOUND` of the previous `hiprand-fortran`
  package, following CMake's `<Package>_Fortran_` spelling (as in FindMPI and FindHDF5).
