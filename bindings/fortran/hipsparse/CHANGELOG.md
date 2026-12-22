# Changelog for the hipSPARSE Fortran binding

## Unreleased

### Added

* Fortran binding for hipSPARSE in the `hipsparse` module. Use `use hipsparse` and link
  `roc::hipsparse_fortran`.
* `BUILD_FORTRAN_BINDINGS` builds the binding. It is `ON` on Linux and `OFF` on Windows.
* `BUILD_FORTRAN_CLIENTS` builds the tests in `test/`.
* `FORTRAN_ARRAY_INTERFACES` selects the array overloads. It is `assumed-shape` by default and
  can be `none` or `assumed-rank`.
* `find_package(hipsparse-fortran)` finds the binding. The package sets
  `hipsparse_Fortran_LIBRARIES` to the target to link and `hipsparse_Fortran_INCLUDE_DIRS` to the
  directory of the `.mod` files.
* The archive installs under `<libdir>/fortran/<compiler>` and the `.mod` files under
  `<includedir>/fortran/<compiler>`.
* The scalars that follow the pointer mode are `type(c_ptr), value`. This applies to `alpha` and
  `beta` as well as `nnzTotalDevHostPtr` and the dot results. Pass `c_loc(x)`. One interface
  covers both pointer modes.
* The archive has one section per procedure. Link with `-Wl,--gc-sections` to keep only the
  wrappers you call.
