# Changelog for the rocSPARSE Fortran binding

## Unreleased

### Added

* Fortran binding for rocSPARSE in the `rocsparse` module. Use `use rocsparse` and link
  `roc::rocsparse_fortran`.
* `BUILD_FORTRAN_BINDINGS` builds the binding. It is `ON` on Linux and `OFF` on Windows.
* `BUILD_FORTRAN_CLIENTS` builds the tests in `test/`.
* `FORTRAN_ARRAY_INTERFACES` selects the array overloads. It is `assumed-shape` by default and
  can be `none` or `assumed-rank`.
* `find_package(rocsparse-fortran)` finds the binding. The package sets
  `rocsparse_Fortran_LIBRARIES` to the target to link and `rocsparse_Fortran_INCLUDE_DIRS` to the
  directory of the `.mod` files.
* The archive installs under `<libdir>/fortran/<compiler>` and the `.mod` files under
  `<includedir>/fortran/<compiler>`.
* The module binds `rocsparse_int` as `integer(c_int)` and matches a rocSPARSE built without
  `BUILD_ROCSPARSE_ILP64`. An installed rocSPARSE does not record that option. Configure the
  binding with `-DROCSPARSE_ILP64=ON` against an ILP64 build and nothing Fortran is built.
* The archive has one section per procedure. Link with `-Wl,--gc-sections` to keep only the
  wrappers you call.
