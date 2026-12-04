###############################################################################
#
# MIT License
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

# The rest of the suite selects ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS=0.
# Build these targets with the selector unset, as applications see rocWMMA by
# default. Support objects shared by these targets are keyed on the directory
# definitions, so they are also built in the default mode.
get_directory_property(_trait_default_defs COMPILE_DEFINITIONS)
list(REMOVE_ITEM _trait_default_defs ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS=0)
set_directory_properties(PROPERTIES COMPILE_DEFINITIONS "${_trait_default_defs}")

# Apply this before creating targets so the shared support objects receive it too.
# Intentional legacy queries suppress the diagnostic locally in the test sources.
add_compile_options(-Werror=deprecated-declarations)

# Probe independently of rocWMMA's default-selection logic. Compile without
# linking an executable, and distinguish a broken probe environment from an STL
# that rejects specialization. Keep the try-compile setting local to this probe.
include(CheckCXXSourceCompiles)
function(rocwmma_check_legacy_std_traits)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  check_cxx_source_compiles([=[
#include <type_traits>
static_assert(std::is_signed<float>::value, "standard traits are available");
]=] ROCWMMA_STL_TRAIT_PROBE_COMPILES)
  if(NOT ROCWMMA_STL_TRAIT_PROBE_COMPILES)
    message(FATAL_ERROR "Cannot compile the standard type-trait probe; see the CMake configure log")
  endif()

  check_cxx_source_compiles([=[
#include <type_traits>
#if defined(__clang__)
#if __has_warning("-Winvalid-specialization")
// Do not let an application workaround such as -Wno-invalid-specialization
// change the expected default: rocWMMA still disables legacy traits on this STL.
#pragma clang diagnostic error "-Winvalid-specialization"
#endif
#endif
struct rocwmma_trait_probe {};
namespace std {
template <> struct is_arithmetic<rocwmma_trait_probe> : true_type {};
template <> struct is_floating_point<rocwmma_trait_probe> : true_type {};
template <> struct is_signed<rocwmma_trait_probe> : true_type {};
}
]=] ROCWMMA_STL_ACCEPTS_LEGACY_STD_TRAITS)
  if(ROCWMMA_STL_ACCEPTS_LEGACY_STD_TRAITS)
    set(_expected_legacy_default 1 PARENT_SCOPE)
  else()
    set(_expected_legacy_default 0 PARENT_SCOPE)
  endif()
endfunction()
rocwmma_check_legacy_std_traits()

set(ROCWMMA_TEST_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
                              ${CMAKE_CURRENT_SOURCE_DIR}/../fill_fragment_test
                              ${ROCWMMA_TEST_INCLUDE_DIRS})

# Host-side trait answers. float8.cpp mocks part of the configuration before
# including float8.hpp, so these sources stay in their own executable. Use the
# Google Test main so these host tests run without device discovery, including
# when the installed smoke/regression entries pass --emulation.
add_rocwmma_unit_test(float_test_default_mode
                      ${CMAKE_CURRENT_SOURCE_DIR}/../float_test/test/float8.cpp
                      ${CMAKE_CURRENT_SOURCE_DIR}/../float_test/test/xf32.cpp)
target_link_libraries(float_test_default_mode GTest::gtest_main)

# Exercise the public header and a regular device test in the shipped mode.
# Fill-fragment tests belong to the standard tier. Include real smoke/regression
# cases so the corresponding installed entries do not run empty GTest filters.
set(_fill_fragment_dir ${CMAKE_CURRENT_SOURCE_DIR}/../fill_fragment_test/test)
add_rocwmma_unit_test(trait_default_mode_test ${UnitCommonSources}
                      ${CMAKE_CURRENT_SOURCE_DIR}/test/trait_default_mode.cpp
                      ${_fill_fragment_dir}/fill_fragment_a_32.cpp
                      ${_fill_fragment_dir}/emulation/smoketest-fill_fragment_b_32.cpp
                      ${_fill_fragment_dir}/emulation/regressiontest-fill_fragment_a_32.cpp)
target_compile_definitions(trait_default_mode_test PRIVATE
                           ROCWMMA_EXPECTED_LEGACY_STD_TRAIT_SPECIALIZATIONS=${_expected_legacy_default})
