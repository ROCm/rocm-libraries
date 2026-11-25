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

# The legacy specializations should be on by default exactly when this
# toolchain's standard library accepts them.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles([=[
#include <type_traits>
struct rocwmma_trait_probe {};
namespace std { template <> struct is_signed<rocwmma_trait_probe> : true_type {}; }
int main() { return 0; }
]=] ROCWMMA_STL_ACCEPTS_STD_TRAIT_SPECIALIZATIONS)
if(ROCWMMA_STL_ACCEPTS_STD_TRAIT_SPECIALIZATIONS)
  set(_expected_legacy_default 1)
else()
  set(_expected_legacy_default 0)
endif()

set(ROCWMMA_TEST_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
                              ${CMAKE_CURRENT_SOURCE_DIR}/../contamination_test
                              ${ROCWMMA_TEST_INCLUDE_DIRS})

# Host-side trait answers. float8.cpp mocks part of the configuration before
# including float8.hpp, so these sources stay in their own executable.
add_rocwmma_unit_test(float_test_default_mode ${UnitCommonSources}
                      ${CMAKE_CURRENT_SOURCE_DIR}/../float_test/test/float8.cpp
                      ${CMAKE_CURRENT_SOURCE_DIR}/../float_test/test/xf32.cpp)

# Expected default, and device code for the affected types.
set(_contamination_dir ${CMAKE_CURRENT_SOURCE_DIR}/../contamination_test/test)
add_rocwmma_unit_test(trait_default_mode_test ${UnitCommonSources}
                      ${CMAKE_CURRENT_SOURCE_DIR}/test/trait_default_mode.cpp
                      ${_contamination_dir}/load_contamination_a_32_f8.cpp
                      ${_contamination_dir}/load_contamination_a_32_bf8.cpp
                      ${_contamination_dir}/load_contamination_a_32_f8_fnuz.cpp
                      ${_contamination_dir}/load_contamination_a_32_bf8_fnuz.cpp
                      ${_contamination_dir}/load_contamination_a_32_xf32.cpp)
target_compile_definitions(trait_default_mode_test PRIVATE
                           ROCWMMA_EXPECTED_LEGACY_STD_TRAIT_SPECIALIZATIONS=${_expected_legacy_default})

# Library headers must not use the deprecated specializations themselves.
foreach(_target float_test_default_mode trait_default_mode_test)
  target_compile_options(${_target} PRIVATE -Werror=deprecated-declarations)
endforeach()
