# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

include_guard(GLOBAL)

# Set '_variable' to '_value', remembering the previous content on a stack so
# nested overrides can be undone with 'restore_variable'.
#
# Example:
#   # Set 'FOO' temporarily to '123'.
#   override_variable(FOO 123)
#   # Use 'FOO'.
#   do_thing(FOO)
#   # Set 'FOO' back, or unset it if it was unset before.
#   restore_variable(FOO)
macro(override_variable _variable _value)
  if(DEFINED ${_variable})
    # Escape semicolons: list(APPEND) would otherwise split a list value into
    # several stack entries and restore_variable could not pop it back.
    string(REPLACE ";" "\\;" _old_value "${${_variable}}")
    list(APPEND OLD_${_variable} "${_old_value}")
  else()
    list(APPEND OLD_${_variable} "__primlibs_undefined__")
  endif()
  set(${_variable} ${_value})
endmacro()

# Undo the most recent override_variable of '_variable'. If it was unset when
# overridden, it is unset again.
macro(restore_variable _variable)
  list(POP_BACK OLD_${_variable} _value)
  if("${_value}" STREQUAL "__primlibs_undefined__")
    unset(${_variable})
  else()
    string(REPLACE "\\;" ";" _value "${_value}")
    set(${_variable} "${_value}")
  endif()
endmacro()

# Filters out unused C++ flags from a variable into a out variable. This is
# used to ignore warnings when building depedencies.
function(filter_cxx_flags_for_deps _flags_variable _out_variable)
  separate_arguments(_cxx_flags_list NATIVE_COMMAND ${${_flags_variable}})
  list(
    REMOVE_ITEM
    _cxx_flags_list /WX -Werror -Werror=pedantic -pedantic-errors
  )
  if(MSVC)
    # Remove MSVC warning flags
    list(FILTER _cxx_flags_list EXCLUDE REGEX "^/[Ww]([0-4]?)(all)?$")
    list(APPEND _cxx_flags_list /w)
  else()
    # Remove GCC/LLVM flags
    list(FILTER _cxx_flags_list EXCLUDE REGEX "^-W(all|extra|everything)$")
    list(APPEND _cxx_flags_list -w)
  endif()
  list(JOIN _cxx_flags_list " " ${_out_variable})
  set(${_out_variable} ${${_out_variable}} PARENT_SCOPE)
endfunction()

# Finds the Git executable that supports sparse checkout. Exposes 'GIT_PATH'
# and 'GIT_VERSION'.
function(find_git)
  set(REQUIRED_MIN_GIT_VERSION "2.25")
  message(STATUS "Looking for Git (>=${REQUIRED_MIN_GIT_VERSION}) ...")
  if (NOT GIT_PATH)
    find_program(system_git git PATHS /usr/bin NO_DEFAULT_PATH)
    if(NOT (${system_git} STREQUAL "system_git-NOTFOUND"))
      # We found a system installed Git.
      set(
        GIT_PATH ${system_git}
        CACHE INTERNAL "Path to the git executable"
      )
    else()
      # We found Git made available through CMake.
      find_package(Git QUIET)
      if(GIT_FOUND)
        set(
          GIT_PATH ${GIT_EXECUTABLE}
          CACHE INTERNAL "Path to the git executable"
        )
      else()
        # Everything failed, but we need Git!
        message(
          FATAL_ERROR
          "Could not locate Git to restore sparse checkout of monorepo."
        )
      endif()
    endif()

    if(NOT DEFINED GIT_VERSION)
      execute_process(
        COMMAND ${GIT_PATH} "--version" OUTPUT_VARIABLE git_version_output
      )
      string(
        REGEX MATCH "([0-9]+\\.[0-9]+\\.[0-9]+)" GIT_VERSION "${git_version_output}"
      )
      set(GIT_VERSION ${GIT_VERSION} PARENT_SCOPE)
      if (GIT_VERSION VERSION_LESS REQUIRED_MIN_GIT_VERSION)
        message(STATUS "Found git at: ${GIT_PATH}")
        message(
          FATAL_ERROR
          "Git version ${GIT_VERSION} is too old. "
          "Please upgrade to git >= 2.25"
        )
      endif()

      message(STATUS "Found git (${GIT_VERSION}) at: ${GIT_PATH}")
    endif()
  endif()
endfunction()
