# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Selector models and tuned tables live in DVC rather than git: git carries a
# pointer, <file>.dvc, and `dvc pull` fetches the file beside it. The engine
# embeds or generates code from some of them.
#
# ROCKE_REQUIRE_DVC_DATA (default: HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS when
# rocKE builds inside the provider, else OFF) decides what a missing file does:
# ON stops configuration with the command that fetches it; OFF warns, and the
# caller builds without what needs the file, as the provider does with a
# descriptor that was not pulled. The Python GEMM dispatcher follows the
# environment variable of the same name (dispatch/gemm/selector.py).
if(DEFINED HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS AND HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS)
  set(_rocke_require_dvc_data_default ON)
else()
  set(_rocke_require_dvc_data_default OFF)
endif()
option(ROCKE_REQUIRE_DVC_DATA
       "Fail configure, instead of warning, when DVC-tracked rocKE data is not pulled (the Python GEMM dispatcher reads the env var ROCKE_REQUIRE_DVC_DATA the same way)"
       ${_rocke_require_dvc_data_default})
unset(_rocke_require_dvc_data_default)

# rocke_require_dvc_data(<file>...)
#
# Stops configuration when a file is missing, whatever ROCKE_REQUIRE_DVC_DATA
# says: for data the engine cannot build without.
function(rocke_require_dvc_data)
  foreach(_file IN LISTS ARGN)
    if(NOT EXISTS "${_file}")
      message(FATAL_ERROR
              "${_file} is not here. It is DVC-tracked data (pointer ${_file}.dvc); "
              "fetch it with `dvc pull ${_file}.dvc` and configure again.")
    endif()
  endforeach()
endfunction()

# rocke_check_dvc_data(<out_var> <what> <file>...)
#
# Sets <out_var> to TRUE when every file is here. A missing file stops
# configuration under ROCKE_REQUIRE_DVC_DATA; otherwise it is a warning that
# names <what> the build leaves out, and <out_var> is FALSE.
function(rocke_check_dvc_data out_var what)
  set(_have TRUE)
  foreach(_file IN LISTS ARGN)
    if(NOT EXISTS "${_file}")
      set(_have FALSE)
      if(ROCKE_REQUIRE_DVC_DATA)
        message(FATAL_ERROR
                "${_file} is not here. It is DVC-tracked data (pointer ${_file}.dvc); "
                "fetch it with `dvc pull ${_file}.dvc` and configure again "
                "(ROCKE_REQUIRE_DVC_DATA is ON).")
      endif()
      message(WARNING
              "${_file} is not here. It is DVC-tracked data (pointer ${_file}.dvc); "
              "fetch it with `dvc pull ${_file}.dvc`. This build leaves out ${what}. "
              "Set ROCKE_REQUIRE_DVC_DATA=ON to make this an error.")
    endif()
  endforeach()
  set(${out_var} ${_have} PARENT_SCOPE)
endfunction()
