# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# rocke_require_dvc_data(<file>...)
#
# Selector models and tuned tables live in DVC rather than git: git carries a
# pointer, <file>.dvc, and `dvc pull` fetches the file beside it. The engine
# embeds or generates code from some of them, so configuration stops here, with
# the command that fetches a missing file, rather than failing later in a
# custom command or building an engine without its data.
function(rocke_require_dvc_data)
  foreach(_file IN LISTS ARGN)
    if(NOT EXISTS "${_file}")
      message(FATAL_ERROR
              "${_file} is not here. It is DVC-tracked data (pointer ${_file}.dvc); "
              "fetch it with `dvc pull ${_file}.dvc` and configure again.")
    endif()
  endforeach()
endfunction()
