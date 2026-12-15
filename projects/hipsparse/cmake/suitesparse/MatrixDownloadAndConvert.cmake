# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Downloads the SuiteSparse matrices in TEST_MATRICES and converts them to the hipSPARSE .bin format
# with hipsparse_mtx2bin. Included by the suitesparse_<x>.cmake files, see README.

if(WIN32)
  find_program(HIPSPARSE_MTX2BIN hipsparse_mtx2bin PATHS build/Release)
else()
  find_program(HIPSPARSE_MTX2BIN hipsparse_mtx2bin PATHS build)
endif()

if(NOT HIPSPARSE_MTX2BIN)
  message(FATAL_ERROR "hipsparse_mtx2bin not found, build it first (see README).")
endif()

if(NOT CMAKE_MATRICES_DIR)
  set(CMAKE_MATRICES_DIR "./")
  message(WARNING "Unspecified CMAKE_MATRICES_DIR, the default value of CMAKE_MATRICES_DIR is set to './'")
endif()

# convert relative path to absolute
get_filename_component(CMAKE_MATRICES_DIR "${CMAKE_MATRICES_DIR}"
                       ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
file(MAKE_DIRECTORY "${CMAKE_MATRICES_DIR}")

foreach(m IN LISTS TEST_MATRICES)
  string(REPLACE "/" ";" sep_m "${m}")
  list(GET sep_m 1 mat)

  # Download and convert test matrices if not already converted
  if(NOT EXISTS "${CMAKE_MATRICES_DIR}/${mat}.bin")
    message("-- Downloading and extracting test matrix ${m}.tar.gz")
    file(DOWNLOAD "https://sparse.tamu.edu/MM/${m}.tar.gz" "${CMAKE_MATRICES_DIR}/${mat}.tar.gz"
         SHOW_PROGRESS INACTIVITY_TIMEOUT 20
         STATUS DL)

    list(GET DL 0 stat)
    list(GET DL 1 msg)

    if(NOT stat EQUAL 0)
      message("-- Download failed (${msg}), trying mirror ...")
      # Try again using ufl links
      file(DOWNLOAD "https://www.cise.ufl.edu/research/sparse/MM/${m}.tar.gz" "${CMAKE_MATRICES_DIR}/${mat}.tar.gz"
           SHOW_PROGRESS INACTIVITY_TIMEOUT 20
           STATUS DL)

      list(GET DL 0 stat)
      list(GET DL 1 msg)

      if(NOT stat EQUAL 0)
        file(REMOVE "${CMAKE_MATRICES_DIR}/${mat}.tar.gz")
        message(FATAL_ERROR "${msg}")
      endif()
    endif()

    execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xf "${mat}.tar.gz"
                    RESULT_VARIABLE STATUS
                    WORKING_DIRECTORY "${CMAKE_MATRICES_DIR}")
    if(STATUS AND NOT STATUS EQUAL 0)
      file(REMOVE_RECURSE "${CMAKE_MATRICES_DIR}/${mat}.tar.gz" "${CMAKE_MATRICES_DIR}/${mat}")
      message(FATAL_ERROR "uncompressing ${mat}.tar.gz failed, aborting.")
    endif()

    file(RENAME "${CMAKE_MATRICES_DIR}/${mat}/${mat}.mtx" "${CMAKE_MATRICES_DIR}/${mat}.mtx")

    # Write to a temporary name so that an interrupted conversion leaves no .bin that a rerun would skip
    execute_process(COMMAND "${HIPSPARSE_MTX2BIN}" "${mat}.mtx" "${mat}.bin.part"
                    RESULT_VARIABLE STATUS
                    WORKING_DIRECTORY "${CMAKE_MATRICES_DIR}")
    if(STATUS AND NOT STATUS EQUAL 0)
      file(REMOVE_RECURSE "${CMAKE_MATRICES_DIR}/${mat}.bin.part" "${CMAKE_MATRICES_DIR}/${mat}.tar.gz"
                          "${CMAKE_MATRICES_DIR}/${mat}" "${CMAKE_MATRICES_DIR}/${mat}.mtx")
      message(FATAL_ERROR "${HIPSPARSE_MTX2BIN} failed on ${mat}, aborting.")
    endif()

    file(RENAME "${CMAKE_MATRICES_DIR}/${mat}.bin.part" "${CMAKE_MATRICES_DIR}/${mat}.bin")
    message(STATUS "${mat} success.")

    file(REMOVE_RECURSE "${CMAKE_MATRICES_DIR}/${mat}.tar.gz" "${CMAKE_MATRICES_DIR}/${mat}"
                        "${CMAKE_MATRICES_DIR}/${mat}.mtx")
  endif()
endforeach()
