# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
#
# rocke project umbrella:
#   - platform/ : the authoring SDK + engine (former rocKE/).
#   - library/  : the kernel library. Its Python (kernels/builders/dispatch/
#     benchmarks) is editable-installed and wheeled by the rocke-pyenv /
#     rocke-wheels blocks below. Its C++ mirrors (library/cpp:
#     librocke_library.a, exported as ckc::rocke_library, and the
#     rocke_library_engine pybind module) are added by platform/CMakeLists.txt
#     after rocke_core. library/ is not added as a subdirectory here.
#
# NOTE: add_subdirectory(platform) is deferred to after the ROCKE_BUILD_PYENV /
# ROCKE_WHEEL_DIR / ROCKE_WHEEL_VERSION declarations below so that
# platform/CMakeLists.txt sees those variables when it registers the wheel
# install() rules.

# ---------------------------------------------------------------------------
# rocke-pyenv: build-time editable Python environment.
#
# The platform `rocke` package and the library packages (kernels/builders/
# dispatch) live under two separate source roots. Rather than scatter sys.path
# surgery across every script/test, we editable-install BOTH into a build-local
# venv. Editable installs point at live source, so code edits need no reinstall;
# the install only re-runs when a pyproject.toml changes (gated by the stamp).
# Build-time Python codegen should use ${ROCKE_PYENV_PYTHON} and depend on the
# stamp. See rocke/BUILDING.md.
# ---------------------------------------------------------------------------
option(ROCKE_BUILD_PYENV "Create the build-local editable rocke Python env" ON)
if(ROCKE_BUILD_PYENV)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    set(ROCKE_PYENV_DIR "${CMAKE_BINARY_DIR}/rocke-pyenv")
    set(ROCKE_PYENV_STAMP "${CMAKE_BINARY_DIR}/rocke-pyenv.stamp")
    if(WIN32)
        # The venv mirrors the invoking interpreter's filename (python.exe or
        # python3.exe depending on the installation).  Derive it from
        # Python3_EXECUTABLE so the path always matches what venv actually creates.
        cmake_path(GET Python3_EXECUTABLE FILENAME _rocke_py_name)
        set(_rocke_pyenv_python "${ROCKE_PYENV_DIR}/Scripts/${_rocke_py_name}")
    else()
        set(_rocke_pyenv_python "${ROCKE_PYENV_DIR}/bin/python")
    endif()
    set(ROCKE_PYENV_PYTHON "${_rocke_pyenv_python}"
        CACHE FILEPATH "Interpreter for the rocke editable Python env")

    # cmake/make_pyenv.py creates the venv and owns the Python build tooling it
    # needs: it checks, with the venv's own interpreter, that setuptools can make
    # editable installs and build wheels without pip's isolated build
    # environment. The venv gets --system-site-packages so it reuses the
    # interpreter's packages (the system ROCm torch is never reinstalled); when
    # Python3_EXECUTABLE is itself a virtualenv, the script also adds that
    # virtualenv's site directories, which --system-site-packages alone skips.
    #
    # Hermetic mode. When rocKE is built as part of the hip-kernel-provider
    # (ROCKE_INSTALL_PROVIDER_CTEST_SUBDIR is set by the provider), the build
    # must not need a package index: release builds run offline and the Python
    # tooling comes from the interpreter's environment. So the script downloads
    # nothing and gives the venv no pip of its own (--offline), pip resolves no
    # dependencies (NumPy etc. are runtime dependencies that the editable install
    # does not need to build) and builds without its isolated build environment,
    # which would download setuptools.
    # The same check runs here at configure time, against Python3_EXECUTABLE, so
    # a missing tool fails before the build starts. Standalone builds upgrade
    # pip, setuptools and wheel in the venv instead.
    set(_rocke_make_pyenv "${CMAKE_CURRENT_SOURCE_DIR}/cmake/make_pyenv.py")
    if(ROCKE_INSTALL_PROVIDER_CTEST_SUBDIR)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" "${_rocke_make_pyenv}" --check
            RESULT_VARIABLE _rocke_build_tools_rc
            ERROR_VARIABLE _rocke_build_tools_error
            OUTPUT_QUIET)
        if(NOT _rocke_build_tools_rc EQUAL 0)
            message(FATAL_ERROR
                "cmake/make_pyenv.py --check failed for ${Python3_EXECUTABLE} "
                "(exit ${_rocke_build_tools_rc}):\n${_rocke_build_tools_error}")
        endif()
        set(_rocke_make_pyenv_flags --offline)
        set(_rocke_pyenv_platform_flags --no-deps --no-build-isolation)
        set(_rocke_pyenv_isolation_flags --no-build-isolation)
    else()
        set(_rocke_make_pyenv_flags "")
        set(_rocke_pyenv_platform_flags "")
        set(_rocke_pyenv_isolation_flags "")
    endif()

    add_custom_command(
        OUTPUT "${ROCKE_PYENV_STAMP}"
        COMMAND "${Python3_EXECUTABLE}" "${_rocke_make_pyenv}" ${_rocke_make_pyenv_flags}
                "${ROCKE_PYENV_DIR}"
        # editable_mode=compat writes a .pth pointing at the source root, so even
        # newly added modules are importable without reinstalling.
        COMMAND "${ROCKE_PYENV_PYTHON}" -m pip install -q ${_rocke_pyenv_platform_flags}
                --config-settings editable_mode=compat
                -e "${CMAKE_CURRENT_SOURCE_DIR}/platform"
        COMMAND "${ROCKE_PYENV_PYTHON}" -m pip install -q --no-deps ${_rocke_pyenv_isolation_flags}
                --config-settings editable_mode=compat
                -e "${CMAKE_CURRENT_SOURCE_DIR}/library"
        COMMAND "${CMAKE_COMMAND}" -E touch "${ROCKE_PYENV_STAMP}"
        DEPENDS "${_rocke_make_pyenv}"
                "${CMAKE_CURRENT_SOURCE_DIR}/platform/pyproject.toml"
                "${CMAKE_CURRENT_SOURCE_DIR}/library/pyproject.toml"
        COMMENT "rocke-pyenv: editable-installing platform + library"
        VERBATIM)

    add_custom_target(rocke-pyenv ALL
        DEPENDS "${ROCKE_PYENV_STAMP}"
        COMMENT "rocke-pyenv: build-time editable Python environment")

    # -----------------------------------------------------------------------
    # rocke wheels: build pure-Python wheels for the platform and library
    # packages so they can be shipped in the test artifact and pip-installed
    # in CI instead of relying on raw directory copies + PYTHONPATH hacks.
    # -----------------------------------------------------------------------
    set(ROCKE_WHEEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/wheels"
        CACHE PATH "Output directory for rocke Python wheels")
    set(ROCKE_WHEEL_VERSION "0.1.0" CACHE STRING "rocke Python wheel version")

    # Each wheel depends on ITS OWN Python sources, not just its pyproject.toml.
    # Without these globs a kernel edit never rebuilds the wheel, so the whole
    # downstream staleness chain (wheel -> content digest -> venv reinstall ->
    # repack) is inert in exactly the case it exists for: someone editing a
    # kernel. There are two wheels and they need separate globs -- the kernel
    # bodies live under library/, so wiring only the platform wheel would leave
    # the real case broken. The platform glob takes the package's JSON data too:
    # the arch-domain columns ship in that wheel and drive the lowerer, so
    # regenerating one has to rebuild it like any source edit.
    file(GLOB_RECURSE _rocke_platform_sources CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/platform/python/*.py"
         "${CMAKE_CURRENT_SOURCE_DIR}/platform/python/*.json")
    file(GLOB_RECURSE _rocke_library_sources CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/library/*.py")

    # SOURCE_DATE_EPOCH makes the wheels byte-reproducible. Without it, two
    # builds of identical sources produce wheels with different sha256s (zip
    # entry timestamps come from file mtimes), which was measured here: two
    # back-to-back `pip wheel` runs over an unmodified tree differed. That
    # would make the content-digest staleness chain fire on every mtime bump --
    # a git checkout, a touch, a fresh clone -- and force a full recompile of
    # every kernel for every arch, which is exactly the churn the digest exists
    # to prevent. Pinned to a fixed epoch rather than the commit date so the
    # value does not itself become a rebuild trigger.
    set(_rocke_wheel_env "${CMAKE_COMMAND}" -E env "SOURCE_DATE_EPOCH=1700000000")

    set(_rocke_library_wheel_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_library_wheel.py")
    set(_rocke_platform_wheel "${ROCKE_WHEEL_DIR}/rocke-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")
    add_custom_command(
        OUTPUT "${_rocke_platform_wheel}"
        # Built from a temporary copy of just what the wheel ships (pyproject.toml,
        # README.md, python/) so that setuptools' build/ and *.egg-info never
        # land in the source tree. See cmake/build_library_wheel.py.
        COMMAND ${_rocke_wheel_env}
                "${ROCKE_PYENV_PYTHON}" "${_rocke_library_wheel_script}"
                "${CMAKE_CURRENT_SOURCE_DIR}/platform" "${ROCKE_WHEEL_DIR}"
                pyproject.toml README.md python
        DEPENDS "${ROCKE_PYENV_STAMP}"
                "${_rocke_library_wheel_script}"
                "${CMAKE_CURRENT_SOURCE_DIR}/platform/pyproject.toml"
                ${_rocke_platform_sources}
        COMMENT "Building rocke platform wheel"
        VERBATIM)

    # The library wheel is built from a copy of library/ in a temporary
    # directory, not in place: setuptools writes build/lib/**/*.py next to the
    # sources, which would match the glob above and force a CMake re-run on
    # the next build. (Filtering the list does not help: CONFIGURE_DEPENDS
    # re-checks the unfiltered glob.) See cmake/build_library_wheel.py.
    set(_rocke_library_wheel "${ROCKE_WHEEL_DIR}/rocke_library-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")
    add_custom_command(
        OUTPUT "${_rocke_library_wheel}"
        COMMAND ${_rocke_wheel_env}
                "${ROCKE_PYENV_PYTHON}" "${_rocke_library_wheel_script}"
                "${CMAKE_CURRENT_SOURCE_DIR}/library" "${ROCKE_WHEEL_DIR}"
        DEPENDS "${ROCKE_PYENV_STAMP}"
                "${_rocke_library_wheel_script}"
                "${CMAKE_CURRENT_SOURCE_DIR}/library/pyproject.toml"
                ${_rocke_library_sources}
        COMMENT "Building rocke-library wheel"
        VERBATIM)

    add_custom_target(rocke-wheels ALL
        DEPENDS "${_rocke_platform_wheel}" "${_rocke_library_wheel}"
        COMMENT "rocke-wheels: building platform + library Python wheels")
endif()

# External assets used by installed library tests belong to the embedding
# project, not the standalone platform. Missing assets retain the tests' skip
# behavior.
include(GNUInstallDirs)

if(ROCKE_INSTALL_PROVIDER_CTEST_SUBDIR)
    set(ROCKE_TEST_INSTALL_DIR
        "${CMAKE_INSTALL_BINDIR}/${ROCKE_INSTALL_PROVIDER_CTEST_SUBDIR}")
else()
    set(ROCKE_TEST_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")
endif()

if(DEFINED ROCM_LIBRARIES_ROOT)
    set(_rocke_asset_repository_root "${ROCM_LIBRARIES_ROOT}")
else()
    set(_rocke_asset_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
endif()
set(_rocke_sdpa_template
    "${_rocke_asset_repository_root}/projects/hipdnn/tools/IngestorGenerator/configs/templates/attention_sdpa_fwd.graph.json")
set(_rocke_sdpa_bundles
    "${_rocke_asset_repository_root}/dnn-providers/integration-tests/integration-test-bundles")
set(_rocke_sdpa_bwd_json_helper
    "${_rocke_asset_repository_root}/projects/hipdnn/flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/utilities/json/SdpaBackwardAttributes.hpp")
set(_rocke_pack_headers
    "${_rocke_asset_repository_root}/dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/packs")

set(_rocke_discover_test_assets ON)
if((DEFINED ROCKE_INSTALL_TESTS AND NOT ROCKE_INSTALL_TESTS)
   OR (DEFINED ROCKE_INSTALL_PYTHON_TESTS AND NOT ROCKE_INSTALL_PYTHON_TESTS))
    set(_rocke_discover_test_assets OFF)
endif()

set(_rocke_sdpa_files "")
set(_rocke_sdpa_stage_bwd OFF)
if(_rocke_discover_test_assets
   AND EXISTS "${_rocke_sdpa_template}"
   AND NOT IS_DIRECTORY "${_rocke_sdpa_template}"
   AND IS_DIRECTORY "${_rocke_sdpa_bundles}")
    # The backward bundles and the backward node's JSON helper are gated on the
    # helper alone, so a moved helper never turns off the forward assets. The
    # require flag below stays on, so the require-mode tests fail on the missing
    # helper instead of skipping.
    set(_rocke_sdpa_kinds "Fwd")
    if(EXISTS "${_rocke_sdpa_bwd_json_helper}"
       AND NOT IS_DIRECTORY "${_rocke_sdpa_bwd_json_helper}")
        set(_rocke_sdpa_stage_bwd ON)
        set(_rocke_sdpa_kinds "Fwd|Backward")
    else()
        message(WARNING
            "rocKE: hipDNN's SdpaBackward JSON helper is missing "
            "(${_rocke_sdpa_bwd_json_helper}); staging only the SdpaFwd assets. "
            "The attention tests that need it fail in require mode.")
    endif()
    file(GLOB_RECURSE _rocke_sdpa_files CONFIGURE_DEPENDS
         RELATIVE "${_rocke_sdpa_bundles}" "${_rocke_sdpa_bundles}/*.json")
    # Stage the whole SdpaFwd (and SdpaBackward) sets; hipdnn_assets.py owns
    # graph selection.
    list(FILTER _rocke_sdpa_files INCLUDE REGEX
         "^[^/]+/Sdpa(${_rocke_sdpa_kinds})[^/]*/.+\\.json$")
endif()
if(_rocke_sdpa_files)
    set(ROCKE_REQUIRE_INSTALLED_HIPDNN_SDPA_ASSETS ON)
endif()

set(_rocke_dense_geometry_header
    "${_rocke_pack_headers}/Gfx950AttentionDenseGeometry.hpp")
set(_rocke_unified_geometry_header
    "${_rocke_pack_headers}/Gfx950AttentionUnified3DGeometry.hpp")
# test_attention_tiled_3d_reduce_lds.py holds the provider's C++ mirror of the
# split-KV reduce's segment bound to the Python gate. When the headers are
# staged, rocke_library_attention_cpu_pytest fails, instead of skipping, if the
# installed copy is missing.
if(_rocke_discover_test_assets
   AND EXISTS "${_rocke_dense_geometry_header}"
   AND EXISTS "${_rocke_unified_geometry_header}")
    set(ROCKE_REQUIRE_INSTALLED_HKP_PACK_HEADERS ON)
endif()

add_subdirectory(platform)

if(ROCKE_INSTALL_TESTS AND ROCKE_INSTALL_PYTHON_TESTS)
    if(_rocke_sdpa_files)
        set(_rocke_sdpa_hipdnn_dest
            "${ROCKE_TEST_INSTALL_DIR}/tests/library/tests/sdpa/hipdnn")
        install(FILES "${_rocke_sdpa_template}"
                DESTINATION "${_rocke_sdpa_hipdnn_dest}")
        if(_rocke_sdpa_stage_bwd)
            install(FILES "${_rocke_sdpa_bwd_json_helper}"
                    DESTINATION "${_rocke_sdpa_hipdnn_dest}")
        endif()
        foreach(_rocke_sdpa_file IN LISTS _rocke_sdpa_files)
            cmake_path(GET _rocke_sdpa_file PARENT_PATH _rocke_sdpa_file_dir)
            install(FILES "${_rocke_sdpa_bundles}/${_rocke_sdpa_file}"
                    DESTINATION "${_rocke_sdpa_hipdnn_dest}/integration-test-bundles/${_rocke_sdpa_file_dir}")
        endforeach()
    endif()

    if(ROCKE_REQUIRE_INSTALLED_HKP_PACK_HEADERS)
        install(FILES "${_rocke_dense_geometry_header}"
                      "${_rocke_unified_geometry_header}"
                DESTINATION "${ROCKE_TEST_INSTALL_DIR}/tests/library/tests/hkp_packs")
    endif()
endif()
