# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
#
# Build-time hip UKD -> compile -> prune -> kpack packaging for the
# hip-kernel-provider. All functions are provider-internal and namespaced hkp_*.
# hkp = Hip Kernel-provider Packaging.

include_guard(GLOBAL)

# Captured at include time so it survives into functions: inside a function
# CMAKE_CURRENT_LIST_DIR reflects the invoking listfile, not this module.
set(HKP_PKG_DIR "${CMAKE_CURRENT_LIST_DIR}/..")
set(HKP_PYTHON_ROOT "${HKP_PKG_DIR}/python")
set(HKP_TOOL "${HKP_PKG_DIR}/tools/hkp_pack.py")
set(HKP_WHEEL_DIGEST_TOOL "${HKP_PKG_DIR}/tools/hkp_wheel_digest.py")
set(HKP_FIXTURES "${HKP_PKG_DIR}/tests/fixtures")

# The file every pack writes at the top of its output root to mark that root complete.
# One name for all of them: a caller installing a staged tree excludes it with a single
# pattern that never needs a clause per pack. Distinctive enough that the pattern cannot
# match a descriptor -- no authored or emitted file carries this name.
#
# Cached rather than plain, because this module is included from a subdirectory and the
# install() rules that must exclude the stamp are written by the parent, which a plain
# variable set here never reaches.
set(HKP_PACK_STAMP_NAME ".hkp-packed.stamp" CACHE INTERNAL
    "Name of the completion stamp each pack writes inside its output root")

# Descriptor families a build option switches on and off, as <folder>=<option>. A
# family lives in a top-level child folder of any source root; with its option OFF
# every root is packed with that folder excluded. A new family is one entry here.
set(HKP_DESCRIPTOR_FAMILIES
    "rocKE=HIPKERNELPROVIDER_ENABLE_ROCKE"
    "FlyDSL=HIPKERNELPROVIDER_ENABLE_FLYDSL")

include(KpackPython)

# ---------------------------------------------------------------------------
# hkp_resolve_kpack(<out_var> <python_exe>)
#   Resolve the rocm_kpack python dir, or hard-fail: this pipeline cannot pack
#   without it, so there is no skip path.
#
#   Also verifies <python_exe> can import it. Resolution only proves the
#   directory exists; the import still fails when the interpreter differs from
#   the one the tree's compiled msgpack/zstandard extensions were built for.
#   Probing here reports that at configure time instead of mid-build.
# ---------------------------------------------------------------------------
function(hkp_resolve_kpack out_var python_exe)
    kpack_resolve_python_dir(_python_dir)
    if("${_python_dir}" STREQUAL "")
        kpack_unset_reason(_reason)
        message(FATAL_ERROR "hkp: ${_reason}. rocm_kpack is required to pack "
            "descriptors; there is no skip path. HIPDNN_ENABLE_KERNEL_INGESTOR, which "
            "packs them, is ON by default: configure with "
            "-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF to build without it.")
    endif()
    kpack_check_python_deps("${python_exe}" "${_python_dir}" _missing)
    if(_missing)
        string(REPLACE ";" ", " _missing_csv "${_missing}")
        message(FATAL_ERROR
            "hkp: ${python_exe} cannot import ${_missing_csv} (rocm_kpack "
            "needs zstandard>=0.20.0 and msgpack). If the resolved tree was "
            "staged for a different Python, install the dependencies for this "
            "interpreter or point -DPython3_EXECUTABLE at the one they were "
            "built for, or configure with -DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF "
            "(ON by default) to build without descriptor packaging.")
    endif()
    set(${out_var} "${_python_dir}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_is_concrete_arch(<out_var> <arch>)
#   TRUE when <arch> (already stripped of any :feature suffix) is a concrete gfx target
#   name: a lowercase processor id (gfx942) optionally followed by lowercase
#   hyphen-separated words that name a distinct target (gfx1250-strict), and none of
#   those words is generic, all, dcgpu, dgpu or igpu (generic targets and TheRock family
#   names, which no device reports). Only the shape is checked.
# ---------------------------------------------------------------------------
function(hkp_is_concrete_arch out_var arch)
    if(arch MATCHES "^gfx[0-9a-f]+(-[a-z]+)*$"
       AND NOT arch MATCHES "-(generic|all|dcgpu|dgpu|igpu)(-|$)")
        set(${out_var} TRUE PARENT_SCOPE)
    else()
        set(${out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# hkp_selected_arches(<out_var> <out_source_var> <out_rejected_var>)
#   Normalize GPU_TARGETS (or AMDGPU_TARGETS) into a bare gfx arch list,
#   stripping feature suffixes (gfx942:xnack-) and dropping anything that is not
#   a concrete gfx target name.
#
#   A concrete name is one hkp_is_concrete_arch() accepts. Dropped:
#     - TheRock family names, recognised by any hyphen-separated word of
#       dcgpu, dgpu, igpu or all, so a variant such as gfx950-dcgpu-asan is
#       dropped with its family (gfx94X-dcgpu, gfx950-dcgpu, gfx906-dgpu,
#       gfx90c-igpu, gfx950-all);
#     - generic targets (gfx11-generic), which no device reports;
#     - anything else not of that shape (native, GFX942, gfx).
#   Only the shape is checked: an unrecognised lowercase suffix (gfx1250-typo) is
#   kept and fails in the compiler rather than here.
#
#   <out_source_var> receives the name of the variable the
#   targets came from, or empty when neither is set, so a caller can name it in a
#   diagnostic. <out_rejected_var> receives the dropped entries, so a caller left with
#   no architecture can say which spellings caused it. No intersection with a fixed
#   fixture set: the tool compiles from authored sources for whatever arch is requested.
#   Only the fixed-arch slotted fixture roots intersect, in _hkp_wire_fixed_arch_root().
#
#   The only consumer of GPU_TARGETS in dnn-providers/. The sibling kpack
#   producer, src/engines/asm_sdpa_engine/CMakeLists.txt, declares an explicit
#   list instead because it globs prebuilt .co files; this step compiles from
#   source and can target any real gfx, so it reads GPU_TARGETS.
#
#   Elsewhere in this repo a gfxNNX-style label is a selector matched against a
#   concrete arch (shared/ctest/parse_test_categories.py,
#   test/therock/test_runner.py); here the value reaches --offload-arch,
#   where a family name is unusable rather than coarse. Hence
#   drop-with-warning, not passthrough, and no family-to-arch expansion table.
# ---------------------------------------------------------------------------
function(hkp_selected_arches out_var out_source_var out_rejected_var)
    set(_targets "")
    set(_source "")
    if(DEFINED GPU_TARGETS AND GPU_TARGETS)
        set(_targets ${GPU_TARGETS})
        set(_source "GPU_TARGETS")
    elseif(DEFINED AMDGPU_TARGETS AND AMDGPU_TARGETS)
        set(_targets ${AMDGPU_TARGETS})
        set(_source "AMDGPU_TARGETS")
    endif()

    set(_selected "")
    set(_rejected "")
    foreach(_arch IN LISTS _targets)
        string(REGEX REPLACE ":.*$" "" _bare "${_arch}")
        if(NOT _bare)
            continue()
        endif()
        hkp_is_concrete_arch(_concrete "${_bare}")
        if(NOT _concrete)
            message(WARNING
                "hkp: ignoring '${_arch}' from ${_source}; it is not a concrete gfx "
                "target name (a TheRock family, a generic target, or an unrecognised "
                "spelling), so no device can select it. Nothing is packed for it. "
                "Name concrete gfx targets in ${_source} to pack for them.")
            list(APPEND _rejected "${_arch}")
            continue()
        endif()
        list(APPEND _selected "${_bare}")
    endforeach()
    list(REMOVE_DUPLICATES _selected)
    set(${out_var} "${_selected}" PARENT_SCOPE)
    set(${out_source_var} "${_source}" PARENT_SCOPE)
    set(${out_rejected_var} "${_rejected}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_disabled_kinds(<out_var> <enable_rocke>)
#   The UKD kinds this build disables, as `<kind>=<option>` pairs naming the build
#   option that switched each one off: `rocke=HIPKERNELPROVIDER_ENABLE_ROCKE` when
#   <enable_rocke> is false, empty otherwise. Only producers gated by a build option are
#   disabled by kind; every other content is switched off by folder
#   (HKP_DESCRIPTOR_FAMILIES). The pack step, the configure-time probe and the
#   dormant-root STATUS line all read this one list.
# ---------------------------------------------------------------------------
function(_hkp_disabled_kinds out_var enable_rocke)
    set(_pairs "")
    if(NOT enable_rocke)
        list(APPEND _pairs "rocke=HIPKERNELPROVIDER_ENABLE_ROCKE")
    endif()
    set(${out_var} "${_pairs}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_disabled_kind_names(<out_var> <enable_rocke>)
#   The bare kind names of _hkp_disabled_kinds(), the form the packer's --disable-kind
#   and load_flat_input(disabled_kinds=) take. Every consumer of the list reads it here.
# ---------------------------------------------------------------------------
function(_hkp_disabled_kind_names out_var enable_rocke)
    _hkp_disabled_kinds(_pairs "${enable_rocke}")
    list(TRANSFORM _pairs REPLACE "=.*$" "")
    set(${out_var} "${_pairs}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_pack_producer()
#   Resolve the producer half of one pack step into the caller's scope:
#
#     _interp          interpreter the pack tool runs under
#     _interp_what     how diagnostics name that interpreter
#     _producer_deps   file-level dependencies of the pack step beyond its inputs
#     _tool_cmd        `cmake -E env ... -- <interp> <tool>` prefix; the env carries
#                      the op-schema registry (_hkp_op_schema_registry_env)
#     _producer_arg    producer flag(s) appended to the tool's arguments
#
#   Validates the ENABLE_ROCKE contract documented on hkp_wire_pack_target().
#
#   Called only from hkp_wire_pack_target(), and reads that function's variables
#   rather than taking arguments: its parsed ARG_* values, and _given_keywords,
#   every keyword the call named.
# ---------------------------------------------------------------------------
function(_hkp_pack_producer)
    if(NOT DEFINED ARG_ENABLE_ROCKE)
        message(FATAL_ERROR
            "hkp: root '${ARG_NAME}' was wired without ENABLE_ROCKE; pass "
            "ENABLE_ROCKE ON or OFF.")
    endif()

    if(NOT ARG_ENABLE_ROCKE)
        foreach(_kw IN LISTS _given_keywords)
            if(_kw MATCHES "^ROCKE_")
                message(FATAL_ERROR
                    "hkp: root '${ARG_NAME}' disables rocKE but was wired with "
                    "${_kw}, which names a rocKE toolchain this build does not have.")
            endif()
        endforeach()
        _hkp_op_schema_registry_env(_tool_env)
        if(ARG_PACK_JOBS)
            list(APPEND _tool_env "HKP_PACK_JOBS=${ARG_PACK_JOBS}")
        endif()
        set(_interp "${Python3_EXECUTABLE}" PARENT_SCOPE)
        set(_interp_what "base interpreter (rocKE disabled, root '${ARG_NAME}')"
            PARENT_SCOPE)
        set(_producer_deps "" PARENT_SCOPE)
        set(_tool_cmd "${CMAKE_COMMAND}" -E env ${_tool_env} --
            "${Python3_EXECUTABLE}" "${HKP_TOOL}" PARENT_SCOPE)
        # A kind whose producer this build never made prunes like an arch-pruned UKD
        # rather than reaching a producer that does not exist.
        _hkp_disabled_kind_names(_kinds "${ARG_ENABLE_ROCKE}")
        set(_disable_args "")
        foreach(_kind IN LISTS _kinds)
            list(APPEND _disable_args --disable-kind "${_kind}")
        endforeach()
        set(_producer_arg ${_disable_args} PARENT_SCOPE)
        return()
    endif()

    foreach(_kw IN ITEMS ROCKE_INTERP ROCKE_READY ROCKE_PYTHON_DIR ROCKE_WHEEL_STAMP)
        if(NOT ARG_${_kw})
            message(FATAL_ERROR
                "hkp: root '${ARG_NAME}' enables rocKE but was wired without "
                "${_kw}.")
        endif()
    endforeach()

    # All roots use the supplied interpreter and private wheels, including
    # hip-only roots: producer selection is per descriptor, not per root.
    #
    # Tool environment. Two backend pins belong here, alongside the in-process
    # ones the producer sets:
    #
    #   ROCKE_BACKEND=python   -- belt to the producer's backend= kwarg. The
    #     kwarg is not threaded down; compile_kernel MUTATES os.environ around
    #     the call because lower_kernel_via_backend calls resolve_backend() with
    #     no argument. Setting the env var directly makes the pin survive that
    #     indirection changing.
    #   ROCKE_CPP_STRICT=1     -- turns a silent cpp->python degradation into a
    #     hard BackendError at the point of failure. It does not fire on an
    #     explicit python request, so the two pins compose.
    #
    # ROCKE_CPP_QUIET_FALLBACK is deliberately unset: silencing that warning
    # hides the degradation these pins exist to catch.
    #
    # ROCKE_COMGR_LIB overrides a shadowed System32 amd_comgr on Windows, or names the
    # COMGR whose LLVM a catalog was measured with; forward it when set (runtime
    # resolution, no find_library). ROCKE_LLVM_FLAVOR pins the IR flavor rocke lowers
    # to instead of the one it derives from that COMGR's LLVM.
    _hkp_op_schema_registry_env(_tool_env)
    list(APPEND _tool_env "ROCKE_BACKEND=python" "ROCKE_CPP_STRICT=1")
    if(ARG_PACK_JOBS)
        list(APPEND _tool_env "HKP_PACK_JOBS=${ARG_PACK_JOBS}")
    endif()
    if(ARG_ROCKE_COMGR_LIB)
        list(APPEND _tool_env "ROCKE_COMGR_LIB=${ARG_ROCKE_COMGR_LIB}")
    endif()
    if(ARG_ROCKE_LLVM_FLAVOR)
        list(APPEND _tool_env "ROCKE_LLVM_FLAVOR=${ARG_ROCKE_LLVM_FLAVOR}")
    endif()

    set(_interp "${ARG_ROCKE_INTERP}" PARENT_SCOPE)
    set(_interp_what "rocKE wheel interpreter (root '${ARG_NAME}')" PARENT_SCOPE)
    set(_producer_deps "${ARG_ROCKE_READY}" "${ARG_ROCKE_WHEEL_STAMP}" PARENT_SCOPE)
    set(_tool_cmd "${CMAKE_COMMAND}" -E env ${_tool_env}
        --modify "PYTHONPATH=path_list_prepend:${ARG_ROCKE_PYTHON_DIR}" --
        "${ARG_ROCKE_INTERP}" "${HKP_TOOL}" PARENT_SCOPE)
    set(_producer_arg --rocke-wheel-stamp "${ARG_ROCKE_WHEEL_STAMP}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_filter_inputs(<out_var> <root> <files> <exclude_folders>)
#   <files>, minus the ones under <root> the packer never reads: a path with any hidden
#   segment (one starting with `.`), and a path inside a folder of <exclude_folders> (a
#   top-level folder, or a `/`-separated path under <root>), matched case-insensitively
#   as the packer matches it. Segments are taken from the path relative to <root>, so a
#   hidden directory above <root> does not matter.
# ---------------------------------------------------------------------------
function(_hkp_filter_inputs out_var root files exclude_folders)
    set(_kept "")
    set(_excluded "${exclude_folders}")
    list(TRANSFORM _excluded TOLOWER)
    foreach(_file IN LISTS files)
        file(RELATIVE_PATH _rel "${root}" "${_file}")
        string(REPLACE "/" ";" _segments "${_rel}")
        set(_drop FALSE)
        foreach(_segment IN LISTS _segments)
            if("${_segment}" MATCHES "^[.]")
                set(_drop TRUE)
            endif()
        endforeach()
        string(TOLOWER "${_rel}" _rel_lower)
        foreach(_folder IN LISTS _excluded)
            string(REGEX REPLACE "/+$" "" _folder "${_folder}")
            string(FIND "${_rel_lower}" "${_folder}/" _at)
            if(_at EQUAL 0)
                set(_drop TRUE)
            endif()
        endforeach()
        if(NOT _drop)
            list(APPEND _kept "${_file}")
        endif()
    endforeach()
    set(${out_var} "${_kept}" PARENT_SCOPE)
endfunction()

# _hkp_require_dvc_arg(<out_var>)
#   The packer argument for HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS: a model file left
#   behind by a skipped `dvc pull` ships without its UHD and warns, unless the build asks
#   for strict DVC (release builds), where `--require-dvc` makes it fail the pack.
function(_hkp_require_dvc_arg out_var)
    set(_arg "")
    if(HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS)
        set(_arg --require-dvc)
    endif()
    set(${out_var} "${_arg}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_write_input_manifest(<out_var>)
#   Write hkp_wire_pack_target()'s input manifest and return its path. Reads the
#   caller's ARG_NAME, ARG_ENABLE_ROCKE, ARG_ROCKE_COMGR_LIB, ARG_ROCKE_LLVM_FLAVOR,
#   _source_inputs, _tool_sources and _stage_manifest.
#
#   The globs in hkp_wire_pack_target() carry each input as its own edge, which covers
#   an added or edited file but not a REMOVED one: a shorter DEPENDS list makes no input
#   newer and changes no command, so the edge would stay clean, the wipe would never
#   fire, and the staged copy of a deleted descriptor would survive an incremental
#   build.
#
#   This manifest puts the input SET into the edge. Its content changes when a path
#   leaves either glob or a STAGE_FILES pair is dropped, which makes it newer than the
#   stamp and forces the pack.
#   file(CONFIGURE) rewrites only when the content differs, so an unchanged tree does
#   not repack on every configure. It lives in the binary dir rather than under
#   ARG_OUT_ROOT because the pack command wipes that tree -- a dependency deleted by the
#   command it guards would make every build repack. @ONLY because the body is paths,
#   not a template.
# ---------------------------------------------------------------------------
function(_hkp_write_input_manifest out_var)
    set(_input_manifest "${CMAKE_CURRENT_BINARY_DIR}/hkp-${ARG_NAME}-inputs.txt")
    set(_manifest_paths ${_source_inputs} ${_tool_sources} ${_stage_manifest})
    list(SORT _manifest_paths)
    string(REPLACE ";" "\n" _manifest_body "${_manifest_paths}")
    # The COMGR and the IR flavor decide the code every rocKE kernel compiles to, so a
    # change of either has to repack like a changed source.
    if(ARG_ENABLE_ROCKE)
        string(APPEND _manifest_body
               "\n# rocke comgr: ${ARG_ROCKE_COMGR_LIB}\n# rocke llvm flavor: ${ARG_ROCKE_LLVM_FLAVOR}")
    endif()
    # cmake-lint: disable=E1126
    #   cmake-lint carries no form spec for file(CONFIGURE) and reports it as an
    #   invalid discriminator. It is valid CMake from 3.18; the floor here is 3.25.
    file(CONFIGURE OUTPUT "${_input_manifest}" CONTENT "${_manifest_body}\n" @ONLY)
    set(${out_var} "${_input_manifest}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_resolve_stage_files(<out_sources> <out_commands> <out_manifest> <name> <out_root>
#                          [<src> <dest>]...)
#   Resolve STAGE_FILES pairs into pack inputs (<out_sources>), COMMAND steps that
#   copy each file (<out_commands>), and "<src> -> <dest>" manifest lines
#   (<out_manifest>). Each <dest> is relative to <out_root> and must stay inside it.
# ---------------------------------------------------------------------------
function(_hkp_resolve_stage_files out_sources out_commands out_manifest name out_root)
    set(_pairs ${ARGN})
    list(LENGTH _pairs _stage_len)
    math(EXPR _stage_odd "${_stage_len} % 2")
    if(_stage_odd)
        message(FATAL_ERROR
            "hkp: root '${name}' has an odd STAGE_FILES list (${_pairs}); "
            "it takes <src> <dest> pairs.")
    endif()
    set(_sources "")
    set(_dirs "")
    set(_copies "")
    set(_manifest "")
    while(_pairs)
        list(POP_FRONT _pairs _src _rel)
        cmake_path(NORMAL_PATH _rel OUTPUT_VARIABLE _norm)
        cmake_path(HAS_ROOT_PATH _norm _rooted)
        if(_rooted OR _norm STREQUAL "" OR _norm STREQUAL ".." OR _norm MATCHES "^\\.\\./")
            message(FATAL_ERROR
                "hkp: root '${name}' stages '${_src}' to '${_rel}', "
                "which is not a path inside OUT_ROOT (${out_root}).")
        endif()
        set(_dest "${out_root}/${_norm}")
        get_filename_component(_dir "${_dest}" DIRECTORY)
        list(APPEND _sources "${_src}")
        list(APPEND _dirs "${_dir}")
        list(APPEND _copies COMMAND "${CMAKE_COMMAND}" -E copy "${_src}" "${_dest}")
        list(APPEND _manifest "${_src} -> ${_norm}")
    endwhile()
    set(_commands "")
    if(_dirs)
        list(REMOVE_DUPLICATES _dirs)
        set(_commands COMMAND "${CMAKE_COMMAND}" -E make_directory ${_dirs})
    endif()
    list(APPEND _commands ${_copies})
    set(${out_sources} "${_sources}" PARENT_SCOPE)
    set(${out_commands} "${_commands}" PARENT_SCOPE)
    set(${out_manifest} "${_manifest}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_wire_pack_target(NAME <label> SOURCE_ROOT <dir>
#               ARCHES <list> HIP_COMPILER <path>
#               HIP_PATH <path> DEVICE_LIB_PATH <path>
#               ROCM_KPACK_DIR <dir> OUT_ROOT <dir> ENABLE_ROCKE <bool>
#               [ROCKE_INTERP <path> ROCKE_READY <path> ROCKE_PYTHON_DIR <dir>
#                ROCKE_WHEEL_STAMP <path> [ROCKE_COMGR_LIB <path>]
#                [ROCKE_LLVM_FLAVOR <flavor>]]
#               [EXCLUDE_FOLDERS <name>...] [PACK_JOBS <n>]
#               [STAGE_FILES <src> <dest> [<src> <dest>...]])
#   Wire the compile -> prune -> pack DAG for ONE authored source root.
#
#   The root is walked recursively. Each descriptor's authored
#   subpath is preserved into the packed tree. Producer selection is per-UKD on
#   kernel_source.kind, never per-folder, so one root feeds all producers into
#   ONE kpack per arch.
#
#   OUT_ROOT is where the packer writes: one output folder, wiped and filled by
#   this invocation alone. No two invocations may share a destination. One
#   source root may be invoked more than once, into different output roots.
#   Installation is not wired here -- a root delivers into arch_content/ or
#   test_arch_content/ in the build tree, and those two trees are installed
#   wholesale by hip-kernel-provider/CMakeLists.txt.
#
#   STAGE_FILES copies each <src> to OUT_ROOT/<dest> as steps of the pack command,
#   after the packer and before the stamp: the pack wipes OUT_ROOT, so a separate
#   copy rule would be deleted on repack. <dest> must not name a path the packer
#   writes, and may neither be rooted nor climb out of OUT_ROOT.
#
#   A source root that is not a directory, or a missing output root, is a
#   configure error: each one makes the pack step write nothing, and a consumer
#   cannot tell that apart from a broken layout.
#
#   What actually differs between roots is declared, not forked into a second
#   function:
#
#   ENABLE_ROCKE says whether the rocKE producer may run, and is required so no
#   caller can reach either mode by omission. It mirrors
#   HIPKERNELPROVIDER_ENABLE_ROCKE: the rocKE engine and its wheels exist only
#   when that option is ON, so a root cannot enable a producer the build never made.
#
#   ON: ROCKE_INTERP, ROCKE_READY, ROCKE_PYTHON_DIR and ROCKE_WHEEL_STAMP are
#   required. Every root runs under ROCKE_INTERP with ROCKE_PYTHON_DIR prepended
#   to PYTHONPATH, so `import rocke`/`kernels` resolve from the private wheels
#   wherever a UKD names them. Producer selection stays per-UKD on
#   kernel_source.kind, including roots holding only hip descriptors.
#   ROCKE_READY is the private directory's wheel-install stamp. The pack step
#   depends on it rather than only the interpreter, so changing a kernel under
#   rocke/library restages the pack. ROCKE_WHEEL_STAMP is the wheel content
#   digest, recorded into each rocKE UKD's provenance so a shipped kernel names
#   the wheel that produced it. ROCKE_COMGR_LIB and ROCKE_LLVM_FLAVOR, if set, are
#   forwarded to the tool environment; both decide the code a rocKE kernel compiles to,
#   so they are part of the pack's input set and changing either repacks.
#
#   OFF: every ROCKE_* keyword is a configure error, since each would name a
#   toolchain the build does not have. The root runs under the base
#   Python3_EXECUTABLE (hip compiles shell out to clang++ and are
#   interpreter-agnostic) with no rocKE environment, no PYTHONPATH prepend and
#   no wheel edge, and the tool gets --disable-kind for each kind
#   _hkp_disabled_kinds() lists (rocke): a rocKE UKD prunes as an arch-pruned one
#   does, and a KDP left with no UKD does not ship.
#
#   EXCLUDE_FOLDERS names folders of the root the pack does not read at all: the
#   families of HKP_DESCRIPTOR_FAMILIES whose option is OFF (top-level folders), and for
#   the production root the bundles of HKP_PRODUCT_EXCLUDED_BUNDLES and for the
#   integration root those of HKP_INTEGRATION_EXCLUDED_BUNDLES (`/`-separated paths).
#
#   PACK_JOBS caps the worker processes one pack may spawn; 1 selects the packer's
#   serial path. Omitted, the packer sizes its pool against the machine. Roots have
#   no ordering edge between them, so the generator runs them at once: the test
#   roots name a small cap so their pools do not multiply, and the product root
#   omits it because it is the root expected to be large enough to repay a full pool,
#   unless HIPKERNELPROVIDER_PRODUCT_PACK_JOBS names one.
#
#   NAME is the source label written into every descriptor's provenance. NAME, the
#   absolute SOURCE_ROOT, OUT_ROOT and ARCHES go into a global registry read by
#   hkp_verify_embedded_sources() and hkp_register_census_tests().
#
#   Every root resolves UED graph patterns against
#   HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY, which hkp_add_packaging sets. Changing
#   that file repacks every root.
# ---------------------------------------------------------------------------
function(hkp_wire_pack_target)
    set(_one NAME SOURCE_ROOT ARCHES HIP_COMPILER HIP_PATH DEVICE_LIB_PATH
        ROCM_KPACK_DIR OUT_ROOT ENABLE_ROCKE ROCKE_INTERP ROCKE_READY
        ROCKE_PYTHON_DIR ROCKE_COMGR_LIB ROCKE_LLVM_FLAVOR ROCKE_WHEEL_STAMP
        PACK_JOBS)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "${_one}" "EXCLUDE_FOLDERS;STAGE_FILES")
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "hkp_wire_pack_target: unrecognised argument(s): "
            "${ARG_UNPARSED_ARGUMENTS}")
    endif()
    # Every keyword the call named, including one given an empty value: without
    # CMP0174 (CMake 3.31), PARSE_ARGV leaves such a keyword's ARG_* variable
    # undefined and out of ARG_KEYWORDS_MISSING_VALUES, so `ROCKE_INTERP ""` is
    # visible only in the arguments themselves.
    set(_given_keywords "")
    foreach(_arg IN LISTS ARGV)
        if(_arg IN_LIST _one)
            list(APPEND _given_keywords "${_arg}")
        endif()
    endforeach()

    if(NOT IS_DIRECTORY "${ARG_SOURCE_ROOT}")
        message(FATAL_ERROR
            "hkp: source root '${ARG_NAME}' is not a directory: "
            "${ARG_SOURCE_ROOT}")
    endif()
    if(NOT ARG_OUT_ROOT)
        message(FATAL_ERROR
            "hkp: root '${ARG_NAME}' (${ARG_SOURCE_ROOT}) has no OUT_ROOT, so "
            "the pack step has nowhere to write.")
    endif()
    _hkp_pack_producer()
    set(_exclude_args "")
    foreach(_folder IN LISTS ARG_EXCLUDE_FOLDERS)
        list(APPEND _exclude_args --exclude-folder "${_folder}")
    endforeach()
    _hkp_require_dvc_arg(_require_dvc_arg)
    _hkp_resolve_stage_files(_stage_sources _stage_commands _stage_manifest
                             "${ARG_NAME}" "${ARG_OUT_ROOT}" ${ARG_STAGE_FILES})

    set(_inter_root "${CMAKE_CURRENT_BINARY_DIR}/hkp-${ARG_NAME}-intermediate")
    # Inside the output root, so the stamp shares the fate of the tree it vouches for.
    # A stamp kept anywhere else witnesses only the pack's own run: it can say "the pack
    # finished", never "the output is still there". Whatever empties the tree -- a partial
    # restore, a stray clean, a disk that filled -- takes the stamp with it, and the next
    # build packs again instead of reading a stamp that outlived its descriptors.
    #
    # Dot-prefixed to match the convention the packer already uses for the in-progress
    # shard directories it does not ship.
    set(_stamp "${ARG_OUT_ROOT}/${HKP_PACK_STAMP_NAME}")

    # The authored root is a tree: glob recursively so a descriptor added in any
    # child folder retriggers the pack step. The packer itself walks recursively
    # so a flat glob here would drop the dependency edge for every nested descriptor.
    #
    # Files the packer never reads are no input: hidden paths and the excluded family
    # folders.
    file(GLOB_RECURSE _all_source_inputs CONFIGURE_DEPENDS
         "${ARG_SOURCE_ROOT}/*")
    _hkp_filter_inputs(_source_inputs "${ARG_SOURCE_ROOT}" "${_all_source_inputs}"
                       "${ARG_EXCLUDE_FOLDERS}")

    # Editing the tool's own sources must retrigger the pack step, else the
    # artifacts go stale against the current pipeline code. The resolved
    # rocm_kpack package counts too: kpack_resolver.py imports it and it decides
    # the archive format, so a packer change there must invalidate the stamp.
    file(GLOB _tool_sources CONFIGURE_DEPENDS
         "${HKP_PYTHON_ROOT}/hkp_pack/*.py"
         "${ARG_ROCM_KPACK_DIR}/rocm_kpack/*.py")

    _hkp_write_input_manifest(_input_manifest)

    hkp_require_kpack_runtime("${_interp}" "the ${_interp_what}")

    string(REPLACE ";" "," _arch_csv "${ARG_ARCHES}")

    # A root without a nodes pattern never reads the registry, so a build with no
    # registry file still packs it.
    _hkp_op_schema_registry_inputs(_registry_deps)

    # The wipe removes the stamp along with the tree, because the stamp lives inside it.
    # So no stamp exists from the moment a pack begins until it completes: a pack that
    # dies after the wipe -- a compiler failure, a killed job, an interrupted build --
    # leaves an empty tree AND no stamp, and the next build packs again rather than
    # reading the edge as up to date and letting the embedding check walk nothing and
    # pass at zero descriptors.
    #
    # It does not by itself cover a tree emptied while its stamp survives: the build
    # reads the edge as up to date and the embedding check walks nothing and passes,
    # because a root with no descriptors is otherwise a legal pass. The rule that catches
    # it -- a stamped root must hold at least one descriptor -- is stamped_root_failures()
    # in hkp_verify_embedded_sources.py.
    #
    # The output root is created before the stamp is written, because a pack that emits
    # nothing never creates it and `touch` does not create parents. Such a root holds
    # the stamp alone, and installs as an empty directory: the install rules exclude the
    # stamp file, not the directory it sits in.
    #
    # STAGE_FILES copies run before the stamp, so a stamp never vouches for a tree
    # missing them.
    add_custom_command(
        OUTPUT "${_stamp}"
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${ARG_OUT_ROOT}"
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_inter_root}"
        COMMAND ${_tool_cmd}
                --source-root "${ARG_SOURCE_ROOT}"
                --out-root "${ARG_OUT_ROOT}"
                --arches "${_arch_csv}"
                --hip-compiler "${ARG_HIP_COMPILER}"
                --hip-path "${ARG_HIP_PATH}"
                --hip-device-lib-path "${ARG_DEVICE_LIB_PATH}"
                --inter-root "${_inter_root}"
                --kpack-python-dir "${ARG_ROCM_KPACK_DIR}"
                --source-label "${ARG_NAME}"
                --generic-targets-json "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}"
                ${_producer_arg}
                ${_exclude_args}
                ${_require_dvc_arg}
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${ARG_OUT_ROOT}"
        ${_stage_commands}
        COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
        DEPENDS "${HKP_TOOL}" ${_source_inputs} ${_tool_sources}
                "${_input_manifest}" "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}"
                ${_registry_deps}
                ${_producer_deps} ${_stage_sources}
        COMMENT "hkp: packing root '${ARG_NAME}' for ${ARG_ARCHES}"
        VERBATIM)

    add_custom_target(hkp_packaging_${ARG_NAME} ALL
                      DEPENDS "${_stamp}"
                      COMMENT "hkp: descriptor packaging (${ARG_NAME})")
    if(TARGET hkp_rocke_wheel_python_interp)
        # Every root shares one private wheel directory. Keep a single producer:
        # parallel consumers must not clear/repopulate it while another packs.
        add_dependencies(hkp_packaging_${ARG_NAME} hkp_rocke_wheel_python_interp)
    endif()
    if(TARGET generate_hipdnn_op_schema_registry)
        # The registry is an output of that target's custom command in another
        # directory. A file-level DEPENDS does not order this target after the
        # command that regenerates it.
        add_dependencies(hkp_packaging_${ARG_NAME} generate_hipdnn_op_schema_registry)
    endif()
    set_property(GLOBAL PROPERTY HKP_PACK_STAMP_${ARG_NAME} "${_stamp}")

    # The key manifest normalises each registered path the same lexical way, so
    # the two spellings agree and the verify step compares them exactly.
    get_filename_component(_abs_source_root "${ARG_SOURCE_ROOT}" ABSOLUTE)
    set_property(GLOBAL PROPERTY HKP_PACK_SOURCE_ROOT_${ARG_NAME} "${_abs_source_root}")

    # Where this root's shards land and which arches it was wired for.
    # hkp_register_census_tests() reads both to address this root's OWN shard.
    set_property(GLOBAL PROPERTY HKP_PACK_OUT_ROOT_${ARG_NAME} "${ARG_OUT_ROOT}")
    set_property(GLOBAL PROPERTY HKP_PACK_ARCHES_${ARG_NAME} "${ARG_ARCHES}")

    set_property(GLOBAL APPEND PROPERTY HKP_PACK_LABELS "${ARG_NAME}")
endfunction()

# ---------------------------------------------------------------------------
# _hkp_record_dormant_pack(<name>)
#   Record <name> as known-but-deliberately-unwired, in the registry
#   hkp_wire_pack_target() fills. A consumer must tell wired, dormant and unknown apart,
#   and absence from HKP_PACK_LABELS alone collapses the last two. The name is the whole
#   record: nothing was packed, so there is no OUT_ROOT, arch list or stamp.
# ---------------------------------------------------------------------------
function(_hkp_record_dormant_pack name)
    set_property(GLOBAL APPEND PROPERTY HKP_PACK_DORMANT_LABELS "${name}")
endfunction()

# ---------------------------------------------------------------------------
# _hkp_key_manifest_args(<out_arg> <out_dep> <target>)
#   Resolve the key manifest <target> published, as a command argument and a
#   dependency.
#
#   embed_kernel_sources() records the path on the target. Reading it back is
#   what stops a consumer in another directory scope from spelling the same rule
#   a second time and naming a file nothing writes -- which reads as an empty
#   table and passes, exactly as a target that embeds nothing does.
#
#   A target that never called embed_kernel_sources() has no property and gets
#   no flag, which is a fact about the target rather than about a directory. A
#   target with kernels registered but no manifest is neither case: the check
#   has been ordered before the embedding.
# ---------------------------------------------------------------------------
function(_hkp_key_manifest_args out_arg out_dep target)
    get_target_property(_manifest ${target} KERNELEMBEDDING_KEY_MANIFEST)
    if(NOT _manifest)
        get_target_property(_declared ${target} KERNELEMBEDDING_KERNEL_FILES)
        if(_declared)
            message(FATAL_ERROR
                    "hkp_verify_embedded_sources: target '${target}' has kernels "
                    "registered for embedding but publishes no key manifest. Call "
                    "embed_kernel_sources(TARGET ${target} ...) before verifying it.")
        endif()
        set(${out_arg} "" PARENT_SCOPE)
        set(${out_dep} "" PARENT_SCOPE)
        return()
    endif()

    set(${out_arg} --key-manifest "${_manifest}" PARENT_SCOPE)
    # Naming an absent file as a dependency asks the generator for a rule that
    # produces it. The table is written at configure time, so it is absent only
    # when the target registered no kernel between the two calls.
    set(_dep "")
    if(EXISTS "${_manifest}")
        set(_dep "${_manifest}")
    endif()
    set(${out_dep} "${_dep}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_verify_embedded_sources(TARGET <t> STAGED_DESCRIPTOR_ROOTS <roots>
#                             PACK_NAMES <names>)
#   Add a build step that checks <t> against the staged descriptors it serves.
#
#   Every value of STAGED_DESCRIPTOR_ROOTS is a packer output tree. None of them
#   is an authored source tree.
#
#   Every embedded_source descriptor under STAGED_DESCRIPTOR_ROOTS names a kernel
#   source. The step reads the key table embed_kernel_sources() wrote for <t>
#   and fails the build when a named source is absent from it, or when the file
#   registered under a key is not the file at the authored location the
#   descriptor's provenance records.
#
#   A descriptor resolves its own source root from its provenance.source_label,
#   through the registry hkp_wire_pack_target() fills. The step joins that root
#   with the descriptor's rel_dir and source_file, and compares the whole path
#   against the registered one. Every wired label goes to every call site, so a
#   descriptor written by a pack no PACK_NAMES value lists still resolves.
#
#   PACK_NAMES lists the pack roots that write STAGED_DESCRIPTOR_ROOTS. Each one
#   contributes its stamp file twice: as a dependency, so packing a root reruns
#   the check, and as an argument, so the step also fails when a stamped pack
#   root holds no descriptor at all. A name whose root is not wired contributes
#   neither, so a dormant root -- one with an empty source root, or with nothing to
#   pack for this build -- is not held to that rule.
#
#   An absent root, an empty root, a root with no embedded_source descriptor and
#   an empty key table each pass. A root emptied after its pack stamped it does not.
#
#   The comparison runs one way, from a staged descriptor to the table. A key no
#   descriptor names is not an error, and neither is a descriptor no pack stages.
#   The tool's docstring records why neither reverse direction can be turned on
#   while the descriptor and the embedding declaration are written independently.
# ---------------------------------------------------------------------------
function(hkp_verify_embedded_sources)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "TARGET" "STAGED_DESCRIPTOR_ROOTS;PACK_NAMES")

    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
                "hkp_verify_embedded_sources: unrecognised argument(s): "
                "${ARG_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT ARG_TARGET)
        message(FATAL_ERROR "hkp_verify_embedded_sources called without a TARGET!")
    endif()
    if(NOT TARGET ${ARG_TARGET})
        message(FATAL_ERROR
                "hkp_verify_embedded_sources: the target ${ARG_TARGET} does not exist "
                "yet. Call it after the target is created.")
    endif()
    if(NOT Python3_EXECUTABLE)
        message(FATAL_ERROR
                "hkp_verify_embedded_sources: Python3_EXECUTABLE is empty. The "
                "descriptor packaging finds the interpreter, so add it before the "
                "targets it verifies.")
    endif()

    # Resolved from the defining listfile: the callers are sibling directories that
    # never see this module's include-time variables.
    set(_tool "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tools/hkp_verify_embedded_sources.py")
    # The sidecar reader the tool imports; an edit to it changes the verdict.
    set(_tool_modules
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../python/hkp_pack/provenance_sidecar.py"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../python/hkp_pack/errors.py")
    set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/hkp-verify-${ARG_TARGET}.stamp")

    _hkp_key_manifest_args(_manifest_arg _manifest_dep "${ARG_TARGET}")

    set(_root_args "")
    foreach(_root IN LISTS ARG_STAGED_DESCRIPTOR_ROOTS)
        list(APPEND _root_args --staged-descriptor-root "${_root}")
    endforeach()

    # Every wired label, at every call site. A label the registry knows but no
    # property backs contributes nothing, the same rule the stamp lookup follows.
    set(_source_root_args "")
    get_property(_labels GLOBAL PROPERTY HKP_PACK_LABELS)
    foreach(_label IN LISTS _labels)
        get_property(_label_root GLOBAL PROPERTY HKP_PACK_SOURCE_ROOT_${_label})
        if(_label_root)
            list(APPEND _source_root_args --source-root "${_label}=${_label_root}")
        endif()
    endforeach()

    # The stamp file, not the packaging target: a target-level edge orders the two
    # steps but leaves the check stale after a repack.
    set(_pack_stamps "")
    set(_stamp_args "")
    set(_pack_targets "")
    foreach(_pack IN LISTS ARG_PACK_NAMES)
        get_property(_pack_stamp GLOBAL PROPERTY HKP_PACK_STAMP_${_pack})
        if(_pack_stamp)
            list(APPEND _pack_stamps "${_pack_stamp}")
            # The same stamp again as an argument, so the tool holds the root it
            # sits in to the non-empty rule.
            list(APPEND _stamp_args --pack-stamp "${_pack_stamp}")
        endif()
        if(TARGET hkp_packaging_${_pack})
            list(APPEND _pack_targets hkp_packaging_${_pack})
        endif()
    endforeach()

    add_custom_command(
        OUTPUT "${_stamp}"
        COMMAND "${Python3_EXECUTABLE}" "${_tool}"
                --target "${ARG_TARGET}"
                ${_manifest_arg}
                ${_root_args}
                ${_stamp_args}
                ${_source_root_args}
        COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
        DEPENDS "${_tool}" ${_tool_modules} ${_manifest_dep} ${_pack_stamps}
        COMMENT "hkp: verifying embedded kernel sources (${ARG_TARGET})"
        VERBATIM)

    add_custom_target(hkp_verify_${ARG_TARGET} ALL
                      DEPENDS "${_stamp}"
                      COMMENT "hkp: embedded source verification (${ARG_TARGET})")
    if(_pack_targets)
        # The stamps are written from another directory, where a file-level edge
        # alone leaves generators that build per directory without a rule for them.
        add_dependencies(hkp_verify_${ARG_TARGET} ${_pack_targets})
    endif()
    add_dependencies(${ARG_TARGET} hkp_verify_${ARG_TARGET})
endfunction()

# ---------------------------------------------------------------------------
# hkp_imported_library_location(<target> <out_path>)
#   Full path of the loadable library behind an imported <target>, or empty.
#
#   The configuration is chosen deliberately rather than by taking whichever
#   one the package exported first: the configuration being built when that is
#   known, else a documented order, else any exported configuration that
#   resolves. A package may also export a configuration whose file is not on
#   disk, so each candidate is checked and the scan continues past one that
#   fails -- stopping at the first exported entry yields nothing in that case
#   even when another configuration would have worked.
#
#   IMPORTED_IMPLIB is deliberately never consulted: the caller hands this path
#   to rocke, which ctypes.CDLLs it, and a Windows import library is not
#   loadable. Returning empty lets rocke resolve normally, which a dead path
#   would not.
# ---------------------------------------------------------------------------
function(hkp_imported_library_location target out_path)
    set(_derived "")
    # A multi-config generator does not know the configuration at configure
    # time, so CMAKE_BUILD_TYPE may be empty and the rest of the order decides.
    # NOCONFIG is what an export() with no build type emits.
    set(_preferred "")
    if(CMAKE_BUILD_TYPE)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _preferred)
    endif()
    list(APPEND _preferred RELEASE RELWITHDEBINFO MINSIZEREL DEBUG NOCONFIG)

    # IN_LIST against a NOTFOUND property is a hard error, which is what the
    # guard prevents.
    get_target_property(_cfgs ${target} IMPORTED_CONFIGURATIONS)
    if(_cfgs)
        foreach(_cfg IN LISTS _preferred)
            if(NOT _cfg IN_LIST _cfgs)
                continue()
            endif()
            get_target_property(_loc ${target} IMPORTED_LOCATION_${_cfg})
            if(_loc AND EXISTS "${_loc}")
                set(_derived "${_loc}")
                break()
            endif()
        endforeach()
    endif()
    # Nothing preferred resolved: any real library beats none.
    if(NOT _derived AND _cfgs)
        foreach(_cfg IN LISTS _cfgs)
            get_target_property(_loc ${target} IMPORTED_LOCATION_${_cfg})
            if(_loc AND EXISTS "${_loc}")
                set(_derived "${_loc}")
                break()
            endif()
        endforeach()
    endif()
    # A package that exports no configurations at all.
    if(NOT _derived)
        get_target_property(_loc ${target} IMPORTED_LOCATION)
        if(_loc AND EXISTS "${_loc}")
            set(_derived "${_loc}")
        endif()
    endif()
    set(${out_path} "${_derived}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_default_rocke_comgr_lib()
#   Give HIPKERNELPROVIDER_ROCKE_COMGR_LIB a package-derived default in the
#   CALLER's scope, so a correctly configured build needs no explicit path.
#   Does nothing when the variable already holds a value.
#
#   The result is a plain (non-cache) variable on purpose. It has to be visible
#   both to hkp_probe_comgr_resolvable, whose assertion only runs when the
#   override is non-empty, and to the pack step and ctest entries -- one value,
#   or configure validates something the build does not use.
#
#   Every path out of here says what it decided. Staying empty is safe, because
#   rocke then resolves comgr itself, but it is indistinguishable at a glance
#   from "no override was wanted" -- and on Windows rocke's own search can reach
#   a System32 amd_comgr.dll, which is the failure this default exists to avoid.
# ---------------------------------------------------------------------------
function(hkp_default_rocke_comgr_lib)
    if(HIPKERNELPROVIDER_ROCKE_COMGR_LIB)
        return()
    endif()
    # hip's config supplies the target on Linux but not on Windows, so the
    # package is searched for only when it is genuinely absent.
    if(NOT TARGET amd_comgr)
        find_package(amd_comgr CONFIG QUIET)
    endif()
    if(NOT TARGET amd_comgr)
        message(STATUS
            "hkp: no amd_comgr target and no amd_comgr CONFIG package, so "
            "HIPKERNELPROVIDER_ROCKE_COMGR_LIB stays empty and rocke will "
            "resolve comgr by its own search.")
        return()
    endif()
    hkp_imported_library_location(amd_comgr _derived)
    if(_derived)
        set(HIPKERNELPROVIDER_ROCKE_COMGR_LIB "${_derived}" PARENT_SCOPE)
        message(STATUS
            "hkp: HIPKERNELPROVIDER_ROCKE_COMGR_LIB derived from the "
            "amd_comgr package: ${_derived}")
    else()
        get_target_property(_cfgs amd_comgr IMPORTED_CONFIGURATIONS)
        if(NOT _cfgs)
            set(_cfgs "<none>")
        endif()
        message(STATUS
            "hkp: the amd_comgr target exists but exports no library path that "
            "is present on disk, so HIPKERNELPROVIDER_ROCKE_COMGR_LIB stays "
            "empty and rocke will resolve comgr by its own search. Exported "
            "configurations: ${_cfgs}")
    endif()
endfunction()

# ---------------------------------------------------------------------------
# hkp_probe_comgr_resolvable(<out_ok> <out_detail>)
#   Configure-time gate for the rocKE producer, scoped to what is knowable at
#   configure time.
#
#   This probe does NOT check that `rocke`/`kernels` import. That check belongs
#   after private wheel installation in hkp_rocke_wheel_python_interp: the
#   private import directory is populated at build time, and the build imports
#   from those wheels rather than from the source tree.
#
#   An explicitly-set ROCKE_COMGR_LIB is checked as an ASSERTION, which rocKE
#   itself does not do: `_candidate_lib_paths` puts the override first and
#   `_load_lib` falls through to the next candidate when it does not load. The
#   override exists for Windows, where a System32 amd_comgr.dll can shadow the
#   ROCm one -- so falling through lands on the shadowing DLL, i.e. the override
#   fails open into the exact failure it was set to prevent. Comparing what
#   loaded against what was asked for turns that into a configure error.
#
#   The probe reads the resolver from the source tree deliberately: it asks
#   about the machine's comgr, not about the wheels.
# ---------------------------------------------------------------------------
function(hkp_probe_comgr_resolvable out_ok out_detail)
    set(_rocke_root "${HKP_PKG_DIR}/../rocke")
    # Joined with the platform's own PYTHONPATH separator. The assignment reaches
    # `cmake -E env` as one argv element because the expansion at the call site below is
    # quoted; a quoted argument never splits on a semicolon, so the Windows separator
    # needs no escaping here. Escaping it would put a literal backslash in the child's
    # first sys.path entry.
    if(WIN32)
        set(_sep ";")
    else()
        set(_sep ":")
    endif()
    set(_pp "${_rocke_root}/platform/python${_sep}${_rocke_root}/library")
    # Probe under the SAME override the build will use, so configure and build
    # ask the same question. Without this a machine that only resolves comgr via
    # the override would fail configure despite being correctly configured.
    set(_probe_extra_env "")
    if(HIPKERNELPROVIDER_ROCKE_COMGR_LIB)
        set(_probe_extra_env
            "ROCKE_COMGR_LIB=${HIPKERNELPROVIDER_ROCKE_COMGR_LIB}")
    endif()
    # ctypes records the path it opened on the loaded handle, so comparing that
    # against the override is what distinguishes "the override loaded" from
    # "something else did". Compared through realpath: the ROCm layout reaches
    # one library through several symlinked names.
    set(_probe_py "import os, sys
from rocke.runtime import comgr
lib = comgr._resolve_lib()
want = os.environ.get(\"ROCKE_COMGR_LIB\")
got = getattr(lib, \"_name\", None)
if want and (not got or os.path.realpath(got) != os.path.realpath(want)):
    sys.exit(f\"comgr loaded {got!r} instead of the requested {want!r}\")
try:
    from rocke.core import lower_llvm
    flavor = lower_llvm._resolve_llvm_flavor()
    version = comgr._require_compiler_info().llvm_version
    llvm = \".\".join(map(str, version)) if version else \"unknown\"
except Exception as error:
    flavor, llvm = \"unknown\", f\"unknown ({error})\"
print(f\"{got};{llvm};{flavor}\", end=\"\")
")
    # Each assignment must reach `-E env` as ONE argv element: the Windows
    # PYTHONPATH separator is also CMake's list separator, so an unquoted
    # expansion splits it and `-E env` takes the tail as the executable.
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${_pp}" ${_probe_extra_env} --
                "${Python3_EXECUTABLE}" -c "${_probe_py}"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err)
    if(_rc EQUAL 0)
        set(${out_ok} TRUE PARENT_SCOPE)
        # On success the detail is "<loaded comgr>;<LLVM version>;<rocKE flavor>".
        string(STRIP "${_out}" _detail)
        set(${out_detail} "${_detail}" PARENT_SCOPE)
    else()
        set(${out_ok} FALSE PARENT_SCOPE)
        string(STRIP "${_err}${_out}" _detail)
        set(${out_detail} "${_detail}" PARENT_SCOPE)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# hkp_rocke_wheel_stamp(<out_stamp>)
#   Maintain a content digest of the rocke wheels, rewritten ONLY when the
#   wheels' bytes change.
#
#   ROCKE_WHEEL_VERSION is pinned at 0.1.0 and never bumps, so the wheel
#   filenames are constant and `pip wheel` rewrites both files every build.
#   Keying wheel installation and packing on wheel mtime would therefore recompile
#   every kernel for every arch on every build, even when the wheels are
#   byte-identical. Keying on this stamp instead means a rebuild that produces
#   identical wheels leaves the stamp's mtime untouched, and Ninja's restat
#   prunes everything downstream.
#
#   Declared as BYPRODUCTS rather than OUTPUT precisely because the script may
#   legitimately not write it; an OUTPUT that the command sometimes leaves alone
#   makes Ninja rerun the edge every build.
# ---------------------------------------------------------------------------
function(hkp_rocke_wheel_stamp out_stamp)
    set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/hkp-rocke-wheels.sha256")
    set(_platform_wheel
        "${ROCKE_WHEEL_DIR}/rocke-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")
    set(_library_wheel
        "${ROCKE_WHEEL_DIR}/rocke_library-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")

    add_custom_target(hkp_rocke_wheel_digest ALL
        BYPRODUCTS "${_stamp}"
        COMMAND "${Python3_EXECUTABLE}" "${HKP_WHEEL_DIGEST_TOOL}"
                --stamp "${_stamp}"
                --wheel "${_platform_wheel}"
                --wheel "${_library_wheel}"
        DEPENDS "${_platform_wheel}" "${_library_wheel}"
                "${HKP_WHEEL_DIGEST_TOOL}"
        COMMENT "hkp: digesting rocke wheels"
        VERBATIM)

    # The wheels' OUTPUT rules are declared in rocke/, so the file-level DEPENDS
    # above crosses a directory boundary -- a shape generators are not obliged to
    # resolve. The target-level edge states the ordering directly. Guarded because
    # rocke-wheels exists only under ROCKE_BUILD_PYENV; with it OFF the wheels are
    # supplied inputs whose existence hkp_require_ingestor_toolchain has checked.
    if(TARGET rocke-wheels)
        add_dependencies(hkp_rocke_wheel_digest rocke-wheels)
    endif()

    set(${out_stamp} "${_stamp}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_require_kpack_runtime(<interp> <what>)
#   rocm_kpack is reached by putting a source tree on sys.path, so pip never
#   resolves the msgpack/zstandard it declares. The supplied interpreter needs
#   them present independently for every pack, including hip-only roots. pip is
#   not needed here: only the rocKE wheel install uses it, and checks for it.
#
#   Checked at configure time because the failure is otherwise a mid-build
#   ImportError from inside a dependency, which reads as a packer bug rather
#   than a missing dependency on the build machine.
# ---------------------------------------------------------------------------
function(hkp_require_kpack_runtime interp what)
    if(NOT EXISTS "${interp}")
        message(FATAL_ERROR
            "hkp: ${what} does not exist: ${interp}. Set Python3_EXECUTABLE "
            "to an existing interpreter with msgpack and zstandard supplied.")
    endif()

    execute_process(
        COMMAND "${interp}" -c "import msgpack, zstandard"
        RESULT_VARIABLE _rc
        OUTPUT_QUIET
        ERROR_VARIABLE _err)
    if(NOT _rc EQUAL 0)
        string(STRIP "${_err}" _err)
        message(FATAL_ERROR
            "hkp: ${what} cannot import rocm_kpack's runtime dependencies "
            "(msgpack, zstandard), so the pack step would fail mid-build. "
            "rocm_kpack is used from a source tree, so pip never installs the "
            "dependencies it declares -- install them into the interpreter at "
            "${interp}:\n"
            "    ${interp} -m pip install 'msgpack>=1.0.0' 'zstandard>=0.20.0'\n"
            "or configure with -DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF (ON by default) "
            "to build without descriptor packaging. Python said: ${_err}")
    endif()
endfunction()

# ---------------------------------------------------------------------------
# hkp_rocke_wheel_python_interp(<out_interp> <out_ready> <out_python_dir> <wheel_stamp>)
#   Install the exact local rocke + rocke_library wheels into a build-owned import
#   directory, using the supplied Python3_EXECUTABLE and its existing pip/runtime
#   dependencies. ROCKE_BUILD_PYENV ON supplies wheels via rocke-wheels; OFF uses
#   ROCKE_WHEEL_DIR. Neither mode installs anything into the supplied environment.
#
#   Wheel-content changes trigger replacement. Clear the owned directory
#   first so removed modules cannot survive same-version replacement. Readiness
#   lives inside it and is published only after imports succeed: deleting the
#   tree or interrupting a refresh cannot leave a valid external stamp.
#
#   --no-index and --no-deps restrict pip to the two local inputs. Missing runtime
#   dependencies are errors, not permission to acquire them. The supplied Python
#   retains its normal startup behavior, including .pth and enabled user-site
#   processing; a scoped PYTHONPATH prepend selects the private wheels.
# ---------------------------------------------------------------------------
function(hkp_rocke_wheel_python_interp out_interp out_ready out_python_dir wheel_stamp)
    set(_python_dir "${CMAKE_CURRENT_BINARY_DIR}/hkp-rocke-python")
    set(_ready "${_python_dir}/.installed")
    set(_platform_wheel
        "${ROCKE_WHEEL_DIR}/rocke-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")
    set(_library_wheel
        "${ROCKE_WHEEL_DIR}/rocke_library-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")

    hkp_require_kpack_runtime("${Python3_EXECUTABLE}" "the supplied interpreter")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pip --version
        RESULT_VARIABLE _pip_rc
        OUTPUT_QUIET
        ERROR_VARIABLE _pip_err)
    if(NOT _pip_rc EQUAL 0)
        string(STRIP "${_pip_err}" _pip_err)
        message(FATAL_ERROR
            "hkp: ${Python3_EXECUTABLE} cannot run pip, which installs the rocke "
            "wheels because HIPKERNELPROVIDER_ENABLE_ROCKE is ON. Supply pip in "
            "this interpreter's environment, set Python3_EXECUTABLE to an existing "
            "interpreter with pip, msgpack and zstandard, or configure with "
            "-DHIPKERNELPROVIDER_ENABLE_ROCKE=OFF to pack without rocKE. Packaging "
            "does not bootstrap pip or acquire runtime dependencies.\n"
            "Python said: ${_pip_err}")
    endif()

    set(_import_env "ROCKE_BACKEND=python" "ROCKE_CPP_STRICT=1")
    if(HIPKERNELPROVIDER_ROCKE_COMGR_LIB)
        list(APPEND _import_env "ROCKE_COMGR_LIB=${HIPKERNELPROVIDER_ROCKE_COMGR_LIB}")
    endif()
    add_custom_command(
        OUTPUT "${_ready}"
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_python_dir}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_python_dir}"
        COMMAND "${Python3_EXECUTABLE}" -m pip --disable-pip-version-check install
                --no-index --no-deps --no-cache-dir --target "${_python_dir}"
                "${_platform_wheel}" "${_library_wheel}"
        COMMAND "${CMAKE_COMMAND}" -E env ${_import_env}
                --modify "PYTHONPATH=path_list_prepend:${_python_dir}" --
                "${Python3_EXECUTABLE}" -c "import rocke, kernels, msgpack, zstandard"
        COMMAND "${CMAKE_COMMAND}" -E touch "${_ready}"
        DEPENDS "${Python3_EXECUTABLE}" "${wheel_stamp}" "${HKP_WHEEL_DIGEST_TOOL}"
        COMMENT "hkp: installing local rocke wheels into the private import directory"
        VERBATIM)

    add_custom_target(hkp_rocke_wheel_python_interp ALL DEPENDS "${_ready}"
                      COMMENT "hkp: preparing rocke wheel imports")
    add_dependencies(hkp_rocke_wheel_python_interp hkp_rocke_wheel_digest)
    set(${out_interp} "${Python3_EXECUTABLE}" PARENT_SCOPE)
    set(${out_ready} "${_ready}" PARENT_SCOPE)
    set(${out_python_dir} "${_python_dir}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_require_ingestor_toolchain(<out_arches>)
#   Assert what the ingestor needs to pack anything -- a HIP compiler, a
#   non-empty gfx list, and, when HIPKERNELPROVIDER_ENABLE_ROCKE is ON, the
#   rocke wheel supply -- and return the architecture list. Set
#   HKP_HIP_COMPILER, HKP_HIP_PATH and HKP_DEVICE_LIB_PATH as side effects.
#
#   Without a HIP compiler or a gfx list the packer creates no output root at
#   all, and a consumer of a packed root reports that as a broken layout rather
#   than as a missing prerequisite. A missing wheel supply surfaces later
#   still, inside the private wheel installation or import. Fail here for all
#   three instead, and name the remedy.
#
#   The wheel check covers SUPPLY, not importability. The private directory
#   hkp_rocke_wheel_python_interp populates does not exist until the build runs;
#   imports are asserted there under the environment the pack step will use.
#   With rocKE disabled no wheel exists or is wanted: the hip producer runs
#   alone, and the pack step is told to drop the rocke kind, so rocKE UKDs prune
#   like arch-pruned ones.
# ---------------------------------------------------------------------------
# cmake-lint: disable=R0912
function(hkp_require_ingestor_toolchain out_arches)
    # Resolve the HIP compiler. CMAKE_HIP_COMPILER is preferred (set by
    # TheRock's toolchain); CMAKE_CXX_COMPILER is the fallback and the
    # typical path outside TheRock.
    if(CMAKE_HIP_COMPILER)
        set(HKP_HIP_COMPILER "${CMAKE_HIP_COMPILER}" PARENT_SCOPE)
        set(HKP_HIP_COMPILER "${CMAKE_HIP_COMPILER}")
    elseif(CMAKE_CXX_COMPILER)
        set(HKP_HIP_COMPILER "${CMAKE_CXX_COMPILER}" PARENT_SCOPE)
        set(HKP_HIP_COMPILER "${CMAKE_CXX_COMPILER}")
    else()
        message(FATAL_ERROR
            "hkp: HIPDNN_ENABLE_KERNEL_INGESTOR is ON (the default) and requires "
            "a HIP compiler to compile the kernels it packs, but neither "
            "CMAKE_HIP_COMPILER nor CMAKE_CXX_COMPILER is set. Set one of "
            "them to clang++/amdclang++, or configure with "
            "-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF.")
    endif()

    # Derive --hip-path from find_package(hip)'s hip_DIR.
    if(hip_DIR)
        get_filename_component(HKP_HIP_PATH "${hip_DIR}/../../.." ABSOLUTE)
    else()
        set(HKP_HIP_PATH "")
    endif()
    set(HKP_HIP_PATH "${HKP_HIP_PATH}" PARENT_SCOPE)

    # Derive --hip-device-lib-path from the compiler location.
    get_filename_component(_compiler_dir "${HKP_HIP_COMPILER}" DIRECTORY)
    set(_device_lib_path "${_compiler_dir}/../amdgcn/bitcode")
    if(IS_DIRECTORY "${_device_lib_path}")
        get_filename_component(HKP_DEVICE_LIB_PATH "${_device_lib_path}" ABSOLUTE)
    else()
        set(HKP_DEVICE_LIB_PATH "")
    endif()
    set(HKP_DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}" PARENT_SCOPE)

    if(HIPKERNELPROVIDER_ENABLE_ROCKE)
        if(NOT ROCKE_WHEEL_DIR OR NOT ROCKE_WHEEL_VERSION)
            message(FATAL_ERROR
                "hkp: HIPKERNELPROVIDER_ENABLE_ROCKE is ON and requires the rocke "
                "wheels to pack rocKE kernels, but ROCKE_WHEEL_DIR "
                "(${ROCKE_WHEEL_DIR}) and ROCKE_WHEEL_VERSION "
                "(${ROCKE_WHEEL_VERSION}) are not both set. Leave "
                "ROCKE_BUILD_PYENV=ON to have the build produce the wheels and set "
                "both variables, with ROCKE_BUILD_PYENV=OFF set ROCKE_WHEEL_DIR "
                "and ROCKE_WHEEL_VERSION to the wheels you supply, or configure "
                "with -DHIPKERNELPROVIDER_ENABLE_ROCKE=OFF to pack without rocKE.")
        endif()

        # ROCKE_BUILD_PYENV=ON makes the wheels build outputs, absent until the build
        # runs. Only with it OFF are they inputs, and only then can they be checked.
        if(NOT ROCKE_BUILD_PYENV)
            set(_platform_wheel
                "${ROCKE_WHEEL_DIR}/rocke-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")
            set(_library_wheel
                "${ROCKE_WHEEL_DIR}/rocke_library-${ROCKE_WHEEL_VERSION}-py3-none-any.whl")
            if(NOT EXISTS "${_platform_wheel}" OR NOT EXISTS "${_library_wheel}")
                message(FATAL_ERROR
                    "hkp: HIPKERNELPROVIDER_ENABLE_ROCKE is ON and ROCKE_BUILD_PYENV "
                    "is OFF, so the rocke wheels must be supplied, but "
                    "ROCKE_WHEEL_DIR (${ROCKE_WHEEL_DIR}) does not hold both of:\n"
                    "    rocke-${ROCKE_WHEEL_VERSION}-py3-none-any.whl\n"
                    "    rocke_library-${ROCKE_WHEEL_VERSION}-py3-none-any.whl\n"
                    "Point ROCKE_WHEEL_DIR at a directory holding both, correct "
                    "ROCKE_WHEEL_VERSION, set ROCKE_BUILD_PYENV=ON to build them, or "
                    "configure with -DHIPKERNELPROVIDER_ENABLE_ROCKE=OFF to pack "
                    "without rocKE.")
            endif()
        endif()
    endif()

    hkp_selected_arches(_arches _arch_source _rejected)
    if(_arches)
        set(${out_arches} "${_arches}" PARENT_SCOPE)
        return()
    endif()
    if(_rejected)
        list(JOIN _rejected ", " _rejected_csv)
        message(FATAL_ERROR
            "hkp: HIPDNN_ENABLE_KERNEL_INGESTOR is ON and requires at least one "
            "concrete gfx architecture to pack for, but every target in "
            "${_arch_source} was unusable: ${_rejected_csv}. These are not concrete "
            "gfx architectures and cannot reach hipcc --offload-arch, so packaging "
            "would produce an EMPTY descriptor tree. Name real gfx architectures "
            "(e.g. gfx942) in ${_arch_source}. A family name like gfx94X-dcgpu is "
            "valid only for the ROCm wheel extra, never for ${_arch_source}.")
    endif()
    if(_arch_source)
        message(FATAL_ERROR
            "hkp: HIPDNN_ENABLE_KERNEL_INGESTOR is ON (the default) and requires "
            "at least one concrete gfx architecture to pack for, but "
            "${_arch_source} (${${_arch_source}}) resolves to an empty "
            "architecture list. Name concrete gfx architectures in "
            "${_arch_source} (for example -D${_arch_source}=gfx942), or configure "
            "with -DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF.")
    endif()
    message(FATAL_ERROR
        "hkp: HIPDNN_ENABLE_KERNEL_INGESTOR is ON (the default) and requires "
        "at least one concrete gfx architecture to pack for, but neither "
        "GPU_TARGETS nor AMDGPU_TARGETS is set (find_package(hip) sets "
        "GPU_TARGETS only when it detects a GPU on this machine), so the "
        "architecture list is empty. Configure with -DGPU_TARGETS=<arch> "
        "naming the gfx architectures to pack for (for example "
        "-DGPU_TARGETS=gfx942), or with -DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF.")
endfunction()

# ---------------------------------------------------------------------------
# _hkp_resolve_production_root(<out_var>)
#   Declare the overridable production source root and resolve it to a path or to empty.
#   Empty is the dormant case and not an error; a value that is set but is not a
#   directory is fatal.
# ---------------------------------------------------------------------------
function(_hkp_resolve_production_root out_var)
    set(HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT
        "${HIPKERNELPROVIDER_PRODUCTION_DESCRIPTOR_SOURCE_ROOT}" CACHE PATH
        "The authored source root the production pack step compiles from, \
defaulting to the provider's in-tree shipped descriptors. Walked recursively; child \
folders under it scope the content (hip/, rocKE/, per-integration folders) and each \
descriptor's authored subpath is preserved into the staged and installed trees. A root \
holding nothing to pack for this build, like an empty value, leaves production \
packaging dormant.")

    set(${out_var} "" PARENT_SCOPE)

    if(HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT)
        if(NOT IS_DIRECTORY "${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}")
            message(FATAL_ERROR
                "hkp: HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT is set but is "
                "not a directory: ${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}")
        endif()
        set(${out_var} "${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}" PARENT_SCOPE)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# _hkp_resolve_op_schema_registry()
#   Declare HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY, the op-schema registry every root
#   resolves UED graph patterns against.
#
#   Configure does not fail when the registry is unavailable. Only a descriptor with a
#   graph_match `nodes` pattern reads it; a `native` one never does, and every shipped
#   descriptor is `native`. A registry that is empty, or that names a missing file, is
#   reported with a STATUS line, and the first root that holds a `nodes` pattern fails
#   with the reason (_hkp_root_probe). For an empty registry the reason is recorded in
#   the global property HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE, which
#   _hkp_op_schema_registry_env() forwards to every tool that resolves patterns.
#
#   The default is the registry that matches the hipDNN this provider builds against,
#   since the runtime header the matcher runs on comes from that hipDNN. An installed
#   hipDNN built with HIPDNN_ENABLE_KERNEL_INGESTOR (imported hipdnn_flatbuffers_sdk
#   target) names its registry, under <prefix>/share/hipdnn_flatbuffers_sdk/, through
#   its package config. An in-tree hipDNN, or a build without the target, uses the copy
#   generated and committed beside the repository's graph schemas. This function is the
#   source of truth for a configured build. hkp_pack's DEFAULT_OP_SCHEMA_REGISTRY
#   (graph_pattern.py) names the same committed copy for runs that get no registry from
#   CMake, and must stay equal to the fallback here.
#
#   The default is recomputed on every configure. A cached value that equals the default
#   the previous configure computed was never overridden, so it follows the new default
#   when the build is reconfigured against a different hipDNN. Any other value was set by
#   the user and is kept, including one present on the first configure (an empty one
#   too). A value equal to the default cannot be told apart from it: given on the first
#   configure, it is kept on that configure and then follows later defaults.
# ---------------------------------------------------------------------------
function(_hkp_resolve_op_schema_registry)
    get_filename_component(_default
        "${HKP_PKG_DIR}/../../../projects/hipdnn/flatbuffers_sdk/op_schema_registry.json"
        ABSOLUTE)
    if(TARGET hipdnn_flatbuffers_sdk)
        get_target_property(_flatbuffers_sdk_imported hipdnn_flatbuffers_sdk IMPORTED)
        if(_flatbuffers_sdk_imported)
            # The package config sets the variable only for a hipDNN built with
            # HIPDNN_ENABLE_KERNEL_INGESTOR. Otherwise there is no registry to default to.
            set(_default "")
            if(DEFINED HIPDNN_FLATBUFFERS_SDK_OP_SCHEMA_REGISTRY)
                set(_default "${HIPDNN_FLATBUFFERS_SDK_OP_SCHEMA_REGISTRY}")
            endif()
        else()
            get_target_property(_flatbuffers_sdk_dir hipdnn_flatbuffers_sdk SOURCE_DIR)
            set(_default "${_flatbuffers_sdk_dir}/op_schema_registry.json")
        endif()
    endif()
    # A FILEPATH cache entry is stored with forward slashes, the INTERNAL marker below
    # verbatim. Normalize once so the two compare equal for a native Windows path.
    if(_default)
        cmake_path(SET _default NORMALIZE "${_default}")
    endif()

    if(NOT DEFINED CACHE{HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}
       OR (DEFINED CACHE{_HKP_OP_SCHEMA_REGISTRY_DEFAULT}
           AND "$CACHE{HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}" STREQUAL
               "$CACHE{_HKP_OP_SCHEMA_REGISTRY_DEFAULT}"))
        set(HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY "${_default}"
            CACHE FILEPATH
            "The op-schema registry JSON that UED graph_match.nodes patterns resolve \
against when descriptors are packed. Defaults to the registry of the hipDNN the \
provider builds against."
            FORCE)
    endif()
    set(_HKP_OP_SCHEMA_REGISTRY_DEFAULT "${_default}" CACHE INTERNAL
        "The HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY default the last configure computed.")

    set_property(GLOBAL PROPERTY HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE "")
    if(NOT HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY)
        if(_default)
            string(CONCAT _reason
                "HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY is empty. Set it to the "
                "op_schema_registry.json of the hipDNN this provider builds against.")
        else()
            if(hipdnn_flatbuffers_sdk_DIR)
                set(_where "hipDNN at ${hipdnn_flatbuffers_sdk_DIR}")
            else()
                set(_where "The installed hipDNN")
            endif()
            # No semicolon: the text travels in a CMake list of environment entries.
            string(CONCAT _reason
                "${_where} was built with HIPDNN_ENABLE_KERNEL_INGESTOR=OFF (or "
                "predates the op-schema registry). Rebuild it or set "
                "HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY.")
        endif()
        set_property(GLOBAL PROPERTY HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE "${_reason}")
        message(STATUS
            "hkp: no op-schema registry is available, so descriptors with a "
            "graph_match `nodes` pattern cannot be packed. ${_reason}")
    elseif(NOT EXISTS "${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")
        message(STATUS
            "hkp: the op-schema registry does not exist: "
            "'${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}'. Descriptors with a "
            "graph_match `nodes` pattern cannot be packed until "
            "HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY names the op_schema_registry.json of "
            "the hipDNN this provider builds against.")
    endif()
endfunction()

# ---------------------------------------------------------------------------
# _hkp_op_schema_registry_env(<out_var>)
#   The `cmake -E env` arguments that give a process running the packer's pattern
#   resolution the build's registry: HKP_OP_SCHEMA_REGISTRY=<path> when the registry
#   is set. Otherwise the variable is unset, so one in the caller's environment cannot
#   stand in for the registry the build lacks, and HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE
#   carries the reason from _hkp_resolve_op_schema_registry() when there is one.
#   Before that function has run there is no reason, and the packer falls back to the
#   repository's registry.
#
#   Every configure-time and build-time tool that loads descriptors takes its registry
#   from here, so no one of them reads a different registry from the pack step.
# ---------------------------------------------------------------------------
function(_hkp_op_schema_registry_env out_var)
    set(_env "")
    if(HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY)
        list(APPEND _env
             "HKP_OP_SCHEMA_REGISTRY=${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")
    else()
        list(APPEND _env "--unset=HKP_OP_SCHEMA_REGISTRY")
        get_property(_unavailable GLOBAL PROPERTY HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE)
        if(_unavailable)
            list(APPEND _env "HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE=${_unavailable}")
        endif()
    endif()
    set(${out_var} "${_env}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_op_schema_registry_inputs(<out_var>)
#   The registry as a file-level input, or empty when there is no such file. Neither a
#   configure dependency nor a DEPENDS entry may name a file that does not exist: the
#   generator treats it as a missing input with no rule to build it.
# ---------------------------------------------------------------------------
function(_hkp_op_schema_registry_inputs out_var)
    set(_inputs "")
    if(HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY
       AND EXISTS "${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")
        set(_inputs "${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")
    endif()
    set(${out_var} "${_inputs}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_resolve_product_pack_jobs(<out_var>)
#   Declare HIPKERNELPROVIDER_PRODUCT_PACK_JOBS and resolve it to the arguments the
#   production root is wired with: `PACK_JOBS <n>` when it is set, nothing when it is
#   empty, so the packer sizes its own pool. Only the production root reads it; the test
#   roots keep their pinned caps. Anything but empty or a positive integer is fatal here
#   rather than at pack time, where HKP_PACK_JOBS would reject it mid-build.
# ---------------------------------------------------------------------------
function(_hkp_resolve_product_pack_jobs out_var)
    set(HIPKERNELPROVIDER_PRODUCT_PACK_JOBS "" CACHE STRING
        "Worker processes the production descriptor pack may spawn (HKP_PACK_JOBS for \
the production root only). Empty lets the packer size its pool against the machine.")

    set(${out_var} "" PARENT_SCOPE)
    if("${HIPKERNELPROVIDER_PRODUCT_PACK_JOBS}" STREQUAL "")
        return()
    endif()
    if(NOT HIPKERNELPROVIDER_PRODUCT_PACK_JOBS MATCHES "^[0-9]+$"
       OR HIPKERNELPROVIDER_PRODUCT_PACK_JOBS LESS 1)
        message(FATAL_ERROR
            "hkp: HIPKERNELPROVIDER_PRODUCT_PACK_JOBS must be empty or an integer of 1 "
            "or more, got '${HIPKERNELPROVIDER_PRODUCT_PACK_JOBS}'.")
    endif()
    set(${out_var} PACK_JOBS "${HIPKERNELPROVIDER_PRODUCT_PACK_JOBS}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_disabled_families(<out_var>)
#   The folders of HKP_DESCRIPTOR_FAMILIES whose option is OFF in this build. An entry
#   that is not `<folder>=<option>`, or whose option is not defined, is a configure error.
# ---------------------------------------------------------------------------
function(_hkp_disabled_families out_var)
    set(_folders "")
    foreach(_family IN LISTS HKP_DESCRIPTOR_FAMILIES)
        string(REPLACE "=" ";" _pair "${_family}")
        list(LENGTH _pair _pair_length)
        list(GET _pair 0 _folder)
        list(GET _pair -1 _option)
        if(NOT _pair_length EQUAL 2 OR "${_folder}" STREQUAL "" OR "${_option}" STREQUAL "")
            message(FATAL_ERROR
                "hkp: HKP_DESCRIPTOR_FAMILIES entry '${_family}' is not of the form "
                "<folder>=<option>.")
        endif()
        if(NOT DEFINED ${_option})
            message(FATAL_ERROR
                "hkp: HKP_DESCRIPTOR_FAMILIES entry '${_family}' names option "
                "'${_option}', which is not defined, so its folder '${_folder}' would be "
                "excluded silently. Define the option before wiring packaging.")
        endif()
        if(NOT ${_option})
            list(APPEND _folders "${_folder}")
        endif()
    endforeach()
    set(${out_var} "${_folders}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_root_probe(<out_shipped> <out_offered> <out_offered_by_arch> <out_ok> <root> <arches>
#                 <exclude_folders> <disabled_kinds>)
#   What a pack of <root> would ship, asked of the packer: its own load_flat_input(),
#   shipped_engines(), offered_engines() and offered_engines_by_arch(), with the same
#   excluded folders, disabled kinds (bare kind names) and op-schema registry
#   (_hkp_op_schema_registry_env) the pack step gets, run under the base interpreter.
#
#   <out_ok> is TRUE when the packer answered. Then <out_shipped> is JSON
#   {"<arch>": ["<engine name>", ...]}, where every arch mapping to an empty list is a
#   root with nothing to pack; <out_offered> is the CMake list of engine names the root
#   carries for any arch at all; and <out_offered_by_arch> is JSON like <out_shipped> for
#   every arch the root's descriptors or the generic-targets table name. The last two are
#   independent of <arches>.
#
#   Asked of the packer rather than mirrored here: what survives turns on the KDP arch
#   list, each UKD's own arch list, standalone-UKD resolution and the filters, and
#   CMake's JSON reader takes seconds per configure on a KDP of a few hundred UKDs.
#
#   When the packer cannot answer -- a malformed root, an interpreter that cannot run
#   it -- <out_ok> is FALSE, both answers are empty, and a STATUS line carries the
#   packer's own reason. Callers then wire the root, so the pack reports what is wrong
#   with it. A root whose `nodes` pattern needs an op-schema registry that is unavailable
#   (_hkp_resolve_op_schema_registry), unreadable or malformed is the exception: the
#   probe fails configure with the packer's reason, since no pack of the root can
#   succeed until the registry is fixed. A root without such a pattern never reads the
#   registry.
#
#   Every descriptor under <root> the packer reads is a configure dependency, as is
#   the op-schema registry, since the answer depends on their contents.
# ---------------------------------------------------------------------------
# cmake-lint: disable=R0913
function(_hkp_root_probe out_shipped out_offered out_offered_by_arch out_ok root arches
         exclude_folders disabled_kinds)
    set(${out_shipped} "" PARENT_SCOPE)
    set(${out_offered} "" PARENT_SCOPE)
    set(${out_offered_by_arch} "{}" PARENT_SCOPE)
    set(${out_ok} FALSE PARENT_SCOPE)

    file(GLOB_RECURSE _descriptors CONFIGURE_DEPENDS "${root}/*.json")
    _hkp_filter_inputs(_descriptors "${root}" "${_descriptors}" "${exclude_folders}")
    _hkp_op_schema_registry_inputs(_registry_inputs)
    set_property(
        DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_descriptors} ${_registry_inputs})
    _hkp_op_schema_registry_env(_registry_env)

    # Each list travels as one prefixed argument, so an empty list is still an argument.
    string(REPLACE ";" "," _arch_csv "${arches}")
    string(REPLACE ";" "," _folder_csv "${exclude_folders}")
    string(REPLACE ";" "," _kind_csv "${disabled_kinds}")
    set(_probe_py "import json, sys
from hkp_pack.descriptors import load_flat_input
from hkp_pack.errors import HkpPackError, OpSchemaRegistryError
from hkp_pack.generic_targets import GenericTargets
from hkp_pack.pipeline import offered_engines, offered_engines_by_arch, shipped_engines
lists = {k: tuple(v for v in rest.split(',') if v)
         for k, _, rest in (a.partition('=') for a in sys.argv[3:])}
try:
    flat = load_flat_input(sys.argv[1], GenericTargets.load(sys.argv[2]),
                           log=lambda *_args: None,
                           exclude_folders=lists['folders'],
                           disabled_kinds=lists['kinds'])
    print(json.dumps({'shipped': shipped_engines(flat, lists['arches']),
                      'offered': offered_engines(flat),
                      'offered_by_arch': offered_engines_by_arch(flat)}))
except OpSchemaRegistryError as exc:
    print(exc, file=sys.stderr)
    sys.exit(4)
except HkpPackError as exc:
    sys.exit(str(exc))
")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${HKP_PYTHON_ROOT}"
                ${_registry_env} --
                "${Python3_EXECUTABLE}" -c "${_probe_py}" "${root}"
                "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}"
                "arches=${_arch_csv}" "folders=${_folder_csv}" "kinds=${_kind_csv}"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err_text
        OUTPUT_STRIP_TRAILING_WHITESPACE)

    if(_rc EQUAL 4)
        string(STRIP "${_err_text}" _err_text)
        message(FATAL_ERROR
            "hkp: root '${root}' holds a graph_match `nodes` pattern, which resolves "
            "against the op-schema registry, and the registry cannot be used: "
            "${_err_text}")
    endif()

    set(_answered FALSE)
    if(_rc EQUAL 0)
        string(JSON _type ERROR_VARIABLE _json_err TYPE "${_out}")
        if(NOT _json_err AND _type STREQUAL "OBJECT")
            set(_answered TRUE)
        else()
            set(_err_text "the probe printed no JSON object")
        endif()
    endif()

    if(NOT _answered)
        # The packer's own reason is the last non-empty line of stderr. The text is
        # never split as a CMake list: a message may itself contain `;`.
        string(REGEX MATCH "[^\n]+\n*$" _last "${_err_text}")
        string(STRIP "${_last}" _last)
        message(STATUS
            "hkp: could not ask the packer what '${root}' ships (${_last}); wiring it "
            "so the pack reports the problem")
        return()
    endif()

    string(JSON _shipped GET "${_out}" shipped)
    string(JSON _offered_by_arch GET "${_out}" offered_by_arch)
    set(_offered "")
    string(JSON _count LENGTH "${_out}" offered)
    if(_count GREATER 0)
        math(EXPR _last_index "${_count} - 1")
        # cmake-lint: disable=E1120
        foreach(_i RANGE ${_last_index})
            string(JSON _engine GET "${_out}" offered ${_i})
            list(APPEND _offered "${_engine}")
        endforeach()
    endif()
    set(${out_ok} TRUE PARENT_SCOPE)
    set(${out_shipped} "${_shipped}" PARENT_SCOPE)
    set(${out_offered} "${_offered}" PARENT_SCOPE)
    set(${out_offered_by_arch} "${_offered_by_arch}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_shipped_engines_for_arch(<out_var> <shipped-json> <arch>)
#   The engine names <shipped-json> (from _hkp_root_probe) lists for <arch>.
# ---------------------------------------------------------------------------
function(_hkp_shipped_engines_for_arch out_var shipped arch)
    set(_engines "")
    string(JSON _count ERROR_VARIABLE _err LENGTH "${shipped}" "${arch}")
    if(NOT _err AND _count GREATER 0)
        math(EXPR _last "${_count} - 1")
        # cmake-lint: disable=E1120
        foreach(_i RANGE ${_last})
            string(JSON _engine GET "${shipped}" "${arch}" ${_i})
            list(APPEND _engines "${_engine}")
        endforeach()
    endif()
    set(${out_var} "${_engines}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_root_ships_engine_for_arch(<out> <root> <engine> <arch>)
#   TRUE when this configuration actually ships <engine> for <arch> from the pack target
#   <root>: <root> is wired, <arch> is among the architectures it was wired for, and what
#   that pack ships for <arch> includes <engine>.
#
#   Arch-aware, for registrations that install into the <arch> shard and are pruned with
#   it (the census, the external and the gpu_ref checks). Host and test sources outside
#   the arch content must not read it: they use hkp_product_offers_engine().
#
#   Evaluated fresh each configure and held in no cache entry, so every registration that
#   depends on the bundle turns on the same answer.
#
#   The third conjunct is the packer's own answer, taken after excluded folders and
#   disabled kinds: <root> carries whatever its production source root points at (for
#   `product`, HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT), and a build pointed at another
#   bundle, or one that filters this engine's kernels out, must not register its tests. A
#   probe that could not answer reads as HIPKERNELPROVIDER_ENABLE_ROCKE: the bundle is
#   rocKE content, and the pack then reports what is wrong with the root.
# ---------------------------------------------------------------------------
function(_hkp_root_ships_engine_for_arch out_var root engine arch)
    set(${out_var} FALSE PARENT_SCOPE)

    get_property(_labels GLOBAL PROPERTY HKP_PACK_LABELS)
    if(NOT "${root}" IN_LIST _labels)
        return()
    endif()

    get_property(_arches GLOBAL PROPERTY HKP_PACK_ARCHES_${root})
    if(NOT "${arch}" IN_LIST _arches)
        return()
    endif()

    get_property(_probe_ok GLOBAL PROPERTY HKP_PACK_PROBE_OK_${root})
    if(NOT _probe_ok)
        set(${out_var} "${HIPKERNELPROVIDER_ENABLE_ROCKE}" PARENT_SCOPE)
        return()
    endif()

    get_property(_shipped GLOBAL PROPERTY HKP_PACK_SHIPPED_ENGINES_${root})
    _hkp_shipped_engines_for_arch(_engines "${_shipped}" "${arch}")
    if("${engine}" IN_LIST _engines)
        set(${out_var} TRUE PARENT_SCOPE)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# hkp_product_ships_engine_for_arch(<out> <engine> <arch>)
#   _hkp_root_ships_engine_for_arch() for the `product` pack target.
# ---------------------------------------------------------------------------
function(hkp_product_ships_engine_for_arch out_var engine arch)
    _hkp_root_ships_engine_for_arch(_ships product "${engine}" "${arch}")
    set(${out_var} "${_ships}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_product_shard_arches(<out>)
#   The architectures the `product` pack target is wired for that it stages a shard for,
#   in wiring order: those whose shard ships at least one engine. The packer stages no
#   directory for an architecture no enabled engine ships for, so a census reading whatever
#   the shard holds, rather than one bundle's inventory, registers at these: an entry for
#   any other architecture fails its preflight before a case runs. Empty when `product` is
#   not wired.
#
#   Arch-aware like hkp_product_ships_engine_for_arch(), and like it a probe that could not
#   answer reads as HIPKERNELPROVIDER_ENABLE_ROCKE, here for every wired architecture.
# ---------------------------------------------------------------------------
function(hkp_product_shard_arches out_var)
    set(${out_var} "" PARENT_SCOPE)

    get_property(_labels GLOBAL PROPERTY HKP_PACK_LABELS)
    if(NOT "product" IN_LIST _labels)
        return()
    endif()

    get_property(_wired GLOBAL PROPERTY HKP_PACK_ARCHES_product)
    get_property(_probe_ok GLOBAL PROPERTY HKP_PACK_PROBE_OK_product)
    if(NOT _probe_ok)
        if(HIPKERNELPROVIDER_ENABLE_ROCKE)
            set(${out_var} "${_wired}" PARENT_SCOPE)
        endif()
        return()
    endif()

    get_property(_shipped GLOBAL PROPERTY HKP_PACK_SHIPPED_ENGINES_product)
    set(_arches "")
    foreach(_arch IN LISTS _wired)
        _hkp_shipped_engines_for_arch(_engines "${_shipped}" "${_arch}")
        if(_engines)
            list(APPEND _arches "${_arch}")
        endif()
    endforeach()
    set(${out_var} "${_arches}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_product_engines_by_arch(<out_known> <out_pairs>)
#   What a `product` shard of each architecture carries, from the packer's own answer:
#   <out_pairs> is a list of `<arch>=<engine name>` for every architecture the product
#   root's descriptors or the generic-targets table name (offered_engines_by_arch()), in
#   architecture order. <out_known> is TRUE when that answer exists, FALSE when `product`
#   is neither wired nor recorded dormant, was never probed, or its probe could not
#   answer; <out_pairs> is then empty.
#
#   Arch-agnostic like hkp_product_offers_engine(): it never reads GPU_TARGETS, so a host
#   or test binary that compiles it in is the same for every target (TheRock packages the
#   census binary as target-neutral). For an architecture this build packs, the entry
#   equals what its shard ships. A census holding an engine to being in its shard reads
#   this rather than mirroring the packer's filters.
# ---------------------------------------------------------------------------
function(hkp_product_engines_by_arch out_known out_pairs)
    set(${out_known} FALSE PARENT_SCOPE)
    set(${out_pairs} "" PARENT_SCOPE)

    get_property(_labels GLOBAL PROPERTY HKP_PACK_LABELS)
    get_property(_dormant GLOBAL PROPERTY HKP_PACK_DORMANT_LABELS)
    if(NOT "product" IN_LIST _labels AND NOT "product" IN_LIST _dormant)
        return()
    endif()
    get_property(_probe_ok GLOBAL PROPERTY HKP_PACK_PROBE_OK_product)
    if(NOT _probe_ok)
        return()
    endif()

    get_property(_by_arch GLOBAL PROPERTY HKP_PACK_OFFERED_BY_ARCH_product)
    set(_pairs "")
    string(JSON _count ERROR_VARIABLE _err LENGTH "${_by_arch}")
    if(NOT _err AND _count GREATER 0)
        math(EXPR _last "${_count} - 1")
        # cmake-lint: disable=E1120
        foreach(_i RANGE ${_last})
            string(JSON _arch MEMBER "${_by_arch}" ${_i})
            _hkp_shipped_engines_for_arch(_engines "${_by_arch}" "${_arch}")
            foreach(_engine IN LISTS _engines)
                list(APPEND _pairs "${_arch}=${_engine}")
            endforeach()
        endforeach()
    endif()
    set(${out_known} TRUE PARENT_SCOPE)
    set(${out_pairs} "${_pairs}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_gfx950_attention_dense_available(<out>)
#   hkp_product_ships_engine_for_arch() for hipkernel:Gfx950AttentionDense on gfx950.
# ---------------------------------------------------------------------------
function(hkp_gfx950_attention_dense_available out_var)
    hkp_product_ships_engine_for_arch(_available "hipkernel:Gfx950AttentionDense" gfx950)
    set(${out_var} "${_available}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_gfx942_attention_unified_3d_available(<out>)
#   hkp_product_ships_engine_for_arch() for hipkernel:Gfx942AttentionUnified3d on gfx942.
# ---------------------------------------------------------------------------
function(hkp_gfx942_attention_unified_3d_available out_var)
    hkp_product_ships_engine_for_arch(_available "hipkernel:Gfx942AttentionUnified3d" gfx942)
    set(${out_var} "${_available}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_product_offers_engine(<out_var> <engine>)
#   TRUE when the `product` root, under this build's excluded folders and disabled
#   kinds, carries <engine> for any arch its descriptors are authored for.
#
#   Arch-agnostic: it reads what the root offers, never GPU_TARGETS, because it gates
#   host and test content outside the arch content, which must work with another build's
#   arch content. Registrations that ship in a per-arch shard use
#   hkp_product_ships_engine_for_arch() instead.
#
#   FALSE when `product` is neither wired nor recorded dormant, and when it was never
#   probed (an empty root). A probe that could not answer reads as
#   HIPKERNELPROVIDER_ENABLE_ROCKE.
# ---------------------------------------------------------------------------
function(hkp_product_offers_engine out_var engine)
    set(${out_var} FALSE PARENT_SCOPE)

    get_property(_labels GLOBAL PROPERTY HKP_PACK_LABELS)
    get_property(_dormant GLOBAL PROPERTY HKP_PACK_DORMANT_LABELS)
    if(NOT "product" IN_LIST _labels AND NOT "product" IN_LIST _dormant)
        return()
    endif()

    get_property(_probed GLOBAL PROPERTY HKP_PACK_PROBE_OK_product SET)
    if(NOT _probed)
        return()
    endif()

    get_property(_probe_ok GLOBAL PROPERTY HKP_PACK_PROBE_OK_product)
    if(NOT _probe_ok)
        set(${out_var} "${HIPKERNELPROVIDER_ENABLE_ROCKE}" PARENT_SCOPE)
        return()
    endif()

    get_property(_offered GLOBAL PROPERTY HKP_PACK_OFFERED_ENGINES_product)
    if("${engine}" IN_LIST _offered)
        set(${out_var} TRUE PARENT_SCOPE)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# hkp_gfx950_conv_fwd_aot_available(<out>)
#   The same predicate for the shape-generic AOT-instance engine,
#   hipkernel:Gfx950ConvFwdAot, which ships its own bundle.
# ---------------------------------------------------------------------------
function(hkp_gfx950_conv_fwd_aot_available out_var)
    _hkp_root_ships_engine_for_arch(_ships product "hipkernel:Gfx950ConvFwdAot" gfx950)
    set(${out_var} "${_ships}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_gfx950_conv_fwd_aot_seed_available(<out>)
#   TRUE when the `integration` test root ships hipkernel:Gfx950ConvFwdAotSeed for
#   gfx950: the small seed catalog over hipkernel:Gfx950ConvFwdAot's native code that the
#   integration binary pins instance by instance. Arch-aware, unlike
#   hkp_product_offers_engine(): the test roots are always this build's own content, so
#   a build that does not pack gfx950 has no seed to run against.
# ---------------------------------------------------------------------------
function(hkp_gfx950_conv_fwd_aot_seed_available out_var)
    _hkp_root_ships_engine_for_arch(_ships integration "hipkernel:Gfx950ConvFwdAotSeed" gfx950)
    set(${out_var} "${_ships}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_gfx950_conv_dgrad_aot_available(<out>)
#   The same predicate for the shape-generic AOT-instance backward-data engine,
#   hipkernel:Gfx950ConvDgradAot, which ships its own bundle (the `product` root).
# ---------------------------------------------------------------------------
function(hkp_gfx950_conv_dgrad_aot_available out_var)
    hkp_product_ships_engine_for_arch(_ships "hipkernel:Gfx950ConvDgradAot" gfx950)
    set(${out_var} "${_ships}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_resolve_rocke_args(out_args out_comgr_lib)
#   Resolve the rocKE toolchain once and return the keyword list every pack target is
#   wired with, plus the comgr library the ctest entries forward. Called once for all
#   roots: hkp_rocke_wheel_python_interp declares a custom command OUTPUT and a target,
#   which a second call would duplicate.
# ---------------------------------------------------------------------------
function(_hkp_resolve_rocke_args out_args out_comgr_lib)
    set(HIPKERNELPROVIDER_ROCKE_COMGR_LIB "" CACHE PATH
        "Explicit libamd_comgr for the rocKE producer to load. Forwarded into \
ROCKE_COMGR_LIB for the pack step and the ctest entries. Leave it empty for \
the normal case: the path is then derived from the amd_comgr package, and it \
stays empty only when no usable location can be derived, which configure \
reports and which leaves rocke to resolve comgr by its own search. Set it to \
override that -- needed on Windows, where a System32 amd_comgr.dll can shadow \
the ROCm one. rocke treats the value as the first CANDIDATE and falls through \
when it does not load, so configure asserts that the library which loaded is \
the one named here.")

    set(HIPKERNELPROVIDER_ROCKE_LLVM_FLAVOR "" CACHE STRING
        "LLVM IR flavor the rocKE producer lowers to (llvm20, llvm22, llvm23, llvm24), \
forwarded into ROCKE_LLVM_FLAVOR for the pack step. Leave it empty to let rocke derive \
it from the LLVM of the COMGR it loads. Set it to lower exactly as a catalog was swept: \
the gfx950 conv AOT catalogs were measured as llvm22 on a COMGR of LLVM 22 or newer. An \
unrecognized value is only rejected when the pack step actually runs, not at configure.")

    # Runs before the copy below and before the probe, so the derived value is
    # what both of them see. An explicitly-set value is left alone.
    hkp_default_rocke_comgr_lib()

    # ROCKE_COMGR_LIB is rocke's runtime environment variable, not a CMake variable: the
    # value comes from our own cache entry and is forwarded into the environment rocke
    # reads.
    set(_rocke_comgr_lib "${HIPKERNELPROVIDER_ROCKE_COMGR_LIB}")

    hkp_probe_comgr_resolvable(_comgr_ok _comgr_detail)
    if(NOT _comgr_ok)
        message(FATAL_ERROR
            "hkp: comgr could not be resolved, so no rocKE kernel can be lowered. "
            "HIPKERNELPROVIDER_ENABLE_ROCKE is ON, which makes comgr a requirement "
            "of every descriptor root. comgr ships with ROCm. Set "
            "HIPKERNELPROVIDER_ROCKE_COMGR_LIB to an explicit libamd_comgr, make "
            "one discoverable, or configure with -DHIPKERNELPROVIDER_ENABLE_ROCKE=OFF "
            "to pack without rocKE. Resolver said:\n"
            "${_comgr_detail}")
    endif()
    # The comgr that lowers the kernels decides their code quality, and nothing
    # ties it to the ROCm the plugin is later loaded into: a build configured
    # against an older ROCm silently ships kernels compiled by that ROCm's LLVM.
    list(LENGTH _comgr_detail _comgr_fields)
    if(_comgr_fields EQUAL 3)
        list(GET _comgr_detail 0 _comgr_loaded)
        list(GET _comgr_detail 1 _comgr_llvm)
        list(GET _comgr_detail 2 _comgr_flavor)
        message(STATUS
            "hkp: rocKE kernels are compiled by ${_comgr_loaded} "
            "(LLVM ${_comgr_llvm}, rocKE flavor ${_comgr_flavor})")
        if(_comgr_flavor STREQUAL "llvm20")
            message(WARNING
                "hkp: rocKE kernels will be compiled by an LLVM 20 comgr "
                "(${_comgr_loaded}), i.e. a ROCm 7.0/7.1 toolchain. Kernels "
                "built this way can run far slower than the same kernels built "
                "by the comgr of a current ROCm, so benchmarks and heuristics "
                "measured on this build do not represent what a current ROCm "
                "ships. Set HIPKERNELPROVIDER_ROCKE_COMGR_LIB to the comgr of "
                "the ROCm the plugin will run on.")
        endif()
    endif()
    hkp_rocke_wheel_stamp(_rocke_wheel_stamp)
    hkp_rocke_wheel_python_interp(_rocke_interp _rocke_ready _rocke_python_dir
                                 "${_rocke_wheel_stamp}")

    # One list for every root, so "every root is wired to rocKE identically" is
    # structural rather than six sites that have to agree. COMGR_LIB is appended
    # only when set: an empty element does not survive unquoted expansion, and
    # losing one would shift every following keyword into the wrong slot.
    set(_rocke_args
        ROCKE_INTERP "${_rocke_interp}"
        ROCKE_READY "${_rocke_ready}"
        ROCKE_PYTHON_DIR "${_rocke_python_dir}"
        ROCKE_WHEEL_STAMP "${_rocke_wheel_stamp}")
    if(_rocke_comgr_lib)
        list(APPEND _rocke_args ROCKE_COMGR_LIB "${_rocke_comgr_lib}")
    endif()
    if(HIPKERNELPROVIDER_ROCKE_LLVM_FLAVOR)
        list(APPEND _rocke_args ROCKE_LLVM_FLAVOR "${HIPKERNELPROVIDER_ROCKE_LLVM_FLAVOR}")
    endif()

    set(${out_args} "${_rocke_args}" PARENT_SCOPE)
    set(${out_comgr_lib} "${_rocke_comgr_lib}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_dormant_reason(<out_var> <root> <shipped-json> <arches>)
#   Why a root packs nothing in this configuration, or empty when it is wired:
#   `empty-root`, or `nothing-to-pack` when <shipped-json> (from _hkp_root_probe) lists
#   no engine for any arch -- every descriptor arch-pruned, or in a disabled folder or
#   kind. The same rule for every root, named or inherited. A probe that could not
#   answer leaves the root wired.
# ---------------------------------------------------------------------------
function(_hkp_dormant_reason out_var root shipped arches)
    set(${out_var} "" PARENT_SCOPE)
    if(NOT root)
        set(${out_var} "empty-root" PARENT_SCOPE)
        return()
    endif()
    if(NOT shipped)
        return()
    endif()
    foreach(_arch IN LISTS arches)
        _hkp_shipped_engines_for_arch(_engines "${shipped}" "${_arch}")
        if(_engines)
            return()
        endif()
    endforeach()
    set(${out_var} "nothing-to-pack" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# _hkp_report_dormant(<reason> <name> <root> <arches> <exclude_folders>
#                     <disabled_kinds>)
#   The STATUS line for a _hkp_dormant_reason() verdict. It names the arch list, the
#   excluded folders that exist under <root> and the kinds pruned with
#   the option that pruned them (<disabled_kinds> is _hkp_disabled_kinds()'s output): the
#   values to change to make packing happen. The production root keeps its own wording.
# ---------------------------------------------------------------------------
# cmake-lint: disable=R0913
function(_hkp_report_dormant reason name root arches exclude_folders disabled_kinds)
    if(reason STREQUAL "empty-root")
        if(name STREQUAL "product")
            message(STATUS
                "hkp: HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT is empty; production "
                "packaging dormant (tests still run against the fixtures).")
        else()
            message(STATUS
                "hkp: root '${name}' has an empty SOURCE_ROOT; ${name} packaging dormant.")
        endif()
        return()
    endif()

    set(_present "")
    if(exclude_folders)
        set(_excluded "${exclude_folders}")
        list(TRANSFORM _excluded TOLOWER)
        file(GLOB _children LIST_DIRECTORIES true RELATIVE "${root}" "${root}/*")
        foreach(_child IN LISTS _children)
            string(TOLOWER "${_child}" _child_lower)
            if(IS_DIRECTORY "${root}/${_child}" AND "${_child_lower}" IN_LIST _excluded)
                list(APPEND _present "${_child}")
            endif()
        endforeach()
        # A nested entry (a bundle path) is named as given when it exists.
        foreach(_folder IN LISTS exclude_folders)
            if(_folder MATCHES "/" AND IS_DIRECTORY "${root}/${_folder}")
                list(APPEND _present "${_folder}")
            endif()
        endforeach()
    endif()
    set(_filters "")
    if(_present)
        list(JOIN _present ", " _names)
        string(APPEND _filters " with disabled folder(s) ${_names} excluded")
    endif()
    foreach(_pair IN LISTS disabled_kinds)
        string(REGEX REPLACE "=.*$" "" _kind "${_pair}")
        string(REGEX REPLACE "^[^=]*=" "" _option "${_pair}")
        string(APPEND _filters " and ${_kind} kernels pruned (${_option}=OFF)")
    endforeach()

    if(name STREQUAL "product")
        message(STATUS
            "hkp: the production root '${root}' has nothing to pack for this build's "
            "architectures (${arches})${_filters}; production packaging dormant (tests "
            "still run against the fixtures).")
    else()
        message(STATUS
            "hkp: root '${name}' ('${root}') has nothing to pack for this build's "
            "architectures (${arches})${_filters}; ${name} packaging dormant.")
    endif()
endfunction()

# ---------------------------------------------------------------------------
# _hkp_wire_root(NAME <n> SOURCE_ROOT <dir> ARCHES <list> OUT_ROOT <dir>
#                ENABLE_ROCKE <bool> [<other hkp_wire_pack_target arguments>]
#                EXCLUDE_FOLDERS <name>...)
#   Wire one root as hkp_wire_pack_target() does, unless the root has nothing to pack.
#   EXCLUDE_FOLDERS must be the last keyword: it is multi-valued, so every other
#   keyword (HIP_COMPILER, HIP_PATH, DEVICE_LIB_PATH, ROCM_KPACK_DIR, ROCKE_*, PACK_JOBS) has to come before it to
#   reach hkp_wire_pack_target() unparsed.
#
#   An empty SOURCE_ROOT is `empty-root`. Any other root is probed for what it ships
#   (_hkp_root_probe(), with the filters the pack step gets); an answered probe that
#   lists no engine for any arch is `nothing-to-pack`, and a failed probe or any engine
#   means wired. A dormant root is recorded through _hkp_record_dormant_pack(), its
#   OUT_ROOT (when given) is removed so a tree from an earlier configuration is not
#   loaded, and one STATUS line says why. It is never validated by
#   hkp_wire_pack_target(), so a ROCKE_* keyword on a dormant root is not diagnosed.
#
#   Every probed root, wired or dormant, sets the global properties
#   HKP_PACK_PROBE_OK_<NAME>, HKP_PACK_OFFERED_ENGINES_<NAME> and
#   HKP_PACK_OFFERED_BY_ARCH_<NAME>; a wired root also sets HKP_PACK_SHIPPED_ENGINES_<NAME>.
#   A root with an empty SOURCE_ROOT is never probed and leaves HKP_PACK_PROBE_OK_<NAME>
#   unset.
#
#   Forwards each parsed keyword to hkp_wire_pack_target() by naming it again, never
#   through ${ARGN} or ${ARGV}: ARCHES is a one-value keyword whose list value would be
#   split.
# ---------------------------------------------------------------------------
function(_hkp_wire_root)
    cmake_parse_arguments(PARSE_ARGV 0 W ""
        "NAME;SOURCE_ROOT;ARCHES;OUT_ROOT;ENABLE_ROCKE" "EXCLUDE_FOLDERS")
    if(NOT DEFINED W_ENABLE_ROCKE)
        message(FATAL_ERROR
            "hkp: root '${W_NAME}' was wired without ENABLE_ROCKE; pass "
            "ENABLE_ROCKE ON or OFF.")
    endif()

    _hkp_disabled_kinds(_disabled_pairs "${W_ENABLE_ROCKE}")
    set(_shipped "")
    if(NOT W_SOURCE_ROOT)
        set(_reason "empty-root")
    else()
        _hkp_disabled_kind_names(_kinds "${W_ENABLE_ROCKE}")
        _hkp_root_probe(_shipped _offered _offered_by_arch _probe_ok "${W_SOURCE_ROOT}"
                        "${W_ARCHES}" "${W_EXCLUDE_FOLDERS}" "${_kinds}")
        set_property(GLOBAL PROPERTY HKP_PACK_PROBE_OK_${W_NAME} "${_probe_ok}")
        set_property(GLOBAL PROPERTY HKP_PACK_OFFERED_ENGINES_${W_NAME} "${_offered}")
        set_property(GLOBAL PROPERTY HKP_PACK_OFFERED_BY_ARCH_${W_NAME} "${_offered_by_arch}")
        _hkp_dormant_reason(_reason "${W_SOURCE_ROOT}" "${_shipped}" "${W_ARCHES}")
    endif()

    if(NOT _reason)
        hkp_wire_pack_target(
            NAME "${W_NAME}"
            SOURCE_ROOT "${W_SOURCE_ROOT}"
            ARCHES "${W_ARCHES}"
            OUT_ROOT "${W_OUT_ROOT}"
            ENABLE_ROCKE "${W_ENABLE_ROCKE}"
            ${W_UNPARSED_ARGUMENTS}
            EXCLUDE_FOLDERS ${W_EXCLUDE_FOLDERS})
        set_property(GLOBAL PROPERTY HKP_PACK_SHIPPED_ENGINES_${W_NAME} "${_shipped}")
        return()
    endif()

    # Every dormant reason passes through here, so none can reach a message(STATUS)
    # while leaving the root looking misspelled to hkp_register_census_tests().
    _hkp_record_dormant_pack("${W_NAME}")

    # A tree left from an earlier configuration that did pack keeps being loaded: the
    # engine selects the plugin-relative directory on existence alone, and nothing else
    # removes it once the pack target and its install rule are gone.
    if(W_OUT_ROOT)
        file(REMOVE_RECURSE "${W_OUT_ROOT}")
    endif()
    _hkp_report_dormant("${_reason}" "${W_NAME}" "${W_SOURCE_ROOT}" "${W_ARCHES}"
                        "${W_EXCLUDE_FOLDERS}" "${_disabled_pairs}")
endfunction()

# ---------------------------------------------------------------------------
# _hkp_wire_fixed_arch_root(NAME <n> OUT_ROOT <dir> ARCH <arch> SELECTED "<list>"
#                           [<other _hkp_wire_root arguments>])
#   Wire one root as _hkp_wire_root() does, for the one arch <arch> its fixture is
#   authored for: ARCHES is <arch> when it is in SELECTED (the build's arches, quoted as
#   one value) and the root is dormant when it is not. The fixture's device-specific
#   shard is then built only for its own arch and ships only in that arch's content. A
#   dormant root is recorded through _hkp_record_dormant_pack(), its OUT_ROOT is
#   removed so a tree from an earlier configuration is not installed, and no pack
#   target exists. An empty ARCHES is never passed on.
#   Like _hkp_wire_root(), EXCLUDE_FOLDERS must be the last keyword.
# ---------------------------------------------------------------------------
function(_hkp_wire_fixed_arch_root)
    cmake_parse_arguments(PARSE_ARGV 0 F "" "NAME;OUT_ROOT;ARCH;SELECTED" "")
    set(_selected ${F_SELECTED})
    if(F_ARCH IN_LIST _selected)
        _hkp_wire_root(NAME "${F_NAME}" OUT_ROOT "${F_OUT_ROOT}" ARCHES "${F_ARCH}"
                       ${F_UNPARSED_ARGUMENTS})
        return()
    endif()
    _hkp_record_dormant_pack("${F_NAME}")
    file(REMOVE_RECURSE "${F_OUT_ROOT}")
    message(STATUS
        "hkp: root '${F_NAME}' is authored for ${F_ARCH}, not among this build's "
        "architectures (${_selected}); ${F_NAME} packaging dormant.")
endfunction()

# ---------------------------------------------------------------------------
# _hkp_wire_pointwise_model_pack(<arches> <rocm_kpack_dir> <unit_root> <root args>...)
#   Stage the pointwise_model set (authored descriptors plus the UHD and model that
#   uhd_model_gen generates), pack it into <unit_root>, and place the model beside the
#   packed descriptor for every arch. Trailing arguments are the per-root arguments
#   every root is wired with (ENABLE_ROCKE, the rocKE keywords, EXCLUDE_FOLDERS last).
#
#   Wired through hkp_wire_pack_target() directly rather than _hkp_wire_root(): the
#   build fills the source root, so the configure-time probe would find no descriptor
#   in it and leave the set dormant.
# ---------------------------------------------------------------------------
function(_hkp_wire_pointwise_model_pack arches rocm_kpack_dir unit_root)
    # Created at configure time because hkp_wire_pack_target refuses a SOURCE_ROOT that is
    # not a directory; the build fills it.
    file(MAKE_DIRECTORY "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}")

    # Staged at configure time: kernel embedding file(READ)s it while configuring, and
    # hkp_verify_embedded_sources() requires it inside SOURCE_ROOT. Edits need a
    # reconfigure.
    file(COPY "${HIPKERNELPROVIDER_POINTWISE_MODEL_AUTHORED_DIR}/kernels"
         DESTINATION "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}")

    set(_pointwise_model_staged)
    # Listed rather than globbed, so a missing descriptor fails the pack as an unresolved
    # reference instead of silently not shipping.
    foreach(_authored_file IN ITEMS
            pointwise_model.kmd.json
            pointwise_model.ued.json
            pointwise_model.udd.json
            pointwise_model_add.kdp.json
            operation_is_add.umd.json
            kernel_dtype_matches_graph.umd.json)
        # copy_if_different does not create the parent directory.
        get_filename_component(_authored_subdir "${_authored_file}" DIRECTORY)
        add_custom_command(
            OUTPUT "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/${_authored_file}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory
                    "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/${_authored_subdir}"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${HIPKERNELPROVIDER_POINTWISE_MODEL_AUTHORED_DIR}/${_authored_file}"
                    "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/${_authored_file}"
            DEPENDS "${HIPKERNELPROVIDER_POINTWISE_MODEL_AUTHORED_DIR}/${_authored_file}"
            COMMENT "hkp: staging authored ${_authored_file}"
            VERBATIM)
        list(APPEND _pointwise_model_staged
             "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/${_authored_file}")
    endforeach()

    # uhd_model_gen <out_dir> <descriptor roots>: it resolves the UED/KMD/UMD provenance
    # from the staged authored copies, so those are file-level inputs, not just siblings.
    set(_pointwise_model_generated
        "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/pointwise_model.uhd.json"
        "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/pointwise_model.bin")
    add_custom_command(
        OUTPUT ${_pointwise_model_generated}
        COMMAND uhd_model_gen "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}"
                "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}"
        DEPENDS uhd_model_gen ${_pointwise_model_staged}
        COMMENT "hkp: generating the pointwise_model UHD and model artifact"
        VERBATIM)

    add_custom_target(hkp_pointwise_model_source
        DEPENDS ${_pointwise_model_staged} ${_pointwise_model_generated}
        COMMENT "hkp: staging and generating the pointwise_model source root")

    # PACK_JOBS precedes the root arguments, whose last keyword is multi-valued.
    hkp_wire_pack_target(
        NAME ${HIPKERNELPROVIDER_POINTWISE_MODEL_SET}
        SOURCE_ROOT "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}"
        ARCHES "${arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${rocm_kpack_dir}"
        OUT_ROOT "${unit_root}/${HIPKERNELPROVIDER_POINTWISE_MODEL_SET}"
        PACK_JOBS 1
        ${ARGN})

    # The configure-time glob sees an empty root, so it cannot order the pack after the
    # root is filled; without this the pack could run first and pack nothing.
    add_dependencies(hkp_packaging_${HIPKERNELPROVIDER_POINTWISE_MODEL_SET}
                     hkp_pointwise_model_source)

    # The packer does not move model files, so place the model beside its descriptor per
    # arch, after the pack: the pack wipes OUT_ROOT, and a missing model silently falls
    # back to declared order (§5 step 7).
    set(_pointwise_model_artifacts)
    foreach(_arch IN LISTS arches)
        add_custom_command(
            OUTPUT "${unit_root}/${HIPKERNELPROVIDER_POINTWISE_MODEL_SET}/${_arch}/pointwise_model.bin"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/pointwise_model.bin"
                    "${unit_root}/${HIPKERNELPROVIDER_POINTWISE_MODEL_SET}/${_arch}/pointwise_model.bin"
            DEPENDS "${HIPKERNELPROVIDER_POINTWISE_MODEL_STAGE_DIR}/pointwise_model.bin"
            COMMENT "hkp: placing the pointwise_model artifact for ${_arch}"
            VERBATIM)
        list(APPEND _pointwise_model_artifacts
             "${unit_root}/${HIPKERNELPROVIDER_POINTWISE_MODEL_SET}/${_arch}/pointwise_model.bin")
    endforeach()

    add_custom_target(hkp_pointwise_model_artifact ALL
        DEPENDS ${_pointwise_model_artifacts}
        COMMENT "hkp: placing the pointwise_model artifact beside its descriptor")

    # Ordered on the packaging TARGET, not its stamp: depending on the stamp would copy
    # that rule chain into this target's build.make, and make would run it twice at once.
    add_dependencies(hkp_pointwise_model_artifact
                     hkp_packaging_${HIPKERNELPROVIDER_POINTWISE_MODEL_SET})
endfunction()

# ---------------------------------------------------------------------------
# hkp_add_packaging()
#   Gate production packaging on ONE source root; producer selection is per-UKD on
#   kernel_source.kind, so every enabled producer is available to every root. Runs only
#   under HIPDNN_ENABLE_KERNEL_INGESTOR, whose prerequisites it asserts first through
#   hkp_require_ingestor_toolchain.
#
#   HIPKERNELPROVIDER_ENABLE_ROCKE decides rocKE for every root at once, test roots as
#   much as production. ON resolves the rocKE toolchain once here for every root, and
#   unresolvable comgr is fatal at configure. OFF resolves nothing rocKE and wires every
#   root with ENABLE_ROCKE OFF: the hip producer packs alone and rocke UKDs prune.
#   Independently, every root is packed with the folders of the HKP_DESCRIPTOR_FAMILIES
#   whose option is OFF excluded.
#
#   The production root defaults to the provider's in-tree descriptor root. Every root,
#   production and test, is wired through _hkp_wire_root(): dormant when its source root
#   is empty, or when the packer, asked at configure with the same filters, would ship
#   nothing for any architecture this build packs for -- a clean skip, not an error,
#   whether the root was named or inherited. Production root set but not a directory =
#   fatal. The one exception is pointwise_model, whose root the build fills
#   (_hkp_wire_pointwise_model_pack).
#
#   HIPKERNELPROVIDER_PRODUCT_STAGE_FILES is the product pack's STAGE_FILES list. A
#   dormant product pack stages nothing, so the caller then delivers that content itself.
# ---------------------------------------------------------------------------
function(hkp_add_packaging)
    if(NOT HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON
       OR NOT EXISTS "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}")
        message(FATAL_ERROR
            "hkp: HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON names no file "
            "('${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}'); build against a "
            "hipdnn_plugin_sdk that ships gpu_generic_targets.json.")
    endif()
    set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" APPEND PROPERTY
        CMAKE_CONFIGURE_DEPENDS "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}")
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    hkp_resolve_kpack(_rocm_kpack_dir "${Python3_EXECUTABLE}")
    hkp_require_ingestor_toolchain(_arches)

    _hkp_resolve_production_root(_source_root)

    _hkp_resolve_op_schema_registry()

    # One list for every root, so "every root is wired to rocKE identically" holds in
    # both modes rather than at six sites that have to agree.
    if(HIPKERNELPROVIDER_ENABLE_ROCKE)
        _hkp_resolve_rocke_args(_rocke_resolved_args _rocke_comgr_lib)
        set(_root_args ENABLE_ROCKE ON ${_rocke_resolved_args})
    else()
        set(_root_args ENABLE_ROCKE OFF)
        set(_rocke_comgr_lib "")
        message(STATUS
            "hkp: rocKE disabled (HIPKERNELPROVIDER_ENABLE_ROCKE=OFF); packing with "
            "the hip producer only")
    endif()
    _hkp_disabled_families(_exclude_folders)
    list(APPEND _root_args EXCLUDE_FOLDERS ${_exclude_folders})

    _hkp_resolve_product_pack_jobs(_product_jobs_args)

    # Production descriptors. HKP_PRODUCT_EXCLUDED_BUNDLES names bundles of the production
    # root (paths relative to it) the consumer found incomplete, e.g. a bundle whose DVC
    # outputs were not pulled: packing what remains of one would ship descriptors that
    # name files it does not have. Appended last, so they join EXCLUDE_FOLDERS.
    _hkp_wire_root(
        NAME product
        SOURCE_ROOT "${_source_root}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR}"
        ${_product_jobs_args}
        STAGE_FILES ${HIPKERNELPROVIDER_PRODUCT_STAGE_FILES}
        ${_root_args} ${HKP_PRODUCT_EXCLUDED_BUNDLES})

    # Test descriptors, one pack per authored set. The shared root is packed into both
    # test roots, so both test binaries see the same authored descriptors; the two need
    # distinct NAMEs. The archive_fixture set is also packed twice, once for each binary.
    set(_authored "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SOURCE_ROOT}")
    set(_unit "${HIPKERNELPROVIDER_UNIT_BUILD_DIR}")
    set(_integration "${HIPKERNELPROVIDER_INTEGRATION_BUILD_DIR}")

    _hkp_wire_root(
        NAME unit_shared
        SOURCE_ROOT "${_authored}/${HIPKERNELPROVIDER_TEST_SET_SHARED}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${_unit}/${HIPKERNELPROVIDER_TEST_SET_SHARED}"
        PACK_JOBS 1
        ${_root_args})

    _hkp_wire_root(
        NAME unit
        SOURCE_ROOT "${_authored}/${HIPKERNELPROVIDER_TEST_SET_UNIT}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${_unit}/${HIPKERNELPROVIDER_TEST_SET_UNIT}"
        PACK_JOBS 1
        ${_root_args})

    _hkp_wire_root(
        NAME integration_shared
        SOURCE_ROOT "${_authored}/${HIPKERNELPROVIDER_TEST_SET_SHARED}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${_integration}/${HIPKERNELPROVIDER_TEST_SET_SHARED}"
        PACK_JOBS 1
        ${_root_args})

    _hkp_wire_root(
        NAME integration
        SOURCE_ROOT "${_authored}/${HIPKERNELPROVIDER_TEST_SET_INTEGRATION}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${_integration}/${HIPKERNELPROVIDER_TEST_SET_INTEGRATION}"
        # The only test root with enough distinct hip variants to build a worker
        # pool, so it is the one that exercises the parallel path in a real
        # build. Falls back to the serial path if that root ever drops below two.
        # HKP_INTEGRATION_EXCLUDED_BUNDLES: its bundles whose DVC outputs were not
        # pulled, as for the production root above.
        PACK_JOBS 2
        ${_root_args} ${HKP_INTEGRATION_EXCLUDED_BUNDLES})

    _hkp_wire_root(
        NAME archive_fixture
        SOURCE_ROOT "${_authored}/${HIPKERNELPROVIDER_TEST_SET_ARCHIVE_FIXTURE}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${_integration}/${HIPKERNELPROVIDER_TEST_SET_ARCHIVE_FIXTURE}"
        PACK_JOBS 1
        ${_root_args})

    # The unit binary's copy of the same set. It stages outside the unit root, so the unit
    # engine does not discover it, and the integration suite cannot corrupt it.
    _hkp_wire_root(
        NAME unit_archive_fixture
        SOURCE_ROOT "${_authored}/${HIPKERNELPROVIDER_TEST_SET_ARCHIVE_FIXTURE}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${HIPKERNELPROVIDER_UNIT_ARCHIVE_FIXTURE_BUILD_DIR}"
        PACK_JOBS 1
        ${_root_args})
    _hkp_wire_pointwise_model_pack("${_arches}" "${_rocm_kpack_dir}" "${_unit}"
                                   ${_root_args})

    # Not under the unit or the integration root: no Container loads this set, so its engine
    # reaches no engine list. The unit binary reads the packed archive and builds its own
    # descriptor tree from it at run time.
    _hkp_wire_root(
        NAME multi_launch
        SOURCE_ROOT "${_authored}/${HIPKERNELPROVIDER_TEST_SET_MULTI_LAUNCH}"
        ARCHES "${_arches}"
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        OUT_ROOT "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${HIPKERNELPROVIDER_TEST_SET_MULTI_LAUNCH}"
        PACK_JOBS 1
        ${_root_args})

    # Shared by the three slotted roots; _root_args stays last (EXCLUDE_FOLDERS).
    set(_slotted_args
        HIP_COMPILER "${HKP_HIP_COMPILER}"
        HIP_PATH "${HKP_HIP_PATH}"
        DEVICE_LIB_PATH "${HKP_DEVICE_LIB_PATH}"
        ROCM_KPACK_DIR "${_rocm_kpack_dir}"
        PACK_JOBS 1
        ${_root_args})

    # The slotted fixture of the pytest suite (RFC 0021). A sibling of the unit and
    # integration trees, not a subtree: hkp_verify_embedded_sources() walks the unit tree
    # and the fixture's embedded sources name no kernel any binary registers. The wildcard
    # arch packs it for every selected arch.
    _hkp_wire_root(
        NAME slotted
        SOURCE_ROOT "${HKP_FIXTURES}/${HIPKERNELPROVIDER_TEST_SET_SLOTTED}"
        ARCHES "${_arches}"
        OUT_ROOT "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${HIPKERNELPROVIDER_TEST_SET_SLOTTED}"
        ${_slotted_args})

    # The consumer-shaped slotted fixture: authored hsaco slots, `dq` a two-launch hsaco
    # `sources` kernel with a generic-target pack. gfx950 only
    # (see _hkp_wire_fixed_arch_root): a lone generic `dq` must not ship to another arch.
    # hsaco runs no compiler, so rocKE state does not gate it.
    _hkp_wire_fixed_arch_root(
        NAME slotted_hsaco
        ARCH gfx950
        SELECTED "${_arches}"
        SOURCE_ROOT "${HKP_FIXTURES}/${HIPKERNELPROVIDER_TEST_SET_SLOTTED_HSACO}"
        OUT_ROOT "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${HIPKERNELPROVIDER_TEST_SET_SLOTTED_HSACO}"
        ${_slotted_args})

    # The slotted multi-launch fixture: every slot is rocKE (develop's gfx1151 decode
    # builders), so it needs rocKE on, and gfx1151 selected (_hkp_wire_fixed_arch_root).
    if(HIPKERNELPROVIDER_ENABLE_ROCKE)
        _hkp_wire_fixed_arch_root(
            NAME slotted_multi_launch
            ARCH gfx1151
            SELECTED "${_arches}"
            SOURCE_ROOT "${HKP_FIXTURES}/${HIPKERNELPROVIDER_TEST_SET_SLOTTED_MULTI_LAUNCH}"
            OUT_ROOT "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${HIPKERNELPROVIDER_TEST_SET_SLOTTED_MULTI_LAUNCH}"
            ${_slotted_args})
    endif()

    hkp_register_tests("${_rocm_kpack_dir}" "${HKP_HIP_COMPILER}"
                       "${HKP_HIP_PATH}" "${HKP_DEVICE_LIB_PATH}"
                       "${_rocke_comgr_lib}")
    if(HIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES)
        include("${HKP_PKG_DIR}/cmake/HkpPackagingProbes.cmake")
        # Probes read the production root, so they skip its excluded bundles too.
        hkp_load_packaging_probes(
            "${_rocm_kpack_dir}" "${HKP_HIP_COMPILER}" "${HKP_HIP_PATH}"
            "${HKP_DEVICE_LIB_PATH}" "${_rocke_comgr_lib}" ${_root_args}
            ${HKP_PRODUCT_EXCLUDED_BUNDLES})
    endif()
endfunction()

# ---------------------------------------------------------------------------
# _hkp_uhd_evaluator_env(<list_var>)
#   Append to <list_var> what test_shipped_model_optionals.py needs: it lints every
#   shipped UHD model through hipDNN's feature evaluator, the superbuild's target, else
#   the installed tool. Without one the test skips, as uhd_gen's suites do, unless the
#   build requires those suites.
# ---------------------------------------------------------------------------
function(_hkp_uhd_evaluator_env list_var)
    set(_env ${${list_var}})
    if(TARGET hipdnn_uhd_features)
        list(APPEND _env "HIPDNN_UHD_FEATURE_EVALUATOR=$<TARGET_FILE:hipdnn_uhd_features>")
    else()
        find_program(HKP_UHD_FEATURE_EVALUATOR hipdnn_uhd_features)
        if(HKP_UHD_FEATURE_EVALUATOR)
            list(APPEND _env "HIPDNN_UHD_FEATURE_EVALUATOR=${HKP_UHD_FEATURE_EVALUATOR}")
        endif()
    endif()
    if(HIPDNN_REQUIRE_UHD_GEN_TESTS)
        list(APPEND _env "HIPDNN_REQUIRE_UHD_GEN_TESTS=1")
    endif()
    set(${list_var} "${_env}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# hkp_register_tests(<rocm_kpack_dir> <hip_compiler> <hip_path>
#                     <device_lib_path> <rocke_comgr_lib>)
#   Register the pytest suite as two build-tree ctest entries running disjoint
#   sets: a quick entry (`-m quick`, the no-compile subset) and a standard entry
#   (`-m "not quick"`, the rest). Tier labels come from HKP_PACK_test_categories,
#   whose cascade runs each test once per tier with no overlap. Configuration
#   fails when Python3_EXECUTABLE cannot import pytest, the module the suite
#   itself imports, so a missing one fails configure with a remedy instead of
#   failing a registered test at run time. jsonschema is not required: schema tests that
#   use jsonschema skip without it.
#
#   The HIP compiler is a requirement of the whole ingestor, so the
#   compiler-dependent tests are hard-gated: their fixture fails on a missing
#   compiler rather than skipping.
#
#   Every rocKE test lives under tests/rocke/, which carries its own conftest; a
#   new rocKE test goes there and nowhere else. With HIPKERNELPROVIDER_ENABLE_ROCKE
#   OFF the build makes no rocKE toolchain for those tests to exercise, and a
#   registered test that skips reads as coverage it is not, so both entries pass
#   --ignore for that directory and never collect it. ON runs every test, and a
#   rocKE fixture fails rather than skips on a missing toolchain.
# ---------------------------------------------------------------------------
function(hkp_register_tests rocm_kpack_dir hip_compiler hip_path
         device_lib_path rocke_comgr_lib)
    if(NOT HIPKERNELPROVIDER_ENABLE_TESTS)
        return()
    endif()

    # Runs under Python3_EXECUTABLE, the interpreter hkp_resolve_kpack proved
    # can import rocm_kpack. Bare PATH `python` may be a different one. The
    # ENVIRONMENT paths are configure-time absolutes, valid because these
    # entries run only in the build tree on the configuring machine.
    #
    # conftest.py reads HIPKERNELPROVIDER_ROCM_KPACK_DIR, so that is the name
    # forwarded here regardless of which variable resolved it.
    #
    # HKP_HIP_COMPILER names the HIP compiler (clang++) that configure found.
    # HKP_HIP_PATH and HKP_DEVICE_LIB_PATH supply the --hip-path and
    # --hip-device-lib-path flags required for standalone device compilation.
    # HKP_OP_SCHEMA_REGISTRY names the registry the pack step resolves graph
    # patterns against; when it is empty the tests use the repository's registry.
    # The tests do not receive HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE, so they never
    # inherit a build's lack of one.
    #
    # HKP_CMAKE_COMMAND and HKP_CMAKE_MAKE_PROGRAM name this build's own CMake
    # and build tool. The python environment tests drive real sub-configures and
    # sub-builds; without these they would resolve `cmake` and `ninja` from PATH
    # and could exercise a different CMake than the one running them.
    set(_pyenv "PYTHONPATH=${HKP_PYTHON_ROOT}"
        "HKP_CMAKE_COMMAND=${CMAKE_COMMAND}"
        "HKP_CMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        "HKP_OP_SCHEMA_REGISTRY=${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")
    if(hip_compiler)
        list(APPEND _pyenv "HKP_HIP_COMPILER=${hip_compiler}")
    endif()
    if(hip_path)
        list(APPEND _pyenv "HKP_HIP_PATH=${hip_path}")
    endif()
    if(device_lib_path)
        list(APPEND _pyenv "HKP_DEVICE_LIB_PATH=${device_lib_path}")
    endif()
    if(rocm_kpack_dir)
        list(APPEND _pyenv "HIPKERNELPROVIDER_ROCM_KPACK_DIR=${rocm_kpack_dir}")
    endif()
    # Forward the rocke comgr override so the comgr-dependent tier resolves the
    # same library the pack step does.
    if(rocke_comgr_lib)
        list(APPEND _pyenv "ROCKE_COMGR_LIB=${rocke_comgr_lib}")
    endif()
    _hkp_uhd_evaluator_env(_pyenv)
    # The generated-header staleness tests format with HKP_CLANG_FORMAT. The lanes install
    # clang-format into the interpreter's own environment, whose scripts directory is not
    # on PATH, so look there first.
    get_filename_component(_hkp_py_dir "${Python3_EXECUTABLE}" DIRECTORY)
    find_program(HKP_CLANG_FORMAT NAMES clang-format-18 clang-format NAMES_PER_DIR
                 HINTS "${_hkp_py_dir}")
    if(HKP_CLANG_FORMAT)
        list(APPEND _pyenv "HKP_CLANG_FORMAT=${HKP_CLANG_FORMAT}")
    endif()

    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import pytest"
        RESULT_VARIABLE _pytest_rc
        OUTPUT_QUIET ERROR_QUIET)
    if(NOT _pytest_rc EQUAL 0)
        message(FATAL_ERROR
            "hkp: pytest is not importable by ${Python3_EXECUTABLE}, so the "
            "descriptor-packaging tests cannot run. Install pytest for that "
            "interpreter, or configure with "
            "-DHIPKERNELPROVIDER_ENABLE_TESTS=OFF.")
    endif()

    set(_rocke_ignore "")
    if(NOT HIPKERNELPROVIDER_ENABLE_ROCKE)
        set(_rocke_ignore "--ignore=${HKP_PKG_DIR}/tests/rocke")
    endif()

    add_test(NAME hip-kernel-provider-hkp-pack-quick
             COMMAND "${Python3_EXECUTABLE}" -m pytest "${HKP_PKG_DIR}/tests" -m quick -v
                     ${_rocke_ignore})
    set_tests_properties(hip-kernel-provider-hkp-pack-quick PROPERTIES
        ENVIRONMENT "${_pyenv}")

    add_test(NAME hip-kernel-provider-hkp-pack
             COMMAND "${Python3_EXECUTABLE}" -m pytest "${HKP_PKG_DIR}/tests" -m "not quick" -v
                     ${_rocke_ignore})
    set_tests_properties(hip-kernel-provider-hkp-pack PROPERTIES
        ENVIRONMENT "${_pyenv}")

    # The quick entry runs hipdnn_uhd_features (test_shipped_model_optionals.py), which in a
    # Windows address-sanitizer build needs the sanitizer, ROCm and build DLL directories on
    # PATH, as uhd_gen_tests and the census entries get them.
    if(DEFINED TEST_ENVIRONMENT_MODIFICATION)
        set_tests_properties(hip-kernel-provider-hkp-pack-quick hip-kernel-provider-hkp-pack
            PROPERTIES ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
    endif()

    # Both entries are add_test()'d in this scope, so the YAML's test_patterns match them
    # via the directory-property loop. EXPLICIT_TESTS is avoided:
    # apply_ctest_category_labels joins it with ';', which execute_process re-splits into
    # separate argv, leaking a second name into the parser's positional install-file slot.
    if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED
       AND COMMAND apply_ctest_category_labels)
        apply_ctest_category_labels("${HKP_PACK_CTEST_CATEGORIES_YAML}")
    endif()
endfunction()


# ---------------------------------------------------------------------------
# _hkp_join_census_cases(<out-var> [<case>...])
#
# Packs an EXPECTED_CASES list into the comma-separated string the binary reads. Comma
# rather than the semicolon CMake lists use: the ENVIRONMENT test property is itself a
# semicolon-separated list of VAR=VALUE.
# ---------------------------------------------------------------------------
function(_hkp_join_census_cases _outvar)
    set(_cases "${ARGN}")
    foreach(_case IN LISTS _cases)
        if(_case MATCHES ",")
            message(FATAL_ERROR
                "hkp: expected census case '${_case}' contains a comma, which is "
                "the separator the pin is delivered with, so the binary would read "
                "it as two names. A GTest case name cannot hold one; this is a typo.")
        endif()
    endforeach()
    list(JOIN _cases "," _joined)
    set(${_outvar} "${_joined}" PARENT_SCOPE)
endfunction()


# ---------------------------------------------------------------------------
# _hkp_record_census_install_entry(<name> <target> <filter> <env> <pass-regex>)
#   Accumulate the installed twin of one census entry into this architecture's shard.
#
#   The installed entry is the same definition as the build-tree one, differing only in
#   that every absolute build path becomes a path relative to the shard file that will
#   carry it. Emitting both from one definition is what stops the two inventories
#   drifting.
#
#   Offsets are not known here. The two descriptor roots are rewritten to placeholders
#   and the binary is left as one, for hkp_finalize_census_install() to resolve once it
#   has CMAKE_INSTALL_BINDIR and the plugin engine directory. The test root is rewritten
#   first: both roots sit under the same engine directory, and doing the shorter one
#   first would leave the longer one half-substituted.
#
#   Labels are not known here either: the build-tree entry receives its tier labels from
#   HKP_PACK_CTEST_CATEGORIES_YAML only after every entry of the call is registered. The
#   twin carries a per-entry placeholder that _hkp_resolve_census_install_labels()
#   replaces with the labels the build-tree entry ends up with.
# ---------------------------------------------------------------------------
function(_hkp_record_census_install_entry _name _target _filter _env _pass_regex)
    # _arch is read from the calling scope rather than passed: every caller is
    # _hkp_add_census_entry, which already has it, and threading it through would put
    # both this function and _hkp_add_census_test one argument over the limit. The
    # guard is what keeps that implicit read honest -- without it an unset _arch files
    # the entry under an empty architecture and the shard silently never appears.
    if(NOT _arch)
        message(FATAL_ERROR
            "hkp: _hkp_record_census_install_entry reached with no _arch in scope, "
            "so census entry '${_name}' has no shard to be filed under. It is "
            "callable only from _hkp_add_census_entry.")
    endif()
    set(_install_env "${_env}")
    if(DEFINED HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR)
        string(REPLACE "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}"
                       "@HKP_CENSUS_TEST_ROOT@" _install_env "${_install_env}")
    endif()
    if(DEFINED HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR)
        string(REPLACE "${HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR}"
                       "@HKP_CENSUS_PRODUCT_ROOT@" _install_env "${_install_env}")
    endif()

    set(_text "add_test([=[${_name}]=] \"@HKP_CENSUS_BINDIR@/${_target}${CMAKE_EXECUTABLE_SUFFIX}\" \"--gtest_filter=${_filter}\")\n")
    string(APPEND _text
        "set_tests_properties([=[${_name}]=] PROPERTIES"
        " ENVIRONMENT \"${_install_env}\""
        " LABELS \"@HKP_CENSUS_LABELS:${_name}@\""
        " TIMEOUT 300")
    if(DEFINED TEST_ENVIRONMENT_MODIFICATION)
        string(APPEND _text
            " ENVIRONMENT_MODIFICATION \"${TEST_ENVIRONMENT_MODIFICATION}\"")
    endif()
    if(_pass_regex)
        string(APPEND _text " PASS_REGULAR_EXPRESSION \"${_pass_regex}\"")
    else()
        string(APPEND _text " FAIL_REGULAR_EXPRESSION \"Census: \"")
    endif()
    string(APPEND _text ")\n")

    set_property(GLOBAL APPEND_STRING PROPERTY HKP_CENSUS_SHARD_TEXT_${_arch} "${_text}")
    set_property(GLOBAL APPEND PROPERTY HKP_CENSUS_SHARD_ARCHES "${_arch}")
    set_property(GLOBAL APPEND PROPERTY HKP_CENSUS_UNLABELLED_${_arch} "${_name}")
endfunction()


# ---------------------------------------------------------------------------
# _hkp_label_census_entries(<arch>...)
#   Tier-label the census entries hkp_register_census_tests() just add_test()'d, then give
#   their installed twins at each <arch> the same labels.
#
#   Called from hkp_register_census_tests(); a CMake function opens no directory scope of
#   its own, so the YAML's regex patterns reach those entries through the parser's
#   directory-property enumeration (see hkp_register_tests() for why EXPLICIT_TESTS is not
#   used). Tier expansion is the parser's, which is why _hkp_add_census_test()'s literal
#   LABELS string cannot carry it.
# ---------------------------------------------------------------------------
function(_hkp_label_census_entries)
    if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED
       AND COMMAND apply_ctest_category_labels)
        apply_ctest_category_labels("${HKP_PACK_CTEST_CATEGORIES_YAML}")
    endif()
    _hkp_resolve_census_install_labels(${ARGN})
endfunction()


# ---------------------------------------------------------------------------
# _hkp_resolve_census_install_labels(<arch>...)
#   Give every installed census twin recorded at <arch> the labels its build-tree entry
#   carries now, and forget it as pending.
#
#   Copying the build-tree labels, rather than re-deriving them for the installed file,
#   is what keeps the two trees in the same tiers. The YAML's census pattern is a regex,
#   which the parser expands against the directory's registered tests; ctest reading an
#   installed file has no such enumeration, so a twin labelled only by its literal
#   descriptive labels would drop out of `ctest -L quick` in the install tree while
#   running in it in the build tree.
#
#   Callable only from the directory scope that add_test()'d the entries, which is the
#   only scope in which their TEST properties can be read.
# ---------------------------------------------------------------------------
function(_hkp_resolve_census_install_labels)
    foreach(_arch IN LISTS ARGN)
        get_property(_pending GLOBAL PROPERTY HKP_CENSUS_UNLABELLED_${_arch})
        get_property(_text GLOBAL PROPERTY HKP_CENSUS_SHARD_TEXT_${_arch})
        foreach(_name IN LISTS _pending)
            get_property(_labels TEST "${_name}" PROPERTY LABELS)
            string(REPLACE "@HKP_CENSUS_LABELS:${_name}@" "${_labels}" _text "${_text}")
        endforeach()
        set_property(GLOBAL PROPERTY HKP_CENSUS_SHARD_TEXT_${_arch} "${_text}")
        set_property(GLOBAL PROPERTY HKP_CENSUS_UNLABELLED_${_arch} "")
    endforeach()
endfunction()


# ---------------------------------------------------------------------------
# _hkp_add_census_test(<name> <target> <gtest-filter> <environment> <pass-regex>)
#
# One CTest entry of a census family. Entry and controls go through here so a drifting
# command or label cannot leave a control no longer controlling its entry.
#
# Empty <pass-regex> is the census entry itself, verdicted on exit status. Nonempty is a
# control, and names the diagnostic the census prints when it refuses; asserting only
# "exited nonzero" would also be satisfied by a binary that never launched.
# PASS_REGULAR_EXPRESSION REPLACES the exit-status check rather than adding to it, so a
# control carries it ALONE; CTest still fails a test that times out or dies on a signal.
# The entry instead carries FAIL_REGULAR_EXPRESSION on the diagnostic prefix, catching a
# run that prints a refusal yet exits zero.
# ---------------------------------------------------------------------------
function(_hkp_add_census_test _name _target _filter _environment _pass_regex)
    add_test(
        NAME "${_name}"
        COMMAND "$<TARGET_FILE:${_target}>"
                "--gtest_filter=${_filter}")
    # TEST_ENVIRONMENT (ASAN symbolizer path, HSA_XNACK, the MIOpen cache redirect) goes
    # FIRST and the census-specific entries LAST: CTest resolves a repeated variable to
    # its last occurrence, so a census value wins any collision with an ambient one.
    set(_merged_environment "")
    if(DEFINED TEST_ENVIRONMENT)
        list(APPEND _merged_environment ${TEST_ENVIRONMENT})
    endif()
    list(APPEND _merged_environment ${_environment})

    _hkp_record_census_install_entry("${_name}" "${_target}" "${_filter}"
                                     "${_merged_environment}" "${_pass_regex}")

    # A census run is one host-only process -- no device, no compile -- so it lands in
    # seconds. 300 absorbs a sanitizer build's slowdown, well inside ctest's 1500 s
    # default.
    set_tests_properties("${_name}" PROPERTIES
        ENVIRONMENT "${_merged_environment}"
        LABELS "unit_test;hip-kernel-provider;host"
        TIMEOUT 300)

    # PATH prepends (Windows ASAN runtime / ROCm / build DLL dirs) go through
    # ENVIRONMENT_MODIFICATION so the runtime PATH is extended rather than replaced, which
    # a literal PATH= entry in ENVIRONMENT cannot do. It needs its own guard: it is
    # Windows-only under BUILD_ADDRESS_SANITIZER, while TEST_ENVIRONMENT is also defined
    # for both THEROCK_SANITIZER ASAN flavours.
    if(DEFINED TEST_ENVIRONMENT_MODIFICATION)
        set_tests_properties("${_name}" PROPERTIES
            ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
    endif()

    if(_pass_regex)
        set_tests_properties("${_name}" PROPERTIES
            PASS_REGULAR_EXPRESSION "${_pass_regex}")
    else()
        set_tests_properties("${_name}" PROPERTIES
            FAIL_REGULAR_EXPRESSION "Census: ")
    endif()
endfunction()


# ---------------------------------------------------------------------------
# _hkp_add_census_entry(<target> <suite> <arch> <shard> <joined-cases>)
#
# One suite's census at one architecture, together with the controls that make it
# observable as a gate. <joined-cases> comes from _hkp_join_census_cases(); empty
# suppresses both the pin and the control that watches it.
# ---------------------------------------------------------------------------
function(_hkp_add_census_entry _target _suite _arch _shard _cases)
    cmake_path(NORMAL_PATH _shard)
    set(_name "hip-kernel-provider-hkp-census-${_arch}-${_suite}")
    # HIPDNN_DESCRIPTOR_RUNTIME_DIR and HIPDNN_DESCRIPTOR_PATH are pinned empty because
    # descriptorSearchDirectories() APPENDS them to the explicit root rather than being
    # overridden by one: left ambient, an export at another tree adds packs the shard does
    # not hold, and one at a multi-arch tree draws a refusal that the root spans shards.
    # Empty is what the loader already treats as absent. ENVIRONMENT rather than
    # ENVIRONMENT_MODIFICATION unset: keeps them in the one string the installed twin is
    # written from.
    #
    # Split at the expected arch so the control that varies only that value rebuilds the
    # rest from the same string.
    set(_env_without_arch
        "HIPDNN_TEST_CENSUS_SUITE=${_suite};HIPDNN_DESCRIPTOR_RUNTIME_DIR=;HIPDNN_DESCRIPTOR_PATH=")
    set(_common "${_env_without_arch};HIPDNN_TEST_EXPECTED_ARCH=${_arch}")
    set(_pin "")
    if(_cases)
        set(_pin ";HIPDNN_TEST_CENSUS_EXPECTED_CASES=${_cases}")
    endif()

    _hkp_add_census_test("${_name}" "${_target}" "${_suite}.*"
                         "${_common};HIPDNN_DESCRIPTOR_DIR=${_shard}${_pin}" "")

    # Control: every case in the suite goes unvisited -- the filter's negative half
    # cancels its positive half, so only the listener's per-iteration completion check
    # turns this red. Neither the filter nor the regex names a case.
    _hkp_add_census_test("${_name}-control-unvisited" "${_target}"
                         "${_suite}.*-${_suite}.*"
                         "${_common};HIPDNN_DESCRIPTOR_DIR=${_shard}${_pin}"
                         "did not complete .* successfully")

    # Control: the explicit root does not exist. The shard name is a sentinel no pack
    # rule writes, and the regex is the preflight's own refusal, so a fallback to the
    # binary's compiled-in root cannot satisfy it.
    _hkp_add_census_test("${_name}-control-absent-root" "${_target}" "${_suite}.*"
                         "${_common};HIPDNN_DESCRIPTOR_DIR=${_shard}-hkp-census-control-absent${_pin}"
                         "Census requires a nonempty HIPDNN_TEST_EXPECTED_ARCH and an existing explicit HIPDNN_DESCRIPTOR_DIR")

    # Control: the loaded packs carry a stamp other than the expected one. Identical to
    # the entry but for the expected arch: 'gfxhkpcensuscontrol' fails
    # hkp_selected_arches()'s ^gfx[0-9a-f]+(-[a-z]+)*$ filter, the only path by which an arch
    # reaches a shard name. The regex is the stamp comparison's own wording.
    _hkp_add_census_test("${_name}-control-unexpected-stamp" "${_target}" "${_suite}.*"
                         "${_env_without_arch};HIPDNN_TEST_EXPECTED_ARCH=gfxhkpcensuscontrol;HIPDNN_DESCRIPTOR_DIR=${_shard}${_pin}"
                         "packs loaded from this root carry the stamps")

    # Control: the pin names a case the suite does not register; the sentinel is not
    # registered by the current suite. The regex is the name check's own wording, which
    # separates this from -control-unvisited: both exit nonzero, only this prints it.
    if(_cases)
        _hkp_add_census_test("${_name}-control-unregistered-case" "${_target}"
                             "${_suite}.*"
                             "${_common};HIPDNN_DESCRIPTOR_DIR=${_shard};HIPDNN_TEST_CENSUS_EXPECTED_CASES=${_cases},HkpCensusControlCaseThatIsNeverRegistered"
                             "is expected but not registered, so the suite has lost a case")
    endif()
endfunction()


# ---------------------------------------------------------------------------
# _hkp_require_census_declaration(suites target pack_name)
#   Fail configure when a census declaration names suites but omits the TARGET or
#   PACK_NAME that would run them. Each condition is independently fatal.
# ---------------------------------------------------------------------------
function(_hkp_require_census_declaration suites target pack_name)
    if(NOT target)
        message(FATAL_ERROR
            "hkp: census suites are declared (${suites}) without a TARGET, so "
            "no binary could run them.")
    endif()
    if(NOT pack_name)
        message(FATAL_ERROR
            "hkp: census suites are declared (${suites}) without a PACK_NAME, "
            "so no shard could be named.")
    endif()
    if(NOT TARGET ${target})
        message(FATAL_ERROR
            "hkp: census suites are declared (${suites}) but the target "
            "${target} does not exist, so no census could be registered. This "
            "call must run after that target is created.")
    endif()
endfunction()


# ---------------------------------------------------------------------------
# _hkp_census_resolve_arches(<out> <pack_name> <requested> <suites> <missing_kw>)
#   The architectures to register <suites> at: every architecture <pack_name> was wired
#   for when <requested> is empty, otherwise those of <requested> that the pack was also
#   wired for.
#
#   A suite states the inventory its bundle emitted, and a bundle emits for the
#   architectures it declares -- not for whatever the build selected. Registering the
#   intersection is what keeps a census addressing a shard its suite has something to say
#   about; the empty intersection registers nothing, which is a configuration fact rather
#   than an error, and says so at STATUS.
# ---------------------------------------------------------------------------
function(_hkp_census_resolve_arches out_var pack_name requested suites missing_kw)
    set(${out_var} "" PARENT_SCOPE)
    if("ARCHES" IN_LIST missing_kw)
        message(FATAL_ERROR
            "hkp: census suites are declared (${suites}) with an ARCHES keyword that "
            "names no architecture. An empty list intersects to nothing, so the census "
            "would register nothing in every configuration while reading as a narrowed "
            "one. Name the architectures the suites' bundle emits for, or drop the "
            "keyword to take every architecture the pack target was wired for.")
    endif()

    get_property(_wired GLOBAL PROPERTY HKP_PACK_ARCHES_${pack_name})
    if(NOT requested)
        set(${out_var} "${_wired}" PARENT_SCOPE)
        return()
    endif()

    set(_selected "")
    foreach(_arch IN LISTS requested)
        if(_arch IN_LIST _wired)
            list(APPEND _selected "${_arch}")
        endif()
    endforeach()

    if(NOT _selected)
        message(STATUS
            "hkp: census suites (${suites}) at pack target '${pack_name}' request "
            "architectures (${requested}) that this build did not wire it for "
            "(${_wired}), so no entry is registered. The suites state an inventory for "
            "architectures this configuration does not pack.")
    endif()
    set(${out_var} "${_selected}" PARENT_SCOPE)
endfunction()


# ---------------------------------------------------------------------------
# The emitted-bundle census. Each generated engine ships a GTest suite that reads what
# loaded through discoverDescriptorSets() and loadValidatedDescriptorSets<Handle>(), and
# compares the loaded pack/kernel identities, runtime source kind and SDK version against
# the inventory its generation emitted: a pack whose symbols do not register drops its
# descriptors at load, and the census sees them missing.
#
# The architecture is supplied EXPLICITLY, from the registry (HKP_PACK_ARCHES_<name>)
# rather than from a probe: a host census must not depend on which card is in the
# machine. Each suite gets an entry per selected arch against that arch's own shard under
# HKP_PACK_OUT_ROOT_<name>, so a suite is declarable only where it reads exactly one
# pack's shard. Call this once per packed target, beside hkp_verify_embedded_sources();
# a missing PACK_NAME, TARGET or recorded arch list is fatal.
#
# A PACK_NAME the registry knows only as DORMANT registers nothing and says so at STATUS;
# an unknown name stays fatal. EXPECTED_CASES optionally pins ONE suite's case-name set
# -- names, never a count, because a case added and a case lost cancel in a count -- and
# supplying the keyword with no names is fatal.
#
# ARCHES optionally narrows which architectures the suites are registered at: omitted
# takes every architecture the pack target was wired for, given takes the intersection
# with that list, and naming the keyword with no architecture is fatal. A suite covering
# the whole root omits it; one stating the inventory of a bundle that emits for specific
# architectures names them.
# ---------------------------------------------------------------------------
function(hkp_register_census_tests)
    if(NOT HIPKERNELPROVIDER_ENABLE_TESTS)
        return()
    endif()

    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "TARGET;PACK_NAME" "SUITES;EXPECTED_CASES;ARCHES")
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "hkp_register_census_tests: unrecognised argument(s): "
            "${ARG_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT ARG_SUITES)
        return()
    endif()
    if("EXPECTED_CASES" IN_LIST ARG_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR
            "hkp: census suites are declared (${ARG_SUITES}) with an EXPECTED_CASES "
            "keyword that names no case. An empty pin admits every case set, which "
            "reads as a pinned suite while checking nothing. List the suite's cases, "
            "or drop the keyword.")
    endif()

    _hkp_require_census_declaration("${ARG_SUITES}" "${ARG_TARGET}" "${ARG_PACK_NAME}")

    get_property(_labels GLOBAL PROPERTY HKP_PACK_LABELS)
    get_property(_dormant_labels GLOBAL PROPERTY HKP_PACK_DORMANT_LABELS)
    if(NOT ARG_PACK_NAME IN_LIST _labels)
        # Registering nothing and saying so keeps a generated integration's census call
        # valid across every configuration; hkp_add_packaging() already named the reason.
        if(ARG_PACK_NAME IN_LIST _dormant_labels)
            message(STATUS
                "hkp: pack target '${ARG_PACK_NAME}' is dormant in this configuration, "
                "so it stages no shard and the census suites declared against it "
                "(${ARG_SUITES}) are not registered. The dormancy message earlier in "
                "this configure names the reason.")
            return()
        endif()
        message(FATAL_ERROR
            "hkp: census suites are declared (${ARG_SUITES}) at pack target "
            "'${ARG_PACK_NAME}', which no hkp_wire_pack_target() call wired, so "
            "there is no shard to census. Wired roots: ${_labels}. Roots left "
            "dormant by this configuration: ${_dormant_labels}.")
    endif()

    get_property(_out_root GLOBAL PROPERTY HKP_PACK_OUT_ROOT_${ARG_PACK_NAME})
    get_property(_wired_arches GLOBAL PROPERTY HKP_PACK_ARCHES_${ARG_PACK_NAME})
    if(NOT _wired_arches)
        message(FATAL_ERROR
            "hkp: census suites are declared (${ARG_SUITES}) at pack target "
            "'${ARG_PACK_NAME}', which was wired with an empty architecture list, "
            "so no shard exists to census. Set GPU_TARGETS/AMDGPU_TARGETS.")
    endif()

    # Which of those the suites actually have something to say about; an empty result has
    # already said why at STATUS.
    _hkp_census_resolve_arches(_arches "${ARG_PACK_NAME}" "${ARG_ARCHES}"
                               "${ARG_SUITES}" "${ARG_KEYWORDS_MISSING_VALUES}")
    if(NOT _arches)
        return()
    endif()

    # A pin names ONE suite's cases. Spread over several it would demand that each
    # register the same set, so the mistake would read as a broken suite rather than as a
    # misplaced argument.
    list(LENGTH ARG_SUITES _suite_count)
    if(ARG_EXPECTED_CASES AND NOT _suite_count EQUAL 1)
        message(FATAL_ERROR
            "hkp: EXPECTED_CASES pins one suite's case-name set, but this call "
            "declares ${_suite_count} suites (${ARG_SUITES}). Split the call so each "
            "pinned suite carries its own list.")
    endif()

    _hkp_join_census_cases(_census_expected_cases ${ARG_EXPECTED_CASES})

    foreach(_suite IN LISTS ARG_SUITES)
        # The entry name carries the arch and the suite and nothing of the pack, so the
        # same suite declared at a second pack target would ask CTest for one name twice,
        # and the second registration would silently take the first one's shard.
        get_property(_owner GLOBAL PROPERTY HKP_CENSUS_SUITE_OWNER_${_suite})
        if(_owner)
            message(FATAL_ERROR
                "hkp: census suite '${_suite}' is declared at two pack targets, "
                "'${_owner}' and '${ARG_PACK_NAME}'. A census entry is named for its "
                "suite and arch alone, so the two collide. Declare the suite at the "
                "one pack whose shard it reads.")
        endif()
        set_property(GLOBAL PROPERTY HKP_CENSUS_SUITE_OWNER_${_suite} "${ARG_PACK_NAME}")

        foreach(_census_arch IN LISTS _arches)
            _hkp_add_census_entry("${ARG_TARGET}" "${_suite}" "${_census_arch}"
                                  "${_out_root}/${_census_arch}"
                                  "${_census_expected_cases}")
        endforeach()
    endforeach()

    # Labelling sits after the loop because every return above it registers nothing.
    _hkp_label_census_entries(${_arches})
endfunction()


# ---------------------------------------------------------------------------
# hkp_reserve_census_shard(<out> <arch> [FILES <file>...])
#   Reserve <arch>'s census shard and return the prefix-relative directory holding it.
#
#   This module owns the layout, so asking it for the path keeps that string out of the
#   call sites. The reservation is the other half and is why this is not a plain getter:
#   hkp_finalize_census_install() only visits architectures listed in
#   HKP_CENSUS_SHARD_ARCHES. An architecture carrying engine-pinned external entries but
#   no census would otherwise never be visited and its entries would be dropped without a
#   word.
#
#   Reserving an architecture that turns out to hold nothing is harmless -- the finalizer
#   skips a shard with no content of any kind.
#
#   FILES names files an entry routed to this shard reads by bare name, such as the
#   --test-config TOML of an engine-pinned external suite. The finalizer copies each one
#   beside the shard's CTest file in the build tree, so the shard resolves them wherever
#   CTest runs it and the wholesale install ships them with it. A *.toml the shard names
#   that no reservation placed fails configuration.
# ---------------------------------------------------------------------------
function(hkp_reserve_census_shard out_var arch)
    cmake_parse_arguments(PARSE_ARGV 2 ARG "" "" "FILES")
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "hkp_reserve_census_shard: unrecognised argument(s): "
            "${ARG_UNPARSED_ARGUMENTS}")
    endif()
    set_property(GLOBAL APPEND PROPERTY HKP_CENSUS_SHARD_ARCHES "${arch}")
    if(ARG_FILES)
        set_property(GLOBAL APPEND PROPERTY HKP_CENSUS_SHARD_FILES_${arch} ${ARG_FILES})
    endif()
    set(${out_var}
        "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}/census/${arch}"
        PARENT_SCOPE)
endfunction()


# ---------------------------------------------------------------------------
# _hkp_write_census_shard(<arch> <text>)
#   Write <arch>'s shard CTest file into the test descriptor build tree, copy the files
#   reserved with the shard beside it, and fail if the text names a *.toml that is not there.
# ---------------------------------------------------------------------------
function(_hkp_write_census_shard arch text)
    set(_shard_dir "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/census/${arch}")
    file(WRITE "${_shard_dir}/CTestTestfile.cmake"
        "# Census entries for ${arch}, generated by hkp_finalize_census_install().\n"
        "# Paths are relative to this file's own directory so the prefix can move.\n"
        "${text}")

    get_property(_files GLOBAL PROPERTY HKP_CENSUS_SHARD_FILES_${arch})
    foreach(_file IN LISTS _files)
        get_filename_component(_name "${_file}" NAME)
        configure_file("${_file}" "${_shard_dir}/${_name}" COPYONLY)
    endforeach()

    # Bare names only: the emitters write a TOML's file name, never a path, quoted as
    # "name.toml" or [[name.toml]], so matching the name covers both forms.
    string(REGEX MATCHALL "[A-Za-z0-9_.-]+\\.toml" _named "${text}")
    list(REMOVE_DUPLICATES _named)
    foreach(_name IN LISTS _named)
        if(NOT EXISTS "${_shard_dir}/${_name}")
            message(FATAL_ERROR
                "hkp: the ${arch} census shard names ${_name}, but nothing places it beside "
                "the shard, so its entries fail from the build tree. Pass the file to "
                "hkp_reserve_census_shard(... FILES <path>) where the entry is routed to "
                "the shard.")
        endif()
    endforeach()
endfunction()


# ---------------------------------------------------------------------------
# hkp_finalize_census_install(COMMON_TEST_FILE <file> BINDIR <dir> PLUGIN_ENGINE_DIR <dir>)
#   Materialise the installed census: one CTest file per architecture that actually has
#   entries, plus the stub in the common entrypoint that finds them. The stub is written
#   even when this configuration has no shard architecture at all: it is arch-neutral, and
#   an install may pair this build's common CTest file with shards another build produced,
#   so the common file must not depend on this build's GPU targets.
#
#   Call once, AFTER every hkp_register_census_tests() has run and after <file> exists.
#   The registrations happen in a test subdirectory that is added before the common file
#   is created, so they accumulate into global properties and this drains them; appending
#   directly from the registration site would write into a file that does not exist yet.
#
#   Shard files are written into the test descriptor BUILD tree, which an existing
#   install(DIRECTORY) already ships wholesale to
#   <plugin-engine-dir>/test_arch_content/hip-kernel-provider. Their destination is
#   therefore reached without a second install rule, and an architecture pruned out of an
#   artifact takes its CTest file with it.
#
#   The same tree is the build tree's copy of each shard and runs there too, because the
#   build tree mirrors the install layout; hkp_reserve_census_shard() covers the files an
#   entry reads by bare name.
#
#   Discovery is a working-directory-relative glob plus subdirs(), deliberately. It must
#   survive the prefix being moved, so it cannot hold a configure-time absolute path; and
#   CMAKE_CURRENT_LIST_DIR and friends are unset when CTest reads these files, so the
#   relative form is not merely tidier, it is the only one that resolves. Discovery keys
#   on a materialised CTest file and nothing else.
# ---------------------------------------------------------------------------
function(hkp_finalize_census_install)
    cmake_parse_arguments(PARSE_ARGV 0 ARG ""
                          "COMMON_TEST_FILE;BINDIR;PLUGIN_ENGINE_DIR" "")

    # Shards are written at configure time into a tree that is installed wholesale, and
    # the discovery stub registers every shard it finds, so one left by an earlier
    # configuration -- an architecture since dropped, a root since redirected -- would
    # keep shipping its entries. Every shard this configuration carries is rewritten below.
    if(HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR)
        file(REMOVE_RECURSE "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/census")
    endif()

    # A prefix that cannot exist, so every offset below is arithmetic on the install
    # layout alone and nothing resolves against this machine.
    set(_synthetic "/__hipdnn_install_root__")
    set(_census_root
        "${_synthetic}/${ARG_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}/census")

    get_property(_arches GLOBAL PROPERTY HKP_CENSUS_SHARD_ARCHES)
    if(_arches)
        list(REMOVE_DUPLICATES _arches)
    endif()

    foreach(_arch IN LISTS _arches)
        # A reserved architecture need not hold anything: hkp_reserve_census_shard() is
        # called wherever a shard destination is needed, which can be ahead of the gate
        # that decides whether this configuration ships the engine at all. Skip the ones
        # that ended up empty, and take census text, staged entries and the per-arch file
        # together so a shard carrying only external entries still gets written.
        get_property(_text GLOBAL PROPERTY HKP_CENSUS_SHARD_TEXT_${_arch})
        get_property(_external GLOBAL PROPERTY
                     EXTERNAL_TEST_INSTALL_STAGING_hkp_census_${_arch})
        get_property(_external_file GLOBAL PROPERTY
                     HKP_CENSUS_EXTERNAL_TEST_FILE_${_arch})
        set(_external_text "")
        if(_external_file AND EXISTS "${_external_file}")
            file(READ "${_external_file}" _external_text)
        endif()
        if(NOT _text AND NOT _external AND NOT _external_text)
            continue()
        endif()

        set(_shard_dir "${_census_root}/${_arch}")
        file(RELATIVE_PATH _bindir_rel "${_shard_dir}" "${_synthetic}/${ARG_BINDIR}")
        file(RELATIVE_PATH _test_root_rel "${_shard_dir}"
             "${_synthetic}/${ARG_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}")
        file(RELATIVE_PATH _product_root_rel "${_shard_dir}"
             "${_synthetic}/${ARG_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}")

        string(REPLACE "@HKP_CENSUS_BINDIR@" "${_bindir_rel}" _text "${_text}")
        string(REPLACE "@HKP_CENSUS_TEST_ROOT@" "${_test_root_rel}" _text "${_text}")
        string(REPLACE "@HKP_CENSUS_PRODUCT_ROOT@" "${_product_root_rel}" _text "${_text}")

        # Engine-pinned external entries routed to this architecture's shard, so pruning
        # removes them along with the engine they name; the call site says why that
        # matters. Their offsets were computed against this directory at staging time,
        # which is why nothing here rewrites them.
        if(_external)
            string(APPEND _text
                "\n# Engine-pinned external integration entries for ${_arch}.\n"
                "${_external}")
        endif()

        # The categorized half of the same story, which reaches the install tree by being
        # appended to a file rather than to a property.
        if(_external_text)
            string(APPEND _text
                "\n# Engine-pinned external integration suites for ${_arch}.\n"
                "${_external_text}")
        endif()

        _hkp_write_census_shard("${_arch}" "${_text}")
    endforeach()

    # Callers supply an entrypoint in both categorization modes, so this is a defect
    # rather than a configuration, and shipping shards nobody can discover is otherwise
    # silent.
    if(NOT ARG_COMMON_TEST_FILE)
        message(WARNING
            "hkp: no common CTest entrypoint was supplied, so the per-architecture census "
            "shards are installed but nothing discovers them. Engine-pinned entries routed "
            "to a shard will be absent from the install tree.")
        return()
    endif()

    file(RELATIVE_PATH _discovery_rel
         "${_synthetic}/${ARG_BINDIR}/hip_kernel_provider" "${_census_root}")
    file(APPEND "${ARG_COMMON_TEST_FILE}"
"
# Census shards. One directory per architecture whose entries this artifact still
# carries; a pruned architecture leaves no CTest file and contributes no tests.
file(GLOB _hkp_census_shards \"${_discovery_rel}/*/CTestTestfile.cmake\")
foreach(_hkp_census_shard IN LISTS _hkp_census_shards)
    get_filename_component(_hkp_census_dir \"\${_hkp_census_shard}\" DIRECTORY)
    subdirs(\"\${_hkp_census_dir}\")
endforeach()
")
endfunction()
