# Computes the intersection of TARGETS and CMAKE_HIP_ARCHITECTURES.
#
# The result takes its elements from CMAKE_HIP_ARCHITECTURES, so target features
# survive, and is deduplicated because CMake populates CMAKE_HIP_ARCHITECTURES
# from rocm_agent_enumerator, which emits one entry per installed device.
function(hipconv_intersect_gpus targets out)
    set(served "")
    foreach(gpu IN LISTS CMAKE_HIP_ARCHITECTURES)
        string(REGEX REPLACE ":.*" "" logical "${gpu}")
        if("${logical}" IN_LIST targets)
            list(APPEND served "${gpu}")
        endif()
    endforeach()
    if(served)
        list(REMOVE_DUPLICATES served)
    endif()
    set(${out} "${served}" PARENT_SCOPE)
endfunction()

# The suffix of a per-GPU target name: the GPU with its target features, as a C identifier.
#
# A feature's sign is spelled out, so gfx942:xnack+ and gfx942:xnack- give gfx942_xnack_on and
# gfx942_xnack_off.
function(hipconv_gpu_suffix gpu out)
    string(REPLACE ":" ";" parts "${gpu}")
    list(POP_FRONT parts base)
    string(MAKE_C_IDENTIFIER "${base}" suffix)
    foreach(feature IN LISTS parts)
        string(REGEX REPLACE "\\+$" "_on" feature "${feature}")
        string(REGEX REPLACE "-$" "_off" feature "${feature}")
        string(MAKE_C_IDENTIFIER "${feature}" feature)
        string(APPEND suffix "_${feature}")
    endforeach()
    set(${out} "${suffix}" PARENT_SCOPE)
endfunction()

# Build one architecture's kernel objects for the GPUs it supports in this build.
#
# TARGETS is the set of GPUs this architecture supports. An architecture that supports
# none of the build's GPUs is not built. See docs/multi-arch-convergence.md.
#
# For each supported GPU in the build, an object library hipconv_arch_<name>_<gpu> compiles the
# architecture. Each links hipconv_arch_<name>_src, an interface library that holds the sources,
# include directories and options.
#
# TARGETS has to be last. publish_to_miopen.sh's embargo guard reads an embargoed arch's
# GPU names straight out of its call site, taking everything from TARGETS to the closing
# paren, and refuses to publish on a token that is not a gfx name.
function(hipconv_add_arch_lib name)
    cmake_parse_arguments(ARG "" "" "TARGETS" ${ARGN})
    if(NOT ARG_TARGETS)
        message(FATAL_ERROR "hipconv_add_arch_lib(${name}): TARGETS is required")
    endif()

    hipconv_intersect_gpus("${ARG_TARGETS}" served_gpus)
    if(NOT served_gpus)
        return()
    endif()

    set(HIPCONV_ARCH_NAME "${name}")
    string(TOUPPER "${name}" HIPCONV_ARCH_NAME_UPPER)

    configure_file(
        ${HIPCONV_ROOT}/src/algorithm_registry.hpp.in
        algorithm_registry.hpp
        @ONLY
    )
    set(sources
        "${CMAKE_CURRENT_SOURCE_DIR}/direct_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/grouped_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/depthwise_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/stream_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/fast_backend.cpp"
        # The architecture's wave size and matrix rate, which the registry row carries; see
        # ArchRates in src/arch_registry.h.
        "${CMAKE_CURRENT_SOURCE_DIR}/arch_rates.cpp"
    )
    # One .cpp per kernel header, globbed here.
    #
    # hipconv_autoshard generates the per-config shard .cpp files for direct,
    # direct_l1, depthwise_1d/2d_toeplitz and depthwise_wgrad_hankel into the
    # build tree and adds them with target_sources, so the glob sees only their
    # host helper .cpp.
    file(GLOB variant_sources CONFIGURE_DEPENDS
        "grouped/*.cpp"
        "grouped/*/*.cpp"
        "depthwise/*.cpp"
        "depthwise/*/*.cpp"
        "direct/*.cpp"
        "direct_wgrad/*.cpp"
        "direct/direct_l1/*.cpp"
        "direct/direct/*.cpp"
        "direct/direct_wgrad/*.cpp"
        "direct/patch_embed/*.cpp"
        "direct/direct_flex/*.cpp"
        "direct/direct_flex_wgrad/*.cpp"
        "direct/stem/*.cpp"
        "direct/stem_wgrad/*.cpp"
        "direct/lowk_wgrad/*.cpp"
        "direct/lowk_fprop/*.cpp"
        "direct/stem_dgrad/*.cpp"
        "stream/*/*.cpp"
        "fast/*/*.cpp"
    )
    list(APPEND sources "${variant_sources}")
    set_source_files_properties(${sources} PROPERTIES LANGUAGE HIP)

    set(src_target hipconv_arch_${name}_src)
    add_library(${src_target} INTERFACE)
    target_sources(${src_target} INTERFACE ${sources})
    target_include_directories(${src_target} INTERFACE
        "${HIPCONV_ROOT}/src"
        "${HIPCONV_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${src_target} INTERFACE hipconv_headers hip::device)
    target_compile_options(${src_target} INTERFACE ${HIPCONV_DEVICE_COMPILE_OPTIONS})

    set(object_targets "")
    foreach(gpu IN LISTS served_gpus)
        hipconv_gpu_suffix("${gpu}" suffix)
        list(APPEND object_targets hipconv_arch_${name}_${suffix})
        hipconv_add_arch_objects(hipconv_arch_${name}_${suffix} ${src_target} "${gpu}")
    endforeach()

    set_target_properties(${src_target} PROPERTIES
        HIPCONV_ARCH_NAME ${name}
        HIPCONV_ARCH_TARGETS "${ARG_TARGETS}"
        HIPCONV_ARCH_GPUS "${served_gpus}"
        HIPCONV_ARCH_OBJECT_TARGETS "${object_targets}"
    )
endfunction()

# One object library of an architecture, compiled for `gpus`.
function(hipconv_add_arch_objects target src_target gpus)
    add_library(${target} OBJECT)
    target_link_libraries(${target} PRIVATE ${src_target})
    # Position-independent so the objects can link into a shared library.
    set_target_properties(${target} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        HIP_ARCHITECTURES "${gpus}"
    )
    # The shipped kernels' disassembly is what hot_loop_check.py reads, so the collection
    # has to run after this library rather than only after the tests. It already did by
    # accident, since every test links this; saying so keeps a library-only build honest.
    if(TARGET collect-asm)
        add_dependencies(collect-asm ${target})
    endif()
endfunction()

function(hipconv_autoshard)
    cmake_parse_arguments(ARG
        ""
        "ARCH;NAMESPACE;KERNEL_CLASS;CONFIG_TABLE;KERNEL;MATCHER_HPP;MATCHER_CPP;NUM_SHARDS"
        "EXTRA_HIP_FLAGS"
        ${ARGN})
    # A family opts into reporting occupancy solely by defining `kernel_handles<cfg>` beside
    # `launch_impl<cfg>` in KERNEL: the generated kernel table detects it with a `requires`
    # expression and wires it up automatically. See docs/kernel-resources.md.
    # A directory that sets HIPCONV_AUTOSHARD_MODEL to a performance model's name, such as gfx950,
    # points each config's kernel at its inputs to that model, which perf_model/<model>_inputs.h
    # computes at compile time from the family's visit_config_fields.
    set(ARG_MODEL "${HIPCONV_AUTOSHARD_MODEL}")
    set(target hipconv_arch_${ARG_ARCH}_src)
    # An architecture that supports no GPU in the build has no target to shard into.
    if(NOT TARGET ${target})
        return()
    endif()
    set(autoshard_target hipconv_arch_${ARG_ARCH}_${ARG_NAMESPACE}_autoshard)
    set(autoshard_cpp ${ARG_NAMESPACE}_autoshard.cpp)
    set(autogen_target ${autoshard_target}_generate)
    set(autogen_dir ${CMAKE_CURRENT_BINARY_DIR}/autoshard)
    set(prefix ${autogen_dir}/${ARG_NAMESPACE}_)
    set(libautoshard_sources
        ${HIPCONV_ROOT}/cmake/libautoshard.cpp
        ${HIPCONV_ROOT}/src/conv_params.cpp
        ${HIPCONV_ROOT}/src/data_type_field.cpp
        ${HIPCONV_ROOT}/src/direction_field.cpp
        ${HIPCONV_ROOT}/src/kv_descriptor.cpp
    )

    file(MAKE_DIRECTORY ${autogen_dir})

    if(NOT TARGET libautoshard)
        # Set the library type to STATIC explicitly.
        #
        # Without a type this follows BUILD_SHARED_LIBS, which MIOpen sets. A Windows DLL
        # exports no symbols without dllexport, so the generators fail to link against
        # make_autoshard.
        add_library(libautoshard STATIC ${libautoshard_sources})
        target_include_directories(libautoshard PUBLIC ${HIPCONV_ROOT}/cmake/ ${HIPCONV_ROOT}/include/ ${HIPCONV_ROOT}/src/)
        target_link_libraries(libautoshard PUBLIC hipconv_headers)
        target_compile_options(libautoshard PRIVATE ${HIPCONV_HOST_WARNING_FLAGS})
    endif()

    configure_file(
        ${HIPCONV_ROOT}/cmake/autoshard.cpp.in
        ${autoshard_cpp}
        @ONLY
    )
    # Compile the matcher as C++ through a wrapper that includes it.
    #
    # hipconv_add_arch_lib marks the matcher LANGUAGE HIP in this directory. Listing it here
    # would make CMake link the generator as HIP, whose link line omits CMAKE_CXX_FLAGS_<CONFIG>
    # and so drops a sanitizer runtime that the C++ objects need.
    set(matcher_cpp ${ARG_NAMESPACE}_matcher.cpp)
    cmake_path(ABSOLUTE_PATH ARG_MATCHER_CPP OUTPUT_VARIABLE matcher_cpp_path)
    file(CONFIGURE OUTPUT ${matcher_cpp}
         CONTENT "#include \"${matcher_cpp_path}\"\n")
    add_executable(${autoshard_target} ${autoshard_cpp} ${matcher_cpp})
    target_link_libraries(${autoshard_target} libautoshard)
    target_include_directories(${autoshard_target} PRIVATE
        "${HIPCONV_ROOT}/src"
        "${HIPCONV_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(${autoshard_target} PRIVATE ${HIPCONV_HOST_WARNING_FLAGS})

    set(generated_files "${prefix}kernel_table.cpp")
    math(EXPR num_shards_1 "${ARG_NUM_SHARDS}-1")
    foreach(i RANGE ${num_shards_1})
        list(APPEND generated_files "${prefix}shard${i}.cpp")
    endforeach()

    add_custom_command(OUTPUT ${generated_files}
                      COMMAND ${autoshard_target} ${autogen_dir}
                      DEPENDS ${autoshard_target})

    # Run the generator in one custom target; the object libraries of every GPU depend on it
    # and compile its output.
    add_custom_target(${autogen_target} DEPENDS ${generated_files})
    get_target_property(object_targets ${target} HIPCONV_ARCH_OBJECT_TARGETS)
    foreach(object_target IN LISTS object_targets)
        add_dependencies(${object_target} ${autogen_target})
    endforeach()

    target_sources(${target} INTERFACE ${generated_files})
    set_source_files_properties(${generated_files} PROPERTIES LANGUAGE HIP)
    if(ARG_EXTRA_HIP_FLAGS)
        set_source_files_properties(${generated_files} PROPERTIES
            COMPILE_OPTIONS "${ARG_EXTRA_HIP_FLAGS}")
    endif()

endfunction()

# Give the architecture `arch` a kernel resource table in each GPU library that holds it.
#
# The table maps each kernel's host handle to the registers and LDS the compiler gave it, so that
# the architecture's get_launch_cost can compute the kernel's occupancy without a GPU. Call it
# after hipconv_add_arch_lib, which it must not be a part of: publish_to_miopen.sh parses that
# call's TARGETS. See docs/kernel-resources.md.
function(hipconv_kernel_resources arch)
    if(TARGET hipconv_arch_${arch}_src)
        set_target_properties(hipconv_arch_${arch}_src PROPERTIES
            HIPCONV_ARCH_KERNEL_RESOURCES ON)
    endif()
endfunction()

# Add the kernel resource table of `object_target`'s code for `gpu` to `library`.
#
# The table is generated from the compiled objects, so it cannot be part of the object library:
# it is compiled into `library`, once the objects exist.
function(hipconv_add_kernel_resources library object_target gpu)
    # The table's target, files and Windows stub are named per library.
    get_target_property(_kernel_resources_gpu ${library} HIPCONV_KERNEL_RESOURCES_GPU)
    if(_kernel_resources_gpu)
        message(FATAL_ERROR "hipconv: ${library} already has the kernel resource table of "
                            "${_kernel_resources_gpu}; a library holds one table, so none can be "
                            "generated for ${gpu} (docs/kernel-resources.md)")
    endif()
    set_target_properties(${library} PROPERTIES HIPCONV_KERNEL_RESOURCES_GPU ${gpu})
    # The generator reads ELF. Where objects are of another format, such as Windows' COFF, the
    # library gets a stand-in that knows no kernel, so that every occupancy is unknown.
    #
    # Both are compiled as HIP like the rest of the library, which carries the device compiler's
    # options.
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(WARNING "hipconv: kernel_resources_gen reads ELF objects only; on "
                        "${CMAKE_SYSTEM_NAME} every occupancy is unknown and ranks as 0")
        set(stub ${HIPCONV_ROOT}/src/kernel_resources_unavailable.cpp)
        set_source_files_properties(${stub} PROPERTIES LANGUAGE HIP)
        target_sources(${library} PRIVATE ${stub})
        return()
    endif()
    if(NOT TARGET kernel_resources_gen)
        add_executable(kernel_resources_gen ${HIPCONV_ROOT}/cmake/kernel_resources_gen.cpp)
        target_compile_options(kernel_resources_gen PRIVATE ${HIPCONV_HOST_WARNING_FLAGS})
    endif()
    set(dir ${CMAKE_CURRENT_BINARY_DIR}/kernel_resources)
    # A multi-config generator (Ninja Multi-Config, Visual Studio) evaluates $<TARGET_OBJECTS:...>
    # to a different path list per config, and a kernel's resources can differ by config too; a
    # name shared across configs would make file(GENERATE) below fail on the conflicting content,
    # so give each config's objects list and table their own name.
    get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_multi_config)
        set(objects ${dir}/${library}_objects_$<CONFIG>.txt)
        set(table ${dir}/${library}_kernel_resources_$<CONFIG>.cpp)
    else()
        set(objects ${dir}/${library}_objects.txt)
        set(table ${dir}/${library}_kernel_resources.cpp)
    endif()
    file(MAKE_DIRECTORY ${dir})
    # One object per line, read by the tool through @<file>: a library has too many objects for
    # a command line.
    file(GENERATE OUTPUT ${objects}
         CONTENT "$<JOIN:$<TARGET_OBJECTS:${object_target}>,\n>\n")
    add_custom_command(OUTPUT ${table}
                       COMMAND kernel_resources_gen ${gpu} ${table} @${objects}
                       DEPENDS kernel_resources_gen $<TARGET_OBJECTS:${object_target}> ${objects}
                       COMMENT "Writing the kernel resource table of ${library}"
                       VERBATIM)
    set_source_files_properties(${table} PROPERTIES LANGUAGE HIP)
    add_custom_target(${library}_kernel_resources DEPENDS ${table})
    add_dependencies(${library}_kernel_resources ${object_target})
    add_dependencies(${library} ${library}_kernel_resources)
    target_sources(${library} PRIVATE ${table})
endfunction()

# Emit the arch registry: one row per GPU in each built architecture's TARGETS.
#
# `targets` lists the hipconv_arch_<name>_src target of each built architecture. For a per-GPU
# library, ONLY_GPU limits the registry to one row, the GPU the library holds code for. The
# library then resolves no other GPU of its architecture, such as gfx1250-strict in
# hipconv_gfx1250.
function(hipconv_make_arch_registry targets out_file_name)
    cmake_parse_arguments(ARG "" "ONLY_GPU" "" ${ARGN})
    string(REGEX REPLACE ":.*" "" only_gpu "${ARG_ONLY_GPU}")
    set(HIPCONV_REG_DECLS "")
    set(HIPCONV_REG_ROWS "")
    foreach(target IN LISTS targets)
        get_target_property(name ${target} HIPCONV_ARCH_NAME)
        get_target_property(gpus ${target} HIPCONV_ARCH_TARGETS)
        if(only_gpu)
            set(gpus "${only_gpu}")
        endif()
        string(APPEND HIPCONV_REG_DECLS
            "#include \"arch/${name}/algorithm_registry.hpp\"\n"
        )
        foreach(gpu IN LISTS gpus)
            string(APPEND HIPCONV_REG_ROWS
                "{ \"${gpu}\", algos_${name}, &rates_${name}, },\n"
            )
        endforeach()
    endforeach()
    configure_file(
        ${HIPCONV_ROOT}/src/arch_registry.cpp.in
        ${out_file_name}
        @ONLY
    )
endfunction()
