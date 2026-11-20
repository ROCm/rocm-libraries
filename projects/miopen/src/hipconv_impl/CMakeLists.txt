# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# One shared library MIOpenCKHipConv_<gfx> per GPU in GPU_TARGETS that hipconv supports, built
# from hipconv's static hipconv_<gpu> (HIPCONV_GPU_LIBRARIES). ConvHipConv loads the library for
# the handle's device (HipConvPlugin::Get in src/solver/conv/hipconv_plugin.cpp). libMIOpen holds
# no hipconv device code.
#
# kpack, TheRock's artifact splitter, ships a MIOpenCK* library whole in the artifact of the GPU
# its name ends with, which puts each plugin in its GPU's artifact. <gfx> is the GPU name without
# target features, as HipConvPlugin::Get forms it.

set(HIPCONV_PLUGIN_TARGETS)
foreach(_library IN LISTS HIPCONV_GPU_LIBRARIES)
    get_target_property(_gpu ${_library} HIPCONV_GPU)
    string(REGEX REPLACE ":.*" "" _gpu_base "${_gpu}")
    set(_plugin "MIOpenCKHipConv_${_gpu_base}")
    if(TARGET ${_plugin})
        message(STATUS "MIOpen hipconv: ${_plugin} already built for another variant of "
                       "${_gpu_base}; skipping ${_gpu}")
        continue()
    endif()

    hipconv_add_plugin(${_plugin} ${_library})
    list(APPEND HIPCONV_PLUGIN_TARGETS ${_plugin})

    # Keeps the host ubsan_offload runtime out of the plugin under a UBSan build, as for
    # libMIOpen (src/CMakeLists.txt).
    if(MIOPEN_DISABLE_DEVICE_UBSAN)
        target_link_options(${_plugin} PRIVATE "SHELL:-Xarch_device -fno-sanitize=undefined")
    endif()

    # Place each plugin beside libMIOpen, where HipConvPlugin::Get looks, in the build tree and
    # after installation.
    set_target_properties(${_plugin} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        INSTALL_RPATH "$ORIGIN")

    miopen_embed_version_resource(${_plugin} "MIOpen hipconv Plugin (${_gpu_base})" ${_plugin})

    install(TARGETS ${_plugin}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endforeach()

if(NOT HIPCONV_PLUGIN_TARGETS)
    message(STATUS "MIOpen hipconv: no GPU in GPU_TARGETS that hipconv supports; "
                   "building no hipconv plugin")
endif()

set(HIPCONV_PLUGIN_TARGETS "${HIPCONV_PLUGIN_TARGETS}" PARENT_SCOPE)
