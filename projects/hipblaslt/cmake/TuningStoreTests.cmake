# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# The host-only tests of the tuning store, for a build with or without clients.
add_executable(hipblaslt-test-tuning-store
    "${PROJECT_SOURCE_DIR}/clients/tests/src/tuning_store_test.cpp"
    "${PROJECT_SOURCE_DIR}/clients/tests/src/tuning_overlay_test.cpp")
target_include_directories(hipblaslt-test-tuning-store
    PRIVATE "${PROJECT_SOURCE_DIR}/clients/common/include")
target_link_libraries(hipblaslt-test-tuning-store
    PRIVATE
        hipblaslt-tuning-store
        GTest::gtest
        GTest::gtest_main
)

# Stand-ins for the runtime's tuning fields, problem setters and support flags,
# so the generated adapters are tested without a device. Each binding is read
# from the table here, independently of those adapters.
block()
    file(READ "${PROJECT_SOURCE_DIR}/tensilelite/tensilelite/Kintsugi/tunable_parameters.json" table)
    string(JSON count LENGTH "${table}" parameters)
    math(EXPR last "${count} - 1")
    set(members "")
    set(flags "")
    set(bindings "")
    set(extension_setters "")
    foreach(index RANGE ${last})
        string(JSON runtime GET "${table}" parameters ${index} runtime)
        string(JSON field GET "${runtime}" tuning_field)
        string(JSON setter GET "${runtime}" problem_setter)
        string(JSON flag GET "${runtime}" support_field)
        string(JSON extension_setter GET "${runtime}" extension_setter)
        string(APPEND members "        int64_t ${field} = -1;\n"
                              "        void ${setter}(int64_t value) { ${field} = value; }\n")
        string(APPEND flags "        bool ${flag} = false;\n")
        string(APPEND bindings "        {&TestTuning::${field}, &TestSupport::${flag}},\n")
        string(APPEND extension_setters "        case ${index}: tuning.${extension_setter}(value); break;\n")
    endforeach()
    # Embed the CLI export so installed tests need no access to the source tree.
    set(golden "${PROJECT_SOURCE_DIR}/utilities/kintsugi/tests/fixtures/overlay_golden.csv")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${golden}")
    file(READ "${golden}" overlay_csv)
    configure_file("${PROJECT_SOURCE_DIR}/clients/tests/src/tuning_overlay_test.hpp.in"
                   "tuning_store/tuning_overlay_test.hpp" @ONLY)
    foreach(target hipblaslt-test-tuning-store hipblaslt-test)
        if(TARGET ${target})
            target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/tuning_store")
        endif()
    endforeach()
endblock()
