# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Stand-ins for the command pieces InstalledPytestEntry.cmake reads, for the
# tests that run it in CMake's script mode without platform/CMakeLists.txt,
# which defines the real ones: platform/tests/tools/test_installed_pytest_entry.py
# and the provider's descriptor-packaging/tests/test_rocke_ctest_category_wiring.py.
# Include it before the module. Each value is a short text a test can find in a
# registered command, not a real plugin or option. A piece the module starts to
# read is added here too; the module stops the configure when one is missing.
set(_ROCKE_INSTALLED_PYTEST "python -m pytest -p shard")
set(_ROCKE_INSTALLED_PYTEST_WORKERS "-p workers")
set(_ROCKE_INSTALLED_PYTEST_DEFAULT_WORKER_COUNT 4)
set(_ROCKE_INSTALLED_PYTEST_GPU_TEST_POLICY "-p gpu_policy")
set(_ROCKE_INSTALLED_PYTEST_GPU_TEST_LIMIT "--timeout=120 -p gpu_policy")
set(_ROCKE_INSTALLED_GPU_RESOURCE_LOCK "rocke_gpu")
