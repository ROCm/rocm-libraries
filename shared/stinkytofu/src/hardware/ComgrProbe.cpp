// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "stinkytofu/hardware/ComgrProbe.hpp"

#include "stinkytofu/Config/Config.h"
#include "stinkytofu/support/ErrorHandling.hpp"

#ifdef STINKYTOFU_HAS_COMGR
#include <amd_comgr/amd_comgr.h>

#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <Windows.h>
#include <delayimp.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

std::string getRocmBinDir() {
    char* rocmPath = nullptr;
    size_t len = 0;
    _dupenv_s(&rocmPath, &len, "ROCM_PATH");
    if (!rocmPath) return {};
    std::string binDir = std::string(rocmPath) + "\\bin";
    free(rocmPath);
    return binDir;
}

FARPROC WINAPI delayLoadHook(unsigned dliNotify, PDelayLoadInfo pdli) {
    if (dliNotify != dliNotePreLoadLibrary) return nullptr;

    std::string binDir = getRocmBinDir();
    if (binDir.empty()) return nullptr;

    std::string fullPath = binDir + "\\" + pdli->szDll;
    HMODULE mod =
        LoadLibraryExA(fullPath.c_str(), nullptr,
                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    return reinterpret_cast<FARPROC>(mod);
}

}  // namespace

extern "C" const PfnDliHook __pfnDliNotifyHook2 = delayLoadHook;

bool isRocmPathSet() {
    static int cached = -1;
    if (cached >= 0) return cached;
    std::string binDir = getRocmBinDir();
    if (binDir.empty()) {
        fprintf(stderr, "stinkytofu: ROCM_PATH not set, comgr probing disabled\n");
        cached = 0;
        return false;
    }
    cached = 1;
    return true;
}
#endif  // _WIN32

#endif  // STINKYTOFU_HAS_COMGR

namespace stinkytofu {

#ifdef STINKYTOFU_HAS_COMGR

namespace {

struct ComgrData {
    amd_comgr_data_t handle{};
    bool valid = false;

    ComgrData() = default;
    ~ComgrData() {
        if (valid) amd_comgr_release_data(handle);
    }
    ComgrData(const ComgrData&) = delete;
    ComgrData& operator=(const ComgrData&) = delete;
};

struct ComgrDataSet {
    amd_comgr_data_set_t handle{};
    bool valid = false;

    ComgrDataSet() = default;
    ~ComgrDataSet() {
        if (valid) amd_comgr_destroy_data_set(handle);
    }
    ComgrDataSet(const ComgrDataSet&) = delete;
    ComgrDataSet& operator=(const ComgrDataSet&) = delete;
};

struct ComgrActionInfo {
    amd_comgr_action_info_t handle{};
    bool valid = false;

    ComgrActionInfo() = default;
    ~ComgrActionInfo() {
        if (valid) amd_comgr_destroy_action_info(handle);
    }
    ComgrActionInfo(const ComgrActionInfo&) = delete;
    ComgrActionInfo& operator=(const ComgrActionInfo&) = delete;
};

constexpr const char* kProbeSourceName = "probe.s";

// The message for a comgr call that failed before the assembler gave an answer, or nothing if it
// succeeded. Such a failure says nothing about the input.
std::optional<std::string> comgrFailure(amd_comgr_status_t status, const char* call,
                                        const std::string& isaName) {
    if (status == AMD_COMGR_STATUS_SUCCESS) return std::nullopt;
    return "assembler probe for " + isaName + " could not run: " + call + " returned status " +
           std::to_string(static_cast<int>(status));
}

Expected<std::string> actionLog(amd_comgr_data_set_t outputs, const std::string& isaName) {
    size_t count = 0;
    if (auto failure =
            comgrFailure(amd_comgr_action_data_count(outputs, AMD_COMGR_DATA_KIND_LOG, &count),
                         "amd_comgr_action_data_count", isaName))
        return Expected<std::string>::Error(*failure);
    std::string log;
    for (size_t i = 0; i < count; ++i) {
        ComgrData entry;
        if (auto failure = comgrFailure(
                amd_comgr_action_data_get_data(outputs, AMD_COMGR_DATA_KIND_LOG, i, &entry.handle),
                "amd_comgr_action_data_get_data", isaName))
            return Expected<std::string>::Error(*failure);
        entry.valid = true;
        size_t size = 0;
        if (auto failure = comgrFailure(amd_comgr_get_data(entry.handle, &size, nullptr),
                                        "amd_comgr_get_data", isaName))
            return Expected<std::string>::Error(*failure);
        std::string text(size, '\0');
        if (auto failure = comgrFailure(amd_comgr_get_data(entry.handle, &size, text.data()),
                                        "amd_comgr_get_data", isaName))
            return Expected<std::string>::Error(*failure);
        log += text;
    }
    return log;
}

// Whether the log holds an assembler error located in the probe source, such as
// "/tmp/comgr-1-0-a/input/probe.s:1:1: error: invalid instruction".
bool rejectsProbeSource(const std::string& log) {
    const std::string location = std::string(kProbeSourceName) + ":";
    std::istringstream lines(log);
    for (std::string line; std::getline(lines, line);) {
        auto at = line.find(location);
        if (at != std::string::npos && line.find(": error:", at) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

Expected<bool> assembleWithComgr(const std::string& asmString, const std::string& isaName,
                                 uint32_t wavefrontSize) {
#ifdef _WIN32
    if (!isRocmPathSet()) return false;
#endif
    // Nothing assembles for an ISA this comgr does not know.
    if (!comgrSupportsIsa(isaName)) return false;

    std::optional<std::string> failure;
    auto failed = [&](amd_comgr_status_t status, const char* call) {
        failure = comgrFailure(status, call, isaName);
        return failure.has_value();
    };

    ComgrData data;
    if (failed(amd_comgr_create_data(AMD_COMGR_DATA_KIND_SOURCE, &data.handle),
               "amd_comgr_create_data"))
        return Expected<bool>::Error(*failure);
    data.valid = true;
    if (!asmString.empty() &&
        failed(amd_comgr_set_data(data.handle, asmString.size(), asmString.c_str()),
               "amd_comgr_set_data"))
        return Expected<bool>::Error(*failure);
    if (failed(amd_comgr_set_data_name(data.handle, kProbeSourceName), "amd_comgr_set_data_name"))
        return Expected<bool>::Error(*failure);

    ComgrDataSet inputSet, outputSet;
    if (failed(amd_comgr_create_data_set(&inputSet.handle), "amd_comgr_create_data_set"))
        return Expected<bool>::Error(*failure);
    inputSet.valid = true;
    if (failed(amd_comgr_create_data_set(&outputSet.handle), "amd_comgr_create_data_set"))
        return Expected<bool>::Error(*failure);
    outputSet.valid = true;
    if (failed(amd_comgr_data_set_add(inputSet.handle, data.handle), "amd_comgr_data_set_add"))
        return Expected<bool>::Error(*failure);

    ComgrActionInfo actionInfo;
    if (failed(amd_comgr_create_action_info(&actionInfo.handle), "amd_comgr_create_action_info"))
        return Expected<bool>::Error(*failure);
    actionInfo.valid = true;
    if (failed(amd_comgr_action_info_set_language(actionInfo.handle, AMD_COMGR_LANGUAGE_NONE),
               "amd_comgr_action_info_set_language") ||
        failed(amd_comgr_action_info_set_isa_name(actionInfo.handle, isaName.c_str()),
               "amd_comgr_action_info_set_isa_name") ||
        failed(amd_comgr_action_info_set_logging(actionInfo.handle, true),
               "amd_comgr_action_info_set_logging"))
        return Expected<bool>::Error(*failure);

    std::vector<const char*> options;
    if (wavefrontSize == 64) options.push_back("-mwavefrontsize64");
    if (!options.empty() && failed(amd_comgr_action_info_set_option_list(
                                       actionInfo.handle, options.data(), options.size()),
                                   "amd_comgr_action_info_set_option_list"))
        return Expected<bool>::Error(*failure);

    auto status = amd_comgr_do_action(AMD_COMGR_ACTION_ASSEMBLE_SOURCE_TO_RELOCATABLE,
                                      actionInfo.handle, inputSet.handle, outputSet.handle);
    if (status == AMD_COMGR_STATUS_SUCCESS) return true;

    // The action also fails when comgr cannot set up its work directory in TMPDIR, before the
    // assembler sees the input. Only a diagnostic on the probe source is a rejection.
    auto log = actionLog(outputSet.handle, isaName);
    if (!log) return Expected<bool>::Error(log.getError());
    if (rejectsProbeSource(*log)) return false;
    std::string message = "assembler probe for " + isaName +
                          " failed without an assembler diagnostic (comgr status " +
                          std::to_string(static_cast<int>(status)) +
                          "; check that TMPDIR is writable)";
    if (!log->empty()) message += ". comgr log:\n" + *log;
    return Expected<bool>::Error(message);
}

bool tryAssembleWithComgr(const std::string& asmString, const std::string& isaName,
                          uint32_t wavefrontSize) {
    auto accepted = assembleWithComgr(asmString, isaName, wavefrontSize);
    if (!accepted) report_fatal_error(accepted.getError());
    return *accepted;
}

bool hasComgrSupport() {
#ifdef _WIN32
    return isRocmPathSet();
#else
    return true;
#endif
}

bool comgrSupportsIsa(const std::string& isaName) {
#ifdef _WIN32
    if (!isRocmPathSet()) return false;
#endif
    size_t count = 0;
    if (amd_comgr_get_isa_count(&count) != AMD_COMGR_STATUS_SUCCESS) return false;
    for (size_t i = 0; i < count; ++i) {
        const char* name = nullptr;
        if (amd_comgr_get_isa_name(i, &name) != AMD_COMGR_STATUS_SUCCESS) continue;
        if (name && isaName == name) return true;
    }
    return false;
}

#else  // !STINKYTOFU_HAS_COMGR

Expected<bool> assembleWithComgr(const std::string& /*asmString*/, const std::string& /*isaName*/,
                                 uint32_t /*wavefrontSize*/) {
    return false;
}

bool tryAssembleWithComgr(const std::string& /*asmString*/, const std::string& /*isaName*/,
                          uint32_t /*wavefrontSize*/) {
    return false;
}

bool hasComgrSupport() {
    return false;
}

bool comgrSupportsIsa(const std::string& /*isaName*/) {
    return false;
}

#endif  // STINKYTOFU_HAS_COMGR

}  // namespace stinkytofu
