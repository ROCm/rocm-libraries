// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * rocke_runtime/comgr.hpp -- LLVM IR text to an HSA code object through
 * libamd_comgr, in process: the C++ twin of python/rocke/runtime/comgr.py.
 *
 *   Python (runtime/comgr.py)                  C++ (this file)
 *   build_hsaco_from_llvm_ir(ir, isa, options) -> rocke::Compiler::compile
 *   ComgrTimings                               -> rocke::CompileTimings
 *   ComgrError                                 -> std::runtime_error
 *
 * A developer and test helper, not part of the engine: it is header-only and
 * C++ only, and rocke_core neither includes nor links it, so the code
 * generation library stays free of HIP and COMGR. Use it through the CMake
 * target rocke_runtime (option ROCKE_BUILD_RUNTIME).
 *
 * Both languages drive one COMGR pipeline, so one COMGR library gives the same
 * code object bytes from either: a single SOURCE named kernel.ll, language
 * LLVM_IR, one action info for COMPILE_SOURCE_TO_BC, CODEGEN_BC_TO_RELOCATABLE
 * and LINK_RELOCATABLE_TO_EXECUTABLE, and the first EXECUTABLE of the result.
 *
 * Bind to the COMGR library already retained by the engine's native compiler
 * query. Do not rediscover ROCm installations or load a competing LLVM.
 * Linux only: the loader calls are dlopen and dlsym.
 */
#ifndef ROCKE_RUNTIME_COMGR_HPP
#define ROCKE_RUNTIME_COMGR_HPP

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <dlfcn.h>

// Types and constants only: every COMGR function is called through the
// library opened below.
#include "rocke/detail/compiler_version.hpp"
#include "rocke_runtime/detail/compiler_options.hpp"
#include <amd_comgr/amd_comgr.h>

namespace rocke
{

// Wall time of each COMGR action, in milliseconds.
struct CompileTimings
{
    double bc_ms = 0;
    double relocatable_ms = 0;
    double executable_ms = 0;
};

namespace detail
{

// The COMGR entry points the pipeline calls, bound to one loaded library.
struct Comgr
{
    decltype(amd_comgr_status_string)* status_string = nullptr;
    decltype(amd_comgr_create_data_set)* create_data_set = nullptr;
    decltype(amd_comgr_destroy_data_set)* destroy_data_set = nullptr;
    decltype(amd_comgr_create_data)* create_data = nullptr;
    decltype(amd_comgr_release_data)* release_data = nullptr;
    decltype(amd_comgr_set_data)* set_data = nullptr;
    decltype(amd_comgr_set_data_name)* set_data_name = nullptr;
    decltype(amd_comgr_get_data)* get_data = nullptr;
    decltype(amd_comgr_data_set_add)* data_set_add = nullptr;
    decltype(amd_comgr_action_data_count)* action_data_count = nullptr;
    decltype(amd_comgr_action_data_get_data)* action_data_get_data = nullptr;
    decltype(amd_comgr_create_action_info)* create_action_info = nullptr;
    decltype(amd_comgr_destroy_action_info)* destroy_action_info = nullptr;
    decltype(amd_comgr_action_info_set_isa_name)* set_isa_name = nullptr;
    decltype(amd_comgr_action_info_set_language)* set_language = nullptr;
    decltype(amd_comgr_action_info_set_option_list)* set_option_list = nullptr;
    decltype(amd_comgr_action_info_set_logging)* set_logging = nullptr;
    decltype(amd_comgr_do_action)* do_action = nullptr;
};

template <typename Function>
void comgr_bind(void* library, const char* name, Function*& slot)
{
    slot = reinterpret_cast<Function*>(dlsym(library, name));
    if(!slot)
        throw std::runtime_error(std::string("COMGR library has no ") + name);
}

inline Comgr comgr_load()
{
    const auto* info = ckc::candidate_compiler_info();
    if(!info)
        throw std::runtime_error("cannot find the COMGR library used for native lowering");
    const char* path = info->comgr_path ? info->comgr_path : info->requested_comgr;
    if(!path)
        throw std::runtime_error("COMGR candidate has no library path");
    struct Close
    {
        void operator()(void* handle) const noexcept
        {
            (void)dlclose(handle);
        }
    };
    std::unique_ptr<void, Close> ref(dlopen(path, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL));
    void* library = ref.get();
    if(!library)
        throw std::runtime_error(std::string("cannot bind the retained COMGR library: ") + path);
    Comgr c;
    comgr_bind(library, "amd_comgr_status_string", c.status_string);
    comgr_bind(library, "amd_comgr_create_data_set", c.create_data_set);
    comgr_bind(library, "amd_comgr_destroy_data_set", c.destroy_data_set);
    comgr_bind(library, "amd_comgr_create_data", c.create_data);
    comgr_bind(library, "amd_comgr_release_data", c.release_data);
    comgr_bind(library, "amd_comgr_set_data", c.set_data);
    comgr_bind(library, "amd_comgr_set_data_name", c.set_data_name);
    comgr_bind(library, "amd_comgr_get_data", c.get_data);
    comgr_bind(library, "amd_comgr_data_set_add", c.data_set_add);
    comgr_bind(library, "amd_comgr_action_data_count", c.action_data_count);
    comgr_bind(library, "amd_comgr_action_data_get_data", c.action_data_get_data);
    comgr_bind(library, "amd_comgr_create_action_info", c.create_action_info);
    comgr_bind(library, "amd_comgr_destroy_action_info", c.destroy_action_info);
    comgr_bind(library, "amd_comgr_action_info_set_isa_name", c.set_isa_name);
    comgr_bind(library, "amd_comgr_action_info_set_language", c.set_language);
    comgr_bind(library, "amd_comgr_action_info_set_option_list", c.set_option_list);
    comgr_bind(library, "amd_comgr_action_info_set_logging", c.set_logging);
    comgr_bind(library, "amd_comgr_do_action", c.do_action);
    return c;
}

// A failed load throws and is tried again by the next call; a successful one
// is kept, like the engine's handle.
inline const Comgr& comgr()
{
    static const Comgr instance = comgr_load();
    return instance;
}

// Owns one COMGR handle (data, data set or action info).
template <typename Handle>
class ComgrOwned
{
public:
    using Destroy = amd_comgr_status_t(Handle);

    explicit ComgrOwned(Destroy* destroy)
        : destroy_(destroy)
    {
    }
    ComgrOwned(const ComgrOwned&) = delete;
    ComgrOwned& operator=(const ComgrOwned&) = delete;
    ~ComgrOwned()
    {
        if(value.handle)
            destroy_(value);
    }

    Handle value{};

private:
    Destroy* destroy_;
};

inline std::vector<std::byte>
    comgr_read(const Comgr& c, amd_comgr_data_set_t set, amd_comgr_data_kind_t kind, size_t index)
{
    ComgrOwned<amd_comgr_data_t> data(c.release_data);
    size_t size = 0;
    if(c.action_data_get_data(set, kind, index, &data.value) != AMD_COMGR_STATUS_SUCCESS
       || c.get_data(data.value, &size, nullptr) != AMD_COMGR_STATUS_SUCCESS)
        return {};
    std::vector<std::byte> bytes(size);
    if(c.get_data(data.value, &size, reinterpret_cast<char*>(bytes.data()))
       != AMD_COMGR_STATUS_SUCCESS)
        return {};
    bytes.resize(size);
    return bytes;
}

// The diagnostics COMGR logged into `set` (the output set of a failed action).
inline std::string comgr_log(const Comgr& c, amd_comgr_data_set_t set)
{
    std::string text;
    size_t count = 0;
    if(c.action_data_count(set, AMD_COMGR_DATA_KIND_LOG, &count) != AMD_COMGR_STATUS_SUCCESS)
        return text;
    for(size_t i = 0; i < count; ++i)
    {
        const std::vector<std::byte> bytes = comgr_read(c, set, AMD_COMGR_DATA_KIND_LOG, i);
        text.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    return text;
}

inline void comgr_check(const Comgr& c,
                        amd_comgr_status_t status,
                        const char* where,
                        const std::string& log = {})
{
    if(status == AMD_COMGR_STATUS_SUCCESS)
        return;
    const char* text = nullptr;
    c.status_string(status, &text);
    std::string message = std::string("COMGR ") + where + ": " + (text ? text : "unknown status");
    if(!log.empty())
        message += "\n" + log;
    throw std::runtime_error(message);
}

inline void comgr_action(const Comgr& c,
                         amd_comgr_action_kind_t kind,
                         const char* name,
                         amd_comgr_action_info_t info,
                         amd_comgr_data_set_t input,
                         amd_comgr_data_set_t output,
                         double* elapsed_ms)
{
    const auto start = std::chrono::steady_clock::now();
    const amd_comgr_status_t status = c.do_action(kind, info, input, output);
    *elapsed_ms
        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
    if(status != AMD_COMGR_STATUS_SUCCESS)
        comgr_check(c, status, name, comgr_log(c, output));
}

} // namespace detail

class Compiler
{
public:
    // The COMGR ISA name of a target id: "gfx950" gives
    // "amdgcn-amd-amdhsa--gfx950", and target features stay
    // ("gfx942:sramecc+:xnack-"). Text only: the id is not validated.
    static std::string isa_for(const std::string& arch)
    {
        return "amdgcn-amd-amdhsa--" + arch;
    }

    // Compile LLVM IR to an executable. Reject unmeasured or refused backend options
    // before LLVM's process-fatal argument parser sees them.
    static std::vector<std::byte> compile(const std::string& llvm_ir,
                                          const std::string& isa,
                                          const std::vector<std::string>& options = {"-O3"},
                                          CompileTimings* timings = nullptr)
    {
        const auto* compiler = ckc::candidate_compiler_info();
        for(const auto& text : options)
            if(text.find('\0') != std::string::npos)
                throw std::invalid_argument("NUL in COMGR option");
        for(std::size_t i = 0; i < options.size(); ++i)
        {
            std::string_view option = options[i];
            if(option == "-mllvm")
            {
                if(++i == options.size())
                    throw std::invalid_argument("-mllvm needs an option");
                option = options[i];
            }
            else if(option.starts_with("-mllvm="))
                option.remove_prefix(7);
            else
                continue;
            option = option.substr(0, option.find('='));
            if(!compiler || !detail::option_accepted(option, compiler->llvm_major))
                throw std::invalid_argument(
                    "LLVM backend option not qualified for the loaded compiler: "
                    + std::string(option));
        }
        const detail::Comgr& c = detail::comgr();
        detail::ComgrOwned<amd_comgr_data_set_t> source_set(c.destroy_data_set);
        detail::ComgrOwned<amd_comgr_data_set_t> bc_set(c.destroy_data_set);
        detail::ComgrOwned<amd_comgr_data_set_t> relocatable_set(c.destroy_data_set);
        detail::ComgrOwned<amd_comgr_data_set_t> executable_set(c.destroy_data_set);
        detail::ComgrOwned<amd_comgr_data_t> source(c.release_data);
        detail::ComgrOwned<amd_comgr_action_info_t> info(c.destroy_action_info);

        detail::comgr_check(c, c.create_data_set(&source_set.value), "create_data_set");
        detail::comgr_check(
            c, c.create_data(AMD_COMGR_DATA_KIND_SOURCE, &source.value), "create_data");
        detail::comgr_check(
            c, c.set_data(source.value, llvm_ir.size(), llvm_ir.data()), "set_data");
        detail::comgr_check(c, c.set_data_name(source.value, "kernel.ll"), "set_data_name");
        detail::comgr_check(c, c.data_set_add(source_set.value, source.value), "data_set_add");

        std::vector<const char*> option_list;
        option_list.reserve(options.size());
        for(const auto& option : options)
            option_list.push_back(option.c_str());
        detail::comgr_check(c, c.create_action_info(&info.value), "create_action_info");
        detail::comgr_check(c, c.set_isa_name(info.value, isa.c_str()), "set_isa_name");
        detail::comgr_check(
            c, c.set_language(info.value, AMD_COMGR_LANGUAGE_LLVM_IR), "set_language");
        detail::comgr_check(c,
                            c.set_option_list(info.value, option_list.data(), option_list.size()),
                            "set_option_list");
        // Logging only moves the diagnostics from stderr into the output set,
        // where a failure can report them; the code object is the same.
        detail::comgr_check(c, c.set_logging(info.value, true), "set_logging");

        CompileTimings elapsed;
        detail::comgr_check(c, c.create_data_set(&bc_set.value), "create_data_set");
        detail::comgr_action(c,
                             AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC,
                             "COMPILE_SOURCE_TO_BC",
                             info.value,
                             source_set.value,
                             bc_set.value,
                             &elapsed.bc_ms);
        detail::comgr_check(c, c.create_data_set(&relocatable_set.value), "create_data_set");
        detail::comgr_action(c,
                             AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE,
                             "CODEGEN_BC_TO_RELOCATABLE",
                             info.value,
                             bc_set.value,
                             relocatable_set.value,
                             &elapsed.relocatable_ms);
        detail::comgr_check(c, c.create_data_set(&executable_set.value), "create_data_set");
        detail::comgr_action(c,
                             AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE,
                             "LINK_RELOCATABLE_TO_EXECUTABLE",
                             info.value,
                             relocatable_set.value,
                             executable_set.value,
                             &elapsed.executable_ms);

        std::vector<std::byte> hsaco
            = detail::comgr_read(c, executable_set.value, AMD_COMGR_DATA_KIND_EXECUTABLE, 0);
        if(hsaco.empty())
            throw std::runtime_error("COMGR produced no code object");
        if(timings)
            *timings = elapsed;
        return hsaco;
    }
};

} // namespace rocke

#endif // ROCKE_RUNTIME_COMGR_HPP
