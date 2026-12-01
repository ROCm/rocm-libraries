// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// LLVM (C API) and amd-comgr identity, comgr's pinned environment, and the comgr link.
#include "codegen/toolchain.h"

#include <amd_comgr/amd_comgr.h>
#include <llvm-c/Core.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <link.h>
extern char** environ;
#endif

namespace jitkc::codegen::toolchain
{

namespace
{

std::string hex(const uint8_t* p, size_t n)
{
    static const char* d = "0123456789abcdef";
    std::string s;
    s.reserve(2 * n);
    for(size_t i = 0; i < n; ++i)
    {
        s += d[p[i] >> 4];
        s += d[p[i] & 15];
    }
    return s;
}

#if !defined(_WIN32)
struct BuildIdSearch
{
    uintptr_t addr = 0;
    bool found = false;
    std::string id;
};

int findBuildId(dl_phdr_info* info, size_t, void* data)
{
    auto* s = static_cast<BuildIdSearch*>(data);
    bool contains = false;
    for(int i = 0; i < info->dlpi_phnum && !contains; ++i)
    {
        const auto& ph = info->dlpi_phdr[i];
        const uintptr_t start = info->dlpi_addr + ph.p_vaddr;
        contains = ph.p_type == PT_LOAD && s->addr >= start && s->addr < start + ph.p_memsz;
    }
    if(!contains)
        return 0;
    s->found = true;
    for(int i = 0; i < info->dlpi_phnum && s->id.empty(); ++i)
    {
        const auto& ph = info->dlpi_phdr[i];
        if(ph.p_type != PT_NOTE)
            continue;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(info->dlpi_addr + ph.p_vaddr);
        const uint8_t* end = p + ph.p_memsz;
        while(p + 12 <= end)
        {
            uint32_t namesz = 0, descsz = 0, type = 0;
            std::memcpy(&namesz, p, 4);
            std::memcpy(&descsz, p + 4, 4);
            std::memcpy(&type, p + 8, 4);
            const uint8_t* name = p + 12;
            const uint8_t* desc = name + ((namesz + 3u) & ~3u);
            if(desc + descsz > end || desc < name)
                break;
            if(type == 3 /* NT_GNU_BUILD_ID */ && namesz == 4 && std::memcmp(name, "GNU", 4) == 0)
            {
                s->id = hex(desc, descsz);
                break;
            }
            p = desc + ((descsz + 3u) & ~3u);
        }
    }
    return 1;
}
#endif

// The identity of the loaded library that contains `symbol`: its GNU build id on ELF platforms; on
// Windows the PE header's TimeDateStamp and SizeOfImage (with /Brepro, as LLVM builds use, the
// stamp is a hash of the image). "unknown" when it cannot be read.
std::string libraryBuildId(const void* symbol)
{
#if defined(_WIN32)
    HMODULE m = nullptr;
    if(!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                               | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(symbol),
                           &m)
       || !m)
        return "unknown";
    const auto* base = reinterpret_cast<const uint8_t*>(m);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if(dos->e_magic != IMAGE_DOS_SIGNATURE)
        return "unknown";
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    if(nt->Signature != IMAGE_NT_SIGNATURE)
        return "unknown";
    char buf[64];
    std::snprintf(buf,
                  sizeof(buf),
                  "pe-%08lx-%08lx",
                  static_cast<unsigned long>(nt->FileHeader.TimeDateStamp),
                  static_cast<unsigned long>(nt->OptionalHeader.SizeOfImage));
    return buf;
#else
    BuildIdSearch s;
    s.addr = reinterpret_cast<uintptr_t>(symbol);
    dl_iterate_phdr(findBuildId, &s);
    return s.id.empty() ? "unknown" : "build-id " + s.id;
#endif
}

std::mutex& linkMutex()
{
    static std::mutex m;
    return m;
}

void unsetVar(const std::string& name)
{
#if defined(_WIN32)
    _putenv_s(name.c_str(), "");
    SetEnvironmentVariableA(name.c_str(), nullptr);
#else
    unsetenv(name.c_str());
#endif
}

void setVar(const char* name, const char* value)
{
#if defined(_WIN32)
    _putenv_s(name, value);
    SetEnvironmentVariableA(name, value);
#else
    setenv(name, value, 1);
#endif
}

std::string statusText(amd_comgr_status_t s)
{
    const char* t = nullptr;
    if(amd_comgr_status_string(s, &t) != AMD_COMGR_STATUS_SUCCESS || !t)
        return "status " + std::to_string(static_cast<int>(s));
    return t;
}

} // namespace

void pinComgrEnvironment()
{
    static std::once_flag once;
    std::call_once(once, [] {
        std::vector<std::string> entries, names;
#if defined(_WIN32)
        if(char* block = GetEnvironmentStringsA())
        {
            for(const char* e = block; *e; e += std::strlen(e) + 1)
                entries.emplace_back(e);
            FreeEnvironmentStringsA(block);
        }
#else
        for(char** e = environ; e && *e; ++e)
            entries.emplace_back(*e);
#endif
        for(const std::string& e : entries)
        {
            const size_t eq = e.find('=');
            if(eq == std::string::npos || eq == 0) // Windows' "=C:=C:\..." per-drive entries
                continue;
            std::string name = e.substr(0, eq);
            std::string key = name;
#if defined(_WIN32)
            for(char& c : key) // environment names are case-insensitive on Windows
                c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
#endif
            if(key.rfind("AMD_COMGR_", 0) == 0 || key == "LLVM_PATH")
                names.push_back(name);
        }
        for(const std::string& n : names)
            unsetVar(n);
        setVar("AMD_COMGR_CACHE", "0");
    });
}

const std::string& comgrIdentity()
{
    static const std::string v = [] {
        size_t major = 0, minor = 0;
        amd_comgr_get_version(&major, &minor);
        return "comgr " + std::to_string(major) + "." + std::to_string(minor) + " ("
               + libraryBuildId(reinterpret_cast<const void*>(&amd_comgr_get_version)) + ")";
    }();
    return v;
}

const std::string& llvmIdentity()
{
    static const std::string v = [] {
        unsigned maj = 0, min = 0, pat = 0;
        LLVMGetVersion(&maj, &min, &pat);
        return std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat) + " ("
               + libraryBuildId(reinterpret_cast<const void*>(&LLVMGetVersion)) + ")";
    }();
    return v;
}

bool comgrSharesLlvm()
{
    static const bool shared = [] {
#if defined(_WIN32)
        return false; // amd_comgr carries its own (static) LLVM; LLVM-C.dll is a separate copy
#else
        // dlsym on comgr's own handle searches comgr and its dependencies: the LLVM C function it
        // resolves to is this process's only if comgr runs on the same LLVM library.
        Dl_info info{};
        if(!dladdr(reinterpret_cast<const void*>(&amd_comgr_get_version), &info) || !info.dli_fname)
            return false;
        void* h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
        if(!h)
            return false;
        void* s = dlsym(h, "LLVMGetVersion");
        dlclose(h);
        return s == reinterpret_cast<const void*>(&LLVMGetVersion);
#endif
    }();
    return shared;
}

std::string link(const std::vector<uint8_t>& relocatable,
                 const std::string& target,
                 std::vector<uint8_t>& codeObject)
{
    pinComgrEnvironment();
    std::lock_guard<std::mutex> lock(linkMutex());
    amd_comgr_data_t input{}, log{}, output{};
    amd_comgr_data_set_t inSet{}, outSet{};
    amd_comgr_action_info_t info{};
    bool haveInput = false, haveLog = false, haveOutput = false, haveIn = false, haveOut = false,
         haveInfo = false;
    std::string diag;
    auto check = [&](amd_comgr_status_t s, const char* what) {
        if(s != AMD_COMGR_STATUS_SUCCESS && diag.empty())
            diag = std::string("link: comgr ") + what + ": " + statusText(s);
        return diag.empty();
    };
    const std::string isa = "amdgcn-amd-amdhsa--" + target;
    if(check(amd_comgr_create_data(AMD_COMGR_DATA_KIND_RELOCATABLE, &input), "create_data"))
        haveInput = true;
    if(diag.empty())
        check(amd_comgr_set_data(
                  input, relocatable.size(), reinterpret_cast<const char*>(relocatable.data())),
              "set_data");
    if(diag.empty())
        check(amd_comgr_set_data_name(input, "kernel.o"), "set_data_name");
    if(diag.empty() && check(amd_comgr_create_data_set(&inSet), "create_data_set"))
        haveIn = true;
    if(diag.empty())
        check(amd_comgr_data_set_add(inSet, input), "data_set_add");
    if(diag.empty() && check(amd_comgr_create_data_set(&outSet), "create_data_set"))
        haveOut = true;
    if(diag.empty() && check(amd_comgr_create_action_info(&info), "create_action_info"))
        haveInfo = true;
    if(diag.empty())
        check(amd_comgr_action_info_set_isa_name(info, isa.c_str()),
              ("set_isa_name '" + isa + "'").c_str());
    if(diag.empty())
        check(amd_comgr_action_info_set_logging(info, true), "set_logging");
    if(diag.empty())
    {
        amd_comgr_status_t s = amd_comgr_do_action(
            AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, info, inSet, outSet);
        if(s != AMD_COMGR_STATUS_SUCCESS)
        {
            diag = "link: comgr link failed: " + statusText(s);
            size_t n = 0;
            if(amd_comgr_action_data_count(outSet, AMD_COMGR_DATA_KIND_LOG, &n)
                   == AMD_COMGR_STATUS_SUCCESS
               && n > 0
               && amd_comgr_action_data_get_data(outSet, AMD_COMGR_DATA_KIND_LOG, 0, &log)
                      == AMD_COMGR_STATUS_SUCCESS)
            {
                haveLog = true;
                size_t size = 0;
                if(amd_comgr_get_data(log, &size, nullptr) == AMD_COMGR_STATUS_SUCCESS && size > 0)
                {
                    std::string text(size, '\0');
                    if(amd_comgr_get_data(log, &size, text.data()) == AMD_COMGR_STATUS_SUCCESS)
                    {
                        text.resize(size);
                        while(!text.empty() && (text.back() == '\n' || text.back() == '\0'))
                            text.pop_back();
                        if(!text.empty())
                            diag += ":\n" + text;
                    }
                }
            }
        }
    }
    if(diag.empty())
    {
        size_t n = 0;
        if(check(amd_comgr_action_data_count(outSet, AMD_COMGR_DATA_KIND_EXECUTABLE, &n),
                 "action_data_count")
           && n != 1)
            diag = "link: comgr produced " + std::to_string(n) + " code objects, expected 1";
    }
    if(diag.empty()
       && check(amd_comgr_action_data_get_data(outSet, AMD_COMGR_DATA_KIND_EXECUTABLE, 0, &output),
                "get_data"))
        haveOutput = true;
    if(diag.empty())
    {
        size_t size = 0;
        if(check(amd_comgr_get_data(output, &size, nullptr), "get_data size"))
        {
            codeObject.resize(size);
            if(check(amd_comgr_get_data(output, &size, reinterpret_cast<char*>(codeObject.data())),
                     "get_data"))
                codeObject.resize(size);
        }
        if(diag.empty() && codeObject.empty())
            diag = "link: comgr wrote an empty code object";
    }
    if(haveOutput)
        amd_comgr_release_data(output);
    if(haveLog)
        amd_comgr_release_data(log);
    if(haveInfo)
        amd_comgr_destroy_action_info(info);
    if(haveOut)
        amd_comgr_destroy_data_set(outSet);
    if(haveIn)
        amd_comgr_destroy_data_set(inSet);
    if(haveInput)
        amd_comgr_release_data(input);
    if(!diag.empty())
        codeObject.clear();
    return diag;
}

} // namespace jitkc::codegen::toolchain
