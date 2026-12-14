// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hip/hip_runtime_api.h>
#include <string>
#include <string_view>
#include <vector>

namespace hip_kernel_provider::compilation
{

/// One embedded header handed to hiprtcCreateProgram.
struct EmbeddedHeader
{
    const char* name;
    std::string_view text;
};

/// Everything hiprtc compiles a program from: its source and every embedded header.
struct ProgramSources
{
    std::string_view source;
    std::vector<EmbeddedHeader> headers;
};

/// The embedded source of @p programName and the embedded headers, in the order
/// hiprtcCreateProgram receives them. Throws HipdnnPluginException for an unknown program.
ProgramSources loadProgramSources(const std::string& programName);

class Program
{
public:
    /// Tag selecting the constructor that loads an existing code object.
    struct LoadCodeObject
    {
    };

    /// Compiles @p kernelFileName with @p options and loads the result.
    Program(const std::string& kernelFileName, const std::vector<std::string>& options);

    /// Loads @p codeObject, a code object compiled earlier, without compiling.
    Program(LoadCodeObject tag, std::string programName, std::vector<char> codeObject);

    /// Compiles @p sources as @p programName with @p options and returns the code object.
    /// Throws HipdnnPluginException, with the compiler log, if compilation fails.
    static std::vector<char> compile(const std::string& programName,
                                     const ProgramSources& sources,
                                     const std::vector<std::string>& options);

    hipFunction_t getKernel(const std::string& kernelName) const;

    /// The loaded code object.
    const std::vector<char>& binary() const noexcept
    {
        return _binary;
    }

    ~Program();

    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&) = default;
    Program& operator=(Program&&) = default;

private:
    std::string _programName;
    hipModule_t _module = nullptr;
    std::vector<char> _binary;
};

} // namespace hip_kernel_provider::compilation
