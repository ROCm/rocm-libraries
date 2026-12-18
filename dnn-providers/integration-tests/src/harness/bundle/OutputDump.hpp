// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>

namespace hipdnn_integration_tests::bundle
{

using DumpDataType = hipdnn_flatbuffers_sdk::data_objects::DataType;

// The tensor dump could not be written, or a tensor cannot be dumped. It is not a verdict of the
// case: the run stops.
class DumpError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

// Runs `step`, which does dump work only. An exception other than DumpError becomes a DumpError,
// so that no failure of the dump can pass as a failure of the case. `what` names the step; it is
// a literal, so that the guard itself allocates nothing.
template <class Step>
void dumpGuard(const char* what, Step&& step)
{
    try
    {
        step();
    }
    catch(const DumpError&)
    {
        throw;
    }
    catch(const std::exception& e)
    {
        throw DumpError(std::string(what) + ": " + e.what());
    }
}

// The environment variable that names the dump root. Unset or empty: nothing is dumped.
inline constexpr const char* OUTPUT_DUMP_ENV = "HIPDNN_TEST_DUMP_DIR";

// The dump root named by OUTPUT_DUMP_ENV, or an empty path when it is unset or empty.
inline std::filesystem::path outputDumpRoot()
{
    return std::filesystem::path(hipdnn_data_sdk::utilities::getEnv(OUTPUT_DUMP_ENV));
}

enum class DumpRole
{
    In,
    Ref,
    Eng
};

// The engine name as a directory name: ':' becomes '_'.
inline std::string dumpEngineDir(std::string engine)
{
    std::replace(engine.begin(), engine.end(), ':', '_');
    return engine;
}

// The path of one tensor file under a case folder: in/<id>.bin, ref/<id>.bin or
// eng/<engine dir>/<id>.bin.
inline std::filesystem::path
    dumpRelativePath(DumpRole role, const std::string& id, const std::string& engineDir)
{
    const std::string file = id + ".bin";
    switch(role)
    {
    case DumpRole::In:
        return std::filesystem::path("in") / file;
    case DumpRole::Ref:
        return std::filesystem::path("ref") / file;
    case DumpRole::Eng:
        return std::filesystem::path("eng") / engineDir / file;
    default:
        throw DumpError("unknown dump role");
    }
}

// The data type name of the dump format, or nullopt for a type the format does not hold.
inline std::optional<std::string> dumpDataTypeName(DumpDataType type)
{
    using DataType = DumpDataType;
    switch(type)
    {
    case DataType::FLOAT:
        return "fp32";
    case DataType::HALF:
        return "fp16";
    case DataType::BFLOAT16:
        return "bf16";
    case DataType::INT32:
        return "int32";
    case DataType::INT64:
        return "int64";
    default:
        return std::nullopt;
    }
}

// The bytes of one element of a type that dumpDataTypeName names; 0 for any other type.
inline size_t dumpElementSize(DumpDataType type)
{
    using DataType = DumpDataType;
    switch(type)
    {
    case DataType::FLOAT:
    case DataType::INT32:
        return 4;
    case DataType::HALF:
    case DataType::BFLOAT16:
        return 2;
    case DataType::INT64:
        return 8;
    default:
        return 0;
    }
}

// The bytes of a scalar `value` in the data type `type`, which is fp32 or int32.
inline std::string dumpScalarBytes(DumpDataType type, double value)
{
    using DataType = DumpDataType;
    std::string bytes;
    switch(type)
    {
    case DataType::FLOAT:
    {
        const auto typed = static_cast<float>(value);
        bytes.assign(reinterpret_cast<const char*>(&typed), sizeof(typed));
        return bytes;
    }
    case DataType::INT32:
    {
        const auto typed = static_cast<int32_t>(value);
        bytes.assign(reinterpret_cast<const char*>(&typed), sizeof(typed));
        return bytes;
    }
    default:
        throw DumpError("a baked scalar of this data type cannot be dumped");
    }
}

namespace detail
{

inline void removeQuietly(const std::filesystem::path& path)
{
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

enum class FileState
{
    Absent,
    Regular,
    Other
};

// What `path` is. A path that is not there is Absent; any other failure of the lookup (a symbolic
// link loop, no access) is a DumpError, never Absent.
inline FileState fileState(const std::filesystem::path& path)
{
    std::error_code error;
    const std::filesystem::file_status status = std::filesystem::status(path, error);
    if(status.type() == std::filesystem::file_type::not_found)
    {
        return FileState::Absent;
    }
    if(error)
    {
        throw DumpError("cannot look up " + path.string() + ": " + error.message());
    }
    return status.type() == std::filesystem::file_type::regular ? FileState::Regular
                                                                : FileState::Other;
}

inline void createParent(const std::filesystem::path& path)
{
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    if(error)
    {
        throw DumpError("cannot create " + path.parent_path().string() + ": " + error.message());
    }
}

// Closes `file`, and only after a successful close renames `tmpPath` to `finalPath`. A failed
// attempt removes its own temporary file.
inline void publishTemp(std::ofstream& file,
                        const std::filesystem::path& tmpPath,
                        const std::filesystem::path& finalPath)
{
    file.close();
    if(file.fail())
    {
        removeQuietly(tmpPath);
        throw DumpError("cannot write " + tmpPath.string());
    }
    std::error_code error;
    std::filesystem::rename(tmpPath, finalPath, error);
    if(error)
    {
        removeQuietly(tmpPath);
        throw DumpError("cannot rename " + tmpPath.string() + ": " + error.message());
    }
}

} // namespace detail

// Writes `bytes` to `path` through `<path>.tmp` and a rename, so that no half-written file
// carries the final name. A stale `<path>.tmp` is overwritten. An existing `path` is replaced.
// Throws DumpError.
inline void writeFileAtomic(const std::filesystem::path& path, const std::string& bytes)
{
    detail::createParent(path);
    const std::filesystem::path tmpPath = path.string() + ".tmp";
    std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
    if(!file.is_open())
    {
        throw DumpError("cannot open " + tmpPath.string());
    }
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    detail::publishTemp(file, tmpPath, path);
}

// Writes one tensor to `root / relativePath` in logical dense row-major order, little-endian,
// in the tensor's own data type. `strides` are in elements and give the position of each
// logical index inside `hostData`, which holds `hostElements` elements.
//
// Returns false and writes nothing when `root` is empty, or when the file already exists; an
// existing file is never replaced. Throws DumpError for a data type the dump does not hold, a
// negative stride, strides that reach past `hostElements`, and any failure to write the file.
inline bool writeDumpTensor(const std::filesystem::path& root,
                            const std::filesystem::path& relativePath,
                            DumpDataType dataType,
                            const std::vector<int64_t>& dims,
                            const std::vector<int64_t>& strides,
                            const void* hostData,
                            size_t hostElements)
{
    if(root.empty())
    {
        return false;
    }
    const size_t elementSize = dumpElementSize(dataType);
    if(elementSize == 0 || dims.size() != strides.size())
    {
        throw DumpError("cannot dump " + relativePath.string()
                        + ": unsupported data type or dims and strides differ");
    }
    const std::filesystem::path finalPath = root / relativePath;
    const auto state = detail::fileState(finalPath);
    if(state == detail::FileState::Regular)
    {
        return false;
    }
    if(state == detail::FileState::Other)
    {
        throw DumpError(finalPath.string() + " exists and is not a regular file");
    }

    std::vector<int64_t> shape = dims;
    std::vector<int64_t> step = strides;
    if(shape.empty())
    {
        shape.push_back(1);
        step.push_back(1);
    }
    int64_t total = 1;
    int64_t farthest = 0;
    for(size_t axis = 0; axis < shape.size(); ++axis)
    {
        if(step[axis] < 0 || shape[axis] < 0)
        {
            throw DumpError("cannot dump " + relativePath.string() + ": negative dim or stride");
        }
        total *= shape[axis];
        farthest += (shape[axis] - 1) * step[axis];
    }
    if(total > 0 && static_cast<size_t>(farthest) >= hostElements)
    {
        throw DumpError("cannot dump " + relativePath.string()
                        + ": strides reach past the host data");
    }

    detail::createParent(finalPath);
    const std::filesystem::path tmpPath = finalPath.string() + ".tmp";
    std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
    if(!file.is_open())
    {
        throw DumpError("cannot open " + tmpPath.string());
    }
    const auto* base = static_cast<const unsigned char*>(hostData);
    const int64_t inner = shape.back();
    const int64_t innerStep = step.back();
    const int64_t rows = inner == 0 ? 0 : total / inner;
    std::vector<int64_t> index(shape.size(), 0);
    std::vector<char> buffer;
    constexpr size_t FLUSH_BYTES = size_t{8} << 20;
    for(int64_t row = 0; row < rows; ++row)
    {
        int64_t offset = 0;
        for(size_t axis = 0; axis + 1 < shape.size(); ++axis)
        {
            offset += index[axis] * step[axis];
        }
        const unsigned char* source = base + static_cast<size_t>(offset) * elementSize;
        const size_t used = buffer.size();
        buffer.resize(used + static_cast<size_t>(inner) * elementSize);
        if(innerStep == 1)
        {
            std::memcpy(buffer.data() + used, source, static_cast<size_t>(inner) * elementSize);
        }
        else
        {
            for(int64_t i = 0; i < inner; ++i)
            {
                std::memcpy(buffer.data() + used + static_cast<size_t>(i) * elementSize,
                            source + static_cast<size_t>(i * innerStep) * elementSize,
                            elementSize);
            }
        }
        if(buffer.size() >= FLUSH_BYTES)
        {
            file.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            buffer.clear();
        }
        for(size_t axis = shape.size() - 1; axis-- > 0;)
        {
            if(++index[axis] < shape[axis])
            {
                break;
            }
            index[axis] = 0;
        }
    }
    file.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    detail::publishTemp(file, tmpPath, finalPath);
    return true;
}

// One tensor of a case folder, as the case table of the dump format lists it.
struct DumpedTensor
{
    std::string id;
    DumpRole role = DumpRole::In;
    int64_t uid = 0;
    std::string dtype;
    std::vector<int64_t> dims;
    size_t bytes = 0;
};

// The tolerance one output was graded with.
struct DumpedTolerance
{
    std::string id;
    float atol = 0.0f;
    float rtol = 0.0f;
    std::string kind;
};

// Where and what one engine run dumps. An empty `root` is off.
struct OutputDumpSink
{
    // The case folder.
    std::filesystem::path root;
    std::string engineDir;
    // The model's tensor id of each graph uid; names the files and the table rows.
    std::unordered_map<int64_t, std::string> ids;
    // True when the case folder already lists this engine as complete: its files are kept.
    bool published = false;
    std::vector<DumpedTensor> tensors;
    std::vector<DumpedTolerance> tolerances;
    // True when a ragged tensor was left out of the dump.
    bool raggedSkipped = false;
    // True when every output that the run compared is in the dump, whatever the grading found.
    bool outputsCaptured = false;

    // The id of `uid`, or `fallback` when the model has none.
    const std::string& idOf(int64_t uid, const std::string& fallback) const
    {
        const auto found = ids.find(uid);
        return found != ids.end() ? found->second : fallback;
    }
};

// Writes one tensor to the sink's case folder as `role` and records it in the sink's table. A
// file that exists is kept. A ragged tensor is left out and sets `raggedSkipped`. Throws
// DumpError for every failure, including a failed copy of the tensor to the host.
inline void dumpTensorToSink(OutputDumpSink& sink,
                             DumpRole role,
                             int64_t uid,
                             const std::string& graphName,
                             DumpDataType dataType,
                             hipdnn_data_sdk::utilities::ITensor& tensor)
{
    dumpGuard("tensor", [&] {
        if(tensor.raggedIterationInfo().has_value())
        {
            sink.raggedSkipped = true;
            return;
        }
        const auto typeName = dumpDataTypeName(dataType);
        if(!typeName.has_value())
        {
            throw DumpError("tensor " + graphName + " has a data type the dump does not hold: "
                            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType));
        }
        const std::string& id = sink.idOf(uid, graphName);
        const auto relativePath = dumpRelativePath(role, id, sink.engineDir);
        const auto state = detail::fileState(sink.root / relativePath);
        if(state == detail::FileState::Other)
        {
            throw DumpError(relativePath.string() + " exists and is not a regular file");
        }
        if(state == detail::FileState::Absent)
        {
            writeDumpTensor(sink.root,
                            relativePath,
                            dataType,
                            tensor.dims(),
                            tensor.strides(),
                            tensor.rawHostData(),
                            tensor.elementSpace());
        }
        sink.tensors.push_back(DumpedTensor{id,
                                            role,
                                            uid,
                                            *typeName,
                                            tensor.dims(),
                                            tensor.elementCount() * dumpElementSize(dataType)});
    });
}

// Writes the value a scalar tensor has in the graph, as an input of the sink's case folder.
inline void dumpScalarToSink(OutputDumpSink& sink,
                             int64_t uid,
                             const std::string& graphName,
                             DumpDataType dataType,
                             const std::vector<int64_t>& dims,
                             double value)
{
    const auto typeName = dumpDataTypeName(dataType);
    if(!typeName.has_value())
    {
        throw DumpError("scalar " + graphName + " has a data type the dump does not hold");
    }
    const std::string& id = sink.idOf(uid, graphName);
    const auto relativePath = dumpRelativePath(DumpRole::In, id, sink.engineDir);
    const std::string bytes = dumpScalarBytes(dataType, value);
    writeDumpTensor(sink.root,
                    relativePath,
                    dataType,
                    dims,
                    std::vector<int64_t>(dims.size(), 1),
                    bytes.data(),
                    1);
    sink.tensors.push_back(
        DumpedTensor{id, DumpRole::In, uid, *typeName, dims, dumpElementSize(dataType)});
}

} // namespace hipdnn_integration_tests::bundle
