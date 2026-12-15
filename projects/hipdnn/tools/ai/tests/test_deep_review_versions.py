# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Behaviour tests for the hipdnn-deep-review versions.py helper (RFC 0005 version checks).

Every test builds its own history in a bare local `origin.git` (written with one
`git fast-import`) and a clone of it, so no test needs the network. The behavioural rows are
one parametrized test over `CASES`; the fetch, exit-code, import, batching and encoding checks
are separate tests because their flow differs.
"""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-deep-review"
    / "scripts"
    / "versions.py"
)


@pytest.fixture(scope="module", autouse=True)
def isolated_git(tmp_path_factory):
    """Every git call of the module, the fixtures' and the script's, reads no user or system
    config, where a setting such as `safe.bareRepository=explicit` would fail the bare-repo
    calls. Module scope, so the module-scoped replay repository is written under it too.
    """
    empty = tmp_path_factory.mktemp("gitcfg") / "gitconfig"
    empty.write_text("")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GIT_CONFIG_GLOBAL", str(empty))
        mp.setenv("GIT_CONFIG_NOSYSTEM", "1")
        for who in ("AUTHOR", "COMMITTER"):
            mp.setenv(f"GIT_{who}_NAME", "Test")
            mp.setenv(f"GIT_{who}_EMAIL", "test@example.com")
        yield


@pytest.fixture
def versions():
    spec = importlib.util.spec_from_file_location("hipdnn_deep_review_versions", SCRIPT)
    assert spec and spec.loader, f"could not load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*cmd, cwd=None, stdin=None):
    r = subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True)
    assert r.returncode == 0, r.stderr.decode("utf-8", errors="replace")
    return r.stdout.decode("utf-8", errors="replace").strip()


# ---------------------------------------------------------------------------------------------
# Repository template
# ---------------------------------------------------------------------------------------------

HD = "projects/hipdnn"
BE_H = f"{HD}/backend/include/hipdnn_backend.h"
BE_ORDER = f"{HD}/backend/include/utilities/EngineOrdering.hpp"
BE_SRC = f"{HD}/backend/src/Handle.cpp"
BE_ENGINE = f"{HD}/backend/src/plugin/EnginePlugin.cpp"
BE_CORE = f"{HD}/backend/src/plugin/PluginCore.cpp"
BE_HEUR = f"{HD}/backend/src/plugin/HeuristicPlugin.cpp"
BE_CONFIG = f"{HD}/backend/cmake/hipdnn_backendConfig.cmake.in"
BE_CMAKE = f"{HD}/backend/CMakeLists.txt"
BE_VER_IN = f"{HD}/backend/version.h.in"
FE = f"{HD}/frontend/include/hipdnn_frontend"
FE_GRAPH = f"{FE}/Graph.hpp"
FE_SDPA = f"{FE}/attributes/SdpaBackwardAttributes.hpp"
FE_UTIL = f"{FE}/Utilities.hpp"
FE_DETAIL = f"{FE}/detail/EngineQueries.hpp"
DS_HALF = f"{HD}/data_sdk/include/hipdnn_data_sdk/utilities/Half.hpp"
DS_CACHE = f"{HD}/data_sdk/include/hipdnn_data_sdk/utilities/CacheRootDefaults.h.in"
DS_VER_IN = f"{HD}/data_sdk/version.h.in"
FB_FBS = f"{HD}/flatbuffers_sdk/schemas/graph.fbs"
FB_GEN = f"{HD}/flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/data_objects/graph_generated.h"
FB_CACHEKEY = f"{HD}/flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/data_objects/cachekey_generated.h"
FB_OPERANDS = f"{HD}/flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/data_objects/node_operands_generated.h"
PS_TARGETS_IN = f"{HD}/plugin_sdk/cmake/GpuGenericTargetsTable.hpp.in"
FB_JSON = (
    f"{HD}/flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp"
)
FB_CHECK = f"{HD}/flatbuffers_sdk/cmake/hipdnn_flatbuffers_version_check.cmake"
PS = f"{HD}/plugin_sdk/include/hipdnn_plugin_sdk"
PS_ENGINE_VER = f"{PS}/engine_api_version.h"
PS_HEUR_VER = f"{PS}/heuristic_api_version.h"
PS_API = f"{PS}/PluginApi.h"
PS_ENGINE_API = f"{PS}/EnginePluginApi.h"
PS_HEUR_API = f"{PS}/HeuristicsPluginApi.h"
PS_FLOORS = f"{PS}/PluginVersionConstants.hpp"
PS_UTILS = f"{PS}/PluginUtils.hpp"
PS_DATA = f"{HD}/plugin_sdk/data/defaults.json"
PS_UED = f"{HD}/plugin_sdk/schemas/universal_engine_descriptor.schema.json"
PS_UHD = f"{HD}/plugin_sdk/schemas/uhd.schema.json"
FB_REGISTRY = f"{HD}/flatbuffers_sdk/op_schema_registry.json"
TS_H = f"{HD}/test_sdk/include/hipdnn_test_sdk/utilities/TestHelpers.hpp"
TS_SRC = f"{HD}/test_sdk/src/TestHelpers.cpp"
SAMPLE = f"{HD}/samples/example_engine_plugin"

PACKAGES = (
    "backend",
    "frontend",
    "data_sdk",
    "flatbuffers_sdk",
    "plugin_sdk",
    "test_sdk",
)
ORDER = PACKAGES + ("engine_api", "heuristic_api")
PROVIDER_DIRS = {
    "hip_kernel_provider": "dnn-providers/hip-kernel-provider",
    "hipblaslt_provider": "dnn-providers/hipblaslt-provider",
    "miopen_provider": "dnn-providers/miopen-provider",
}
DEFAULT = {
    "backend": "0.5.0",
    "frontend": "0.6.0",
    "data_sdk": "0.2.0",
    "flatbuffers_sdk": "0.2.0",
    "plugin_sdk": "1.1.0",
    "test_sdk": "0.3.0",
    "engine_api": "1.6.0",
    "heuristic_api": "0.1.0",
    "hip_kernel_provider": "0.3.0",
    "hipblaslt_provider": "0.2.0",
    "miopen_provider": "0.2.0",
}
# Tier of each signal id, written out here so the suite does not take the tiers from the
# script it tests.
TIERS = {
    "break-no-major": "BLOCKING",
    "version-decrease": "BLOCKING",
    "required-entry-point-no-major": "BLOCKING",
    "api-version-collision": "BLOCKING",
    "release-target-not-above-tip": "BLOCKING",
    "not-above-tip": "IMPORTANT",
    "dependent-not-bumped": "IMPORTANT",
    "addition-patch-only": "IMPORTANT",
    "optional-entry-point-no-minor": "IMPORTANT",
    "plugin-sdk-bump-filter-tests": "IMPORTANT",
    "missing-introduced-in": "SUGGESTION",
    "behavior-no-patch": "SUGGESTION",
}
KEY = "pr-test"
RELEASE = "10.3"


def version_path(comp):
    if comp in PROVIDER_DIRS:
        return f"{PROVIDER_DIRS[comp]}/version.json"
    return f"{HD}/{comp}/version.json"


def version_json(comp, v):
    key = f"{comp}_version" if comp in PROVIDER_DIRS else f"hipdnn_{comp}_version"
    return json.dumps({key: v}, indent=4) + "\n"


def engine_hdr(v):
    major, minor, patch = v.split(".")
    return (
        "// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.\n"
        "// SPDX-License-Identifier:  MIT\n\n"
        "#pragma once\n\n"
        "/**\n * @file engine_api_version.h\n"
        " * @brief Version constants for the engine plugin C ABI\n */\n\n"
        "// NOLINTBEGIN(modernize-macro-to-enum)\n"
        f"#define HIPDNN_ENGINE_API_VERSION_MAJOR {major}\n\n"
        f"#define HIPDNN_ENGINE_API_VERSION_MINOR {minor}\n\n"
        f"#define HIPDNN_ENGINE_API_VERSION_PATCH {patch}\n"
        "// NOLINTEND(modernize-macro-to-enum)\n\n"
        "#define HIPDNN_STRINGIFY_(x) #x\n"
        "#define HIPDNN_STRINGIFY(x) HIPDNN_STRINGIFY_(x)\n"
        "#define HIPDNN_ENGINE_API_VERSION                                     \\\n"
        "    HIPDNN_STRINGIFY(HIPDNN_ENGINE_API_VERSION_MAJOR)                 \\\n"
        '    "." HIPDNN_STRINGIFY(HIPDNN_ENGINE_API_VERSION_MINOR) "." HIPDNN_STRINGIFY( \\\n'
        "        HIPDNN_ENGINE_API_VERSION_PATCH)\n"
    )


def heur_hdr(v, literal=None):
    major, minor, patch = v.split(".")
    return (
        "// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.\n"
        "// SPDX-License-Identifier:  MIT\n\n"
        "#pragma once\n\n"
        "// NOLINTBEGIN(modernize-macro-to-enum)\n"
        f"#define HIPDNN_HEURISTIC_API_VERSION_MAJOR {major}\n\n"
        f"#define HIPDNN_HEURISTIC_API_VERSION_MINOR {minor}\n\n"
        f"#define HIPDNN_HEURISTIC_API_VERSION_PATCH {patch}\n"
        "// NOLINTEND(modernize-macro-to-enum)\n\n"
        "/**\n * @brief Full version string in semantic versioning format\n */\n"
        f'#define HIPDNN_HEURISTIC_API_VERSION "{literal or v}"\n'
    )


def vers(**numbers):
    """Delta that sets version numbers: package and provider `version.json` files, and the
    engine/heuristic API macro headers."""
    out = {}
    for comp, v in numbers.items():
        if comp == "engine_api":
            out[PS_ENGINE_VER] = engine_hdr(v)
        elif comp == "heuristic_api":
            out[PS_HEUR_VER] = heur_hdr(v)
        else:
            out[version_path(comp)] = version_json(comp, v)
    return out


BACKEND_H = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef int hipdnnStatus_t;
typedef struct hipdnnHandle* hipdnnHandle_t;

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnCreate(hipdnnHandle_t* handle);
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnDestroy(hipdnnHandle_t handle);
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetStream(hipdnnHandle_t handle, void* stream);

#ifdef __cplusplus
}
#endif
"""

GRAPH_HPP = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <ostream>
#include <string>

namespace hipdnn_frontend
{
class INode
{
public:
    virtual ~INode() = default;
    virtual int kind() const = 0;
};

struct Options
{
    int level = 0;
    bool verbose = false;
};

class Builder
{
    int _count = 0;
    int stepImpl();

public:
    int step();
};

class Graph : public INode
{
public:
    Graph() = default;
    std::string to_json();
    std::string to_json() const;
    int build(int handle);
    int validate(int mode, bool strict = false) const;
    int getId() const { return _id; }
    inline int width() const { return 1; }
    int kind() const override { return 1; }
    [[deprecated("use getId")]] int legacyId() const;
    friend bool operator==(const Graph& a, const Graph& b) { return a._id == b._id; }
    friend struct GraphAccess;

private:
    int effectiveDataType() const { return 1; }
    int validateSinkToken(int token) const;
    int _id = 0;

protected:
    int hookPoint();
};
} // namespace hipdnn_frontend
"""

SDPA_HPP = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <memory>

namespace hipdnn_frontend::graph
{
class SdpaBackwardAttributes
{
public:
    SdpaBackwardAttributes& set_sink_token(const std::shared_ptr<int>& value);
    SdpaBackwardAttributes& set_dsink_token(const std::shared_ptr<int>& value);
    SdpaBackwardAttributes& set_rng_dump(const std::shared_ptr<int>& value);
    int get_seed() const { return _seed; }

private:
    int _seed = 0;
};
} // namespace hipdnn_frontend::graph
"""

UTIL_HPP = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

namespace hipdnn_frontend
{
namespace detail
{
inline int clampValue(int v) { return v < 0 ? 0 : v; }
} // namespace detail

inline int defaultAlignment() { return 16; }

enum class DataType
{
    FLOAT,
    HALF,
    BFLOAT16
};

constexpr int K_MAX_DIMS = 8;
} // namespace hipdnn_frontend
"""

GRAPH_FBS = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

namespace hipdnn_flatbuffers_sdk.data_objects;

struct Dim {
  x:int;
  y:int;
}

table Node {
  name:string;
  alpha:float;
}

table Graph {
  nodes:[Node];
}

root_type Graph;
"""

PLUGIN_API_H = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

typedef int hipdnnPluginStatus_t;

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetName(const char** name);
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetVersion(const char** version);
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetApiVersion(const char** version);
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginSetLogLevel(int level);

#ifdef __cplusplus
}
#endif
// NOLINTEND
"""

ENGINE_API_H = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <stdint.h>

#include <hipdnn_plugin_sdk/PluginApi.h>

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnEnginePluginGetAllEngineIds(
    int64_t* engine_ids, uint32_t max_engines, uint32_t* num_engines);

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginCreateHandle(void** handle);

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginExecuteOpGraphWithOverrides(void* handle, const void* graph);

#ifdef __cplusplus
}
#endif
// NOLINTEND
"""

HEUR_API_H = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_plugin_sdk/PluginApi.h>

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnHeuristicPluginGetAllPolicyIds(int64_t* ids, uint32_t max_ids, uint32_t* num_ids);

HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnHeuristicPluginGetPolicyName(int64_t id, const char** name);

#ifdef __cplusplus
}
#endif
// NOLINTEND
"""

FLOORS_HPP = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <string_view>

namespace hipdnn_plugin_sdk
{
inline constexpr std::string_view K_ENGINE_PLUGIN_API_VERSION_BASELINE = "1.0.0";

inline constexpr std::string_view K_CU_SEQ_LEN_MIN_API_VERSION = "1.6.0";

inline std::string_view computeMinimumEnginePluginApiVersion(bool isOverrideShapeEnabled,
                                                             bool isRaggedEnabled)
{
    if(isRaggedEnabled)
    {
        return K_CU_SEQ_LEN_MIN_API_VERSION;
    }
    return isOverrideShapeEnabled ? K_CU_SEQ_LEN_MIN_API_VERSION
                                  : K_ENGINE_PLUGIN_API_VERSION_BASELINE;
}
} // namespace hipdnn_plugin_sdk
"""

ENGINE_PLUGIN_CPP = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "EnginePlugin.hpp"

namespace hipdnn_backend
{
namespace plugin
{

void EnginePlugin::resolveSymbols()
{
    const auto funcNameGetAllEngineIds = "hipdnnEnginePluginGetAllEngineIds";
    _funcGetAllEngineIds = _lib.getSymbol<decltype(_funcGetAllEngineIds)>(funcNameGetAllEngineIds);

    const auto funcNameCreateHandle = "hipdnnEnginePluginCreateHandle";
    _funcCreateHandle = _lib.getSymbol<decltype(_funcCreateHandle)>(funcNameCreateHandle);

    if(!tryAssignSymbol(_funcExecuteOpGraphWithOverrides,
                        "hipdnnEnginePluginExecuteOpGraphWithOverrides"))
    {
        HIPDNN_BACKEND_LOG_INFO("Plugin does not support override-aware execute");
    }
}

} // namespace plugin
} // namespace hipdnn_backend
"""

HEUR_PLUGIN_CPP = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "HeuristicPlugin.hpp"

namespace hipdnn_backend
{
namespace plugin
{

void HeuristicPlugin::resolveSymbols()
{
#define GET_REQUIRED_SYMBOL(funcPtr, symbolName)                         \\
    do                                                                   \\
    {                                                                    \\
        (funcPtr) = _lib.getSymbol<decltype(funcPtr)>(symbolName);       \\
    } while(0)

    GET_REQUIRED_SYMBOL(_funcs.getName, "hipdnnPluginGetName");
    GET_REQUIRED_SYMBOL(_funcs.getVersion, "hipdnnPluginGetVersion");
    GET_REQUIRED_SYMBOL(_funcs.getApiVersion, "hipdnnPluginGetApiVersion");
    tryAssignSymbol(_funcs.setLogLevel, "hipdnnPluginSetLogLevel");
    GET_REQUIRED_SYMBOL(_funcs.getAllPolicyIds, "hipdnnHeuristicPluginGetAllPolicyIds");
    GET_REQUIRED_SYMBOL(_funcs.getPolicyName, "hipdnnHeuristicPluginGetPolicyName");
}

} // namespace plugin
} // namespace hipdnn_backend
"""


PLUGIN_CORE_CPP = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "PluginCore.hpp"

namespace hipdnn_backend
{
namespace plugin
{

void PluginBase::resolveSymbols()
{
    _funcGetName = _lib.getSymbol<decltype(_funcGetName)>("hipdnnPluginGetName");
    _funcGetVersion = _lib.getSymbol<decltype(_funcGetVersion)>("hipdnnPluginGetVersion");
    tryAssignSymbol(_funcGetApiVersion, "hipdnnPluginGetApiVersion");
    tryAssignSymbol(_funcSetLogLevel, "hipdnnPluginSetLogLevel");
}

} // namespace plugin
} // namespace hipdnn_backend
"""


def template():
    """The tree every world starts from: each package with its `version.json`, public
    headers, sources, tests and build files; three providers and the sample."""
    files = {
        BE_H: BACKEND_H,
        BE_ORDER: "#pragma once\n\nnamespace hipdnn_backend\n{\ninline int engineRank() { return 0; }\n}\n",
        BE_SRC: '#include "Handle.hpp"\n\nint hipdnnHandleImpl()\n{\n    return 0;\n}\n',
        BE_ENGINE: ENGINE_PLUGIN_CPP,
        BE_HEUR: HEUR_PLUGIN_CPP,
        BE_CORE: PLUGIN_CORE_CPP,
        BE_CONFIG: "@PACKAGE_INIT@\n\ninclude(CMakeFindDependencyMacro)\n",
        BE_CMAKE: "add_library(hipdnn_backend)\n",
        BE_VER_IN: '#define HIPDNN_BACKEND_VERSION "@VERSION@"\n',
        f"{HD}/backend/tests/HandleTest.cpp": "TEST(Handle, Create) {}\n",
        FE_GRAPH: GRAPH_HPP,
        FE_SDPA: SDPA_HPP,
        FE_UTIL: UTIL_HPP,
        FE_DETAIL: "#pragma once\n\nnamespace hipdnn_frontend::detail\n{\ninline int engineCount() { return 0; }\n} // namespace hipdnn_frontend::detail\n",
        f"{HD}/frontend/cmake/hipdnn_frontendConfig.cmake.in": "@PACKAGE_INIT@\n",
        DS_HALF: "#pragma once\n\nnamespace hipdnn_data_sdk::utilities\n{\nstruct Half\n{\n    unsigned short bits = 0;\n};\n} // namespace hipdnn_data_sdk::utilities\n",
        DS_CACHE: '#pragma once\n\n#define HIPDNN_DEFAULT_CACHE_ROOT "@HIPDNN_CACHE_ROOT@"\n',
        DS_VER_IN: '#define HIPDNN_DATA_SDK_VERSION "@VERSION@"\n',
        FB_FBS: GRAPH_FBS,
        FB_GEN: "// automatically generated by the FlatBuffers compiler, do not modify\n#pragma once\nstruct GraphT {};\n",
        FB_JSON: "#pragma once\n\nnamespace hipdnn_flatbuffers_sdk::json\n{\ninline int graphJsonVersion() { return 1; }\n} // namespace hipdnn_flatbuffers_sdk::json\n",
        FB_CHECK: "set(HIPDNN_FLATBUFFERS_MIN_VERSION 24.3.25)\n",
        PS_ENGINE_VER: engine_hdr(DEFAULT["engine_api"]),
        PS_HEUR_VER: heur_hdr(DEFAULT["heuristic_api"]),
        PS_API: PLUGIN_API_H,
        PS_ENGINE_API: ENGINE_API_H,
        PS_HEUR_API: HEUR_API_H,
        PS_FLOORS: FLOORS_HPP,
        PS_UTILS: "#pragma once\n\nnamespace hipdnn_plugin_sdk\n{\ninline int pluginUtilsVersion() { return 1; }\n} // namespace hipdnn_plugin_sdk\n",
        PS_DATA: '{\n    "default_policy": "heuristic"\n}\n',
        FB_REGISTRY: '{\n    "ops": ["graph"]\n}\n',
        PS_UED: '{\n    "title": "universal engine descriptor"\n}\n',
        PS_UHD: '{\n    "title": "uhd"\n}\n',
        f"{HD}/plugin_sdk/cmake/hipdnn_plugin_sdkConfig.cmake.in": "@PACKAGE_INIT@\n",
        TS_H: "#pragma once\n\nnamespace hipdnn_test_sdk::utilities\n{\nint makeTestHandle(int seed);\nint destroyTestHandle(int handle);\n} // namespace hipdnn_test_sdk::utilities\n",
        TS_SRC: "#include <hipdnn_test_sdk/utilities/TestHelpers.hpp>\n\nint hipdnn_test_sdk::utilities::makeTestHandle(int seed)\n{\n    return seed;\n}\n",
        f"{SAMPLE}/version.json": json.dumps(
            {"example_engine_plugin_version": "0.1.0"}, indent=4
        )
        + "\n",
        f"{SAMPLE}/src/Plugin.cpp": "int samplePlugin() { return 0; }\n",
        "README.md": "rocm-libraries\n",
    }
    for comp in PACKAGES:
        files[version_path(comp)] = version_json(comp, DEFAULT[comp])
    for comp, root in PROVIDER_DIRS.items():
        files[version_path(comp)] = version_json(comp, DEFAULT[comp])
        files[f"{root}/src/Provider.cpp"] = "int provider() { return 0; }\n"
        files[f"{root}/tests/ProviderTest.cpp"] = "TEST(Provider, Load) {}\n"
        files[f"{root}/README.md"] = "provider\n"
    return files


# ---------------------------------------------------------------------------------------------
# Delta helpers: a delta maps a path to new text, None (delete) or a function of the old text
# ---------------------------------------------------------------------------------------------


def rep(old, new):
    def fn(text):
        assert text.count(old) == 1, f"fixture anchor not unique: {old!r}"
        return text.replace(old, new)

    return fn


def after(anchor, new):
    return rep(anchor, anchor + new)


def before(anchor, new):
    return rep(anchor, new + anchor)


def merge(*deltas):
    """One delta from several; a later function of the text applies to the earlier value of
    the same path (a function or a literal), anything else replaces it."""
    out = {}
    for delta in deltas:
        for path, value in (delta or {}).items():
            prev = out.get(path)
            if callable(value) and callable(prev):
                out[path] = (lambda f, g: lambda text: g(f(text)))(prev, value)
            elif callable(value) and isinstance(prev, str):
                out[path] = value(prev)
            else:
                out[path] = value
    return out


def apply(state, delta):
    new = dict(state)
    for path, value in (delta or {}).items():
        if value is None:
            assert path in new, f"fixture deletes a missing file: {path}"
            del new[path]
        elif callable(value):
            assert path in new, f"fixture edits a missing file: {path}"
            new[path] = value(new[path])
        else:
            new[path] = value
    return new


GRAPH_ANCHOR = "    Graph() = default;\n"
BACKEND_END = "\n#ifdef __cplusplus\n}"


def fe_add(version=None, name="nodeCount"):
    """A public method added to `Graph`, with an Introduced-in comment naming `version`
    (no comment when `version` is None)."""
    comment = f"    // Introduced in hipdnn_frontend {version}\n" if version else ""
    return {FE_GRAPH: after(GRAPH_ANCHOR, f"{comment}    int {name}() const;\n")}


def be_add(version, decl="hipdnnGetVersionInfo(hipdnnHandle_t handle, int* info)"):
    """A C function added to `hipdnn_backend.h` with an Introduced-in comment."""
    return {
        BE_H: before(
            BACKEND_END,
            f"\n// Introduced in hipdnn_backend {version}\n"
            f"HIPDNN_BACKEND_EXPORT hipdnnStatus_t {decl};\n",
        )
    }


def ts_add(text):
    return {TS_H: before("} // namespace hipdnn_test_sdk::utilities", text)}


def docs_in(*comps):
    out = {}
    for comp in comps:
        out[f"{HD}/{comp}/README.md"] = f"{comp}\n"
        out[f"{HD}/{comp}/docs/x.md"] = f"{comp} docs\n"
    return out


# ---------------------------------------------------------------------------------------------
# World: bare origin plus a clone
# ---------------------------------------------------------------------------------------------


class _Stream:
    """A `git fast-import` stream; every commit carries its whole tree."""

    def __init__(self, time=1_700_000_000):
        self.parts, self.marks, self.time = [], 0, time

    def commit(self, ref, parent, files, message):
        self.marks += 1
        self.time += 60
        msg = message.encode("utf-8")
        out = [
            f"commit {ref}\nmark :{self.marks}\n".encode(),
            f"committer t <t@t> {self.time} +0000\n".encode(),
            b"data %d\n" % len(msg) + msg + b"\n",
        ]
        if parent:
            out.append(f"from {parent}\n".encode())
        out.append(b"deleteall\n")
        for path, text in sorted(files.items()):
            data = text.encode("utf-8")
            out.append(f"M 100644 inline {path}\n".encode() + b"data %d\n" % len(data))
            out.append(data + b"\n")
        self.parts.append(b"".join(out) + b"\n")
        return f":{self.marks}"

    def load(self, bare, marks_file):
        run(
            "git",
            "-C",
            str(bare),
            "fast-import",
            "--quiet",
            f"--export-marks={marks_file.as_posix()}",
            stdin=b"".join(self.parts) + b"done\n",
        )
        marks = {}
        for line in marks_file.read_text().splitlines():
            mark, sha = line.split()
            marks[mark] = sha
        return marks


def newest(names):
    return max(names, key=lambda n: tuple(int(p) for p in n.split(".")))


def write_history(
    s,
    prefix="",
    *,
    common=None,
    release=None,
    releases=(RELEASE,),
    base=None,
    tips=(),
    head=None,
):
    """Add one world's commits to stream `s` under `refs/heads/<prefix>`: a root commit on
    `develop`, release branch(es) `release/therock-<x>` from the root (root + `release`),
    BASE on `develop` (root + `base`), target-tip commits on `develop` after BASE (`tips`:
    (subject, delta) pairs), and HEAD on `feature/pr` from BASE (BASE + `head`). Returns
    the marks and the tip's tree."""
    heads = f"refs/heads/{prefix}"
    root_state = apply(template(), common)
    root = s.commit(f"{heads}develop", None, root_state, "root")
    rel_state = apply(root_state, release)
    rel_marks = {
        name: s.commit(
            f"{heads}release/therock-{name}", root, rel_state, f"release {name}"
        )
        for name in releases
    }
    base_state = apply(root_state, base)
    base_mark = s.commit(f"{heads}develop", root, base_state, "base")
    state, prev, tip_marks = base_state, base_mark, []
    for subject, delta in tips:
        state = apply(state, delta)
        prev = s.commit(f"{heads}develop", prev, state, subject)
        tip_marks.append((prev, subject))
    head_state = apply(base_state, head)
    head_mark = s.commit(f"{heads}feature/pr", base_mark, head_state, "head")
    return {
        "root": root,
        "base": base_mark,
        "head": head_mark,
        "tips": tip_marks,
        "releases": rel_marks,
        "tip_state": state,
    }


class History:
    """SHAs of one world's history, resolved from fast-import marks. `clone` is the repo
    `check` reads; `release_ref` names the newest release branch as `check` resolves it.
    """

    def __init__(self, written, marks, clone, ref_prefix):
        self.clone = clone
        self.root = marks[written["root"]]
        self.base = marks[written["base"]]
        self.head = marks[written["head"]]
        self.tips = [(marks[m], subject) for m, subject in written["tips"]]
        self.tip = self.tips[-1][0] if self.tips else self.base
        self.tip_state = written["tip_state"]
        self.releases = {name: marks[m] for name, m in written["releases"].items()}
        if self.releases:
            name = newest(self.releases)
            self.release_ref = f"{ref_prefix}release/therock-{name}"
            self.release = self.releases[name]
        else:
            self.release_ref = self.release = None

    def subject_sha(self, subject):
        """The target commit with this subject: a tip commit, or the root commit (subject
        `root`), which sets every version file a later commit leaves alone."""
        for sha, s in self.tips:
            if s == subject:
                return sha
        if subject == "root":
            return self.root
        raise AssertionError(f"no target commit with subject {subject!r}")


class World(History):
    """One world in its own bare `origin.git` plus a clone of it, for tests that write refs
    or files (round mode, fetch). `check` reads the clone; the release branch is
    `origin/release/therock-<x>` there."""

    def __init__(self, tmp, **history):
        self.tmp = Path(tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.origin = self.tmp / "origin.git"
        run("git", "init", "-q", "--bare", "-b", "develop", str(self.origin))
        s = _Stream()
        written = write_history(s, **history)
        marks = s.load(self.origin, self.tmp / "marks.txt")
        self.time = s.time
        super().__init__(written, marks, self.tmp / "clone", "origin/")
        run("git", "clone", "-q", "--no-checkout", str(self.origin), str(self.clone))

    def push_tip(self, subject, delta):
        """Append a commit to `develop` in the origin only (the clone does not see it)."""
        s = _Stream(time=self.time)
        self.tip_state = apply(self.tip_state, delta)
        mark = s.commit("refs/heads/develop", self.tip, self.tip_state, subject)
        marks = s.load(self.origin, self.tmp / "marks-tip.txt")
        self.time = s.time
        self.tip = marks[mark]
        self.tips.append((self.tip, subject))
        return self.tip


def make_round(
    world,
    *,
    n=1,
    target="develop",
    stack_parent="none",
    range_review=False,
    conflicts=(),
    versions_txt=True,
):
    """Round directory `ev/r<n>` as `pin.py init` and the orchestrator leave it: PIN.md
    (TARGET_TIP is the tip when the round was pinned), drift.txt and, with `versions_txt`,
    a versions.txt plus the `refs/review/<KEY>/{tip,release}` refs a `fetch` would write.
    """
    ev = world.tmp / "ev"
    rdir = ev / f"r{n}"
    rdir.mkdir(parents=True, exist_ok=True)
    pin = [
        ("SKILL", SCRIPT.parent.parent),
        ("EVIDENCE", ev),
        ("SCRATCH", world.tmp / "scratch"),
        ("CLONE", world.clone),
        ("KEY", KEY),
        ("REPO", world.tmp / "scratch" / f"r{n}" / "head"),
        ("REPO_BASE", world.tmp / "scratch" / f"r{n}" / "base"),
        ("Pinned", "2026-12-04T00:00:00Z"),
        ("TARGET", target),
        ("TARGET_TIP", world.tip),
        ("HEAD", world.head),
        ("HEAD_SHORT", world.head[:12]),
        ("BASE", world.base),
        ("Stack parent", stack_parent),
    ]
    (rdir / "PIN.md").write_bytes("".join(f"{k}: {v}\n" for k, v in pin).encode())
    if range_review:
        drift = (
            f"Target tip: {world.tip}\nMerge: not checked (range review)\nConflicts: \n"
            "Trigger: no (range review)\n"
        )
    else:
        drift = (
            f"Target tip: {world.tip}\nMerge: {'conflicts' if conflicts else 'clean'}\n"
            f"Conflicts: {', '.join(conflicts)}\n"
            f"Trigger: {'yes' if conflicts else 'no (target tip is BASE)'}\n"
        )
    (rdir / "drift.txt").write_bytes(drift.encode())
    if versions_txt:
        tip_line = "N/A (range review)" if range_review else world.tip
        rel_line = f"{world.release_ref} {world.release}" if world.release else "none"
        (rdir / "versions.txt").write_bytes(
            f"Version tip: {tip_line}\nRelease ref: {rel_line}\nTarget: {target}\n".encode()
        )
        if not range_review:
            run(
                "git",
                "-C",
                str(world.clone),
                "update-ref",
                f"refs/review/{KEY}/tip",
                world.tip,
            )
        if world.release:
            run(
                "git",
                "-C",
                str(world.clone),
                "update-ref",
                f"refs/review/{KEY}/release",
                world.release,
            )
    return ev


def replay_argv(world, flags=()):
    argv = [
        "check",
        "--clone",
        str(world.clone),
        "--base",
        world.base,
        "--head",
        world.head,
    ]
    if "--range" not in flags:
        argv += ["--tip", world.tip]
    if "--no-release" not in flags:
        argv += ["--release", world.release_ref]
    if "--target" not in flags:
        argv += ["--target", "develop"]
    return argv + list(flags)


def round_argv(ev, n=1):
    return ["check", "--evidence", str(ev), "--round", str(n)]


def run_main(versions, capsys, argv):
    """Run `versions.main(argv)` in process: (exit code, stdout, stderr). `sys.exit("msg")`
    is exit code 1 with the message on stderr, as for the script run as a process."""
    capsys.readouterr()
    code = 0
    msg = ""
    try:
        code = versions.main(argv) or 0
    except SystemExit as e:
        if isinstance(e.code, str):
            code, msg = 1, e.code
        else:
            code = e.code or 0
    out, err = capsys.readouterr()
    return code, out, err + msg


# ---------------------------------------------------------------------------------------------
# Output grammar
# ---------------------------------------------------------------------------------------------

COMPONENT_RE = re.compile(
    r"COMPONENT (\S+) base=(\S+) tip=(\S+) head=(\S+) release=(\S+) "
    r"class=(none|patch|minor|breaking|needs-judgement) surface=(\d+) src=(\d+)"
)
SIGNAL_RE = re.compile(
    r"SIGNAL (\S+) (\S+) (BLOCKING|IMPORTANT|SUGGESTION) source-claim"
)
PROOF_RE = re.compile(r"PROOF (\S+) (\S+) (numbers|files|taken|release|evidence) (.+)")
HANDOFF_RE = re.compile(
    r"HANDOFF DRIFT (\S+) version\.json base=(\S+) tip=(\S+) head=(\S+)"
)
JUDGE_RE = re.compile(r"JUDGE (\S+) (\S+) (\S+): (.*)")
HUMAN_RE = re.compile(
    r"HUMAN (\S+) base=(\S+) tip=(\S+) head=(\S+) release=(\S+) changed=(\d+)"
)
UNKNOWN_RE = re.compile(r"UNKNOWN (\S+) version=(\S+)")
# First word of every record line; the header lines (Version tip, Release ref, Target, Note)
# name refs and branches and are not records.
RECORD_WORDS = ("COMPONENT", "SIGNAL", "PROOF", "JUDGE", "HUMAN", "HANDOFF", "UNKNOWN")
HEADER_RE = {
    "Version tip": re.compile(r"Version tip: ([0-9a-f]{40}|N/A \(range review\))"),
    "Release ref": re.compile(r"Release ref: (\S+ [0-9a-f]{40}|none)"),
    "Target": re.compile(r"Target: \S+ \((develop|release|stacked)\)"),
    "Note": re.compile(r"Note: stacked on \S+; collisions on develop are out of reach"),
}


def parse(out):
    """Records of a `check` report; any line outside the grammar fails the test."""
    rec = {
        "headers": {},
        "components": {},
        "order": [],
        "signals": [],
        "proofs": [],
        "handoffs": [],
        "judges": [],
        "humans": {},
        "unknowns": [],
        "lines": out.splitlines(),
    }
    for line in rec["lines"]:
        if not line.strip():
            continue
        head, sep, rest = line.partition(": ")
        if sep and head in HEADER_RE:
            rec["headers"][head] = rest
            continue
        if m := COMPONENT_RE.fullmatch(line):
            name = m.group(1)
            rec["order"].append(name)
            rec["components"][name] = dict(
                zip(
                    ("base", "tip", "head", "release", "class", "surface", "src"),
                    m.groups()[1:],
                )
            )
        elif m := SIGNAL_RE.fullmatch(line):
            rec["signals"].append(m.groups())
        elif m := PROOF_RE.fullmatch(line):
            rec["proofs"].append(m.groups())
        elif m := HANDOFF_RE.fullmatch(line):
            rec["handoffs"].append(m.groups())
        elif m := JUDGE_RE.fullmatch(line):
            rec["judges"].append(m.groups())
        elif m := HUMAN_RE.fullmatch(line):
            rec["humans"][m.group(1)] = dict(
                zip(("base", "tip", "head", "release", "changed"), m.groups()[1:])
            )
        elif m := UNKNOWN_RE.fullmatch(line):
            rec["unknowns"].append(m.groups())
        else:
            raise AssertionError(f"line outside the check grammar: {line!r}")
    return rec


# ---------------------------------------------------------------------------------------------
# Case table
# ---------------------------------------------------------------------------------------------


def C(base, tip, head, cls=None, *, release=None, surface=None, src=None):
    """Expected COMPONENT fields; `cls` may be `!x` for "anything but x"."""
    out = {"base": base, "tip": tip, "head": head}
    for key, value in (
        ("class", cls),
        ("release", release),
        ("surface", surface),
        ("src", src),
    ):
        if value is not None:
            out[key] = value
    return out


def D(comp, cls="none", **kw):
    """A component left at its default numbers."""
    v = DEFAULT[comp]
    return C(v, v, v, cls, **kw)


def sig(comp, sid):
    return (comp, sid, TIERS[sid])


class Line(str):
    """An expected evidence line, matched by equality; a plain `str` is a fragment that
    the line must contain."""


def evidence_matches(want, line):
    return line == want if isinstance(want, Line) else want in line


def case(
    cid,
    *,
    common=None,
    release=None,
    releases=(RELEASE,),
    base=None,
    tips=(),
    head=None,
    flags=(),
    round=None,
    components,
    signals=(),
    proofs=(),
    judges=(),
    judges_exact=True,
    humans=None,
    handoffs=(),
    unknowns=(),
    headers=None,
    note=None,
    every_row=None,
    absent=(),
):
    """One behavioural row. `signals` is the exact set of (component, id, tier); `judges`
    are required (component, id, path suffix[, payload regex or predicate]) records, the
    exact set unless `judges_exact` is False, and a (component, id, path suffix) listed n
    times needs n records; `proofs` are (component, id, kind[, argument]) records, and the
    proofs listed for one (component, id) are all of its PROOF lines, one per kind listed:
    a signal whose proofs a row lists prints no other. The `evidence` proofs listed for one
    (component, id) are its evidence lines, one line per proof: a `Line` equals its line,
    a plain string is a fragment the line contains."""
    assert components, f"{cid}: every row asserts numbers of at least one component"
    return pytest.param(
        {
            "world": dict(
                common=common,
                release=release,
                releases=releases,
                base=base,
                tips=tips,
                head=head,
            ),
            "flags": flags,
            "round": round,
            "components": components,
            "signals": set(signals),
            "proofs": proofs,
            "judges": judges,
            "judges_exact": judges_exact,
            "humans": humans or {},
            "handoffs": set(handoffs),
            "unknowns": set(unknowns),
            "headers": headers or {},
            "note": note,
            "every_row": every_row or {},
            "absent": absent,
        },
        id=cid,
    )


TAKE_FE_05 = "chore(hipdnn): take hipdnn_frontend 0.5.0"
TAKE_FE_06 = "chore(hipdnn): take hipdnn_frontend 0.6.0"
NOTE_PARENT = "stacked on users/x/parent; collisions on develop are out of reach"
GETID = "    int getId() const { return _id; }\n"
GETID_FIX = "    int getId() const { return _id + 0; }\n"
BUILD = "    int build(int handle);\n"
VALIDATE = "    int validate(int mode, bool strict = false) const;\n"
ENGINE_TAIL = "\n} // namespace plugin"
HEUR_TAIL = '    GET_REQUIRED_SYMBOL(_funcs.getPolicyName, "hipdnnHeuristicPluginGetPolicyName");\n'
API_END = "\n#ifdef __cplusplus\n}"
FLOOR_ANCHOR = 'K_CU_SEQ_LEN_MIN_API_VERSION = "1.6.0";\n'
HALF_ASSERT = 'static_assert(sizeof(Half) == 2, "Half is 16 bits");\n'
GET_LIMIT = "    int (*get_limit)(void* handle);\n"
CALLBACKS = (
    "\ntypedef struct hipdnnHeuristicCallbacks\n{\n    int (*get_count)(void* handle);\n"
    + GET_LIMIT
    + "} hipdnnHeuristicCallbacks_t;\n"
)
# A declaration longer than the payload cut whose seven parameters share the first 120
# characters with any parameter appended after them.
LONG_DECL = (
    "    int configureExecution(int workspaceSizeInBytes, int preferredAlignmentInBytes,\n"
    "                           int maximumConcurrentStreams, int requestedPriorityLevel,\n"
    "                           bool enableDeterministicMode, bool enableProfilingHooks,\n"
    "                           bool enableValidationLayer);\n"
)


def windowed(new_name):
    """Payload predicate for a change past the cut: both sides are windows (leading `...`)
    that differ, and only the after side names the new parameter."""

    def check(payload):
        before_side, sep, after_side = payload.partition(" -> ")
        return (
            bool(sep)
            and before_side != after_side
            and before_side.startswith("...")
            and after_side.startswith("...")
            and new_name in after_side
            and new_name not in before_side
        )

    check.__name__ = check.__qualname__ = f"windowed({new_name})"
    return check


def required_entry_point(plugin_sdk="1.2.0"):
    return merge(
        {
            PS_ENGINE_API: before(
                API_END,
                f"\n// Introduced in hipdnn_plugin_sdk {plugin_sdk}\n"
                "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                "    hipdnnEnginePluginFrobnicate(void* handle);\n",
            ),
            BE_ENGINE: before(
                "}\n" + ENGINE_TAIL,
                '\n    const auto funcNameFrobnicate = "hipdnnEnginePluginFrobnicate";\n'
                "    _funcFrobnicate = _lib.getSymbol<decltype(_funcFrobnicate)>(funcNameFrobnicate);\n",
            ),
        },
        vers(plugin_sdk=plugin_sdk, backend="0.5.1"),
    )


def optional_entry_point(comment="Introduced in hipdnn_plugin_sdk 1.2.0"):
    """An optional engine entry point, declared under `comment` and resolved with
    tryAssignSymbol; plugin_sdk and backend bumped."""
    return merge(
        {
            PS_ENGINE_API: before(
                API_END,
                f"\n// {comment}\n"
                "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                "    hipdnnEnginePluginGetHints(void* handle, int* hints);\n",
            ),
            BE_ENGINE: before(
                "}\n" + ENGINE_TAIL,
                '    tryAssignSymbol(_funcGetHints, "hipdnnEnginePluginGetHints");\n',
            ),
        },
        vers(plugin_sdk="1.2.0", backend="0.5.1"),
    )


def floor(name, version="1.7.0", comment=None):
    text = f"\n// Introduced in hipdnn_plugin_sdk {comment}\n" if comment else "\n"
    text += f'inline constexpr std::string_view {name} = "{version}";\n'
    return {PS_FLOORS: after(FLOOR_ANCHOR, text)}


CORE_TAIL = '    tryAssignSymbol(_funcSetLogLevel, "hipdnnPluginSetLogLevel");\n'
GET_HINTS_DECL = (
    "\n// Introduced in hipdnn_plugin_sdk 1.2.0\n"
    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
    "    hipdnnEnginePluginGetHints(void* handle, int* hints);\n"
)
GET_HINTS_LOAD = '    tryAssignSymbol(_funcGetHints, "hipdnnEnginePluginGetHints");\n'
# The optional engine entry point of `optional_entry_point`, present at base only.
GET_HINTS_ENTRY = {
    PS_ENGINE_API: before(API_END, GET_HINTS_DECL),
    BE_ENGINE: before("}\n" + ENGINE_TAIL, GET_HINTS_LOAD),
}

# A PluginApi.h entry point shared by both API rows: declared in PluginApi.h and loaded as
# required by PluginCore.cpp (the engine row) and by HeuristicPlugin.cpp (the heuristic row).
LAST_ERROR_DECL = (
    "\n// Introduced in hipdnn_plugin_sdk 1.2.0\n"
    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
    "    hipdnnPluginGetLastErrorString(const char** message);\n"
)
LAST_ERROR_CORE_LOAD = '    _funcGetLastErrorString = _lib.getSymbol<decltype(_funcGetLastErrorString)>("hipdnnPluginGetLastErrorString");\n'
HEUR_LOG_LEVEL = '    tryAssignSymbol(_funcs.setLogLevel, "hipdnnPluginSetLogLevel");\n'
LAST_ERROR_HEUR_LOAD = '    GET_REQUIRED_SYMBOL(_funcs.getLastErrorString, "hipdnnPluginGetLastErrorString");\n'
LAST_ERROR_ENTRY = {
    PS_API: before(API_END, LAST_ERROR_DECL),
    BE_CORE: after(CORE_TAIL, LAST_ERROR_CORE_LOAD),
    BE_HEUR: before(HEUR_LOG_LEVEL, LAST_ERROR_HEUR_LOAD),
}


def heuristic_entry_point(name, since="1.2.0"):
    """An optional heuristic entry point `name` introduced in plugin_sdk `since`, declared
    and loaded with tryAssignSymbol."""
    return {
        PS_HEUR_API: before(
            API_END,
            f"\n// Introduced in hipdnn_plugin_sdk {since}\n"
            "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
            f"    {name}(int hints);\n",
        ),
        BE_HEUR: after(HEUR_TAIL, f'    tryAssignSymbol(_funcs.{name}, "{name}");\n'),
    }


def include_in(path, target):
    """An `#include <target>` after the `#pragma once` line of `path`."""
    return {path: after("#pragma once\n", f"\n#include <{target}>\n")}


# plugin_sdk's installed header template, configured by CMake from placeholders.
GENERIC_TARGETS_IN = """\
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Generated by CMake from data/gpu_generic_targets.json. Do not edit.

#pragma once

#include <cstddef>
#include <string_view>

namespace hipdnn_plugin_sdk::generated
{
struct GenericTargetRow
{
    std::string_view name;
    std::size_t memberCount;
};

inline constexpr std::size_t GENERIC_TARGET_ROW_COUNT = @HIPDNN_GENERIC_TARGET_ROW_COUNT@;
} // namespace hipdnn_plugin_sdk::generated
"""
GENERIC_TARGET_ROW_COUNT = "inline constexpr std::size_t GENERIC_TARGET_ROW_COUNT = @HIPDNN_GENERIC_TARGET_ROW_COUNT@;\n"
GENERIC_TARGETS_BANNER = (
    "// Generated by CMake from data/gpu_generic_targets.json. Do not edit.\n"
)


BE_GRAPH_API = f"{HD}/backend/include/hipdnn_graph_api.h"
ALIGN = "inline int defaultAlignment() { return 16; }\n"
CLAMP = "inline int clampValue(int v) { return v < 0 ? 0 : v; }\n"
USING_HALF = "using hipdnn_data_sdk::utilities::Half;\n"
USING_INODE = "    using INode::INode;\n"
INHERITING_NODE = (
    "class Node : public INode\n{\npublic:\n"
    + USING_INODE
    + "    int kind() const override { return 2; }\n};\n\n"
)
OUT_OF_CLASS_BUILD = "inline int Graph::build(int handle) { return handle; }\n"
UNICODE_TAKE = "chore(hipdnn): take hipdnn_frontend 0.6.0 \u2192 \u2713 \u7248\u672c"


FE_DEFAULT = D("frontend")
BE_DEFAULT = D("backend")

CASES = [
    # Surface changed with no bump: head = base = tip.
    case(
        "no-bump",
        head=fe_add("0.6.0"),
        components={"frontend": D("frontend", "minor")},
        signals={sig("frontend", "not-above-tip")},
        proofs=[
            ("frontend", "not-above-tip", "numbers"),
            ("frontend", "not-above-tip", "files", "Graph.hpp"),
            ("frontend", "not-above-tip", "taken", "root"),
        ],
    ),
    # Head bumped to the number a target commit already took.
    case(
        "taken-by-tip",
        common=vers(frontend="0.4.0"),
        tips=[(TAKE_FE_05, vers(frontend="0.5.0"))],
        head=merge(vers(frontend="0.5.0"), fe_add("0.5.0")),
        components={"frontend": C("0.4.0", "0.5.0", "0.5.0", "minor")},
        signals={sig("frontend", "not-above-tip")},
        proofs=[
            ("frontend", "not-above-tip", "numbers"),
            ("frontend", "not-above-tip", "files", "Graph.hpp"),
            ("frontend", "not-above-tip", "taken", TAKE_FE_05),
        ],
    ),
    # Clean: head above tip above base, additions only.
    case(
        "clean-minor-bump",
        common=vers(frontend="0.4.0"),
        tips=[(TAKE_FE_05, vers(frontend="0.5.0"))],
        head=merge(vers(frontend="0.6.0"), fe_add("0.6.0")),
        components={"frontend": C("0.4.0", "0.5.0", "0.6.0", "minor", surface="1")},
    ),
    case(
        "docs-only",
        head=docs_in(*PACKAGES),
        components={c: D(c, "none", surface="0") for c in PACKAGES},
    ),
    case(
        "uninstalled-tests",
        head={
            f"{HD}/backend/tests/x.cpp": "TEST(X, Y) {}\n",
            f"{HD}/backend/test/y.cpp": "TEST(Y, Z) {}\n",
            f"{HD}/frontend/tests/x.cpp": "TEST(X, Y) {}\n",
        },
        components={
            "backend": D("backend", surface="0"),
            "frontend": D("frontend", surface="0"),
        },
    ),
    case(
        "cmake-plumbing",
        head={
            BE_CMAKE: "add_library(hipdnn_backend SHARED)\n",
            f"{HD}/backend/cmake/f.cmake": "set(X 1)\n",
            BE_VER_IN: '#define HIPDNN_BACKEND_VERSION "@PROJECT_VERSION@"\n',
        },
        components={"backend": D("backend", surface="0")},
    ),
    # Behaviour-only changes: src, a detail/ path, a namespace detail block, a declaration
    # added inside nested detail namespaces.
    case(
        "src-change-no-bump",
        head={BE_SRC: rep("return 0;", "return 1;")},
        components={"backend": D("backend", "patch", surface="0", src="1")},
        signals={sig("backend", "behavior-no-patch")},
        proofs=[
            ("backend", "behavior-no-patch", "numbers"),
            ("backend", "behavior-no-patch", "files", "Handle.cpp"),
        ],
    ),
    case(
        "detail-path",
        head={FE_DETAIL: rep("return 0;", "return 1;")},
        components={"frontend": D("frontend", "patch", surface="0")},
        signals={sig("frontend", "behavior-no-patch")},
    ),
    case(
        "detail-namespace-block",
        head={FE_UTIL: rep("v < 0 ? 0 : v", "v < 0 ? 1 : v")},
        components={"frontend": D("frontend", "patch")},
        signals={sig("frontend", "behavior-no-patch")},
    ),
    case(
        "detail-namespace-addition",
        head={
            FE_UTIL: after(
                "} // namespace hipdnn_frontend\n",
                "\nnamespace hipdnn_frontend::detail\n{\ninline int extraHelper() { return 2; }\n"
                "} // namespace hipdnn_frontend::detail\n\n"
                "namespace hipdnn_frontend::detail::impl\n{\nstruct Probe\n{\n    int value = 0;\n"
                "};\n} // namespace hipdnn_frontend::detail::impl\n",
            )
        },
        components={"frontend": D("frontend", "patch")},
        signals={sig("frontend", "behavior-no-patch")},
    ),
    # Public-dependency edges from the head's includes.
    case(
        "dependent-includes-data-sdk",
        base={
            PS_UTILS: after(
                "#pragma once\n", "\n#include <hipdnn_data_sdk/utilities/Half.hpp>\n"
            )
        },
        head=vers(data_sdk="0.3.0"),
        components={
            "data_sdk": C("0.2.0", "0.2.0", "0.3.0", "none"),
            "plugin_sdk": D("plugin_sdk", "none"),
        },
        signals={sig("plugin_sdk", "dependent-not-bumped")},
        proofs=[
            ("plugin_sdk", "dependent-not-bumped", "numbers"),
            (
                "plugin_sdk",
                "dependent-not-bumped",
                "evidence",
                "data_sdk (0.2.0 -> 0.3.0)",
            ),
        ],
    ),
    # catches: the stock `dependent-includes-*` rows only reach data_sdk; dropping the
    # `hipdnn_test_sdk/` prefix mapping leaves this plugin_sdk -> test_sdk edge unreported.
    case(
        "dependent-includes-test-sdk",
        base={
            PS_UTILS: after(
                "#pragma once\n",
                "\n#include <hipdnn_test_sdk/utilities/TestHelpers.hpp>\n",
            )
        },
        head=vers(test_sdk="0.4.0"),
        components={
            "test_sdk": C("0.3.0", "0.3.0", "0.4.0", "none"),
            "plugin_sdk": D("plugin_sdk", "none"),
        },
        signals={sig("plugin_sdk", "dependent-not-bumped")},
        proofs=[
            ("plugin_sdk", "dependent-not-bumped", "numbers"),
            (
                "plugin_sdk",
                "dependent-not-bumped",
                "evidence",
                "test_sdk (0.3.0 -> 0.4.0)",
            ),
        ],
    ),
    case(
        "dependent-without-include",
        head=vers(data_sdk="0.3.0"),
        components={
            "data_sdk": C("0.2.0", "0.2.0", "0.3.0", "none"),
            "plugin_sdk": D("plugin_sdk", "none"),
        },
    ),
    case(
        "include-only-in-detail",
        base={
            FE_DETAIL: after(
                "#pragma once\n",
                "\n#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>\n",
            )
        },
        head=vers(flatbuffers_sdk="0.3.0"),
        components={
            "flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "none"),
            "frontend": FE_DEFAULT,
        },
    ),
    # C functions in hipdnn_backend.h.
    case(
        "new-c-function",
        head=merge(be_add("0.6.0"), vers(backend="0.6.0")),
        components={"backend": C("0.5.0", "0.5.0", "0.6.0", "minor", surface="1")},
    ),
    case(
        "removal-of-released",
        head=merge(
            {
                BE_H: rep(
                    "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnDestroy(hipdnnHandle_t handle);\n",
                    "",
                )
            },
            vers(backend="0.6.0"),
        ),
        components={
            "backend": C("0.5.0", "0.5.0", "0.6.0", "breaking", release="0.5.0")
        },
        signals={sig("backend", "break-no-major")},
        proofs=[
            ("backend", "break-no-major", "numbers"),
            ("backend", "break-no-major", "release"),
            ("backend", "break-no-major", "evidence", "hipdnnDestroy"),
        ],
    ),
    case(
        "c-signature-change",
        head=merge(
            {BE_H: rep("void* stream);", "void* stream, int flags);")},
            vers(backend="0.6.0"),
        ),
        components={"backend": C("0.5.0", "0.5.0", "0.6.0", "breaking")},
        signals={sig("backend", "break-no-major")},
        proofs=[
            ("backend", "break-no-major", "numbers"),
            ("backend", "break-no-major", "release"),
            (
                "backend",
                "break-no-major",
                "evidence",
                "hipdnnSetStream(hipdnnHandle_t handle, void* stream, int flags)",
            ),
        ],
    ),
    case(
        "reshape-unreleased-c",
        base=be_add("0.5.0", "hipdnnGetFoo(hipdnnHandle_t handle)"),
        head={
            BE_H: rep(
                "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetFoo(hipdnnHandle_t handle);\n",
                "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetFoo(hipdnnHandle_t handle, int x);\n",
            )
        },
        components={"backend": D("backend", "none")},
    ),
    case(
        "remove-unreleased-c",
        base=be_add("0.5.0", "hipdnnGetFoo(hipdnnHandle_t handle)"),
        head={
            BE_H: rep(
                "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetFoo(hipdnnHandle_t handle);\n",
                "",
            )
        },
        components={"backend": D("backend", "none")},
    ),
    case(
        "remove-unreleased-overload",
        base={
            FE_SDPA: after(
                "set_sink_token(const std::shared_ptr<int>& value);\n",
                "    // Introduced in hipdnn_frontend 0.6.0\n"
                "    SdpaBackwardAttributes& set_sink_token(std::shared_ptr<int>&& value);\n",
            )
        },
        head={
            FE_SDPA: rep(
                "    // Introduced in hipdnn_frontend 0.6.0\n"
                "    SdpaBackwardAttributes& set_sink_token(std::shared_ptr<int>&& value);\n",
                "",
            )
        },
        components={"frontend": D("frontend", "none")},
    ),
    # Plugin entry points and the engine API version.
    case(
        "required-entry-point-no-major",
        head=required_entry_point(),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "breaking"),
            "plugin_sdk": C("1.1.0", "1.1.0", "1.2.0", "minor"),
        },
        signals={
            sig("engine_api", "required-entry-point-no-major"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "required-entry-point-no-major",
                "evidence",
                Line(
                    "required entry points hipdnnEnginePluginFrobnicate with API 1.6.0 -> 1.6.0"
                ),
            ),
            ("plugin_sdk", "plugin-sdk-bump-filter-tests", "numbers"),
        ],
    ),
    case(
        "required-entry-point-major",
        head=merge(required_entry_point(), vers(engine_api="2.0.0")),
        components={"engine_api": C("1.6.0", "1.6.0", "2.0.0", "breaking")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    # The API row's class follows the change, not the bump: a required heuristic entry
    # point is breaking even under a major bump.
    case(
        "required-heuristic-entry-point-major",
        head=merge(
            {
                PS_HEUR_API: before(
                    API_END,
                    "\n// Introduced in hipdnn_plugin_sdk 1.2.0\n"
                    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                    "    hipdnnHeuristicPluginRank(int64_t id, int* rank);\n",
                ),
                BE_HEUR: after(
                    HEUR_TAIL,
                    '    GET_REQUIRED_SYMBOL(_funcs.rank, "hipdnnHeuristicPluginRank");\n',
                ),
            },
            vers(plugin_sdk="1.2.0", backend="0.5.1", heuristic_api="1.0.0"),
        ),
        components={"heuristic_api": C("0.1.0", "0.1.0", "1.0.0", "breaking")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "heuristic_api_version.h")],
    ),
    # A released plugin-API declaration re-signed under a major API bump: the row is
    # breaking, and the bump satisfies it.
    case(
        "changed-signature-major",
        head=merge(
            {
                PS_ENGINE_API: rep(
                    "CreateHandle(void** handle);",
                    "CreateHandle(void** handle, int flags);",
                )
            },
            vers(engine_api="2.0.0", plugin_sdk="2.0.0"),
        ),
        components={
            "engine_api": C("1.6.0", "1.6.0", "2.0.0", "breaking"),
            "plugin_sdk": C("1.1.0", "1.1.0", "2.0.0", "breaking"),
        },
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    case(
        "floor-function-signature",
        head={
            PS_FLOORS: rep(
                "bool isRaggedEnabled)",
                "bool isRaggedEnabled,\n    bool isSinkEnabled)",
            )
        },
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0"),
            "plugin_sdk": D("plugin_sdk", "needs-judgement"),
        },
        signals={sig("plugin_sdk", "not-above-tip")},
        judges=[("plugin_sdk", "cxx-signature-changed", "PluginVersionConstants.hpp")],
    ),
    case(
        "optional-entry-point-no-minor",
        head=merge(optional_entry_point(), vers(engine_api="1.6.1")),
        components={"engine_api": C("1.6.0", "1.6.0", "1.6.1", "minor")},
        signals={
            sig("engine_api", "optional-entry-point-no-minor"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "optional-entry-point-no-minor",
                "evidence",
                Line(
                    "optional entry points hipdnnEnginePluginGetHints with API 1.6.0 -> 1.6.1"
                ),
            ),
        ],
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    case(
        "optional-entry-point-minor",
        head=merge(optional_entry_point(), vers(engine_api="1.7.0")),
        components={"engine_api": C("1.6.0", "1.6.0", "1.7.0", "minor")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    case(
        "optional-heuristic-entry-point",
        head=merge(
            {
                PS_HEUR_API: before(
                    API_END,
                    "\n// Introduced in hipdnn_plugin_sdk 1.2.0\n"
                    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                    "    hipdnnHeuristicPluginSetHints(int hints);\n",
                ),
                BE_HEUR: after(
                    HEUR_TAIL,
                    '    tryAssignSymbol(_funcs.setHints, "hipdnnHeuristicPluginSetHints");\n',
                ),
            },
            vers(plugin_sdk="1.2.0", backend="0.5.1", heuristic_api="0.1.1"),
        ),
        components={"heuristic_api": C("0.1.0", "0.1.0", "0.1.1", "minor")},
        signals={
            sig("heuristic_api", "optional-entry-point-no-minor"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "heuristic_api",
                "optional-entry-point-no-minor",
                "evidence",
                Line(
                    "optional entry points hipdnnHeuristicPluginSetHints with API 0.1.0 -> 0.1.1"
                ),
            ),
        ],
        judges=[("plugin_sdk", "macro-or-constant-changed", "heuristic_api_version.h")],
    ),
    case(
        "api-collision",
        tips=[
            (
                "feat(hipdnn): engine API 1.7.0 for feature A",
                merge(vers(engine_api="1.7.0"), floor("K_FEATURE_A_MIN_API_VERSION")),
            )
        ],
        head=merge(
            vers(engine_api="1.7.0", plugin_sdk="1.2.0"),
            floor("K_FEATURE_B_MIN_API_VERSION", comment="1.2.0"),
        ),
        components={"engine_api": C("1.6.0", "1.7.0", "1.7.0", "minor")},
        signals={
            sig("engine_api", "api-version-collision"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    case(
        "identical-sets",
        tips=[
            (
                "feat(hipdnn): engine API 1.7.0 for feature A",
                merge(
                    vers(engine_api="1.7.0"),
                    floor("K_FEATURE_A_MIN_API_VERSION", comment="1.2.0"),
                ),
            )
        ],
        head=merge(
            vers(engine_api="1.7.0", plugin_sdk="1.2.0"),
            floor("K_FEATURE_A_MIN_API_VERSION", comment="1.2.0"),
        ),
        components={"engine_api": C("1.6.0", "1.7.0", "1.7.0", "minor")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    case(
        "tip-only-floor-change",
        tips=[
            (
                "feat(hipdnn): floor for feature A",
                floor("K_FEATURE_A_MIN_API_VERSION", "1.6.0"),
            )
        ],
        head=docs_in("frontend"),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "none"),
            "frontend": FE_DEFAULT,
        },
    ),
    # Release-branch target.
    case(
        "release-target",
        common=vers(frontend="0.5.0"),
        tips=[(TAKE_FE_06, vers(frontend="0.6.0"))],
        head=merge(vers(frontend="0.6.0"), fe_add("0.6.0")),
        flags=("--target", "release/therock-11.0"),
        components={"frontend": C("0.5.0", "0.6.0", "0.6.0", "minor")},
        signals={sig("frontend", "release-target-not-above-tip")},
        proofs=[
            ("frontend", "release-target-not-above-tip", "numbers"),
            ("frontend", "release-target-not-above-tip", "files", "Graph.hpp"),
            ("frontend", "release-target-not-above-tip", "taken", TAKE_FE_06),
        ],
        headers={"Target": "release/therock-11.0 (release)"},
    ),
    case(
        "package-version-decrease",
        head=vers(frontend="0.5.0"),
        components={"frontend": C("0.6.0", "0.6.0", "0.5.0", "none")},
        signals={sig("frontend", "version-decrease")},
        proofs=[("frontend", "version-decrease", "numbers")],
    ),
    # Providers: HUMAN only when the provider changed.
    case(
        "providers-changed",
        head={
            f"{PROVIDER_DIRS['hipblaslt_provider']}/README.md": "provider docs\n",
            f"{PROVIDER_DIRS['hipblaslt_provider']}/tests/ProviderTest.cpp": "TEST(P, Q) {}\n",
            f"{PROVIDER_DIRS['hip_kernel_provider']}/src/Provider.cpp": "int provider() { return 1; }\n",
            f"{PROVIDER_DIRS['miopen_provider']}/README.md": "provider docs\n",
            version_path("miopen_provider"): version_json("miopen_provider", "0.3.0"),
        },
        components={"backend": BE_DEFAULT},
        humans={
            "hip_kernel_provider": dict(
                base="0.3.0", tip="0.3.0", head="0.3.0", release="0.3.0", changed="1"
            ),
            "miopen_provider": dict(
                base="0.2.0", tip="0.2.0", head="0.3.0", release="0.2.0", changed="0"
            ),
        },
    ),
    case(
        "providers-unchanged",
        head=docs_in("backend"),
        components={"backend": BE_DEFAULT},
    ),
    # A tip-only provider bump prints no row; a provider whose own number moved prints one.
    case(
        "provider-tip-only-bump",
        tips=[
            (
                "chore(miopen): take miopen_provider 0.3.0",
                vers(miopen_provider="0.3.0"),
            )
        ],
        head=docs_in("backend"),
        components={"backend": BE_DEFAULT},
    ),
    case(
        "provider-bumped-with-tip-bump",
        tips=[
            (
                "chore(miopen): take miopen_provider 0.3.0",
                vers(miopen_provider="0.3.0"),
            )
        ],
        head=vers(miopen_provider="0.4.0"),
        components={"backend": BE_DEFAULT},
        humans={
            "miopen_provider": dict(
                base="0.2.0", tip="0.3.0", head="0.4.0", release="0.2.0", changed="0"
            ),
        },
    ),
    # Range review: no tip comparison.
    case(
        "range-review",
        head=merge(vers(frontend="0.5.0"), be_add("0.5.0")),
        round=dict(range_review=True),
        components={
            "frontend": C("0.6.0", "n/a", "0.5.0", "none"),
            "backend": C("0.5.0", "n/a", "0.5.0", "minor"),
        },
        signals={sig("frontend", "version-decrease")},
        proofs=[("frontend", "version-decrease", "numbers")],
        headers={"Version tip": "N/A (range review)"},
        every_row={"tip": "n/a"},
    ),
    case(
        "over-bump",
        head=merge(vers(frontend="0.8.0"), fe_add("0.8.0")),
        components={"frontend": C("0.6.0", "0.6.0", "0.8.0", "minor")},
    ),
    case(
        "addition-patch-bump",
        head=merge(vers(frontend="0.6.1"), fe_add("0.6.1")),
        components={"frontend": C("0.6.0", "0.6.0", "0.6.1", "minor")},
        signals={sig("frontend", "addition-patch-only")},
        proofs=[("frontend", "addition-patch-only", "numbers")],
    ),
    case(
        "mixed-fix-add-patch-bump",
        head=merge(
            vers(frontend="0.6.1"), fe_add("0.6.1"), {FE_GRAPH: rep(GETID, GETID_FIX)}
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.6.1", "needs-judgement")},
        judges=[("frontend", "mixed-fix-add", "Graph.hpp")],
    ),
    # Default-OFF / WIP headers count as surface.
    case(
        "compatibility-header",
        head={
            f"{HD}/frontend/include/hipdnn_compatibility/x.h": "#pragma once\n\n"
            "// Introduced in hipdnn_frontend 0.6.0\nint hipdnnCompatProbe(int x);\n"
        },
        components={"frontend": D("frontend", "minor", surface="1")},
        signals={sig("frontend", "not-above-tip")},
    ),
    case(
        "ingestor-header",
        head={
            f"{PS}/ingestor/x.hpp": "#pragma once\n\nnamespace hipdnn_plugin_sdk::ingestor\n{\n"
            "// Introduced in hipdnn_plugin_sdk 1.1.0\nint ingestProbe(int x);\n}\n"
        },
        components={"plugin_sdk": D("plugin_sdk", "minor", surface="1")},
        signals={sig("plugin_sdk", "not-above-tip")},
    ),
    case(
        "uhd-header",
        head={
            f"{PS}/heuristics/uhd/x.hpp": "#pragma once\n\nnamespace hipdnn_plugin_sdk::uhd\n{\n"
            "// Introduced in hipdnn_plugin_sdk 1.1.0\nint uhdProbe(int x);\n}\n"
        },
        components={"plugin_sdk": D("plugin_sdk", "minor", surface="1")},
        signals={sig("plugin_sdk", "not-above-tip")},
    ),
    # backend: include/*.h only; non-surface source under the root is patch-class.
    case(
        "engine-ordering",
        head={BE_ORDER: rep("return 0;", "return 1;")},
        components={"backend": D("backend", "patch", surface="0", src="1")},
        signals={sig("backend", "behavior-no-patch")},
    ),
    case(
        "backend-include-h",
        head={
            f"{HD}/backend/include/x.h": "#pragma once\n\n// Introduced in hipdnn_backend 0.5.0\n"
            "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnProbe(int x);\n"
        },
        components={"backend": D("backend", "minor", surface="1")},
        signals={sig("backend", "not-above-tip")},
    ),
    case(
        "backend-includes-dir",
        head={f"{HD}/backend/includes/x.h": "#pragma once\nint probe(int x);\n"},
        components={"backend": D("backend", "patch", surface="0")},
        signals={sig("backend", "behavior-no-patch")},
    ),
    case(
        "backend-include-extra-dir",
        head={f"{HD}/backend/include_extra/x.h": "#pragma once\nint probe(int x);\n"},
        components={"backend": D("backend", "patch", surface="0")},
        signals={sig("backend", "behavior-no-patch")},
    ),
    case(
        "backend-tests-include",
        head={f"{HD}/backend/tests/include/x.h": "#pragma once\nint probe(int x);\n"},
        components={"backend": D("backend", "none", surface="0")},
    ),
    # Schema: the .fbs is the surface, generated headers are not.
    case(
        "fbs-append-field",
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {
                FB_FBS: rep(
                    "  alpha:float;\n}",
                    "  alpha:float;\n  // Introduced in hipdnn_flatbuffers_sdk 0.3.0\n  beta:float;\n}",
                )
            },
        ),
        components={
            "flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "minor", surface="1")
        },
    ),
    case(
        "fbs-new-table",
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {
                FB_FBS: before(
                    "table Graph {",
                    "// Introduced in hipdnn_flatbuffers_sdk 0.3.0\ntable Edge {\n  src:int;\n  dst:int;\n}\n\n",
                )
            },
        ),
        components={"flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "minor")},
    ),
    case(
        "fbs-struct-change",
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {
                FB_FBS: rep(
                    "  y:int;\n",
                    "  y:int;\n  // Introduced in hipdnn_flatbuffers_sdk 0.3.0\n  z:int;\n",
                )
            },
        ),
        components={"flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "needs-judgement")},
        judges=[
            (
                "flatbuffers_sdk",
                "schema-struct-changed",
                "graph.fbs",
                r"^struct Dim \{x:int, y:int\} -> struct Dim \{x:int, y:int, z:int\}$",
            )
        ],
    ),
    case(
        "fbs-reorder",
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {
                FB_FBS: rep(
                    "  name:string;\n  alpha:float;\n",
                    "  alpha:float;\n  name:string;\n",
                )
            },
        ),
        components={"flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "needs-judgement")},
        judges=[
            (
                "flatbuffers_sdk",
                "schema-field-reordered-or-retyped",
                "graph.fbs",
                r"^table Node \{name:string, alpha:float\} -> "
                r"table Node \{alpha:float, name:string\}$",
            )
        ],
    ),
    case(
        "fbs-removal-vs-release",
        head=merge(
            vers(flatbuffers_sdk="0.3.0"), {FB_FBS: rep("  alpha:float;\n", "")}
        ),
        components={"flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "breaking")},
        signals={sig("flatbuffers_sdk", "break-no-major")},
        proofs=[
            ("flatbuffers_sdk", "break-no-major", "numbers"),
            ("flatbuffers_sdk", "break-no-major", "release"),
            ("flatbuffers_sdk", "break-no-major", "evidence", "alpha:float"),
        ],
    ),
    case(
        "generated-only",
        head={FB_GEN: rep("struct GraphT {};", "struct GraphT { int x; };")},
        components={"flatbuffers_sdk": D("flatbuffers_sdk", "none", surface="0")},
    ),
    # Python-generated installed headers have no .fbs, so they are surface.
    case(
        "python-generated-header-is-surface",
        common={
            FB_CACHEKEY: "#pragma once\ninline int cacheKeyVersion() { return 1; }\n"
        },
        head=merge(
            vers(flatbuffers_sdk="0.2.1"),
            {FB_CACHEKEY: rep("return 1;", "return 2;")},
        ),
        components={
            "flatbuffers_sdk": C("0.2.0", "0.2.0", "0.2.1", "!none", surface="1")
        },
    ),
    case(
        "python-generated-operands-is-surface",
        common={FB_OPERANDS: "#pragma once\ninline int operandCount() { return 1; }\n"},
        head=merge(
            vers(flatbuffers_sdk="0.2.1"),
            {FB_OPERANDS: rep("return 1;", "return 2;")},
        ),
        components={
            "flatbuffers_sdk": C("0.2.0", "0.2.0", "0.2.1", "!none", surface="1")
        },
    ),
    # A schema change rewrites the generated headers' bodies: those edits stay out of
    # mixed-fix-add, which would otherwise fire on every field addition.
    # catches: mixed_pass counting the changed bodies of `keep` generated headers, which
    # turns a clean minor (field added, headers regenerated) into needs-judgement.
    case(
        "regenerated-headers-with-field-addition-no-mixed-judge",
        common={
            FB_CACHEKEY: "#pragma once\ninline int cacheKeyVersion() { return 1; }\n",
            FB_OPERANDS: "#pragma once\ninline int operandCount() { return 1; }\n",
        },
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {
                FB_FBS: rep(
                    "  alpha:float;\n}",
                    "  alpha:float;\n  // Introduced in hipdnn_flatbuffers_sdk 0.3.0\n  beta:float;\n}",
                ),
                FB_CACHEKEY: rep("return 1;", "return 2;"),
                FB_OPERANDS: rep("return 1;", "return 2;"),
            },
        ),
        components={
            "flatbuffers_sdk": C(
                "0.2.0", "0.2.0", "0.3.0", "minor", surface="3", src="0"
            )
        },
        signals=(),
        judges=[],
    ),
    # A `.hpp.in` surface template is parsed as a header: a declaration added under a
    # minor bump is a clean minor.
    # catches: the template read as a config file, where the added line is a
    # `config-changed` judge and the row needs judgement.
    case(
        "plugin-sdk-generic-targets-template",
        common={PS_TARGETS_IN: GENERIC_TARGETS_IN},
        head=merge(
            vers(plugin_sdk="1.2.0"),
            {
                PS_TARGETS_IN: after(
                    GENERIC_TARGET_ROW_COUNT,
                    "// Introduced in hipdnn_plugin_sdk 1.2.0\n"
                    "inline constexpr std::size_t GENERIC_TARGET_MEMBER_COUNT = @HIPDNN_GENERIC_TARGET_MEMBER_COUNT@;\n",
                )
            },
        ),
        components={"plugin_sdk": C("1.1.0", "1.1.0", "1.2.0", "minor", surface="1")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[],
    ),
    # A changed placeholder in a constant's initializer is a changed constant.
    # catches: the template read as a config file (`config-changed` in place of
    # `macro-or-constant-changed`).
    case(
        "plugin-sdk-generic-targets-template-placeholder",
        common={PS_TARGETS_IN: GENERIC_TARGETS_IN},
        head={
            PS_TARGETS_IN: rep(
                "@HIPDNN_GENERIC_TARGET_ROW_COUNT@", "@HIPDNN_GENERIC_TARGET_COUNT@"
            )
        },
        components={"plugin_sdk": D("plugin_sdk", "needs-judgement", surface="1")},
        signals={sig("plugin_sdk", "not-above-tip")},
        judges=[
            ("plugin_sdk", "macro-or-constant-changed", "GpuGenericTargetsTable.hpp.in")
        ],
    ),
    # A comment-only edit of the template changes no declaration: no judge, no signal.
    # catches: the template read as a config file, which keeps `//` lines, so the
    # comment edit is a `config-changed` judge and an unbumped plugin_sdk is
    # not-above-tip.
    case(
        "plugin-sdk-generic-targets-template-comment-only",
        common={PS_TARGETS_IN: GENERIC_TARGETS_IN},
        head={
            PS_TARGETS_IN: rep(
                GENERIC_TARGETS_BANNER,
                "// Generated by CMake from data/gpu_generic_targets.json by\n"
                "// GpuGenericTargets.cmake. Do not edit.\n",
            )
        },
        components={"plugin_sdk": D("plugin_sdk", "none", surface="1")},
        signals=(),
        judges=[],
    ),
    # The template is a public header of plugin_sdk: its includes are dependency edges.
    # catches: a `.hpp.in` excluded from the public headers, so the include of a bumped
    # data_sdk header adds no edge and the unbumped plugin_sdk raises nothing.
    case(
        "plugin-sdk-generic-targets-template-include-edge",
        common=merge(
            {PS_TARGETS_IN: GENERIC_TARGETS_IN},
            include_in(PS_TARGETS_IN, "hipdnn_data_sdk/utilities/Half.hpp"),
        ),
        head=vers(data_sdk="0.3.0"),
        components={
            "data_sdk": C("0.2.0", "0.2.0", "0.3.0", "none"),
            "plugin_sdk": D("plugin_sdk", "none"),
        },
        signals={sig("plugin_sdk", "dependent-not-bumped")},
        proofs=[
            ("plugin_sdk", "dependent-not-bumped", "numbers"),
            (
                "plugin_sdk",
                "dependent-not-bumped",
                "evidence",
                "data_sdk (0.2.0 -> 0.3.0)",
            ),
        ],
    ),
    case(
        "fbs-field-attribute-change",
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {FB_FBS: rep("  name:string;\n", "  name:string (cache_uid);\n")},
        ),
        components={"flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "needs-judgement")},
        judges=[
            (
                "flatbuffers_sdk",
                "schema-field-reordered-or-retyped",
                "graph.fbs",
                r"^name:string -> name:string \(cache_uid\)$",
            )
        ],
    ),
    case(
        "fbs-enum-value-attribute-kept",
        common={
            FB_FBS: before(
                "table Node {", "enum Mode : byte {\n  A = 0,\n  B = 1\n}\n\n"
            )
        },
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {FB_FBS: rep("  B = 1\n}", "  B = 1 (deprecated)\n}")},
        ),
        components={"flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "!breaking")},
    ),
    # An enumerator's metadata list holds commas; the enumerator is still a declaration.
    # catches: parse_fbs splitting the enum body on every comma, which drops
    # `D = 4 (deprecated, id: 2)` and with it the added surface.
    case(
        "fbs-enum-value-multi-attribute-added",
        common={
            FB_FBS: before(
                "table Node {", "enum Mode : byte {\n  A = 0,\n  B = 1\n}\n\n"
            )
        },
        head=merge(
            vers(flatbuffers_sdk="0.3.0"),
            {
                FB_FBS: rep(
                    "  B = 1\n}",
                    "  B = 1,\n  // Introduced in hipdnn_flatbuffers_sdk 0.3.0\n"
                    "  D = 4 (deprecated, id: 2)\n}",
                )
            },
        ),
        components={
            "flatbuffers_sdk": C("0.2.0", "0.2.0", "0.3.0", "minor", surface="1")
        },
    ),
    # Installed package configs, cmake files and data json.
    case(
        "config-cmake-in",
        head={
            BE_CONFIG: after(
                "include(CMakeFindDependencyMacro)\n",
                "set(HIPDNN_BACKEND_FEATURE ON)\n",
            )
        },
        components={"backend": D("backend", "needs-judgement", surface="1")},
        signals={sig("backend", "not-above-tip")},
        judges=[
            (
                "backend",
                "config-changed",
                "hipdnn_backendConfig.cmake.in",
                r"^hipdnn_backendConfig\.cmake\.in changed$",
            )
        ],
    ),
    case(
        "installed-cmake",
        head={FB_CHECK: rep("24.3.25", "25.2.10")},
        components={
            "flatbuffers_sdk": D("flatbuffers_sdk", "needs-judgement", surface="1")
        },
        signals={sig("flatbuffers_sdk", "not-above-tip")},
        judges=[
            (
                "flatbuffers_sdk",
                "config-changed",
                "hipdnn_flatbuffers_version_check.cmake",
            )
        ],
    ),
    case(
        "plugin-sdk-data-json",
        head={PS_DATA: rep('"heuristic"', '"exhaustive"')},
        components={"plugin_sdk": D("plugin_sdk", "needs-judgement", surface="1")},
        signals={sig("plugin_sdk", "not-above-tip")},
        judges=[("plugin_sdk", "config-changed", "defaults.json")],
    ),
    # catches: an installed JSON data file that matches no surface glob, so file_class returns
    # `patch` and a changed registry is never offered to the lane as a config change.
    case(
        "flatbuffers-op-schema-registry-json",
        head={FB_REGISTRY: rep('"graph"', '"graph", "matmul"')},
        components={
            "flatbuffers_sdk": D("flatbuffers_sdk", "needs-judgement", surface="1")
        },
        signals={sig("flatbuffers_sdk", "not-above-tip")},
        judges=[("flatbuffers_sdk", "config-changed", "op_schema_registry.json")],
    ),
    # catches: the installed UED JSON Schema matching no surface glob, so a changed schema
    # reads as a patch.
    case(
        "plugin-sdk-ued-schema-json",
        head={PS_UED: rep("universal engine descriptor", "ued v2")},
        components={"plugin_sdk": D("plugin_sdk", "needs-judgement", surface="1")},
        signals={sig("plugin_sdk", "not-above-tip")},
        judges=[
            (
                "plugin_sdk",
                "config-changed",
                "universal_engine_descriptor.schema.json",
            )
        ],
    ),
    # catches: a `schemas/*.json` glob widening the surface to uhd.schema.json, which the
    # plugin_sdk CMakeLists does not install.
    case(
        "plugin-sdk-uhd-schema-not-installed",
        head={PS_UHD: rep('"uhd"', '"uhd v2"')},
        components={"plugin_sdk": D("plugin_sdk", "patch", surface="0", src="1")},
        signals={sig("plugin_sdk", "behavior-no-patch")},
    ),
    # needs-judgement set (C++ declarations).
    case(
        "cxx-signature-change",
        head={FE_GRAPH: rep(BUILD, "    int build(int handle, int flags);\n")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "cxx-signature-changed",
                "Graph.hpp",
                r"^int build\(int handle\) -> int build\(int handle, int flags\)$",
            )
        ],
    ),
    case(
        "default-argument",
        head={FE_GRAPH: rep("bool strict = false", "bool strict = true")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "default-argument-changed",
                "Graph.hpp",
                r"^int validate\(int mode, bool strict = false\) const -> "
                r"int validate\(int mode, bool strict = true\) const$",
            )
        ],
    ),
    case(
        "enum-mid-list",
        head={
            FE_UTIL: rep(
                "    FLOAT,\n    HALF,",
                "    FLOAT,\n    // Introduced in hipdnn_frontend 0.6.0\n    INT8,\n    HALF,",
            )
        },
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "enum-insert-or-implicit-change",
                "Utilities.hpp",
                r"^DataType::HALF -> DataType::HALF ; "
                r"DataType::BFLOAT16 -> DataType::BFLOAT16$",
            )
        ],
    ),
    case(
        "constant-value",
        head={FE_UTIL: rep("K_MAX_DIMS = 8;", "K_MAX_DIMS = 12;")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "macro-or-constant-changed",
                "Utilities.hpp",
                r"^constexpr int K_MAX_DIMS = 8 -> constexpr int K_MAX_DIMS = 12$",
            )
        ],
    ),
    case(
        "mixed-fix-add",
        head=merge(fe_add("0.6.0"), {FE_GRAPH: rep(GETID, GETID_FIX)}),
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "mixed-fix-add", "Graph.hpp")],
    ),
    case(
        "moved-and-rvalue-overload",
        head={
            FE_SDPA: rep(
                "    SdpaBackwardAttributes& set_sink_token(const std::shared_ptr<int>& value);\n"
                "    SdpaBackwardAttributes& set_dsink_token(const std::shared_ptr<int>& value);\n"
                "    SdpaBackwardAttributes& set_rng_dump(const std::shared_ptr<int>& value);\n",
                "    SdpaBackwardAttributes& set_rng_dump(const std::shared_ptr<int>& value);\n"
                "    SdpaBackwardAttributes& set_sink_token(const std::shared_ptr<int>& value);\n"
                "    // Introduced in hipdnn_frontend 0.6.0\n"
                "    SdpaBackwardAttributes& set_sink_token(std::shared_ptr<int>&& value);\n"
                "    SdpaBackwardAttributes& set_dsink_token(const std::shared_ptr<int>& value);\n",
            )
        },
        components={"frontend": D("frontend", "minor")},
        signals={sig("frontend", "not-above-tip")},
    ),
    case(
        "defaulted-parameter-appended",
        head={FE_GRAPH: rep(BUILD, "    int build(int handle, bool async = false);\n")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "cxx-signature-changed", "Graph.hpp")],
    ),
    case(
        "one-record-per-path",
        head=merge(
            fe_add("0.6.0"),
            {
                FE_GRAPH: rep(BUILD, "    int build(int handle, int flags);\n"),
            },
            {
                FE_GRAPH: rep(
                    VALIDATE,
                    "    int validate(int mode, int level, bool strict = false) const;\n",
                )
            },
            {FE_GRAPH: rep(GETID, GETID_FIX)},
        ),
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "cxx-signature-changed",
                "Graph.hpp",
                r"(build.* ; .*validate|validate.* ; .*build)",
            ),
            (
                "frontend",
                "mixed-fix-add",
                "Graph.hpp",
                r"^1 changed declaration\(s\) -> 1 added declaration\(s\) in frontend: .*nodeCount",
            ),
        ],
    ),
    case(
        "remove-non-const-overload",
        head=merge(
            vers(frontend="0.7.0"), {FE_GRAPH: rep("    std::string to_json();\n", "")}
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking")},
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "std::string to_json()"),
        ],
    ),
    case(
        "return-type",
        head={FE_GRAPH: rep(GETID, "    long getId() const { return _id; }\n")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "cxx-signature-changed",
                "Graph.hpp",
                r"int getId.*->.*long getId",
            )
        ],
    ),
    case(
        "parameter-rename",
        head={FE_GRAPH: rep(BUILD, "    int build(int h);\n")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "ignored-attributes",
        head={
            FE_GRAPH: rep(
                "    int kind() const override { return 1; }\n",
                "    [[nodiscard]] int kind() const { return 1; }\n",
            )
        },
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "deprecated-added",
        head={
            FE_GRAPH: rep(
                VALIDATE,
                '    [[deprecated("use build")]] int validate(int mode, bool strict = false) const;\n',
            )
        },
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "cxx-signature-changed", "Graph.hpp")],
    ),
    case(
        "deprecated-removed",
        head={
            FE_GRAPH: rep('[[deprecated("use getId")]] int legacyId', "int legacyId")
        },
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "cxx-signature-changed", "Graph.hpp")],
    ),
    case(
        "deprecated-message",
        head={FE_GRAPH: rep('"use getId"', '"use getId instead"')},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "cxx-signature-changed", "Graph.hpp")],
    ),
    case(
        "namespace-inline-removed",
        head={FE_UTIL: rep("inline int defaultAlignment()", "int defaultAlignment()")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "cxx-signature-changed", "Utilities.hpp")],
    ),
    case(
        "member-inline-removed",
        head={FE_GRAPH: rep("    inline int width() const", "    int width() const")},
        components={"frontend": D("frontend", "none")},
    ),
    # A long declaration whose change lies past the payload cut: both sides still differ.
    case(
        "long-signature-windowed",
        common={FE_GRAPH: after(BUILD, LONG_DECL)},
        head={
            FE_GRAPH: rep(
                "bool enableValidationLayer);",
                "bool enableValidationLayer, bool enableAsyncSubmission);",
            )
        },
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "cxx-signature-changed",
                "Graph.hpp",
                windowed("enableAsyncSubmission"),
            )
        ],
    ),
    case(
        "plugin-sdk-bump",
        head=vers(plugin_sdk="1.2.0"),
        components={"plugin_sdk": C("1.1.0", "1.1.0", "1.2.0", "none")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
    ),
    # Introduced-in comments (no fixture comment rule here: the rows test the comment).
    case(
        "introduced-in-comment",
        head=merge(vers(frontend="0.7.0"), fe_add("0.7.0")),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor")},
    ),
    case(
        "wrapped-lowercase",
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: after(
                    GRAPH_ANCHOR,
                    "    /// Returns the node count. This method was introduced\n"
                    "    /// in hipdnn_frontend 0.7.0.\n    int nodeCount() const;\n",
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor")},
    ),
    case(
        "added-in-comment",
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: after(
                    GRAPH_ANCHOR,
                    "    /** Added in hipdnn_frontend 0.7.0. */\n    int nodeCount() const;\n",
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor")},
    ),
    case(
        "introduced-in-missing",
        head=merge(vers(frontend="0.7.0"), fe_add(None)),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor")},
        signals={sig("frontend", "missing-introduced-in")},
        proofs=[("frontend", "missing-introduced-in", "files", "Graph.hpp")],
    ),
    case(
        "one-comment-two-declarations",
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: after(
                    GRAPH_ANCHOR,
                    "    // Introduced in hipdnn_frontend 0.7.0\n"
                    "    int nodeCount() const;\n    int edgeCount() const;\n",
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor")},
    ),
    case(
        "added-in-non-comment",
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: after(
                    GRAPH_ANCHOR,
                    '    const char* note() const { return "Added in hipdnn_frontend 0.7.0"; }\n',
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor")},
        signals={sig("frontend", "missing-introduced-in")},
    ),
    case(
        "names-older-version",
        common=vers(frontend="0.5.0"),
        head=merge(vers(frontend="0.6.0"), fe_add("0.5.0")),
        components={"frontend": C("0.5.0", "0.5.0", "0.6.0", "minor")},
        judges=[
            (
                "frontend",
                "introduced-in-version-mismatch",
                "Graph.hpp",
                r"^0\.5\.0 vs head=0\.6\.0$",
            )
        ],
    ),
    case(
        "names-head-version",
        common=vers(frontend="0.5.0"),
        head=merge(vers(frontend="0.6.0"), fe_add("0.6.0")),
        components={"frontend": C("0.5.0", "0.5.0", "0.6.0", "minor")},
    ),
    case(
        "version-on-next-line",
        common=vers(frontend="0.5.0"),
        head=merge(
            vers(frontend="0.6.0"),
            {
                FE_GRAPH: after(
                    GRAPH_ANCHOR,
                    "    /**\n     * introduced in\n     * hipdnn_frontend 0.5.0\n     */\n"
                    "    int nodeCount() const;\n",
                )
            },
        ),
        components={"frontend": C("0.5.0", "0.5.0", "0.6.0", "minor")},
        judges=[
            (
                "frontend",
                "introduced-in-version-mismatch",
                "Graph.hpp",
                r"^0\.5\.0 vs head=0\.6\.0$",
            )
        ],
    ),
    case(
        "names-other-component-head",
        head=merge(
            vers(test_sdk="0.4.0", frontend="0.7.0"),
            ts_add(
                "// Introduced in hipdnn_frontend 0.7.0\nint resetTestHandle(int handle);\n"
            ),
        ),
        components={
            "test_sdk": C("0.3.0", "0.3.0", "0.4.0", "minor"),
            "frontend": C("0.6.0", "0.6.0", "0.7.0", "none"),
        },
    ),
    case(
        "names-other-component-old",
        head=merge(
            vers(test_sdk="0.4.0", frontend="0.7.0"),
            ts_add(
                "// Introduced in hipdnn_frontend 0.6.0\nint resetTestHandle(int handle);\n"
            ),
        ),
        components={
            "test_sdk": C("0.3.0", "0.3.0", "0.4.0", "minor"),
            "frontend": C("0.6.0", "0.6.0", "0.7.0", "none"),
        },
        judges=[
            (
                "frontend",
                "introduced-in-version-mismatch",
                "TestHelpers.hpp",
                r"^0\.6\.0 vs head=0\.7\.0$",
            )
        ],
    ),
    # Two distinct named versions in one file: one mismatch record per version.
    case(
        "two-mismatched-versions",
        common=vers(frontend="0.5.0"),
        head=merge(
            vers(frontend="0.6.0"), fe_add("0.5.0"), fe_add("0.4.0", name="edgeCount")
        ),
        components={"frontend": C("0.5.0", "0.5.0", "0.6.0", "minor")},
        judges=[
            (
                "frontend",
                "introduced-in-version-mismatch",
                "Graph.hpp",
                r"^0\.5\.0 vs head=0\.6\.0$",
            ),
            (
                "frontend",
                "introduced-in-version-mismatch",
                "Graph.hpp",
                r"^0\.4\.0 vs head=0\.6\.0$",
            ),
        ],
    ),
    # absent numbers never raise.
    case(
        "new-component-file-deleted",
        common={version_path("data_sdk"): None},
        head=merge(vers(data_sdk="0.1.0"), {DS_HALF: None}),
        components={"data_sdk": C("absent", "absent", "0.1.0", release="absent")},
    ),
    case(
        "sample-excluded",
        head={
            f"{SAMPLE}/version.json": json.dumps(
                {"example_engine_plugin_version": "0.2.0"}, indent=4
            )
            + "\n",
            f"{SAMPLE}/src/Plugin.cpp": "int samplePlugin() { return 1; }\n",
        },
        components={"backend": BE_DEFAULT, "frontend": FE_DEFAULT},
        absent=("sample", "example_engine_plugin", "samples"),
    ),
    # Target kinds.
    case(
        "stack-parent",
        head=docs_in("frontend"),
        round=dict(
            target="users/x/parent",
            stack_parent="15700 https://github.com/ROCm/rocm-libraries/pull/15700",
        ),
        components={"frontend": FE_DEFAULT},
        headers={"Target": "users/x/parent (stacked)"},
        note=NOTE_PARENT,
    ),
    case(
        "other-branch-not-stacked",
        head=docs_in("frontend"),
        round=dict(target="users/x/other", stack_parent="none"),
        components={"frontend": FE_DEFAULT},
        headers={"Target": "users/x/other (develop)"},
        note="",
    ),
    case(
        "replay-stacked",
        head=docs_in("frontend"),
        flags=("--stacked", "--target", "users/x/parent"),
        components={"frontend": FE_DEFAULT},
        headers={"Target": "users/x/parent (stacked)"},
        note=NOTE_PARENT,
    ),
    case(
        "no-release-ref",
        head=merge(
            {
                BE_H: rep(
                    "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnDestroy(hipdnnHandle_t handle);\n",
                    "",
                )
            },
            vers(backend="0.6.0"),
        ),
        flags=("--no-release",),
        components={"backend": C("0.5.0", "0.5.0", "0.6.0")},
        judges=[
            (
                "backend",
                "no-release-ref",
                "hipdnn_backend.h",
                r"hipdnnDestroy\(hipdnnHandle_t handle\) -> removed \(no release ref\)$",
            )
        ],
        headers={"Release ref": "none"},
    ),
    case(
        "heuristic-literal-mismatch",
        head=merge(
            vers(plugin_sdk="1.2.0"), {PS_HEUR_VER: heur_hdr("0.1.0", literal="0.2.0")}
        ),
        components={"heuristic_api": C("0.1.0", "0.1.0", "0.1.0")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[
            (
                "heuristic_api",
                "heuristic-version-literal-mismatch",
                "heuristic_api_version.h",
                r"^literal 0\.2\.0 -> macros 0\.1\.0$",
            ),
            ("plugin_sdk", "macro-or-constant-changed", "heuristic_api_version.h"),
        ],
    ),
    # base != tip rows.
    case(
        "head-equals-base-below-tip",
        common=vers(frontend="0.4.0"),
        tips=[(TAKE_FE_05, vers(frontend="0.5.0"))],
        head=fe_add("0.4.0"),
        components={"frontend": C("0.4.0", "0.5.0", "0.4.0", "minor")},
        signals={sig("frontend", "not-above-tip")},
        proofs=[
            ("frontend", "not-above-tip", "numbers"),
            ("frontend", "not-above-tip", "files", "Graph.hpp"),
        ],
    ),
    case(
        "head-above-tip-patch-of-tip",
        common=vers(frontend="0.4.0"),
        tips=[(TAKE_FE_05, vers(frontend="0.5.0"))],
        head=merge(vers(frontend="0.5.1"), fe_add("0.5.1")),
        components={"frontend": C("0.4.0", "0.5.0", "0.5.1", "minor")},
    ),
    case(
        "dependent-of-version-only-bump",
        common=merge(
            vers(test_sdk="0.4.0"),
            {
                TS_H: after(
                    "#pragma once\n",
                    "\n#include <hipdnn_data_sdk/utilities/Half.hpp>\n",
                )
            },
        ),
        tips=[("chore(hipdnn): take hipdnn_data_sdk 0.3.0", vers(data_sdk="0.3.0"))],
        head=vers(data_sdk="0.3.0"),
        components={
            "data_sdk": C("0.2.0", "0.3.0", "0.3.0", "none"),
            "test_sdk": C("0.4.0", "0.4.0", "0.4.0", "none"),
        },
        signals={
            sig("data_sdk", "not-above-tip"),
            sig("test_sdk", "dependent-not-bumped"),
        },
        proofs=[
            ("test_sdk", "dependent-not-bumped", "numbers"),
            (
                "test_sdk",
                "dependent-not-bumped",
                "evidence",
                "data_sdk (0.2.0 -> 0.3.0)",
            ),
        ],
    ),
    # A dependent bumped only to satisfy dependent-not-bumped, to the number the tip took.
    case(
        "dependent-only-bump-collides-with-tip",
        common=merge(
            vers(test_sdk="0.4.0"),
            {
                TS_H: after(
                    "#pragma once\n",
                    "\n#include <hipdnn_data_sdk/utilities/Half.hpp>\n",
                )
            },
        ),
        tips=[("chore(hipdnn): take hipdnn_test_sdk 0.5.0", vers(test_sdk="0.5.0"))],
        head=vers(data_sdk="0.3.0", test_sdk="0.5.0"),
        components={
            "data_sdk": C("0.2.0", "0.2.0", "0.3.0", "none"),
            "test_sdk": C("0.4.0", "0.5.0", "0.5.0", "none"),
        },
        signals={sig("test_sdk", "not-above-tip")},
    ),
    case(
        "patch-taken-between",
        common=vers(backend="0.4.0"),
        tips=[("chore(hipdnn): take hipdnn_backend 0.4.2", vers(backend="0.4.2"))],
        head=merge(vers(backend="0.4.1"), {BE_SRC: rep("return 0;", "return 1;")}),
        components={"backend": C("0.4.0", "0.4.2", "0.4.1", "patch")},
        signals={sig("backend", "not-above-tip")},
    ),
    # Taken patch numbers.
    case(
        "patch-taken",
        common=vers(backend="0.6.0"),
        tips=[("chore(hipdnn): take hipdnn_backend 0.6.1", vers(backend="0.6.1"))],
        head=merge(vers(backend="0.6.1"), {BE_SRC: rep("return 0;", "return 1;")}),
        components={"backend": C("0.6.0", "0.6.1", "0.6.1", "patch")},
        signals={sig("backend", "not-above-tip")},
        proofs=[
            ("backend", "not-above-tip", "numbers"),
            ("backend", "not-above-tip", "files", "Handle.cpp"),
            (
                "backend",
                "not-above-tip",
                "taken",
                "chore(hipdnn): take hipdnn_backend 0.6.1",
            ),
        ],
    ),
    case(
        "patch-above-tip",
        common=vers(backend="0.6.0"),
        tips=[("docs(hipdnn): note", {"README.md": "rocm-libraries notes\n"})],
        head=merge(vers(backend="0.6.1"), {BE_SRC: rep("return 0;", "return 1;")}),
        components={"backend": C("0.6.0", "0.6.0", "0.6.1", "patch")},
    ),
    case(
        "no-patch-bump",
        common=vers(backend="0.6.0"),
        tips=[("chore(hipdnn): take hipdnn_backend 0.6.2", vers(backend="0.6.2"))],
        head={BE_SRC: rep("return 0;", "return 1;")},
        components={"backend": C("0.6.0", "0.6.2", "0.6.0", "patch")},
        signals={sig("backend", "behavior-no-patch")},
        proofs=[
            ("backend", "behavior-no-patch", "numbers"),
            ("backend", "behavior-no-patch", "files", "Handle.cpp"),
        ],
    ),
    # drift.txt conflicts: DRIFT owns a conflicted version.json.
    *[
        case(
            cid,
            common=vers(backend="0.4.0"),
            tips=[("chore(hipdnn): take hipdnn_backend 0.5.0", vers(backend="0.5.0"))],
            head=merge(vers(backend="0.4.1"), {BE_SRC: rep("return 0;", "return 1;")}),
            round=dict(target=target, conflicts=conflicts),
            components={"backend": C("0.4.0", "0.5.0", "0.4.1", "patch")},
            signals=signals,
            handoffs=handoffs,
        )
        for cid, target, conflicts, signals, handoffs in (
            (
                "conflicted-version-json",
                "develop",
                (version_path("backend"),),
                (),
                {("backend", "0.4.0", "0.5.0", "0.4.1")},
            ),
            (
                "conflicted-version-json-release-target",
                "release/therock-11.0",
                (version_path("backend"),),
                (),
                {("backend", "0.4.0", "0.5.0", "0.4.1")},
            ),
            (
                "conflict-in-header-only",
                "develop",
                (BE_H,),
                {sig("backend", "not-above-tip")},
                (),
            ),
            (
                "conflict-in-other-version-json",
                "develop",
                (version_path("frontend"),),
                {sig("backend", "not-above-tip")},
                (),
            ),
        )
    ],
    case(
        "absent-at-tip",
        tips=[
            (
                "chore(hipdnn): drop test_sdk version file",
                {version_path("test_sdk"): None},
            )
        ],
        head=ts_add(
            "// Introduced in hipdnn_test_sdk 0.3.0\nint resetTestHandle(int handle);\n"
        ),
        components={"test_sdk": C("0.3.0", "absent", "0.3.0", "minor")},
    ),
    case(
        "absent-at-release",
        release={version_path("test_sdk"): None},
        head={TS_H: rep("int destroyTestHandle(int handle);\n", "")},
        components={"test_sdk": C("0.3.0", "0.3.0", "0.3.0", "none", release="absent")},
    ),
    case(
        "unlisted-component",
        head={
            f"{HD}/newcomp/version.json": json.dumps(
                {"hipdnn_newcomp_version": "0.1.0"}, indent=4
            )
            + "\n",
            f"{SAMPLE}/version.json": json.dumps(
                {"example_engine_plugin_version": "0.2.0"}, indent=4
            )
            + "\n",
        },
        components={"backend": BE_DEFAULT},
        unknowns={("newcomp", "0.1.0")},
        absent=("example_engine_plugin", "samples"),
    ),
    case(
        "installed-header-template",
        head=merge(
            vers(data_sdk="0.3.0"),
            {DS_CACHE: rep("@HIPDNN_CACHE_ROOT@", "@HIPDNN_KERNEL_CACHE_ROOT@")},
        ),
        components={"data_sdk": C("0.2.0", "0.2.0", "0.3.0", "!none", surface="1")},
        judges=[("data_sdk", "macro-or-constant-changed", "CacheRootDefaults.h.in")],
    ),
    case(
        "root-version-template",
        head={DS_VER_IN: rep("@VERSION@", "@PROJECT_VERSION@")},
        components={"data_sdk": D("data_sdk", "none", surface="0")},
    ),
    # private/protected members and friends: removals and changes.
    case(
        "private-member-and-method-removed",
        head=merge(
            {FE_GRAPH: rep("    int effectiveDataType() const { return 1; }\n", "")},
            {FE_GRAPH: rep("    int _id = 0;\n", "")},
        ),
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "protected-method-removed",
        head={FE_GRAPH: rep("    int hookPoint();\n", "")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "private-signature-changed",
        head={
            FE_GRAPH: rep(
                "validateSinkToken(int token)", "validateSinkToken(long token)"
            )
        },
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "unlabelled-class-member-removed",
        head={FE_GRAPH: rep("    int stepImpl();\n", "")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "public-method-removed",
        head=merge(vers(frontend="0.7.0"), {FE_GRAPH: rep(BUILD, "")}),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking")},
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "int build(int handle)"),
        ],
    ),
    case(
        "struct-member-removed",
        head=merge(
            vers(frontend="0.7.0"), {FE_GRAPH: rep("    bool verbose = false;\n", "")}
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking")},
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "bool verbose"),
        ],
    ),
    case(
        "private-body-changed",
        head={
            FE_GRAPH: rep(
                "effectiveDataType() const { return 1; }",
                "effectiveDataType() const { return 2; }",
            )
        },
        components={"frontend": D("frontend", "patch")},
        signals={sig("frontend", "behavior-no-patch")},
    ),
    case(
        "hidden-friend-removed",
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: rep(
                    "    friend bool operator==(const Graph& a, const Graph& b) { return a._id == b._id; }\n",
                    "",
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking")},
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "operator==(const Graph& a"),
        ],
    ),
    case(
        "private-data-member-retyped",
        head={FE_GRAPH: rep("    int _id = 0;\n", "    long _id = 1;\n")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "friend-struct-removed",
        head={FE_GRAPH: rep("    friend struct GraphAccess;\n", "")},
        components={"frontend": D("frontend", "none")},
    ),
    # private/protected members and friends: additions (no Introduced-in comment).
    case(
        "private-helper-added",
        head={FE_GRAPH: after("private:\n", "    int helperCount() const;\n")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "private-data-member-added",
        head={FE_GRAPH: after("private:\n", "    int _extra = 0;\n")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "protected-method-added",
        head={FE_GRAPH: after("protected:\n", "    int protectedHook();\n")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "friend-struct-added",
        head={
            FE_GRAPH: after(
                "    friend struct GraphAccess;\n",
                "    friend struct GraphInspector;\n",
            )
        },
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "hidden-friend-added",
        head={
            FE_GRAPH: after(
                GRAPH_ANCHOR,
                "    friend std::ostream& operator<<(std::ostream& os, const Graph& g) { return os << g._id; }\n",
            )
        },
        components={"frontend": D("frontend", "minor")},
        signals={
            sig("frontend", "not-above-tip"),
            sig("frontend", "missing-introduced-in"),
        },
    ),
    case(
        "friend-in-detail-class",
        head={
            FE_UTIL: after(
                "} // namespace hipdnn_frontend\n",
                "\nnamespace hipdnn_frontend::detail\n{\nstruct Access\n{\n"
                "    friend int peek(const Access& a) { return 0; }\n};\n"
                "} // namespace hipdnn_frontend::detail\n",
            )
        },
        components={"frontend": D("frontend", "patch")},
        signals={sig("frontend", "behavior-no-patch")},
    ),
    case(
        "public-helper-added",
        head={FE_GRAPH: after(GRAPH_ANCHOR, "    int helperCount() const;\n")},
        components={"frontend": D("frontend", "minor")},
        signals={
            sig("frontend", "not-above-tip"),
            sig("frontend", "missing-introduced-in"),
        },
    ),
    # static_assert is not a declaration: removing or adding one is a public-header body
    # change (patch), never a break, an addition or a missing Introduced-in comment.
    case(
        "static-assert-removed",
        common={
            DS_HALF: before("} // namespace hipdnn_data_sdk::utilities", HALF_ASSERT)
        },
        head={DS_HALF: rep(HALF_ASSERT, "")},
        components={"data_sdk": D("data_sdk", "patch")},
        signals={sig("data_sdk", "behavior-no-patch")},
    ),
    case(
        "static-assert-added-in-class",
        head={
            FE_GRAPH: after(
                GRAPH_ANCHOR, '    static_assert(sizeof(int) == 4, "int is 32 bits");\n'
            )
        },
        components={"frontend": D("frontend", "patch")},
        signals={sig("frontend", "behavior-no-patch")},
    ),
    # A public struct nested in a private region is still in the skipped region: removing
    # its released member is ignored, like any private member removal.
    case(
        "private-nested-type-member-removed",
        common={
            FE_GRAPH: after(
                "private:\n",
                "    struct Inner\n    {\n        int field;\n        int other;\n    };\n",
            )
        },
        head={FE_GRAPH: rep("        int field;\n", "")},
        components={"frontend": D("frontend", "none")},
    ),
    # C struct fields are identified by their struct: a released field of the same name in
    # another struct does not make an unreleased one released.
    case(
        "c-field-identity-per-struct",
        common={
            BE_H: before(
                BACKEND_END,
                "\ntypedef struct hipdnnStreamInfo\n{\n    void* context;\n} hipdnnStreamInfo_t;\n",
            )
        },
        base={
            BE_H: before(
                BACKEND_END,
                "\n// Introduced in hipdnn_backend 0.5.0\ntypedef struct hipdnnEventInfo\n{\n"
                "    void* context;\n    int flags;\n} hipdnnEventInfo_t;\n",
            )
        },
        head={BE_H: rep("    void* context;\n    int flags;\n", "    int flags;\n")},
        components={"backend": D("backend", "none")},
    ),
    # Function-pointer fields of a released plugin-API C struct are declarations: an added
    # one is an addition, a removed one a break; neither is an entry point.
    case(
        "c-function-pointer-field-added",
        common={PS_HEUR_API: before(API_END, CALLBACKS)},
        head={
            PS_HEUR_API: after(
                GET_LIMIT,
                "    // Introduced in hipdnn_plugin_sdk 1.1.0\n    int (*new_cb)(void*);\n",
            )
        },
        components={
            "plugin_sdk": D("plugin_sdk", "minor", surface="1"),
            "heuristic_api": D("heuristic_api", "none"),
        },
        signals={sig("plugin_sdk", "not-above-tip")},
        proofs=[
            ("plugin_sdk", "not-above-tip", "numbers"),
            ("plugin_sdk", "not-above-tip", "files", "HeuristicsPluginApi.h"),
            ("plugin_sdk", "not-above-tip", "taken", "root"),
        ],
    ),
    case(
        "c-function-pointer-field-removed",
        common={PS_HEUR_API: before(API_END, CALLBACKS)},
        head={PS_HEUR_API: rep(GET_LIMIT, "")},
        components={
            "plugin_sdk": D("plugin_sdk", "breaking"),
            "heuristic_api": D("heuristic_api", "none"),
        },
        signals={
            sig("plugin_sdk", "break-no-major"),
            sig("plugin_sdk", "not-above-tip"),
        },
        proofs=[
            ("plugin_sdk", "break-no-major", "numbers"),
            ("plugin_sdk", "break-no-major", "release"),
            ("plugin_sdk", "break-no-major", "evidence", "get_limit"),
        ],
    ),
    # Several breaks in one component: one SIGNAL, one evidence line per break.
    case(
        "two-breaks-one-signal",
        head=merge(
            {
                BE_H: rep(
                    "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnDestroy(hipdnnHandle_t handle);\n"
                    "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetStream(hipdnnHandle_t handle, void* stream);\n",
                    "",
                )
            },
            vers(backend="0.6.0"),
        ),
        components={
            "backend": C("0.5.0", "0.5.0", "0.6.0", "breaking", release="0.5.0")
        },
        signals={sig("backend", "break-no-major")},
        proofs=[
            ("backend", "break-no-major", "release"),
            ("backend", "break-no-major", "numbers"),
            ("backend", "break-no-major", "evidence", "hipdnnDestroy"),
            ("backend", "break-no-major", "evidence", "hipdnnSetStream"),
        ],
    ),
    # Access labels do not govern friends: a hidden friend of a type nested in a private
    # region is still surface, so removing a released one is a break.
    case(
        "friend-in-private-nested-type",
        common={
            FE_GRAPH: after(
                "private:\n",
                "    struct In\n    {\n"
                "        friend bool operator==(const In&, const In&) { return true; }\n"
                "    };\n",
            )
        },
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: rep(
                    "        friend bool operator==(const In&, const In&) { return true; }\n",
                    "",
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking")},
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "operator==(const In&"),
        ],
    ),
    # `(*p)` in a lambda initializer is an expression, not a declarator: a changed body of
    # a released constant is a changed initializer, never a removal.
    case(
        "initializer-paren-star-not-a-name",
        common={
            FE_UTIL: after(
                "constexpr int K_MAX_DIMS = 8;\n",
                "inline const auto getter = [](int* p) { return (*p); };\n",
            )
        },
        head={FE_UTIL: rep("return (*p); }", "return (*p) + 0; }")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "macro-or-constant-changed", "Utilities.hpp")],
    ),
    # A released plugin-API declaration re-signed without a major API bump: the changed
    # signature is named in the evidence as a required entry point.
    case(
        "required-entry-point-changed-signature-no-major",
        head=merge(
            {
                PS_ENGINE_API: rep(
                    "CreateHandle(void** handle);",
                    "CreateHandle(void** handle, int flags);",
                )
            },
            vers(plugin_sdk="2.0.0"),
        ),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "breaking"),
            "plugin_sdk": C("1.1.0", "1.1.0", "2.0.0", "breaking"),
        },
        signals={
            sig("engine_api", "required-entry-point-no-major"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "required-entry-point-no-major",
                "evidence",
                Line(
                    "required entry points hipdnnEnginePluginCreateHandle with API 1.6.0 -> 1.6.0"
                ),
            ),
            ("plugin_sdk", "plugin-sdk-bump-filter-tests", "numbers"),
        ],
    ),
    # A name newly declared in a plugin-API header that no loader resolves.
    case(
        "entry-point-unresolved",
        head=merge(
            {
                PS_ENGINE_API: before(
                    API_END,
                    "\n// Introduced in hipdnn_plugin_sdk 1.2.0\n"
                    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                    "    hipdnnEnginePluginProbe(void* handle);\n",
                )
            },
            vers(plugin_sdk="1.2.0"),
        ),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "none"),
            "plugin_sdk": C("1.1.0", "1.1.0", "1.2.0", "minor"),
        },
        # The unresolved name is an unbumped change: no collision, no signal of its own.
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[
            (
                "engine_api",
                "entry-point-unresolved",
                "EnginePluginApi.h",
                r"^hipdnnEnginePluginProbe declared -> no loader resolves it$",
            )
        ],
    ),
    # A name newly declared in PluginApi.h that no loader of a row resolves is unresolved
    # for that row, reported against PluginApi.h.
    case(
        "plugin-api-entry-point-unresolved",
        head=merge(
            {
                PS_API: before(
                    API_END,
                    "\n// Introduced in hipdnn_plugin_sdk 1.2.0\n"
                    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                    "    hipdnnPluginProbe(void* handle);\n",
                )
            },
            vers(plugin_sdk="1.2.0"),
        ),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "none"),
            "heuristic_api": C("0.1.0", "0.1.0", "0.1.0", "none"),
            "plugin_sdk": C("1.1.0", "1.1.0", "1.2.0", "minor"),
        },
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[
            (
                comp,
                "entry-point-unresolved",
                "/PluginApi.h",
                r"^hipdnnPluginProbe declared -> no loader resolves it$",
            )
            for comp in ("engine_api", "heuristic_api")
        ],
    ),
    # A required entry point of PluginApi.h resolved only in PluginCore.cpp reaches the
    # engine row, whose loaders are PluginCore.cpp and EnginePlugin.cpp.
    # HeuristicPlugin.cpp is the heuristic row's only loader, so the name is unresolved
    # there.
    # catches: the heuristic row reading PluginCore.cpp, which credits it with a
    # required entry point (breaking, required-entry-point-no-major) its loader never
    # resolves.
    case(
        "plugin-api-required-entry-point-no-major",
        head=merge(
            {
                PS_API: before(
                    API_END,
                    "\n// Introduced in hipdnn_plugin_sdk 1.2.0\n"
                    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                    "    hipdnnPluginGetLastErrorString(const char** message);\n",
                ),
                BE_CORE: after(
                    CORE_TAIL,
                    '    _funcGetLastErrorString = _lib.getSymbol<decltype(_funcGetLastErrorString)>("hipdnnPluginGetLastErrorString");\n',
                ),
            },
            vers(plugin_sdk="1.2.0", backend="0.5.1"),
        ),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "breaking"),
            "heuristic_api": C("0.1.0", "0.1.0", "0.1.0", "none"),
            "plugin_sdk": C("1.1.0", "1.1.0", "1.2.0", "minor"),
        },
        signals={
            sig("engine_api", "required-entry-point-no-major"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "required-entry-point-no-major",
                "evidence",
                Line(
                    "required entry points hipdnnPluginGetLastErrorString with API 1.6.0 -> 1.6.0"
                ),
            ),
            ("plugin_sdk", "plugin-sdk-bump-filter-tests", "numbers"),
        ],
        judges=[
            (
                "heuristic_api",
                "entry-point-unresolved",
                "/PluginApi.h",
                r"^hipdnnPluginGetLastErrorString declared -> no loader resolves it$",
            )
        ],
    ),
    # Another PR took a higher API number first: head sits between base and tip with a
    # different floor set.
    case(
        "api-collision-head-below-tip",
        tips=[
            (
                "feat(hipdnn): engine API 1.8.0 for feature A",
                merge(vers(engine_api="1.8.0"), floor("K_FEATURE_A_MIN_API_VERSION")),
            )
        ],
        head=merge(
            vers(engine_api="1.7.0", plugin_sdk="1.2.0"),
            floor("K_FEATURE_B_MIN_API_VERSION", comment="1.2.0"),
        ),
        components={"engine_api": C("1.6.0", "1.8.0", "1.7.0", "minor")},
        signals={
            sig("engine_api", "api-version-collision"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "api-version-collision",
                "evidence",
                Line(
                    "head 1.7.0 not above tip 1.8.0 with different sets: K_FEATURE_A_MIN_API_VERSION, K_FEATURE_B_MIN_API_VERSION"
                ),
            ),
            ("plugin_sdk", "plugin-sdk-bump-filter-tests", "numbers"),
        ],
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    # Head at the base number and the tip at the base number: an unbumped optional entry
    # point is the no-minor signal's, not a collision.
    case(
        "optional-entry-point-unbumped-no-collision",
        head=optional_entry_point(),
        components={"engine_api": C("1.6.0", "1.6.0", "1.6.0", "minor")},
        signals={
            sig("engine_api", "optional-entry-point-no-minor"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "optional-entry-point-no-minor",
                "evidence",
                Line(
                    "optional entry points hipdnnEnginePluginGetHints with API 1.6.0 -> 1.6.0"
                ),
            ),
            ("plugin_sdk", "plugin-sdk-bump-filter-tests", "numbers"),
        ],
    ),
    # A required -> optional relaxation at an unchanged API number raises no signal.
    case(
        "required-to-optional-unbumped-no-collision",
        head=merge(
            {
                BE_ENGINE: rep(
                    "    _funcCreateHandle = _lib.getSymbol<decltype(_funcCreateHandle)>(funcNameCreateHandle);\n",
                    "    tryAssignSymbol(_funcCreateHandle, funcNameCreateHandle);\n",
                )
            },
            vers(backend="0.5.1"),
        ),
        components={"engine_api": C("1.6.0", "1.6.0", "1.6.0", "none")},
    ),
    # A floor constant added without an API bump is an addition at patch level.
    case(
        "floor-only-addition-no-minor",
        head=merge(
            floor("K_FEATURE_C_MIN_API_VERSION", comment="1.2.0"),
            vers(plugin_sdk="1.2.0"),
        ),
        components={"engine_api": C("1.6.0", "1.6.0", "1.6.0", "minor")},
        signals={
            sig("engine_api", "optional-entry-point-no-minor"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "optional-entry-point-no-minor",
                "evidence",
                Line(
                    "optional entry points K_FEATURE_C_MIN_API_VERSION with API 1.6.0 -> 1.6.0"
                ),
            ),
            ("plugin_sdk", "plugin-sdk-bump-filter-tests", "numbers"),
        ],
    ),
    # A released entry point declared at base and absent at head is a break: the API major
    # did not rise.
    case(
        "removed-entry-point-no-major",
        common=GET_HINTS_ENTRY,
        head=merge(
            {
                PS_ENGINE_API: rep(GET_HINTS_DECL, ""),
                BE_ENGINE: rep(GET_HINTS_LOAD, ""),
            },
            vers(plugin_sdk="2.0.0", backend="0.5.1"),
        ),
        components={"engine_api": C("1.6.0", "1.6.0", "1.6.0", "breaking")},
        signals={
            sig("engine_api", "required-entry-point-no-major"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "required-entry-point-no-major",
                "evidence",
                Line(
                    "removed entry points hipdnnEnginePluginGetHints with API 1.6.0 -> 1.6.0"
                ),
            ),
        ],
    ),
    # An entry point added after the release ref and removed again at head was never
    # shipped: no signal and no break.
    case(
        "removed-unreleased-entry-point-no-signal",
        base=GET_HINTS_ENTRY,
        head=merge(
            {
                PS_ENGINE_API: rep(GET_HINTS_DECL, ""),
                BE_ENGINE: rep(GET_HINTS_LOAD, ""),
            },
            vers(backend="0.5.1"),
        ),
        components={"engine_api": C("1.6.0", "1.6.0", "1.6.0", "none")},
    ),
    # Without a release ref every removal counts.
    case(
        "removed-entry-point-no-release-ref-no-major",
        base=GET_HINTS_ENTRY,
        head=merge(
            {
                PS_ENGINE_API: rep(GET_HINTS_DECL, ""),
                BE_ENGINE: rep(GET_HINTS_LOAD, ""),
            },
            vers(backend="0.5.1"),
        ),
        flags=("--no-release",),
        components={"engine_api": C("1.6.0", "1.6.0", "1.6.0", "breaking")},
        signals={
            sig("engine_api", "required-entry-point-no-major"),
            sig("plugin_sdk", "not-above-tip"),
        },
        proofs=[
            (
                "engine_api",
                "required-entry-point-no-major",
                "evidence",
                Line(
                    "removed entry points hipdnnEnginePluginGetHints with API 1.6.0 -> 1.6.0"
                ),
            ),
        ],
        judges=[("plugin_sdk", "no-release-ref", "EnginePluginApi.h")],
        headers={"Release ref": "none"},
    ),
    # A removed released entry point under an API major bump raises no signal, and the row
    # stays breaking.
    case(
        "removed-entry-point-major-bump",
        common=GET_HINTS_ENTRY,
        head=merge(
            {
                PS_ENGINE_API: rep(GET_HINTS_DECL, ""),
                BE_ENGINE: rep(GET_HINTS_LOAD, ""),
            },
            vers(plugin_sdk="2.0.0", backend="0.5.1", engine_api="2.0.0"),
        ),
        components={"engine_api": C("1.6.0", "1.6.0", "2.0.0", "breaking")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    # A released PluginApi.h name removed at head reaches both API rows.
    case(
        "plugin-api-removed-entry-point-no-major",
        common=LAST_ERROR_ENTRY,
        head=merge(
            {
                PS_API: rep(LAST_ERROR_DECL, ""),
                BE_CORE: rep(LAST_ERROR_CORE_LOAD, ""),
                BE_HEUR: rep(LAST_ERROR_HEUR_LOAD, ""),
            },
            vers(plugin_sdk="2.0.0", backend="0.5.1"),
        ),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "breaking"),
            "heuristic_api": C("0.1.0", "0.1.0", "0.1.0", "breaking"),
        },
        signals={
            sig("engine_api", "required-entry-point-no-major"),
            sig("heuristic_api", "required-entry-point-no-major"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "required-entry-point-no-major",
                "evidence",
                Line(
                    "removed entry points hipdnnPluginGetLastErrorString with API 1.6.0 -> 1.6.0"
                ),
            ),
            (
                "heuristic_api",
                "required-entry-point-no-major",
                "evidence",
                Line(
                    "removed entry points hipdnnPluginGetLastErrorString with API 0.1.0 -> 0.1.0"
                ),
            ),
        ],
    ),
    # Of the engine row's loaders, EnginePlugin.cpp wins over PluginCore.cpp on a name
    # both resolve: the engine row loads the shared name optionally. The heuristic row
    # does not read PluginCore.cpp, and HeuristicPlugin.cpp has no loader line for the
    # name, so it is unresolved there.
    # catches: PluginCore.cpp merged after the row's own loader (the engine row reports
    # a required entry point), and the heuristic row reading PluginCore.cpp's required
    # load.
    case(
        "plugin-api-row-loader-wins-over-core",
        head=merge(
            {
                PS_API: before(API_END, LAST_ERROR_DECL),
                BE_CORE: after(CORE_TAIL, LAST_ERROR_CORE_LOAD),
                BE_ENGINE: before(
                    "}\n" + ENGINE_TAIL,
                    '    tryAssignSymbol(_funcGetLastErrorString, "hipdnnPluginGetLastErrorString");\n',
                ),
            },
            vers(plugin_sdk="1.2.0", backend="0.5.1"),
        ),
        components={
            "engine_api": C("1.6.0", "1.6.0", "1.6.0", "minor"),
            "heuristic_api": C("0.1.0", "0.1.0", "0.1.0", "none"),
            "plugin_sdk": C("1.1.0", "1.1.0", "1.2.0", "minor"),
        },
        signals={
            sig("engine_api", "optional-entry-point-no-minor"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "engine_api",
                "optional-entry-point-no-minor",
                "evidence",
                Line(
                    "optional entry points hipdnnPluginGetLastErrorString with API 1.6.0 -> 1.6.0"
                ),
            ),
            ("plugin_sdk", "plugin-sdk-bump-filter-tests", "numbers"),
        ],
        judges=[
            (
                "heuristic_api",
                "entry-point-unresolved",
                "/PluginApi.h",
                r"^hipdnnPluginGetLastErrorString declared -> no loader resolves it$",
            )
        ],
    ),
    # A load dropped from HeuristicPlugin.cpp is not masked by PluginCore.cpp's load of
    # the same name. A released declaration that becomes unresolved raises no signal or
    # judge of its own (the row stays `none`); its observable is the heuristic row's
    # entry set, which differs from the tip's here and so collides at the tip's API
    # number.
    # catches: the heuristic row reading PluginCore.cpp, where the name stays required,
    # the head set equals the base set and no collision is reported.
    case(
        "heuristic-api-dropped-load-not-masked-by-core",
        common=LAST_ERROR_ENTRY,
        tips=[
            (
                "feat(hipdnn): heuristic API 0.2.0",
                vers(heuristic_api="0.2.0", plugin_sdk="1.2.0"),
            )
        ],
        head=merge(
            {BE_HEUR: rep(LAST_ERROR_HEUR_LOAD, "")},
            vers(heuristic_api="0.2.0", plugin_sdk="1.3.0", backend="0.5.1"),
        ),
        components={
            "engine_api": D("engine_api", "none"),
            "heuristic_api": C("0.1.0", "0.2.0", "0.2.0", "none"),
        },
        signals={
            sig("heuristic_api", "api-version-collision"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "heuristic_api",
                "api-version-collision",
                "evidence",
                Line(
                    "head 0.2.0 not above tip 0.2.0 with different sets: hipdnnPluginGetLastErrorString, hipdnnPluginGetLastErrorString"
                ),
            ),
        ],
        judges=[("plugin_sdk", "macro-or-constant-changed", "heuristic_api_version.h")],
    ),
    # A version-only API bump above base and at or below the tip, with sets equal to base:
    # the tip added a floor this PR does not have, and the PR changed no set, so no
    # collision.
    case(
        "api-bump-equal-to-base-sets-no-collision",
        tips=[
            (
                "feat(hipdnn): engine API 1.7.0 for feature A",
                merge(vers(engine_api="1.7.0"), floor("K_FEATURE_A_MIN_API_VERSION")),
            )
        ],
        head=vers(engine_api="1.7.0", plugin_sdk="1.2.0"),
        components={"engine_api": C("1.6.0", "1.7.0", "1.7.0", "none")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    # The collision signal fires for the heuristic row too.
    case(
        "heuristic-api-collision",
        tips=[
            (
                "feat(hipdnn): heuristic API 0.2.0 for feature A",
                merge(
                    vers(heuristic_api="0.2.0", plugin_sdk="1.2.0", backend="0.5.1"),
                    heuristic_entry_point("hipdnnHeuristicPluginFeatureA"),
                ),
            )
        ],
        head=merge(
            vers(heuristic_api="0.2.0", plugin_sdk="1.3.0", backend="0.5.2"),
            heuristic_entry_point("hipdnnHeuristicPluginFeatureB", "1.3.0"),
        ),
        components={"heuristic_api": C("0.1.0", "0.2.0", "0.2.0", "minor")},
        signals={
            sig("heuristic_api", "api-version-collision"),
            sig("plugin_sdk", "plugin-sdk-bump-filter-tests"),
        },
        proofs=[
            (
                "heuristic_api",
                "api-version-collision",
                "evidence",
                Line(
                    "head 0.2.0 not above tip 0.2.0 with different sets: hipdnnHeuristicPluginFeatureA, hipdnnHeuristicPluginFeatureB"
                ),
            ),
        ],
        judges=[("plugin_sdk", "macro-or-constant-changed", "heuristic_api_version.h")],
    ),
    # Every include mapping of the dependency edges: a public header of the dependent
    # includes the bumped component; the dependent stays at its base number.
    *[
        case(
            cid,
            common=merge(include_in(path, target), extra),
            head=vers(**{dep: new}),
            components={
                dep: C(DEFAULT[dep], DEFAULT[dep], new, "none"),
                dependent: D(dependent, "none"),
            },
            signals={sig(dependent, "dependent-not-bumped")}
            | (
                {sig("plugin_sdk", "plugin-sdk-bump-filter-tests")}
                if dep == "plugin_sdk"
                else set()
            ),
            proofs=[
                (dependent, "dependent-not-bumped", "numbers"),
                (
                    dependent,
                    "dependent-not-bumped",
                    "evidence",
                    f"{dep} ({DEFAULT[dep]} -> {new})",
                ),
            ],
        )
        for cid, dependent, path, target, dep, new, extra in (
            (
                "dependent-includes-flatbuffers-sdk",
                "plugin_sdk",
                PS_UTILS,
                "hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp",
                "flatbuffers_sdk",
                "0.3.0",
                None,
            ),
            (
                "dependent-includes-plugin-sdk",
                "test_sdk",
                TS_H,
                "hipdnn_plugin_sdk/PluginUtils.hpp",
                "plugin_sdk",
                "1.2.0",
                None,
            ),
            (
                "dependent-includes-frontend",
                "test_sdk",
                TS_H,
                "hipdnn_frontend/Graph.hpp",
                "frontend",
                "0.7.0",
                None,
            ),
            (
                "dependent-includes-frontend-umbrella",
                "test_sdk",
                TS_H,
                "hipdnn_frontend.hpp",
                "frontend",
                "0.7.0",
                None,
            ),
            (
                "dependent-includes-compatibility",
                "test_sdk",
                TS_H,
                "hipdnn_compatibility/Compat.h",
                "frontend",
                "0.7.0",
                None,
            ),
            (
                "dependent-includes-backend-header",
                "frontend",
                FE_GRAPH,
                "hipdnn_backend.h",
                "backend",
                "0.6.0",
                None,
            ),
            # Backend headers are matched by the basenames of the tree's backend public
            # headers, not by a fixed name.
            (
                "dependent-includes-backend-header-by-basename",
                "frontend",
                FE_UTIL,
                "hipdnn_graph_api.h",
                "backend",
                "0.6.0",
                {
                    BE_GRAPH_API: "#pragma once\n\n"
                    "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGraphProbe(int x);\n"
                },
            ),
        )
    ],
    # A using-declaration declares its name in the enclosing scope.
    case(
        "using-declaration-removed-released",
        common={FE_UTIL: after(ALIGN, USING_HALF)},
        head=merge(vers(frontend="0.7.0"), {FE_UTIL: rep(USING_HALF, "")}),
        components={
            "frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking", release="0.6.0")
        },
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "Half"),
        ],
    ),
    case(
        "using-declaration-added",
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_UTIL: after(
                    ALIGN, "// Introduced in hipdnn_frontend 0.7.0\n" + USING_HALF
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor", surface="1")},
    ),
    case(
        "using-declaration-added-without-introduced-in",
        head=merge(vers(frontend="0.7.0"), {FE_UTIL: after(ALIGN, USING_HALF)}),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor")},
        signals={sig("frontend", "missing-introduced-in")},
        proofs=[("frontend", "missing-introduced-in", "files", "Utilities.hpp")],
    ),
    case(
        "using-declaration-retargeted",
        common={FE_UTIL: after(ALIGN, USING_HALF)},
        head={FE_UTIL: rep(USING_HALF, "using hipdnn_flatbuffers_sdk::Half;\n")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[
            (
                "frontend",
                "cxx-signature-changed",
                "Utilities.hpp",
                r"hipdnn_data_sdk::utilities::Half.* -> .*hipdnn_flatbuffers_sdk::Half",
            )
        ],
    ),
    case(
        "using-declaration-in-private-region-removed",
        common={FE_GRAPH: after("private:\n", "    using INode::kind;\n")},
        head={FE_GRAPH: rep("    using INode::kind;\n", "")},
        components={"frontend": D("frontend", "none")},
    ),
    case(
        "using-declaration-in-detail-namespace-removed",
        common={FE_UTIL: after(CLAMP, USING_HALF)},
        head={FE_UTIL: rep(USING_HALF, "")},
        components={"frontend": D("frontend", "patch")},
        signals={sig("frontend", "behavior-no-patch")},
        proofs=[
            ("frontend", "behavior-no-patch", "numbers"),
            ("frontend", "behavior-no-patch", "files", "Utilities.hpp"),
        ],
    ),
    # `using INode::INode;` in a class declares that class's constructors.
    case(
        "inheriting-constructor-replaced-by-explicit",
        common={FE_GRAPH: before("class Builder\n", INHERITING_NODE)},
        head={FE_GRAPH: rep(USING_INODE, "    explicit Node(int x);\n")},
        components={"frontend": D("frontend", "needs-judgement")},
        signals={sig("frontend", "not-above-tip")},
        judges=[("frontend", "cxx-signature-changed", "Graph.hpp")],
    ),
    case(
        "inheriting-constructor-removed-released",
        common={FE_GRAPH: before("class Builder\n", INHERITING_NODE)},
        head=merge(vers(frontend="0.7.0"), {FE_GRAPH: rep(USING_INODE, "")}),
        components={
            "frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking", release="0.6.0")
        },
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "using INode::INode"),
        ],
    ),
    # Plugin API numbers that go down, compared as the package numbers are.
    case(
        "engine-api-version-decrease",
        head=vers(engine_api="1.5.0"),
        components={"engine_api": C("1.6.0", "1.6.0", "1.5.0")},
        signals={
            sig("engine_api", "version-decrease"),
            sig("plugin_sdk", "not-above-tip"),
        },
        proofs=[("engine_api", "version-decrease", "numbers")],
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    case(
        "heuristic-api-version-decrease",
        head=vers(heuristic_api="0.0.1"),
        components={"heuristic_api": C("0.1.0", "0.1.0", "0.0.1")},
        signals={
            sig("heuristic_api", "version-decrease"),
            sig("plugin_sdk", "not-above-tip"),
        },
        proofs=[("heuristic_api", "version-decrease", "numbers")],
        judges=[("plugin_sdk", "macro-or-constant-changed", "heuristic_api_version.h")],
    ),
    # Introduced-in comments that name a plugin API compare with that API's number.
    case(
        "engine-plugin-api-introduced-in-matches",
        head=merge(
            optional_entry_point("Introduced in engine plugin API 1.7.0 and optional"),
            vers(engine_api="1.7.0"),
        ),
        components={"engine_api": C("1.6.0", "1.6.0", "1.7.0", "minor")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h")],
    ),
    case(
        "engine-api-introduced-in-mismatch",
        head=merge(
            optional_entry_point("Introduced in engine API 1.8.0"),
            vers(engine_api="1.7.0"),
        ),
        components={"engine_api": C("1.6.0", "1.6.0", "1.7.0", "minor")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[
            ("plugin_sdk", "macro-or-constant-changed", "engine_api_version.h"),
            (
                "engine_api",
                "introduced-in-version-mismatch",
                "EnginePluginApi.h",
                r"^1\.8\.0 vs head=1\.7\.0$",
            ),
        ],
    ),
    case(
        "heuristic-plugin-api-introduced-in-mismatch",
        head=merge(
            {
                PS_HEUR_API: before(
                    API_END,
                    "\n// Introduced in heuristic plugin API 0.3.0\n"
                    "HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t\n"
                    "    hipdnnHeuristicPluginSetHints(int hints);\n",
                ),
                BE_HEUR: after(
                    HEUR_TAIL,
                    '    tryAssignSymbol(_funcs.setHints, "hipdnnHeuristicPluginSetHints");\n',
                ),
            },
            vers(plugin_sdk="1.2.0", backend="0.5.1", heuristic_api="0.2.0"),
        ),
        components={"heuristic_api": C("0.1.0", "0.1.0", "0.2.0", "minor")},
        signals={sig("plugin_sdk", "plugin-sdk-bump-filter-tests")},
        judges=[
            ("plugin_sdk", "macro-or-constant-changed", "heuristic_api_version.h"),
            (
                "heuristic_api",
                "introduced-in-version-mismatch",
                "HeuristicsPluginApi.h",
                r"^0\.3\.0 vs head=0\.2\.0$",
            ),
        ],
    ),
    # A body change in the out-of-class definition of a declared member.
    case(
        "out-of-class-definition-body-changed",
        common={
            FE_GRAPH: before(
                "} // namespace hipdnn_frontend\n", "\n" + OUT_OF_CLASS_BUILD
            )
        },
        head={FE_GRAPH: rep("{ return handle; }", "{ return handle + 1; }")},
        components={"frontend": D("frontend", "patch")},
        signals={sig("frontend", "behavior-no-patch")},
        proofs=[
            ("frontend", "behavior-no-patch", "numbers"),
            ("frontend", "behavior-no-patch", "files", "Graph.hpp"),
        ],
    ),
    # Parameter names are ignored, including the name in a function-pointer declarator.
    case(
        "c-function-pointer-parameter-renamed",
        common={
            BE_H: before(
                BACKEND_END,
                "\nHIPDNN_BACKEND_EXPORT hipdnnStatus_t "
                "hipdnnSetCallback(hipdnnHandle_t handle, void (*cb)(int));\n",
            )
        },
        head={BE_H: rep("(*cb)", "(*callback)")},
        components={"backend": D("backend", "none")},
    ),
    case(
        "cxx-function-pointer-parameter-renamed",
        common={
            FE_GRAPH: after(GRAPH_ANCHOR, "    int setCallback(void (*cb)(int));\n")
        },
        head={FE_GRAPH: rep("(*cb)", "(*callback)")},
        components={"frontend": D("frontend", "none")},
    ),
    # An unnamed `struct X` parameter keeps its tag name: retagging it changes the signature.
    case(
        "c-unnamed-struct-parameter-retagged",
        common=be_add(
            "0.5.0", "hipdnnSetConfig(hipdnnHandle_t handle, struct hipdnnConfigA)"
        ),
        head=merge(
            {BE_H: rep("struct hipdnnConfigA)", "struct hipdnnConfigB)")},
            vers(backend="0.6.0"),
        ),
        components={"backend": C("0.5.0", "0.5.0", "0.6.0", "breaking")},
        signals={sig("backend", "break-no-major")},
        proofs=[
            ("backend", "break-no-major", "numbers"),
            ("backend", "break-no-major", "release"),
            ("backend", "break-no-major", "evidence", "struct hipdnnConfigB"),
        ],
    ),
    # The same holds for an unnamed `enum X` / `union X` parameter.
    # catches: dropping `enum` or `union` from TYPE_PREFIX_WORDS, which strips the tag as a
    # parameter name and leaves both parameters keyed `enum` / `union`.
    *[
        case(
            f"c-unnamed-{tag}-parameter-retagged",
            common=be_add(
                "0.5.0", f"hipdnnSetConfig(hipdnnHandle_t handle, {tag} hipdnnConfigA)"
            ),
            head=merge(
                {BE_H: rep(f"{tag} hipdnnConfigA)", f"{tag} hipdnnConfigB)")},
                vers(backend="0.6.0"),
            ),
            components={"backend": C("0.5.0", "0.5.0", "0.6.0", "breaking")},
            signals={sig("backend", "break-no-major")},
            proofs=[
                ("backend", "break-no-major", "numbers"),
                ("backend", "break-no-major", "release"),
                ("backend", "break-no-major", "evidence", f"{tag} hipdnnConfigB"),
            ],
        )
        for tag in ("enum", "union")
    ],
    # A digit separator is not a character literal: the declaration after it is still read as
    # its own declaration, so the evidence names the removed function and not the constant.
    *[
        case(
            cid,
            common={
                FE_UTIL: after(
                    "constexpr int K_MAX_DIMS = 8;\n",
                    f"inline constexpr int K_LIMIT = {literal};\nint legacyLimit(int x);\n",
                )
            },
            head=merge(
                vers(frontend="0.7.0"), {FE_UTIL: rep("int legacyLimit(int x);\n", "")}
            ),
            components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking")},
            signals={sig("frontend", "break-no-major")},
            proofs=[
                ("frontend", "break-no-major", "numbers"),
                ("frontend", "break-no-major", "release"),
                ("frontend", "break-no-major", "evidence", "int legacyLimit(int x)"),
            ],
            absent=("K_LIMIT",),
        )
        for cid, literal in (
            ("digit-separator-decimal", "1'000"),
            ("digit-separator-hex", "0x1'ff"),
        )
    ],
    # A member with two array bounds is a declaration: adding one is an addition, removing a
    # released one a break.
    case(
        "struct-two-bound-array-member-added",
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: after(
                    "    bool verbose = false;\n",
                    "    // Introduced in hipdnn_frontend 0.7.0\n    int b[2][3];\n",
                )
            },
        ),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "minor", surface="1")},
    ),
    case(
        "struct-two-bound-array-member-removed",
        common={FE_GRAPH: after("    bool verbose = false;\n", "    int b[2][3];\n")},
        head=merge(vers(frontend="0.7.0"), {FE_GRAPH: rep("    int b[2][3];\n", "")}),
        components={"frontend": C("0.6.0", "0.6.0", "0.7.0", "breaking")},
        signals={sig("frontend", "break-no-major")},
        proofs=[
            ("frontend", "break-no-major", "numbers"),
            ("frontend", "break-no-major", "release"),
            ("frontend", "break-no-major", "evidence", "int b"),
        ],
    ),
    # A version file that is not valid JSON reads as absent; no comparison raises.
    case(
        "malformed-version-json-reads-absent",
        head={version_path("data_sdk"): "{not json\n"},
        components={"data_sdk": C("0.2.0", "0.2.0", "absent", "none")},
    ),
    # Surface and plumbing classes of single files.
    case(
        "plugin-sdk-inl-is-surface",
        head={
            f"{PS}/utilities/Ops.inl": "#pragma once\n\nnamespace hipdnn_plugin_sdk\n{\n"
            "// Introduced in hipdnn_plugin_sdk 1.1.0\n"
            "inline int opsProbe(int x) { return x; }\n} // namespace hipdnn_plugin_sdk\n"
        },
        components={"plugin_sdk": D("plugin_sdk", "minor", surface="1")},
        signals={sig("plugin_sdk", "not-above-tip")},
        proofs=[
            ("plugin_sdk", "not-above-tip", "numbers"),
            ("plugin_sdk", "not-above-tip", "files", "Ops.inl"),
            ("plugin_sdk", "not-above-tip", "taken", "root"),
        ],
    ),
    *[
        case(
            cid,
            head={f"{HD}/backend/{rel}": text},
            components={"backend": D("backend", "none", surface="0", src="0")},
        )
        for cid, rel, text in (
            ("cmake-presets-plumbing", "CMakePresets.json", '{\n    "version": 6\n}\n'),
            ("rc-in-plumbing", "src/hipdnn_backend.rc.in", "FILEVERSION @VERSION@\n"),
            (
                "cmake-dir-non-cmake-file-plumbing",
                "cmake/hipdnn_backend.pc.in",
                "Version: @VERSION@\n",
            ),
        )
    ],
    case(
        "provider-integration-tests-only",
        head={
            f"{PROVIDER_DIRS['miopen_provider']}/integration_tests/IntegrationTest.cpp": (
                "TEST(Integration, Run) {}\n"
            )
        },
        components={"backend": BE_DEFAULT},
    ),
]


def assert_report(rec, row, world):
    for name, want in row["components"].items():
        got = rec["components"].get(name)
        assert got, f"no COMPONENT row for {name}: {rec['lines']}"
        for key, value in want.items():
            if isinstance(value, str) and value.startswith("!"):
                assert (
                    got[key] != value[1:]
                ), f"{name} {key}={got[key]}, expected not {value[1:]}"
            else:
                assert got[key] == value, f"{name} {key}={got[key]}, expected {value}"
    for key, value in row["every_row"].items():
        for name in ORDER:
            assert rec["components"][name][key] == value, f"{name} {key}"
    assert len(rec["signals"]) == len(
        set(rec["signals"])
    ), "one SIGNAL per (component, id)"
    assert set(rec["signals"]) == row["signals"], "SIGNAL set"
    for proof in row["proofs"]:
        comp, sid, kind = proof[:3]
        found = [p[3] for p in rec["proofs"] if p[:3] == (comp, sid, kind)]
        assert found, f"missing PROOF {comp} {sid} {kind}: {rec['proofs']}"
        payload = found[0]
        if kind == "numbers":
            c = rec["components"][comp]
            assert payload == f"base={c['base']} tip={c['tip']} head={c['head']}"
        elif kind == "files":
            assert any(p.endswith(proof[3]) for p in payload.split(",")), payload
        elif kind == "taken":
            subject = proof[3]
            assert payload == f"{world.subject_sha(subject)[:12]} {subject}"
        elif kind == "release":
            assert payload == f"{world.release_ref} {world.release}"
    evidence = {}
    for proof in row["proofs"]:
        if proof[2] == "evidence":
            evidence.setdefault(proof[:2], []).append(proof[3])
    for (comp, sid), names in evidence.items():
        lines = [p[3] for p in rec["proofs"] if p[:3] == (comp, sid, "evidence")]
        assert len(lines) == len(names), f"{comp} {sid} evidence lines: {lines}"
        for name in names:
            hits = sum(evidence_matches(name, line) for line in lines)
            assert hits == 1, f"{name}: {lines}"
        for line in lines:
            hits = sum(evidence_matches(name, line) for name in names)
            assert hits == 1, f"{line}: {names}"
    listed = {}
    for proof in row["proofs"]:
        listed.setdefault(proof[:2], []).append(proof[2])
    for (comp, sid), kinds in listed.items():
        got = sorted(p[2] for p in rec["proofs"] if p[:2] == (comp, sid))
        assert got == sorted(kinds), f"PROOF kinds of {comp} {sid}: {got}"
    groups = {}
    for want in row["judges"]:
        groups.setdefault(tuple(want[:3]), []).append(want[3:])
    for (comp, jid, suffix), checks in groups.items():
        left = [
            j[3]
            for j in rec["judges"]
            if j[0] == comp and j[1] == jid and j[2].endswith(suffix)
        ]
        assert len(left) == len(
            checks
        ), f"expected {len(checks)} JUDGE {comp} {jid} *{suffix}: {rec['judges']}"
        for check in (c[0] for c in checks if c):
            hit = next(
                (
                    p
                    for p in left
                    if (check(p) if callable(check) else re.search(check, p))
                ),
                None,
            )
            assert hit is not None, f"no {comp} {jid} payload matches {check}: {left}"
            left.remove(hit)
    if row["judges_exact"]:
        extra = [
            j
            for j in rec["judges"]
            if not any(
                j[0] == w[0] and j[1] == w[1] and j[2].endswith(w[2])
                for w in row["judges"]
            )
        ]
        assert not extra, f"unexpected JUDGE records: {extra}"
    assert rec["humans"] == row["humans"], "HUMAN rows"
    assert set(rec["handoffs"]) == row["handoffs"], "HANDOFF DRIFT records"
    assert set(rec["unknowns"]) == row["unknowns"], "UNKNOWN rows"
    for key, value in row["headers"].items():
        assert rec["headers"].get(key) == value, f"header {key}: {rec['headers']}"
    if row["note"] is not None:
        assert rec["headers"].get("Note", "") == row["note"], "Note line"
    records = [line for line in rec["lines"] if line.split(" ", 1)[0] in RECORD_WORDS]
    for name in row["absent"]:
        assert not any(
            re.search(rf"\b{re.escape(name)}\b", line) for line in records
        ), name


def for_each_ref(repo):
    return run(
        "git", "-C", str(repo), "for-each-ref", "--format=%(refname) %(objectname)"
    )


@pytest.fixture(scope="module")
def replay_repo(tmp_path_factory):
    """Every replay row's history in one bare repo, written by one fast-import: row <cid>
    has `refs/heads/<cid>/{develop,feature/pr,release/therock-<x>}`. Replay `check` reads
    this repo directly and must leave it unchanged."""
    tmp = tmp_path_factory.mktemp("replay")
    bare = tmp / "replay.git"
    run("git", "init", "-q", "--bare", "-b", "develop", str(bare))
    s = _Stream()
    written = {
        p.id: write_history(s, f"{p.id}/", **p.values[0]["world"])
        for p in CASES
        if p.values[0]["round"] is None
    }
    marks = s.load(bare, tmp / "marks.txt")
    refs = for_each_ref(bare)
    yield {cid: History(w, marks, bare, f"{cid}/") for cid, w in written.items()}
    assert for_each_ref(bare) == refs, "a replay check wrote refs"


@pytest.mark.parametrize("row", CASES)
def test_case(versions, capsys, tmp_path, replay_repo, request, row):
    # catches: a wrong tier, class, number, proof, JUDGE, HUMAN, HANDOFF or UNKNOWN record for
    # one RFC 0005 scenario (each row names its scenario).
    if row["round"] is not None:
        world = World(tmp_path, **row["world"])
        argv = round_argv(make_round(world, **row["round"]))
    else:
        world = replay_repo[request.node.callspec.id]
        argv = replay_argv(world, row["flags"])
    code, out, err = run_main(versions, capsys, argv)
    assert code == 0, err
    rec = parse(out)
    if row["round"] is None:
        release = (
            "none"
            if "--no-release" in row["flags"]
            else f"{world.release_ref} {world.release}"
        )
        assert rec["lines"][:3] == [
            f"Version tip: {world.tip}",
            f"Release ref: {release}",
            f"Target: {row['headers'].get('Target', 'develop (develop)')}",
        ], "replay header lines"
    assert_report(rec, row, world)


# ---------------------------------------------------------------------------------------------
# Grammar
# ---------------------------------------------------------------------------------------------


def test_header_lines_follow_the_grammar(versions, capsys, tmp_path):
    # catches: header lines renamed, reordered or reworded, which breaks the literal Coverage
    # lines the API lane copies.
    world = World(tmp_path, head=docs_in("frontend"))
    code, out, err = run_main(versions, capsys, replay_argv(world))
    assert code == 0, err
    lines = out.splitlines()
    for line, key in zip(lines, ("Version tip", "Release ref", "Target")):
        assert HEADER_RE[key].fullmatch(line), f"{key} header: {line!r}"


def test_records_follow_the_grammar_in_stable_order(versions, capsys, tmp_path):
    # catches: a record printed outside the grammar, components out of their fixed order, or
    # HUMAN/UNKNOWN rows mixed into the component records.
    world = World(
        tmp_path,
        common=vers(frontend="0.4.0"),
        tips=[(TAKE_FE_05, vers(frontend="0.5.0"))],
        head=merge(
            vers(frontend="0.5.0"),
            fe_add("0.5.0"),
            {BE_SRC: rep("return 0;", "return 1;")},
            {FE_UTIL: rep("K_MAX_DIMS = 8;", "K_MAX_DIMS = 12;")},
            {
                PS_UTILS: before(
                    "} // namespace hipdnn_plugin_sdk",
                    "// Introduced in hipdnn_plugin_sdk 1.1.0\ninline int pluginUtilsLevel() { return 2; }\n",
                )
            },
            {
                f"{PROVIDER_DIRS['hip_kernel_provider']}/src/Provider.cpp": "int provider() { return 1; }\n"
            },
            {
                f"{HD}/newcomp/version.json": json.dumps(
                    {"hipdnn_newcomp_version": "0.1.0"}
                )
                + "\n"
            },
        ),
    )
    flags = ("--conflicts", version_path("frontend"))
    code, out, err = run_main(versions, capsys, replay_argv(world, flags))
    assert code == 0, err
    rec = parse(out)
    lines = [line for line in rec["lines"] if line.strip()]
    for line, key in zip(lines, ("Version tip", "Release ref", "Target")):
        assert HEADER_RE[key].fullmatch(line), f"{key} header: {line!r}"
    assert rec["order"] == list(ORDER)
    kinds = [line.split()[0] for line in lines]
    for kind in ("SIGNAL", "PROOF", "JUDGE", "HANDOFF", "HUMAN", "UNKNOWN"):
        assert kind in kinds, f"no {kind} record in {lines}"
    assert sig("plugin_sdk", "not-above-tip") in rec["signals"]
    assert any(p[:2] == ("plugin_sdk", "not-above-tip") for p in rec["proofs"])
    last_component = max(i for i, k in enumerate(kinds) if k == "COMPONENT")
    humans = [i for i, k in enumerate(kinds) if k == "HUMAN"]
    unknowns = [i for i, k in enumerate(kinds) if k == "UNKNOWN"]
    assert min(humans) > last_component and min(unknowns) > max(humans)


# ---------------------------------------------------------------------------------------------
# fetch, the live tip and round mode
# ---------------------------------------------------------------------------------------------


def fetch_argv(ev, n=1):
    return ["fetch", "--evidence", str(ev), "--round", str(n)]


def review_ref(world, name):
    return run(
        "git",
        "-C",
        str(world.clone),
        "rev-parse",
        "--verify",
        f"refs/review/{KEY}/{name}",
    )


def test_tip_moving_between_fetches_is_reported(versions, capsys, tmp_path):
    # catches: check comparing against PIN.md's TARGET_TIP (pinned at intake) instead of the
    # tip the latest fetch recorded, so a number the target takes later goes unreported.
    world = World(
        tmp_path,
        common=vers(frontend="0.5.0"),
        head=merge(vers(frontend="0.6.0"), fe_add("0.6.0")),
    )
    ev = make_round(world, versions_txt=False)
    rdir = ev / "r1"
    pin_before = (rdir / "PIN.md").read_bytes()
    old_tip = world.tip
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    code, out, err = run_main(versions, capsys, round_argv(ev))
    assert code == 0, err
    first = parse(out)
    assert first["headers"]["Version tip"] == old_tip
    assert first["components"]["frontend"] == C("0.5.0", "0.5.0", "0.6.0", "minor") | {
        k: first["components"]["frontend"][k] for k in ("release", "surface", "src")
    }
    assert first["signals"] == []

    new_tip = world.push_tip(TAKE_FE_06, vers(frontend="0.6.0"))
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    code, out, err = run_main(versions, capsys, round_argv(ev))
    assert code == 0, err
    second = parse(out)
    assert second["headers"]["Version tip"] == new_tip != old_tip
    assert second["components"]["frontend"]["tip"] == "0.6.0"
    assert set(second["signals"]) == {sig("frontend", "not-above-tip")}
    taken = [
        p[3]
        for p in second["proofs"]
        if p[:3] == ("frontend", "not-above-tip", "taken")
    ]
    assert taken == [f"{new_tip[:12]} {TAKE_FE_06}"]
    assert (rdir / "PIN.md").read_bytes() == pin_before
    assert f"TARGET_TIP: {old_tip}\n" in pin_before.decode()


def test_fetch_writes_review_refs_and_versions_txt(versions, capsys, tmp_path):
    # catches: fetch writing the refs or versions.txt wrongly, or a second fetch (a reopen)
    # changing a result the first one wrote.
    world = World(tmp_path, head=docs_in("frontend"))
    ev = make_round(world, versions_txt=False)
    expected = (
        f"Version tip: {world.tip}\n"
        f"Release ref: origin/release/therock-{RELEASE} {world.release}\n"
        "Target: develop\n"
    )
    for _ in range(2):
        code, out, err = run_main(versions, capsys, fetch_argv(ev))
        assert code == 0, err
        assert (ev / "r1" / "versions.txt").read_bytes() == expected.encode()
        assert review_ref(world, "tip") == world.tip
        assert review_ref(world, "release") == world.release


def test_fetch_records_na_for_a_range_review(versions, capsys, tmp_path):
    # catches: range detection from BASE == TARGET_TIP instead of drift.txt, or the release
    # ref skipped in a range review.
    world = World(
        tmp_path,
        tips=[("docs(hipdnn): note", {"README.md": "rocm-libraries notes\n"})],
        head=docs_in("frontend"),
    )
    assert world.base != world.tip
    ev = make_round(world, range_review=True, versions_txt=False)
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    lines = (ev / "r1" / "versions.txt").read_text().splitlines()
    assert lines[:2] == [
        "Version tip: N/A (range review)",
        f"Release ref: origin/release/therock-{RELEASE} {world.release}",
    ]


def test_fetch_picks_the_newest_release_by_version_sort(versions, capsys, tmp_path):
    # catches: a string sort (7.9 above 10.3) or a stale remote-tracking ref picking the
    # release ref.
    world = World(tmp_path, releases=("7.9", "7.14", "10.3"), head=docs_in("frontend"))
    assert len(set(world.releases.values())) == 3
    run(
        "git",
        "-C",
        str(world.clone),
        "update-ref",
        "-d",
        "refs/remotes/origin/release/therock-10.3",
    )
    ev = make_round(world, versions_txt=False)
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    text = (ev / "r1" / "versions.txt").read_text()
    assert (
        f"Release ref: origin/release/therock-10.3 {world.releases['10.3']}\n" in text
    )
    assert review_ref(world, "release") == world.releases["10.3"]


def test_fetch_drops_a_stale_release_ref(versions, capsys, tmp_path):
    # catches: a review release ref left from an earlier fetch after origin lost every
    # release branch, so check tests release membership against a stale release.
    world = World(tmp_path, head=docs_in("frontend"))
    ev = make_round(world)
    assert review_ref(world, "release") == world.release
    run(
        "git",
        "-C",
        str(world.origin),
        "update-ref",
        "-d",
        f"refs/heads/release/therock-{RELEASE}",
    )
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    assert "Release ref: none\n" in (ev / "r1" / "versions.txt").read_text()
    r = subprocess.run(
        [
            "git",
            "-C",
            str(world.clone),
            "rev-parse",
            "--verify",
            "--quiet",
            f"refs/review/{KEY}/release",
        ],
        capture_output=True,
    )
    assert r.returncode != 0, r.stdout


def test_without_a_release_ref_a_removal_is_judged(versions, capsys, tmp_path):
    # catches: a removal reported as a certain break (or dropped) when no release ref exists
    # to test release membership against.
    world = World(
        tmp_path,
        releases=(),
        head=merge(
            {
                BE_H: rep(
                    "HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnDestroy(hipdnnHandle_t handle);\n",
                    "",
                )
            },
            vers(backend="0.6.0"),
        ),
    )
    ev = make_round(world, versions_txt=False)
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    assert "Release ref: none\n" in (ev / "r1" / "versions.txt").read_text()
    code, out, err = run_main(versions, capsys, round_argv(ev))
    assert code == 0, err
    rec = parse(out)
    assert rec["headers"]["Release ref"] == "none"
    assert rec["components"]["backend"]["head"] == "0.6.0"
    assert [j[:2] for j in rec["judges"]] == [("backend", "no-release-ref")]
    assert not any(s[1] == "break-no-major" for s in rec["signals"])


@pytest.mark.parametrize("failure", ["unreachable-origin", "missing-target-branch"])
def test_fetch_failure_removes_versions_txt(versions, capsys, tmp_path, failure):
    # catches: a failed fetch leaving an earlier versions.txt behind, so check runs on a stale
    # tip instead of stopping the round.
    world = World(tmp_path, head=docs_in("frontend"))
    target = "no-such-branch" if failure == "missing-target-branch" else "develop"
    ev = make_round(world, target=target, versions_txt=False)
    stale = ev / "r1" / "versions.txt"
    stale.write_text(f"Version tip: {world.base}\nRelease ref: none\nTarget: develop\n")
    if failure == "unreachable-origin":
        world.origin.rename(world.tmp / "origin.off")
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 1 and err.startswith("versions: "), (code, err)
    assert not stale.exists()
    code, _, err = run_main(versions, capsys, round_argv(ev))
    assert code == 1 and err.startswith("versions: "), (code, err)


def test_reopen_fetch_failure_touches_nothing_else(versions, capsys, tmp_path):
    # catches: a failed fetch on a reopen rewriting PIN.md or drift.txt, moving refs other
    # than its own two, or leaving the previous versions.txt in place.
    world = World(tmp_path, head=docs_in("frontend"))
    ev = make_round(world, versions_txt=False)
    rdir = ev / "r1"
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    own = {f"refs/review/{KEY}/tip", f"refs/review/{KEY}/release"}

    def other_refs():
        out = run(
            "git",
            "-C",
            str(world.clone),
            "for-each-ref",
            "--format=%(refname) %(objectname)",
        )
        return sorted(line for line in out.splitlines() if line.split()[0] not in own)

    pin, drift, refs = (
        (rdir / "PIN.md").read_bytes(),
        (rdir / "drift.txt").read_bytes(),
        other_refs(),
    )
    world.origin.rename(world.tmp / "origin.off")
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 1 and err.startswith("versions: "), (code, err)
    assert not (rdir / "versions.txt").exists()
    assert (rdir / "PIN.md").read_bytes() == pin
    assert (rdir / "drift.txt").read_bytes() == drift
    assert other_refs() == refs
    (world.tmp / "origin.off").rename(world.origin)
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 0, err
    assert (rdir / "versions.txt").read_text().startswith(f"Version tip: {world.tip}\n")


# ---------------------------------------------------------------------------------------------
# Exit codes, imports, batching, encoding
# ---------------------------------------------------------------------------------------------


def test_check_exit_codes(versions, capsys, tmp_path):
    # catches: a report produced from a missing versions.txt or an unknown ref, or a usage
    # error not exiting 2.
    world = World(tmp_path, head=docs_in("frontend"))
    ev = make_round(world, versions_txt=False)
    code, _, err = run_main(versions, capsys, round_argv(ev))
    assert code == 1 and err.startswith("versions: "), (
        "missing versions.txt",
        code,
        err,
    )
    argv = replay_argv(world)
    argv[argv.index("--base") + 1] = "0" * 40
    code, _, err = run_main(versions, capsys, argv)
    assert code == 1 and err.startswith("versions: "), ("unknown ref", code, err)
    code, _, _ = run_main(versions, capsys, ["check", "--no-such-flag"])
    assert code == 2, "usage error"
    r = subprocess.run(
        [sys.executable, str(SCRIPT), *round_argv(ev)], capture_output=True, text=True
    )
    assert r.returncode == 1 and r.stderr.startswith("versions: "), r.stderr


def test_incomplete_inputs_exit_1_and_tip_with_range_exits_2(
    versions, capsys, tmp_path
):
    # catches: a report produced from incomplete inputs instead of a one-line refusal (a
    # replay without --clone, --base or --head; a versions.txt without its Release ref
    # line; a PIN.md without BASE for check or KEY for fetch), or --tip with --range taken
    # as a range review instead of a usage error.
    world = World(tmp_path, head=docs_in("frontend"))
    for flag in ("--clone", "--base", "--head"):
        argv = replay_argv(world)
        k = argv.index(flag)
        del argv[k : k + 2]
        code, _, err = run_main(versions, capsys, argv)
        assert code == 1 and err.startswith("versions: "), (flag, code, err)
    argv = replay_argv(world, ("--range",)) + ["--tip", world.tip]
    code, _, err = run_main(versions, capsys, argv)
    assert code == 2 and "usage:" in err, ("--tip with --range", code, err)
    ev = make_round(world)
    rdir = ev / "r1"
    (rdir / "versions.txt").write_bytes(
        f"Version tip: {world.tip}\nTarget: develop\n".encode()
    )
    code, _, err = run_main(versions, capsys, round_argv(ev))
    assert code == 1 and err.startswith("versions: "), ("no Release ref", code, err)
    make_round(world)
    pin = rdir / "PIN.md"
    lines = pin.read_bytes().decode().splitlines(keepends=True)

    def pin_without(key):
        pin.write_bytes("".join(ln for ln in lines if not ln.startswith(key)).encode())

    pin_without("BASE:")
    code, _, err = run_main(versions, capsys, round_argv(ev))
    assert code == 1 and err.startswith("versions: "), (
        "PIN.md without BASE",
        code,
        err,
    )
    pin_without("KEY:")
    code, _, err = run_main(versions, capsys, fetch_argv(ev))
    assert code == 1 and err.startswith("versions: "), ("PIN.md without KEY", code, err)


def test_non_ascii_subject_reaches_a_piped_stdout(tmp_path):
    # catches: the report written in the console code page, which fails on a commit subject
    # outside it (the `taken` proof prints the subject) when stdout is a pipe and Python's
    # UTF-8 mode is off.
    world = World(
        tmp_path,
        common=vers(frontend="0.5.0"),
        tips=[(UNICODE_TAKE, vers(frontend="0.6.0"))],
        head=merge(vers(frontend="0.6.0"), fe_add("0.6.0")),
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("PYTHONIOENCODING", "PYTHONUTF8")
    }
    # A legacy code page on every platform, so the subject cannot be written unconverted.
    env["PYTHONIOENCODING"] = "cp1252"
    r = subprocess.run(
        [sys.executable, str(SCRIPT), *replay_argv(world)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert r.returncode == 0, r.stderr.decode("utf-8", errors="replace")
    lines = r.stdout.decode("utf-8").splitlines()
    proof = f"PROOF frontend not-above-tip taken {world.tip[:12]} {UNICODE_TAKE}"
    assert proof in lines, lines


def test_imports_are_stdlib_and_reviewlib_only():
    # catches: a third-party import, which the skill's scripts must not need.
    siblings = {p.stem for p in SCRIPT.parent.glob("*.py")}
    allowed = set(sys.stdlib_module_names) | siblings
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    assert "reviewlib" in names
    assert names <= allowed, names - allowed


def count_git_calls(versions, capsys, monkeypatch, world):
    counts = {"git": 0, "bytes": 0}
    orig_run = subprocess.run
    orig_bytes = getattr(versions, "_git_bytes", None)
    assert (
        orig_bytes is not None
    ), "versions._git_bytes (the cat-file --batch helper) is missing"

    def counting_run(cmd, *a, **k):
        if cmd and Path(str(cmd[0])).stem == "git":
            counts["git"] += 1
        return orig_run(cmd, *a, **k)

    def git_bytes(*a, **k):
        counts["bytes"] += 1
        return orig_bytes(*a, **k)

    monkeypatch.setattr(subprocess, "run", counting_run)
    monkeypatch.setattr(versions, "_git_bytes", git_bytes)
    code, out, err = run_main(versions, capsys, replay_argv(world))
    monkeypatch.undo()
    assert code == 0, err
    rec = parse(out)
    assert rec["components"]["frontend"]["class"] == "minor"
    return counts


def test_git_calls_do_not_grow_with_the_diff(versions, capsys, monkeypatch, tmp_path):
    # catches: per-file git show/cat-file calls, which take minutes on a blobless clone; every
    # git subprocess counts, whichever helper starts it.
    def headers(n):
        return merge(
            vers(frontend="0.7.0"),
            {
                f"{FE}/generated/H{i:02d}.hpp": "#pragma once\n\nnamespace hipdnn_frontend\n{\n"
                f"// Introduced in hipdnn_frontend 0.7.0\nint probe{i}(int x);\n}}\n"
                for i in range(n)
            },
        )

    small = count_git_calls(
        versions, capsys, monkeypatch, World(tmp_path / "a", head=headers(3))
    )
    large = count_git_calls(
        versions, capsys, monkeypatch, World(tmp_path / "b", head=headers(30))
    )
    assert small["bytes"] >= 1 and small["git"] >= 1, small
    assert small == large


def test_multibyte_text_is_sliced_by_bytes(versions, capsys, tmp_path):
    # catches: cat-file --batch output sliced by decoded characters instead of bytes, which
    # shifts every blob after a multibyte one.
    world = World(
        tmp_path,
        head=merge(
            vers(frontend="0.7.0"),
            {
                FE_GRAPH: after(
                    GRAPH_ANCHOR,
                    "    // Größe des Graphen — 节点数量 ✓\n"
                    "    // Introduced in hipdnn_frontend 0.7.0\n    int nodeCount() const;\n",
                ),
                FE_SDPA: after(
                    "    int get_seed() const { return _seed; }\n",
                    "    // Versatz in Bytes — 偏移量 ✓\n"
                    "    // Introduced in hipdnn_frontend 0.7.0\n    int get_offset() const;\n",
                ),
            },
        ),
    )
    code, out, err = run_main(versions, capsys, replay_argv(world))
    assert code == 0, err
    rec = parse(out)
    assert rec["components"]["frontend"] == C("0.6.0", "0.6.0", "0.7.0", "minor") | {
        k: rec["components"]["frontend"][k] for k in ("release", "src")
    } | {"surface": "2"}
    assert rec["signals"] == [] and rec["judges"] == []
