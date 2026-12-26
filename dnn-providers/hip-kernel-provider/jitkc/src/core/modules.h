// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Kernel modules (jitkc.import): the compiler, not the kernel, finds and reads module files.
//
// Before a kernel runs, the compiler scans its code for `jitkc.import("name")` string literals,
// resolves each name to a file, reads it, and scans that text in turn. The resulting set (name ->
// text) is hashed into the artifact key and handed to the front end, which runs a module from this
// snapshot when the kernel imports it. Kernels never open files, and the text that ran is exactly
// the text that was hashed.
//
// Names are dotted identifiers. "std.<a>.<b>" resolves only under the std directory
// (<std>/<a>/<b>.lua), so a kernel directory cannot shadow the standard library; any other name
// resolves under the extra search roots, in order (descriptor "module_paths" first, then the
// context's), as <root>/<a>/<b>.lua. A module bundle beside the descriptor (jitkc_modules/) is searched
// last for both, so a self-contained hipDNN output dir compiles without the source tree.
//
// std: the std the compiler ships is compiled into the library (embedded: name ->
// text), so no path is baked in and nothing is read from disk; an explicit std directory (context
// std_dir, jitkc --std-dir) replaces it, and a build with -DJITKC_DEV_STD_DIR=ON defaults to the live source
// tree. A bundle written by `jitkc hipdnn` records each module's digest (jitkc_modules/digests.json): its
// modules then win over every other place and are used only when their text still has that digest. The
// key hashes each module's jkl token stream (comments and layout do not re-key) plus the std version.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace jitkc
{

struct Module
{
    std::string name; // "std.wmma"
    std::string path; // file it was read from
    std::string chunk; // diagnostics name: "std/wmma.lua", "diagmod/good.lua" (path under its root)
    std::string text;
};

struct ModuleSearch
{
    std::string
        stdDir; // empty = defaultStdDir() (the embedded std unless a dev build names a directory)
    std::vector<std::string> roots; // extra roots for non-std names, in search order
    // A module bundle (`jitkc hipdnn` writes <out>/jitkc_modules): the last place searched, for std.*
    // names the std directory lacks (<bundle>/std/<a>/<b>.lua) and for other names no root has
    // (<bundle>/<a>/<b>.lua). It never overrides a std module the std directory has. Empty = none.
    std::string bundleDir;
};

// Directory name of a module bundle beside a descriptor (see ModuleSearch::bundleDir).
inline constexpr const char* MODULE_BUNDLE_DIR = "jitkc_modules";

struct ModuleSet
{
    std::map<std::string, Module> found;
    // Names a kernel or module mentions that resolve to no file, with the places searched. Only an
    // error if the kernel actually imports them at run time (e.g. in a branch a knob disables).
    std::map<std::string, std::string> missing;
    // The std library version (std/VERSION of the std used: embedded or the given directory; "" when that
    // directory has none). Part of the key when a std module is imported.
    std::string stdVersion;
    bool usesStd() const;
    // Canonical text of the set for the content key: every name with its jkl token stream (comments and
    // whitespace removed) or "missing", and the std version when std is used.
    std::string keyText() const;
};

// Directory of the std the compiler uses by default: "" = the embedded std (release builds); a dev build
// (-DJITKC_DEV_STD_DIR=ON) returns the source tree's std/.
std::string defaultStdDir();

// The embedded std: file text by path relative to std/ ("wmma.lua", "block/gemm.lua", "VERSION").
const std::string* embeddedStdFile(const std::string& rel);
// Names of every embedded file, sorted.
std::vector<std::string> embeddedStdFiles();

// A jkl chunk's token stream: tokens separated by single spaces, comments and layout dropped, strings
// verbatim. Two texts that differ only in comments or whitespace give the same stream.
std::string jklTokenText(const std::string& code);

// Digest of a module text (metadata "digest", bundle digests.json).
std::string moduleDigest(const std::string& text);

// File in a module bundle that lists the digests (`jitkc hipdnn` writes it).
inline constexpr const char* BUNDLE_DIGESTS = "digests.json";

// Module names imported with a string literal in `code` (jitkc.import("x") / jitkc.import "x").
std::vector<std::string> scanImports(const std::string& code);

// True when `name` is a valid module name (dotted identifiers).
bool validModuleName(const std::string& name);

// Resolves the transitive imports of `code`. Returns empty on success, else a diagnostic (bad
// module name, unreadable std directory).
std::string resolveModules(const std::string& code, const ModuleSearch& search, ModuleSet& out);

} // namespace jitkc
