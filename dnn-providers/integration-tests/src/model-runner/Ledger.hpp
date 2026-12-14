// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <set>
#include <string>

namespace hipdnn_integration_tests::model_runner
{

// The case keys that one engine accepted and got right on one GPU architecture, from
// models/<op>/ledger.support.json:
//   {"engines": {"<engine>": {"<gpu arch>": ["<key16>", ...]}}}
// A run notes the keys that are new and the listed keys that the engine now declines, and
// writes them as a delta file. The run never changes the ledger file.
class Ledger
{
public:
    // A missing file gives an empty ledger. Throws std::runtime_error when the file is not a
    // ledger.
    static Ledger
        load(const std::filesystem::path& file, const std::string& engine, const std::string& gpu);

    bool contains(const std::string& key) const;

    // Notes a case that the engine accepted and got right.
    void noteAcceptedCorrect(const std::string& key);

    // Notes a listed case that the engine declined.
    void noteDeclined(const std::string& key);

    // {"op": .., "engine": .., "gpu": .., "add": [..], "remove": [..]}, keys sorted.
    std::string deltaJson(const std::string& op) const;

    std::size_t addedCount() const;
    std::size_t removedCount() const;

private:
    std::string _engine;
    std::string _gpu;
    std::set<std::string> _keys;
    std::set<std::string> _added;
    std::set<std::string> _removed;
};

} // namespace hipdnn_integration_tests::model_runner
