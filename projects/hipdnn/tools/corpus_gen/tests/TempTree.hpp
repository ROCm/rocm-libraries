// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include <filesystem>
#include <fstream>
#include <string>

namespace hipdnn_corpus_gen::test
{

/// A scratch tree of its own under the working directory: /tmp is not always writable in
/// containers.
class TempTree
{
public:
    explicit TempTree(const std::string& name)
        : _dir(hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
              std::filesystem::current_path(), "shapes_test_" + name))
        , _root(_dir.path())
    {
    }

    std::filesystem::path write(const std::string& name, const std::string& text) const
    {
        const auto path = _root / name;
        std::ofstream file(path);
        file << text;
        return path;
    }

private:
    hipdnn_test_sdk::utilities::ScopedDirectory _dir;
    std::filesystem::path _root;
};

} // namespace hipdnn_corpus_gen::test
