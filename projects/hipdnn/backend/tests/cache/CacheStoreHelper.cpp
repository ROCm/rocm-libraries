// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Standalone writer process for TestFileCacheStore's cross-process case.
//
// Invoked as: hipdnn_cache_store_helper_test <root> <writer-index> <writes>
//
// Stores test_helper::writerValue(writer, write) for write = 0..writes-1 at the contended
// address with PutMode::REPLACE. A separate process is needed because the contract under test
// (C1, C2) is about concurrent writers in different processes; it is spawned with exec (or
// CreateProcessW), so it starts single-threaded and never inherits the test binary's runtime
// threads.
//
// Exit codes: 0 every put returned OK; 1 at least one put did not; 2 usage error.

#include "CacheStoreHelperValues.hpp"
#include "cache/FileCacheStore.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

namespace
{

template <typename Char>
int run(int argc, Char** argv)
{
    using namespace hipdnn_backend::cache;

    if(argc != 4)
    {
        return 2;
    }
    try
    {
        FileStoreOptions options;
        options.root = std::filesystem::path(argv[1]);
        const int writer = std::stoi(std::basic_string<Char>(argv[2]));
        const int writes = std::stoi(std::basic_string<Char>(argv[3]));
        if(writer < 0 || writer >= test_helper::WRITER_COUNT || writes < 0
           || writes > test_helper::WRITES_PER_WRITER)
        {
            return 2;
        }

        FileCacheStore store(options);
        const auto address = test_helper::contendedAddress();
        int failures = 0;
        for(int write = 0; write < writes; ++write)
        {
            if(store.put(address, test_helper::writerValue(writer, write), PutMode::REPLACE)
               != StoreStatus::OK)
            {
                ++failures;
            }
        }
        // 0: every write stored; 1: some failed; 3: all failed.
        if(failures == 0)
        {
            return 0;
        }
        return failures == writes ? 3 : 1;
    }
    catch(const std::exception&)
    {
        return 2;
    }
}

} // namespace

#if defined(_WIN32)
// The wide entry point, so a root outside the ANSI code page reaches the store intact.
int wmain(int argc, wchar_t** argv)
{
    return run(argc, argv);
}
#else
int main(int argc, char** argv)
{
    return run(argc, argv);
}
#endif
