// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <memory>
#include <mutex>

// One snapshot derived from a solution library, kept until it is asked for
// another library or another solution count.
//
// The library is identified by its address, not by ownership.
// get_library_and_adapter hands out pointers that do not own the library (see
// nonOwning in tensile_host.cpp), and a weak_ptr taken from one is always
// expired, so a cache that compares against weak_ptr::lock() never hits.
// Use this only for libraries that are never freed, as TensileHost's are: a
// library allocated at the address of a freed one, with the same count, would
// be served the freed one's snapshot.
template <typename Snapshot>
class LibrarySnapshotCache
{
public:
    // The snapshot of `library` at `count` solutions. build() runs only when
    // the library or the count differs from the previous call's, and returns
    // a std::shared_ptr to the new snapshot. If it throws, the cache keeps
    // what it had. The caller holds the lock that keeps `count` and what
    // build() reads consistent.
    template <typename Library, typename Build>
    std::shared_ptr<const Snapshot>
        get(std::shared_ptr<Library> const& library, size_t count, Build&& build)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if(m_library != library.get() || m_count != count || !m_snapshot)
        {
            m_snapshot = build();
            m_library  = library.get();
            m_count    = count;
        }
        return m_snapshot;
    }

private:
    std::mutex                      m_mutex;
    const void*                     m_library = nullptr;
    size_t                          m_count   = 0;
    std::shared_ptr<const Snapshot> m_snapshot;
};
