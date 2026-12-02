// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <mutex>

namespace rocRoller
{
    template <typename Class>
    class LazySingleton
    {
    public:
        // Returned by reference: copying the shared_ptr bumps one process-wide
        // refcount, which serializes concurrent kernel launches across threads.
        // Callers hold no ownership, so creation must never replace an instance
        // another thread may be using; the lock is only taken until it exists.
        static std::shared_ptr<Class> const& getInstance()
        {
            if(!m_instance)
            {
                static std::mutex           initLock;
                std::lock_guard<std::mutex> lock(initLock);
                if(!m_instance)
                {
                    m_instance = std::make_shared<Class>();
                }
            }
            return m_instance;
        }

        static void reset()
        {
            m_instance = nullptr;
        }

    private:
        static std::shared_ptr<Class> m_instance;
    };

    template <typename Class>
    std::shared_ptr<Class> LazySingleton<Class>::m_instance = nullptr;
}
