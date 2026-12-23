// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdlib>
#include <optional>
#include <string>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace hipblaslt_clients
{
#ifdef _WIN32
    inline int setEnv(const char* name, const char* value, int overwrite)
    {
        if(!overwrite && std::getenv(name))
            return 0;
        return _putenv_s(name, value);
    }

    inline int unsetEnv(const char* name)
    {
        return _putenv_s(name, "");
    }

    inline int processId()
    {
        return _getpid();
    }
#else
    inline int setEnv(const char* name, const char* value, int overwrite)
    {
        return ::setenv(name, value, overwrite);
    }

    inline int unsetEnv(const char* name)
    {
        return ::unsetenv(name);
    }

    inline int processId()
    {
        return ::getpid();
    }
#endif

    // Restores the previous value on destruction. A null value unsets the variable.
    // The name must outlive the guard.
    class ScopedEnv
    {
    public:
        ScopedEnv(const char* name, const char* value)
            : m_name(name)
        {
            if(const char* old = std::getenv(name))
                m_saved = old;
            set(value);
        }

        ~ScopedEnv()
        {
            set(m_saved ? m_saved->c_str() : nullptr);
        }

        ScopedEnv(const ScopedEnv&)            = delete;
        ScopedEnv& operator=(const ScopedEnv&) = delete;

    private:
        void set(const char* value)
        {
            if(value)
                setEnv(m_name, value, 1);
            else
                unsetEnv(m_name);
        }

        const char*                m_name;
        std::optional<std::string> m_saved;
    };
}
