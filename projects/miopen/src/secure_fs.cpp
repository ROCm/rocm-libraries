// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <miopen/secure_fs.hpp>
#include <miopen/logger.hpp>

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace miopen {

fs::path GetUserScopedTempDir(std::string_view subdir)
{
#ifndef _WIN32
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    if(xdg != nullptr && xdg[0] != '\0')
    {
        struct stat st{};
        if(::lstat(xdg, &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == ::geteuid() &&
           (st.st_mode & 0077) == 0)
        {
            return fs::path(xdg) / subdir;
        }
    }
    return fs::temp_directory_path() / (std::string(subdir) + "-" + std::to_string(::geteuid()));
#else
    return fs::temp_directory_path() / subdir;
#endif
}

bool EnsureSecureDirectory(const fs::path& dir, bool enforce_strict_perms)
{
    if(dir.empty())
        return false;

#ifndef _WIN32
    auto strip_trailing_slashes = [](std::string s) {
        while(s.size() > 1 && s.back() == '/')
            s.pop_back();
        return s;
    };
    const std::string dir_str = strip_trailing_slashes(dir.string());
    const fs::path clean_dir(dir_str);

    auto is_under = [&](const fs::path& base) -> bool {
        if(base.empty())
            return false;
        const std::string base_str = strip_trailing_slashes(base.string());
        if(dir_str == base_str)
            return true;
        if(base_str == "/")
            return dir_str.size() > 1 && dir_str[0] == '/';
        return dir_str.size() > base_str.size() &&
               dir_str.compare(0, base_str.size(), base_str) == 0 &&
               dir_str[base_str.size()] == '/';
    };

    fs::path validate_root;
    bool under_temp_or_xdg = false;
    std::error_code ec;
    const fs::path temp_base = fs::temp_directory_path(ec);
    if(!ec && is_under(temp_base))
    {
        under_temp_or_xdg = true;
        validate_root     = fs::path(strip_trailing_slashes(temp_base.string()));
    }
    else
    {
        const char* xdg = std::getenv("XDG_RUNTIME_DIR");
        if(xdg != nullptr && xdg[0] != '\0')
        {
            const fs::path xdg_base(xdg);
            if(is_under(xdg_base))
            {
                under_temp_or_xdg = true;
                validate_root     = fs::path(strip_trailing_slashes(xdg_base.string()));
            }
        }
    }
    const bool strict = enforce_strict_perms || under_temp_or_xdg;

    std::vector<fs::path> to_create;
    fs::path cur = clean_dir;
    while(!cur.empty() && cur != cur.root_path())
    {
        struct stat st{};
        if(::lstat(cur.c_str(), &st) == 0)
            break;
        if(errno != ENOENT)
        {
            MIOPEN_LOG_W("Failed to stat directory '" << cur << "': " << std::strerror(errno));
            return false;
        }
        to_create.push_back(cur);
        cur = cur.parent_path();
    }

    for(auto it = to_create.rbegin(); it != to_create.rend(); ++it)
    {
        if(::mkdir(it->c_str(), 0700) != 0 && errno != EEXIST)
        {
            MIOPEN_LOG_E("Failed to create directory '" << *it << "': " << std::strerror(errno));
            return false;
        }
    }

    auto validate_component = [](const fs::path& comp, bool check_perms) -> bool {
        const int fd = ::open(comp.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if(fd < 0)
        {
            MIOPEN_LOG_E("Failed to open directory '" << comp << "': " << std::strerror(errno));
            return false;
        }
        struct stat st{};
        if(::fstat(fd, &st) != 0)
        {
            MIOPEN_LOG_E("Failed to fstat directory '" << comp << "': " << std::strerror(errno));
            ::close(fd);
            return false;
        }
        if(!S_ISDIR(st.st_mode))
        {
            MIOPEN_LOG_E("Path '" << comp << "' is not a directory");
            ::close(fd);
            return false;
        }
        if(st.st_uid != ::geteuid())
        {
            MIOPEN_LOG_E("Directory '" << comp << "' is not owned by current user");
            ::close(fd);
            return false;
        }
        if(check_perms && (st.st_mode & 0077) != 0)
        {
            if(::fchmod(fd, 0700) != 0)
            {
                MIOPEN_LOG_E("Failed to fchmod directory '" << comp
                                                            << "': " << std::strerror(errno));
                ::close(fd);
                return false;
            }
        }
        ::close(fd);
        return true;
    };

    if(strict && !validate_root.empty())
    {
        std::vector<fs::path> to_validate;
        for(fs::path p = clean_dir; !p.empty() && p != validate_root && p != p.root_path();
            p          = p.parent_path())
        {
            to_validate.push_back(p);
        }
        for(auto it = to_validate.rbegin(); it != to_validate.rend(); ++it)
        {
            if(!validate_component(*it, true))
                return false;
        }
        if(to_validate.empty() && !validate_component(clean_dir, true))
            return false;
    }
    else
    {
        if(!validate_component(clean_dir, strict))
            return false;
    }
    return true;
#else
    (void)enforce_strict_perms;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if(ec)
    {
        MIOPEN_LOG_E("Failed to create directory '" << dir << "': " << ec.message());
        return false;
    }
    return true;
#endif
}

bool VerifySecureFile(const fs::path& file)
{
#ifndef _WIN32
    struct stat st{};
    if(::lstat(file.c_str(), &st) != 0)
    {
        if(errno == ENOENT)
            return true;
        MIOPEN_LOG_W("Failed to lstat file '" << file << "': " << std::strerror(errno));
        return false;
    }
    if(!S_ISREG(st.st_mode))
    {
        MIOPEN_LOG_W("File '" << file << "' is not a regular file");
        return false;
    }
    if(st.st_uid != ::geteuid())
    {
        MIOPEN_LOG_W("File '" << file << "' is not owned by current user");
        return false;
    }
    return true;
#else
    std::error_code ec;
    return !fs::is_symlink(file, ec);
#endif
}

#ifndef _WIN32
int OpenSecureFile(const fs::path& file, int flags, mode_t mode)
{
    int fd = ::open(file.c_str(), flags | O_NOFOLLOW | O_CLOEXEC, mode);
    if(fd == -1)
        return -1;

    struct stat st{};
    if(::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid())
    {
        ::close(fd);
        return -1;
    }
    return fd;
}
#endif

} // namespace miopen
