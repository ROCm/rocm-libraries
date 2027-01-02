// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/FileOps.hpp"

#include <array>
#include <cerrno>
#include <cstddef>
#include <utility>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace hipdnn_backend::cache::file_ops
{

namespace
{

constexpr mode_t DIRECTORY_MODE = 0700;
constexpr mode_t FILE_MODE = 0600;

/// What lastErrorCode() reports: the errno behind the calling thread's most recent call.
thread_local uint32_t lastCallError = 0;

/// Starts a call that returns a FileError, forgetting the error of the one before.
void beginCall() noexcept
{
    lastCallError = 0;
}

FileError classifyErrno(int error) noexcept
{
    lastCallError = static_cast<uint32_t>(error);
    switch(error)
    {
    case ENOENT:
    case ENOTDIR:
        return FileError::NOT_FOUND;
    case EEXIST:
        return FileError::EXISTS;
    case EROFS:
    case EACCES:
    case EPERM:
        return FileError::READ_ONLY;
    case EFBIG:
        return FileError::TOO_LARGE;
    case ENOSPC:
    case EDQUOT:
        return FileError::NO_SPACE;
    case ENOTSUP:
#if EOPNOTSUPP != ENOTSUP
    case EOPNOTSUPP:
#endif
        return FileError::NOT_SUPPORTED;
    case EWOULDBLOCK:
        return FileError::BUSY;
    default:
        return FileError::OTHER;
    }
}

FileError lastError() noexcept
{
    return classifyErrno(errno);
}

} // namespace

void FileHandle::close() noexcept
{
    if(valid())
    {
        // Not retried on EINTR: on Linux the descriptor is released even when close reports it.
        ::close(_handle);
        _handle = invalidNativeFileHandle();
    }
}

FileError makeDirectory(const std::filesystem::path& directory) noexcept
{
    beginCall();
    if(::mkdir(directory.c_str(), DIRECTORY_MODE) == 0)
    {
        return FileError::OK;
    }
    const auto error = errno;
    if(error == EEXIST)
    {
        return FileError::OK;
    }
    return classifyErrno(error);
}

bool isReparseOrSymlink(const std::filesystem::path& path) noexcept
{
    struct stat info
    {
    };
    if(::lstat(path.c_str(), &info) != 0)
    {
        return false;
    }
    return S_ISLNK(info.st_mode);
}

FileError createExclusive(const std::filesystem::path& file, FileHandle& out) noexcept
{
    beginCall();
    int fd = -1;
    do
    {
        fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOCTTY, FILE_MODE);
    } while(fd < 0 && errno == EINTR);
    if(fd < 0)
    {
        return lastError();
    }
    out = FileHandle(fd);
    return FileError::OK;
}

FileError writeAll(const FileHandle& file,
                   hipdnn_data_sdk::utilities::cache::ConstBytes bytes) noexcept
{
    beginCall();
    // A write past the soft limit can terminate the host with SIGXFSZ, not just fail with
    // EFBIG. Check the entire request before writing even a prefix. Do not change the host's
    // signal disposition or cache its limit: it can change between writes.
    struct rlimit limit
    {
    };
    if(::getrlimit(RLIMIT_FSIZE, &limit) != 0)
    {
        return lastError();
    }
    if(limit.rlim_cur != RLIM_INFINITY && bytes.size != 0)
    {
        const auto offset = ::lseek(file.get(), 0, SEEK_CUR);
        if(offset < 0)
        {
            return lastError();
        }
        const auto start = static_cast<uint64_t>(offset);
        if(start > limit.rlim_cur || bytes.size > limit.rlim_cur - start)
        {
            return classifyErrno(EFBIG);
        }
    }
    size_t written = 0;
    while(written < bytes.size)
    {
        const auto result = ::write(file.get(), bytes.data + written, bytes.size - written);
        if(result < 0)
        {
            if(errno == EINTR)
            {
                continue;
            }
            return lastError();
        }
        if(result == 0)
        {
            return FileError::OTHER;
        }
        written += static_cast<size_t>(result);
    }
    return FileError::OK;
}

FileError syncToStorage(const FileHandle& file) noexcept
{
    beginCall();
    int result = 0;
    do
    {
        result = ::fsync(file.get());
    } while(result != 0 && errno == EINTR);
    return result == 0 ? FileError::OK : lastError();
}

FileError openForRead(const std::filesystem::path& file, FileHandle& out) noexcept
{
    beginCall();
    // O_NONBLOCK keeps a FIFO planted under an entry's name from blocking the open; it has no
    // effect on regular files, and anything else is refused below.
    int fd = -1;
    do
    {
        fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_NOCTTY | O_NONBLOCK | O_NOFOLLOW);
    } while(fd < 0 && errno == EINTR);
    if(fd < 0)
    {
        return lastError();
    }
    FileHandle handle(fd);
    struct stat info
    {
    };
    if(::fstat(fd, &info) != 0)
    {
        return lastError();
    }
    if(!S_ISREG(info.st_mode))
    {
        return FileError::OTHER;
    }
    out = std::move(handle);
    return FileError::OK;
}

FileError readAll(const FileHandle& file, uint64_t maxBytes, std::vector<uint8_t>& out) noexcept
{
    beginCall();
    out.clear();
    struct stat info
    {
    };
    if(::fstat(file.get(), &info) != 0)
    {
        return lastError();
    }
    if(info.st_size < 0)
    {
        return FileError::OTHER;
    }
    const auto expected = static_cast<uint64_t>(info.st_size);
    if(expected > maxBytes)
    {
        return FileError::TOO_LARGE;
    }
    try
    {
        // One byte more than the size, so the end of file is seen without a second resize when
        // the size is right. The loop still reads to the end: the size is only a hint.
        out.resize(static_cast<size_t>(expected) + 1);
        size_t total = 0;
        while(true)
        {
            if(total == out.size())
            {
                if(total > maxBytes)
                {
                    out.clear();
                    return FileError::TOO_LARGE;
                }
                out.resize(total + 65536);
            }
            const auto result = ::read(file.get(), out.data() + total, out.size() - total);
            if(result < 0)
            {
                if(errno == EINTR)
                {
                    continue;
                }
                const auto error = lastError();
                out.clear();
                return error;
            }
            if(result == 0)
            {
                break;
            }
            total += static_cast<size_t>(result);
        }
        if(total > maxBytes)
        {
            out.clear();
            return FileError::TOO_LARGE;
        }
        out.resize(total);
    }
    catch(...)
    {
        out.clear();
        return FileError::OTHER;
    }
    return FileError::OK;
}

FileError replaceFile(const std::filesystem::path& from, const std::filesystem::path& to) noexcept
{
    beginCall();
    return ::rename(from.c_str(), to.c_str()) == 0 ? FileError::OK : lastError();
}

FileError linkFile(const std::filesystem::path& existing,
                   const std::filesystem::path& newName) noexcept
{
    beginCall();
    if(::link(existing.c_str(), newName.c_str()) == 0)
    {
        return FileError::OK;
    }
    const auto error = errno;
    lastCallError = static_cast<uint32_t>(error);
    switch(error)
    {
    // EPERM: "the file system does not support the creation of hard links" (link(2)), for
    // example FAT and exFAT. EXDEV: the names are on different mounts, which cannot happen for
    // names in one directory unless the file system is a union or bind trick.
    case EPERM:
    case EXDEV:
    case ENOTSUP:
#if EOPNOTSUPP != ENOTSUP
    case EOPNOTSUPP:
#endif
        return FileError::NOT_SUPPORTED;
    default:
        return classifyErrno(error);
    }
}

FileError removeFile(const std::filesystem::path& file) noexcept
{
    beginCall();
    return ::unlink(file.c_str()) == 0 ? FileError::OK : lastError();
}

FileError openLockFile(const std::filesystem::path& file, FileHandle& out) noexcept
{
    beginCall();
    int fd = -1;
    do
    {
        fd = ::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOCTTY | O_NOFOLLOW, FILE_MODE);
    } while(fd < 0 && errno == EINTR);
    if(fd < 0)
    {
        return lastError();
    }
    out = FileHandle(fd);
    return FileError::OK;
}

FileError tryLockExclusive(const FileHandle& file) noexcept
{
    beginCall();
    int result = 0;
    do
    {
        result = ::flock(file.get(), LOCK_EX | LOCK_NB);
    } while(result != 0 && errno == EINTR);
    return result == 0 ? FileError::OK : lastError();
}

void unlockFile(const FileHandle& file) noexcept
{
    ::flock(file.get(), LOCK_UN);
}

uint32_t lastErrorCode() noexcept
{
    return lastCallError;
}

std::string hostName()
{
    std::array<char, 256> buffer{};
    std::string name;
    if(::gethostname(buffer.data(), buffer.size() - 1) == 0)
    {
        for(const char c : buffer)
        {
            if(c == '\0' || name.size() == 32)
            {
                break;
            }
            const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                              || (c >= '0' && c <= '9') || c == '-';
            name.push_back(keep ? c : '-');
        }
    }
    return name.empty() ? std::string("host") : name;
}

uint64_t processId() noexcept
{
    return static_cast<uint64_t>(::getpid());
}

} // namespace hipdnn_backend::cache::file_ops
