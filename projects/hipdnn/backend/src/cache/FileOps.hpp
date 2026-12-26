// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/utilities/cache/CacheBytes.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

/// @file FileOps.hpp
/// @brief The few file system calls the file cache store needs that std::filesystem does not
/// offer: exclusive create, flush to stable storage, replacing rename, hard link, whole-file read
/// without mmap and a non-blocking exclusive lock (RFC 0026 §8.8). One implementation per
/// platform: FileOps.linux.cpp and FileOps.windows.cpp. No call throws or logs; each reports a
/// FileError, and lastErrorCode() gives the system error behind it.
namespace hipdnn_backend::cache::file_ops
{

enum class FileError
{
    OK,
    /// The file or a directory on its path does not exist (ENOENT, ENOTDIR).
    NOT_FOUND,
    /// The name already exists (EEXIST).
    EXISTS,
    /// The medium or directory refuses writes (EROFS, EACCES, EPERM).
    READ_ONLY,
    /// The file system or quota is full (ENOSPC, EDQUOT).
    NO_SPACE,
    /// The file system does not support the operation (hard links on FAT, some SMB servers).
    NOT_SUPPORTED,
    /// A lock is held by someone else, a sharing violation on Windows, or on Windows a create
    /// through a name pending deletion.
    BUSY,
    /// The file is larger than the caller's limit.
    TOO_LARGE,
    /// Any other failure.
    OTHER,
};

#if defined(_WIN32)
/// A Win32 HANDLE, which <windows.h> defines as void*. Spelled here so this header does not
/// need <windows.h>.
using NativeFileHandle = void*;
#else
using NativeFileHandle = int;
#endif

/// The value of a handle that owns nothing: INVALID_HANDLE_VALUE on Windows, -1 elsewhere.
inline NativeFileHandle invalidNativeFileHandle() noexcept
{
#if defined(_WIN32)
    return reinterpret_cast<NativeFileHandle>(static_cast<std::intptr_t>(-1));
#else
    return -1;
#endif
}

/// Owns one open file and closes it on destruction.
class FileHandle
{
public:
    FileHandle() = default;
    explicit FileHandle(NativeFileHandle handle) noexcept
        : _handle(handle)
    {
    }
    ~FileHandle()
    {
        close();
    }

    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;

    FileHandle(FileHandle&& other) noexcept
        : _handle(other._handle)
    {
        other._handle = invalidNativeFileHandle();
    }

    FileHandle& operator=(FileHandle&& other) noexcept
    {
        if(this != &other)
        {
            close();
            _handle = other._handle;
            other._handle = invalidNativeFileHandle();
        }
        return *this;
    }

    bool valid() const noexcept
    {
        return _handle != invalidNativeFileHandle();
    }

    NativeFileHandle get() const noexcept
    {
        return _handle;
    }

    /// Closes the file. Errors from close are ignored: every caller that needs its data on
    /// storage calls syncToStorage() first.
    void close() noexcept;

private:
    NativeFileHandle _handle = invalidNativeFileHandle();
};

#if defined(_WIN32)
/// Converts @p path to an extended-length Win32 path (`\\?\...` or `\\?\UNC\...`) so host
/// applications without a `longPathAware` manifest are not capped at `MAX_PATH`.
std::wstring extendedPath(const std::filesystem::path& path);
std::filesystem::path filesystemPath(const std::filesystem::path& path);
#else
inline const std::filesystem::path& filesystemPath(const std::filesystem::path& path) noexcept
{
    return path;
}
const std::filesystem::path& filesystemPath(const std::filesystem::path&&) = delete;
#endif

/// Creates one directory, mode 0700 on POSIX. Its parent must exist. An existing directory is
/// OK; a missing parent is NOT_FOUND.
FileError makeDirectory(const std::filesystem::path& directory) noexcept;

/// Creates @p file for writing, failing with EXISTS if the name exists (O_EXCL; CREATE_NEW).
FileError createExclusive(const std::filesystem::path& file, FileHandle& out) noexcept;

/// Writes every byte of @p bytes. On Linux refuses a request crossing RLIMIT_FSIZE before
/// issuing the first write, so a cache write need not trigger SIGXFSZ.
FileError writeAll(const FileHandle& file,
                   hipdnn_data_sdk::utilities::cache::ConstBytes bytes) noexcept;

/// Flushes the file's data to stable storage (fsync; FlushFileBuffers).
FileError syncToStorage(const FileHandle& file) noexcept;

/// True if the final path component of @p path is a symbolic link or Windows name-surrogate
/// reparse point (such as an NTFS directory junction or mount point; non-surrogate filter tags
/// like WCI, dedup, WOF, and Cloud Files are allowed). False if missing or a plain file/dir.
bool isReparseOrSymlink(const std::filesystem::path& path) noexcept;

/// Opens an existing regular file for reading. On Windows the file is opened with read, write
/// and delete sharing, so a concurrent replace succeeds. Creates nothing.
FileError openForRead(const std::filesystem::path& file, FileHandle& out) noexcept;

/// Reads the whole file with read() (ReadFile), never mmap. TOO_LARGE if it holds more than
/// @p maxBytes.
FileError readAll(const FileHandle& file, uint64_t maxBytes, std::vector<uint8_t>& out) noexcept;

/// Renames @p from over @p to, replacing it atomically. On Windows a POSIX-semantics replacing
/// rename, falling back to MoveFileExW where that is not supported. On Windows a sharing
/// violation or access denied means that another process holds one of the files open without
/// delete sharing (an antivirus scanner or an indexer, often just after the file was written) or
/// that the destination is pending deletion, not that the medium is read-only. Those are retried
/// with the delays Git for Windows uses, about 0.1 s at most, and then reported as BUSY. Path not
/// found, which some Windows hosts return for a moment when the destination was written just
/// before, is retried the same way and then reported as NOT_FOUND. READ_ONLY means the medium
/// refused the write.
FileError replaceFile(const std::filesystem::path& from, const std::filesystem::path& to) noexcept;

/// Creates @p newName as a hard link to @p existing. EXISTS if @p newName exists; NOT_SUPPORTED
/// if the file system has no hard links or the names are on different devices. Error mapping
/// otherwise as for replaceFile(), without its retries.
FileError linkFile(const std::filesystem::path& existing,
                   const std::filesystem::path& newName) noexcept;

/// Removes a file. NOT_FOUND if it does not exist.
FileError removeFile(const std::filesystem::path& file) noexcept;

/// Opens @p file for locking, creating it if missing. Never follows a final symlink.
FileError openLockFile(const std::filesystem::path& file, FileHandle& out) noexcept;

/// Takes an exclusive lock on the whole file without waiting (flock LOCK_EX | LOCK_NB;
/// LockFileEx LOCKFILE_FAIL_IMMEDIATELY). BUSY if another handle holds it.
FileError tryLockExclusive(const FileHandle& file) noexcept;

/// Releases a lock taken with tryLockExclusive().
void unlockFile(const FileHandle& file) noexcept;

/// The system error behind the most recent call on the calling thread that returns a FileError:
/// errno on Linux, GetLastError() on Windows. 0 when that call succeeded or failed without one
/// (a file of the wrong type, a size limit). Read it right after the call; the next call resets
/// it.
uint32_t lastErrorCode() noexcept;

/// The host name, reduced to [A-Za-z0-9-] and at most 32 characters, or "host" if unknown.
std::string hostName();

/// The current process ID.
uint64_t processId() noexcept;

} // namespace hipdnn_backend::cache::file_ops
