// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <miopen/db.hpp>
#include <miopen/db_record.hpp>
#include <miopen/errors.hpp>
#include <miopen/lock_file.hpp>
#include <miopen/logger.hpp>
#include <miopen/filesystem.hpp>
#include <miopen/secure_fs.hpp>
#include <miopen/unique_path.hpp>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <ios>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>
#include <sstream>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace miopen {

PlainTextDb::PlainTextDb(DbKinds db_kind_, const fs::path& filename_, bool is_system)
    : db_kind(db_kind_),
      disable_file_io(IsUserDbDisabled()),
      filename(filename_),
      lock_file(LockFile::Get(LockFilePath(filename_))),
      warning_if_unreadable(is_system)
{
    if(is_system)
    {
        MIOPEN_THROW("PlainTextDb class is not supported as system database. Use the ReadOnlyRamDb "
                     "class instead.");
    }

    if(!disable_file_io)
    {
        fs::path directory = filename.has_parent_path() ? filename.parent_path() : "";
        if(!directory.empty() && !EnsureSecureDirectory(directory))
        {
            MIOPEN_LOG_W("Unable to create a secure directory: " << directory);
            disable_file_io = true;
        }
    }
}

#define MIOPEN_VALIDATE_LOCK(lock)                       \
    do                                                   \
    {                                                    \
        if(!(lock))                                      \
            MIOPEN_THROW("Db lock has failed to lock."); \
    } while(false)

static std::chrono::seconds GetLockTimeout() { return std::chrono::seconds{60}; }

using exclusive_lock = std::unique_lock<LockFile>;
using shared_lock    = std::shared_lock<LockFile>;

std::optional<DbRecord> PlainTextDb::FindRecord(const std::string& key)
{
    if(disable_file_io)
        return {};
    const auto lock = shared_lock(lock_file, GetLockTimeout());
    MIOPEN_VALIDATE_LOCK(lock);
    return FindRecordUnsafe(key, nullptr);
}

bool PlainTextDb::StoreRecord(const DbRecord& record)
{
    if(disable_file_io)
        return true;
    const auto lock = exclusive_lock(lock_file, GetLockTimeout());
    MIOPEN_VALIDATE_LOCK(lock);
    return StoreRecordUnsafe(record);
}

bool PlainTextDb::UpdateRecord(DbRecord& record)
{
    if(disable_file_io)
        return true;
    const auto lock = exclusive_lock(lock_file, GetLockTimeout());
    MIOPEN_VALIDATE_LOCK(lock);
    return UpdateRecordUnsafe(record);
}

bool PlainTextDb::RemoveRecord(const std::string& key)
{
    if(disable_file_io)
        return true;
    const auto lock = exclusive_lock(lock_file, GetLockTimeout());
    MIOPEN_VALIDATE_LOCK(lock);
    return RemoveRecordUnsafe(key);
}

bool PlainTextDb::Remove(const std::string& key, const std::string& id)
{
    if(disable_file_io)
        return true;
    const auto lock = exclusive_lock(lock_file, GetLockTimeout());
    MIOPEN_VALIDATE_LOCK(lock);
    auto record = FindRecordUnsafe(key, nullptr);
    if(!record)
        return false;
    bool erased = record->EraseValues(id);
    if(!erased)
        return false;
    return StoreRecordUnsafe(*record);
}

std::optional<DbRecord> PlainTextDb::FindRecordUnsafe(const std::string& key, RecordPositions* pos)
{
    if(pos != nullptr)
    {
        pos->begin = -1;
        pos->end   = -1;
    }

    MIOPEN_LOG_I2("Looking for key " << key << " in file " << filename);
    if(!VerifySecureFile(filename))
        return {};

    std::ifstream file(filename, std::ios::binary);

    if(!file)
    {
        const auto log_level = IsWarningIfUnreadable() && !MIOPEN_DISABLE_SYSDB
                                   ? LoggingLevel::Warning
                                   : LoggingLevel::Info2;
        MIOPEN_LOG(log_level, "File is unreadable: " << filename);
        return {};
    }

    int n_line = 0;
    while(true)
    {
        std::string line;
        const auto line_begin = file.tellg();
        if(!std::getline(file, line))
            break;
        ++n_line;
        const auto next_line_begin = file.tellg();

        const auto key_size = line.find('=');
        const bool is_key   = (key_size != std::string::npos && key_size != 0);
        if(!is_key)
        {
            if(!line.empty()) // Do not blame empty lines.
            {
                MIOPEN_LOG_E("Ill-formed record: key not found: " << filename << "#" << n_line);
            }
            continue;
        }
        const auto current_key = line.substr(0, key_size);

        if(current_key != key)
        {
            continue;
        }
        MIOPEN_LOG_I2("Key match: " << current_key);
        const auto contents = line.substr(key_size + 1);

        if(contents.empty())
        {
            MIOPEN_LOG_E("None contents under the key: " << current_key << " form file " << filename
                                                         << "#" << n_line);
            continue;
        }
        MIOPEN_LOG_I2("Contents found: " << contents);

        DbRecord record(key);
        const bool is_parse_ok = record.ParseContents(contents);

        if(!is_parse_ok)
        {
            MIOPEN_LOG_E("Error parsing payload under the key: " << current_key << " form file "
                                                                 << filename << "#" << n_line);
            MIOPEN_LOG_E("Contents: " << contents);
        }
        // A record with matching key have been found.
        if(pos != nullptr)
        {
            pos->begin = line_begin;
            pos->end   = next_line_begin;
        }
        return record;
    }
    // Record was not found
    return {};
}

static void Copy(std::istream& from, std::ostream& to, std::streamoff count)
{
    constexpr auto buffer_size_limit = 4 * 1024 * 1024;
    const auto buffer_size           = std::min<std::streamoff>(buffer_size_limit, count);
    auto buffer                      = std::vector<char>(buffer_size, 0);
    auto left                        = count;

    while(left > 0 && !from.eof())
    {
        const auto to_read = std::min<std::streamoff>(left, buffer_size);
        from.read(buffer.data(), to_read);
        const auto read = from.gcount();
        to.write(buffer.data(), read);
        left -= read;
    }
}

bool PlainTextDb::FlushUnsafe(const DbRecord& record, const RecordPositions* pos)
{
    assert(pos);

    if(pos->begin < 0 || pos->end < 0)
    {
#ifndef _WIN32
        std::ostringstream oss(std::ios::binary);
        record.WriteContents(oss);
        const std::string data = oss.str();
        const int fd           = OpenSecureFile(filename, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if(fd == -1)
        {
            MIOPEN_LOG_E("File is unwritable: " << filename);
            return false;
        }
        std::size_t written = 0;
        while(written < data.size())
        {
            const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
            if(n < 0)
            {
                if(errno == EINTR)
                    continue;
                MIOPEN_LOG_E("Error writing to file: " << filename);
                ::close(fd);
                return false;
            }
            written += static_cast<std::size_t>(n);
        }
        ::close(fd);
#else
        std::ofstream file(filename, std::ios::app | std::ios::binary);
        if(!file)
        {
            MIOPEN_LOG_E("File is unwritable: " << filename);
            return false;
        }
        (void)file.tellp();
        record.WriteContents(file);
#endif
    }
    else
    {
        if(!VerifySecureFile(filename))
            return false;

        std::ifstream from(filename, std::ios::ate | std::ios::binary);

        if(!from)
        {
            MIOPEN_LOG_E("File is unreadable: " << filename);
            return false;
        }

        const auto temp_name = filename.parent_path() / (filename.filename().string() + ".temp." +
                                                         miopen::unique_path().string());

        const auto from_size = from.tellg();
        from.seekg(std::ios::beg);

#ifndef _WIN32
        std::ostringstream oss(std::ios::binary);
        Copy(from, oss, pos->begin);
        record.WriteContents(oss);
        from.seekg(pos->end);
        Copy(from, oss, from_size - pos->end);
        from.close();

        const std::string data = oss.str();
        const int fd           = OpenSecureFile(temp_name, O_WRONLY | O_CREAT | O_EXCL, 0600);
        if(fd == -1)
        {
            MIOPEN_LOG_E("Temp file is unwritable: " << temp_name);
            return false;
        }
        std::size_t written = 0;
        while(written < data.size())
        {
            const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
            if(n < 0)
            {
                if(errno == EINTR)
                    continue;
                MIOPEN_LOG_E("Error writing to temp file: " << temp_name);
                ::close(fd);
                std::error_code rm_ec;
                fs::remove(temp_name, rm_ec);
                return false;
            }
            written += static_cast<std::size_t>(n);
        }
        ::close(fd);
#else
        std::ofstream to(temp_name, std::ios::binary);

        if(!to)
        {
            MIOPEN_LOG_E("Temp file is unwritable: " << temp_name);
            return false;
        }

        Copy(from, to, pos->begin);
        record.WriteContents(to);
        from.seekg(pos->end);
        Copy(from, to, from_size - pos->end);

        from.close();
        to.close();
        if(!to)
        {
            MIOPEN_LOG_E("Error writing to temp file: " << temp_name);
            std::error_code rm_ec;
            fs::remove(temp_name, rm_ec);
            return false;
        }
#endif

        std::error_code ec;
        fs::rename(temp_name, filename, ec);
        if(ec)
        {
            MIOPEN_LOG_E("Failed to rename temp file '" << temp_name << "' to '" << filename
                                                        << "': " << ec.message());
            std::error_code rm_ec;
            fs::remove(temp_name, rm_ec);
            return false;
        }
    }
    return true;
}

bool PlainTextDb::StoreRecordUnsafe(const DbRecord& record)
{
    MIOPEN_LOG_I2("Storing record: " << record.key);
    RecordPositions pos;
    FindRecordUnsafe(record.key, &pos);
    return FlushUnsafe(record, &pos);
}

bool PlainTextDb::UpdateRecordUnsafe(DbRecord& record)
{
    RecordPositions pos;
    const auto old_record = FindRecordUnsafe(record.key, &pos);
    DbRecord new_record(record);
    if(old_record)
    {
        new_record.Merge(*old_record);
        MIOPEN_LOG_I2("Updating record: " << record.key);
    }
    else
    {
        MIOPEN_LOG_I2("Storing record: " << record.key);
    }
    bool result = FlushUnsafe(new_record, &pos);
    if(result)
        record = std::move(new_record);
    return result;
}

bool PlainTextDb::RemoveRecordUnsafe(const std::string& key)
{
    // Create empty record with same key and replace original with that
    // This will remove record
    MIOPEN_LOG_I("Removing record: " << key);
    RecordPositions pos;
    FindRecordUnsafe(key, &pos);
    const DbRecord empty_record(key);
    return FlushUnsafe(empty_record, &pos);
}

} // namespace miopen
