// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_plugin_sdk/CachePluginApi.h>

#include <libpq-fe.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// @file PostgresCachePlugin.cpp
/// @brief PostgreSQL cache-store plugin (`libhipdnn_cache_postgres`, RFC 0026 §8.3), built only
/// when `HIPDNN_CACHE_ENABLE_POSTGRES` is enabled. Serves `postgresql://` and `postgres://`
/// strictly through the public `CachePluginApi.h` C ABI with zero backend linkage.
namespace
{

using Clock = std::chrono::steady_clock;
using Digest = std::array<uint8_t, HIPDNN_CACHE_PLUGIN_DIGEST_BYTES>;

thread_local std::string t_lastError;
thread_local std::optional<Digest> t_justRefreshedByGet;

struct ResultDeleter
{
    void operator()(PGresult* result) const
    {
        PQclear(result);
    }
};
using Result = std::unique_ptr<PGresult, ResultDeleter>;

struct ConnectionDeleter
{
    void operator()(PGconn* connection) const
    {
        PQfinish(connection);
    }
};
using Connection = std::unique_ptr<PGconn, ConnectionDeleter>;

bool waitSocket(PGconn* connection, short events, Clock::time_point deadline)
{
    while(true)
    {
        const auto left
            = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
        if(left.count() <= 0)
        {
            return false;
        }
        pollfd descriptor{};
        descriptor.fd = PQsocket(connection);
        descriptor.events = events;
        const int ready = ::poll(&descriptor, 1, static_cast<int>(left.count()));
        if(ready > 0)
        {
            return true;
        }
        if(ready == 0)
        {
            return false;
        }
        if(errno != EINTR)
        {
            return false;
        }
    }
}

bool isValidTable(const std::string& table)
{
    return !table.empty() && table.size() <= 63
           && std::all_of(table.begin(), table.end(), [](char c) {
                  return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
              });
}

bool isState(const PGresult* result, const char* state)
{
    const char* actual = PQresultErrorField(result, PG_DIAG_SQLSTATE);
    return actual != nullptr && std::strcmp(actual, state) == 0;
}

constexpr const char* UNDEFINED_TABLE = "42P01";
constexpr const char* INSUFFICIENT_PRIVILEGE = "42501";
constexpr const char* READ_ONLY_TRANSACTION = "25006";
constexpr const char* LOCK_NOT_AVAILABLE = "55P03";
constexpr const char* QUERY_CANCELED = "57014";

int64_t lockKey(const uint8_t digest[HIPDNN_CACHE_PLUGIN_DIGEST_BYTES])
{
    uint64_t key = 0;
    for(size_t i = 0; i < sizeof(key); ++i)
    {
        key = (key << 8U) | digest[i];
    }
    return static_cast<int64_t>(key);
}

std::string bigEndian(int64_t value)
{
    std::string bytes(sizeof(value), '\0');
    auto bits = static_cast<uint64_t>(value);
    for(size_t i = 0; i < sizeof(value); ++i)
    {
        bytes[sizeof(value) - 1 - i] = static_cast<char>(bits & 0xFFU);
        bits >>= 8U;
    }
    return bytes;
}

int64_t readBigEndian(const char* bytes)
{
    uint64_t value = 0;
    for(size_t i = 0; i < sizeof(value); ++i)
    {
        value = (value << 8U) | static_cast<uint8_t>(bytes[i]);
    }
    return static_cast<int64_t>(value);
}

std::string redactUrl(const std::string& url)
{
    try
    {
        static const std::regex s_uriPassword(R"(^([A-Za-z][A-Za-z0-9+.-]*://[^:/@]*):[^@]*@)");
        static const std::regex s_keySecret(
            R"((password|passphrase|secret|token|api_key|apikey|access_key)(\s*=\s*)('[^']*'|"[^"]*"|[^&\s;]+))",
            std::regex_constants::ECMAScript | std::regex_constants::icase);
        const auto redacted = std::regex_replace(url, s_uriPassword, "$1:***@");
        return std::regex_replace(redacted, s_keySecret, "$1$2***");
    }
    catch(...)
    {
        return "<postgresql url>";
    }
}

struct StoreOptions
{
    std::string conninfo;
    std::string table = "hipdnn_cache_entries";
    /// Read deadline (`get`, `touch`): 100 ms (RFC 0026 §8.4 C9).
    std::chrono::milliseconds callTimeout{100};
    /// Write deadline (`put`, `remove`): 500 ms to absorb WAL fsync spikes (RFC 0026 §8.4 C9).
    std::chrono::milliseconds writeTimeout{500};
    std::chrono::milliseconds longCallTimeout{5000};
    std::chrono::milliseconds connectTimeout{1000};
    std::chrono::milliseconds mergeLockTimeout{200};
    size_t maxIdleConnections = 8;
    bool readOnly = false;
    bool dropOnDestroy = false;
};

std::optional<uint64_t> parsePositiveMillis(std::string_view text)
{
    if(text.empty())
    {
        return std::nullopt;
    }
    uint64_t value = 0;
    for(const char c : text)
    {
        if(c < '0' || c > '9')
        {
            return std::nullopt;
        }
        const auto digit = static_cast<uint64_t>(c - '0');
        if(value > (std::numeric_limits<uint64_t>::max() - digit) / 10U)
        {
            return std::nullopt;
        }
        value = value * 10U + digit;
    }
    return value > 0 ? std::optional<uint64_t>{value} : std::nullopt;
}

/// Extracts `hipdnn_*` store options from @p url's query string and strips them from the libpq
/// conninfo URI so libpq never rejects unknown parameters.
bool parseUrlOptions(const std::string& url, bool writable, StoreOptions& out)
{
    out = StoreOptions{};
    out.readOnly = !writable;

    const auto qPos = url.find('?');
    if(qPos == std::string::npos)
    {
        out.conninfo = url;
        return true;
    }

    const auto base = url.substr(0, qPos);
    auto tail = url.substr(qPos + 1);
    std::string fragment;
    if(const auto hashPos = tail.find('#'); hashPos != std::string::npos)
    {
        fragment = tail.substr(hashPos);
        tail = tail.substr(0, hashPos);
    }

    std::string keptQuery;
    size_t start = 0;
    while(start <= tail.size())
    {
        const auto end = std::min(tail.find('&', start), tail.size());
        const auto param = std::string_view(tail).substr(start, end - start);
        start = end + 1;
        if(param.empty())
        {
            continue;
        }
        const auto eq = param.find('=');
        const auto key = eq == std::string_view::npos ? param : param.substr(0, eq);
        const auto val = eq == std::string_view::npos ? std::string_view{} : param.substr(eq + 1);

        if(key == "hipdnn_table")
        {
            out.table = std::string(val);
            if(!isValidTable(out.table))
            {
                t_lastError = "invalid hipdnn_table identifier";
                return false;
            }
        }
        else if(key == "hipdnn_timeout_ms")
        {
            const auto ms = parsePositiveMillis(val);
            if(!ms)
            {
                t_lastError = "invalid hipdnn_timeout_ms";
                return false;
            }
            const std::chrono::milliseconds d(*ms);
            out.callTimeout = d;
            out.writeTimeout = d;
            out.longCallTimeout = std::max(out.longCallTimeout, d);
            out.connectTimeout = std::max(out.connectTimeout, d);
        }
        else if(key == "hipdnn_read_timeout_ms")
        {
            const auto ms = parsePositiveMillis(val);
            if(!ms)
            {
                t_lastError = "invalid hipdnn_read_timeout_ms";
                return false;
            }
            out.callTimeout = std::chrono::milliseconds(*ms);
        }
        else if(key == "hipdnn_write_timeout_ms")
        {
            const auto ms = parsePositiveMillis(val);
            if(!ms)
            {
                t_lastError = "invalid hipdnn_write_timeout_ms";
                return false;
            }
            out.writeTimeout = std::chrono::milliseconds(*ms);
        }
        else if(key == "hipdnn_drop_on_destroy")
        {
            out.dropOnDestroy = (val == "1" || val == "true");
        }
        else
        {
            if(!keptQuery.empty())
            {
                keptQuery.push_back('&');
            }
            keptQuery.append(param.data(), param.size());
        }
    }

    out.conninfo = base;
    if(!keptQuery.empty())
    {
        out.conninfo.push_back('?');
        out.conninfo.append(keptQuery);
    }
    out.conninfo.append(fragment);
    return true;
}

class PostgresPluginStore
{
public:
    explicit PostgresPluginStore(StoreOptions options)
        : _options(std::move(options))
        , _description("postgresql store " + redactUrl(_options.conninfo) + " table "
                       + _options.table)
        , _readOnly(_options.readOnly)
    {
    }

    ~PostgresPluginStore()
    {
        if(_options.dropOnDestroy && !_readOnly.load())
        {
            (void)dropTable();
        }
    }

    const char* describe() const noexcept
    {
        return _description.c_str();
    }

    hipdnnCacheStoreStatus_t get(const hipdnnCacheStoreAddress_t& address,
                                 hipdnnCacheStoreValue_t& out)
    {
        try
        {
            Session session(*this, _options.callTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            const auto& t = _options.table;
            const std::string refreshing
                = "WITH touched AS (UPDATE " + t
                  + " SET last_use = clock_timestamp() WHERE namespace = $1 AND digest = $2 AND"
                    " last_use < clock_timestamp() - interval '1 hour')"
                    " SELECT value FROM "
                  + t + " WHERE namespace = $1 AND digest = $2";
            const std::string plain
                = "SELECT value FROM " + t + " WHERE namespace = $1 AND digest = $2";
            const std::string_view ns(address.name_space, address.name_space_size);
            const std::string_view digest(reinterpret_cast<const char*>(address.digest),
                                          HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
            const bool readOnly = _readOnly.load();
            auto status = HIPDNN_CACHE_STORE_FAILED;
            auto result
                = session.run(readOnly ? plain.c_str() : refreshing.c_str(), {ns, digest}, status);
            if(status == HIPDNN_CACHE_STORE_READ_ONLY && !readOnly)
            {
                result = session.run(plain.c_str(), {ns, digest}, status);
            }
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return result && isState(result.get(), UNDEFINED_TABLE) ? HIPDNN_CACHE_STORE_MISS
                                                                        : status;
            }
            if(PQntuples(result.get()) == 0)
            {
                return HIPDNN_CACHE_STORE_MISS;
            }
            const auto len = static_cast<size_t>(PQgetlength(result.get(), 0, 0));
            const auto* raw = reinterpret_cast<const uint8_t*>(PQgetvalue(result.get(), 0, 0));
            auto* held = result.release();
            out.data = len == 0 ? nullptr : raw;
            out.size = len;
            out.release_context = held;
            if(!_readOnly.load())
            {
                Digest d{};
                std::memcpy(d.data(), address.digest, HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
                t_justRefreshedByGet = d;
            }
            return HIPDNN_CACHE_STORE_OK;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    static void releaseValue(void* releaseContext) noexcept
    {
        if(releaseContext != nullptr)
        {
            PQclear(static_cast<PGresult*>(releaseContext));
        }
    }

    hipdnnCacheStoreStatus_t put(const hipdnnCacheStoreAddress_t& address,
                                 const void* data,
                                 size_t sizeBytes,
                                 hipdnnCacheStorePutMode_t mode)
    {
        if(_readOnly.load())
        {
            return HIPDNN_CACHE_STORE_READ_ONLY;
        }
        try
        {
            Session session(*this, _options.writeTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            if(const auto status = ensureTable(session); status != HIPDNN_CACHE_STORE_OK)
            {
                return status;
            }
            const std::string conflict
                = mode == HIPDNN_CACHE_STORE_PUT_IF_ABSENT
                      ? " ON CONFLICT (namespace, digest) DO NOTHING"
                      : " ON CONFLICT (namespace, digest) DO UPDATE SET value = EXCLUDED.value,"
                        " pinned = EXCLUDED.pinned, size = EXCLUDED.size,"
                        " last_use = EXCLUDED.last_use";
            const std::string sql = "INSERT INTO " + _options.table
                                    + " (namespace, digest, pinned, value, size)"
                                      " VALUES ($1, $2, $3, $4, $5)"
                                    + conflict;
            const std::string_view ns(address.name_space, address.name_space_size);
            const std::string_view digest(reinterpret_cast<const char*>(address.digest),
                                          HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
            const char pinned = address.pinned != 0 ? 1 : 0;
            const auto size = bigEndian(static_cast<int64_t>(sizeBytes));
            const char emptyByte = 0;
            const char* payloadPtr
                = (data != nullptr && sizeBytes > 0) ? static_cast<const char*>(data) : &emptyByte;
            auto status = HIPDNN_CACHE_STORE_FAILED;
            const auto result = session.run(sql.c_str(),
                                            {ns,
                                             digest,
                                             std::string_view(&pinned, 1),
                                             std::string_view(payloadPtr, sizeBytes),
                                             size},
                                            status);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return status;
            }
            if(mode == HIPDNN_CACHE_STORE_PUT_IF_ABSENT
               && std::strcmp(PQcmdTuples(result.get()), "0") == 0)
            {
                return HIPDNN_CACHE_STORE_EXISTS;
            }
            return HIPDNN_CACHE_STORE_OK;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    hipdnnCacheStoreStatus_t merge(const hipdnnCacheStoreAddress_t& address,
                                   hipdnnCacheStoreMergeResolveFn_t resolve,
                                   void* resolveContext)
    {
        if(_readOnly.load())
        {
            return HIPDNN_CACHE_STORE_READ_ONLY;
        }
        try
        {
            Session session(*this, _options.longCallTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            if(const auto status = ensureTable(session); status != HIPDNN_CACHE_STORE_OK)
            {
                return status;
            }
            const auto fail = [&session](hipdnnCacheStoreStatus_t status) {
                session.discard();
                return status;
            };

            if(const auto status = session.exec("BEGIN"); status != HIPDNN_CACHE_STORE_OK)
            {
                return fail(status);
            }
            const std::string lockTimeout = "SET LOCAL lock_timeout = '"
                                            + std::to_string(_options.mergeLockTimeout.count())
                                            + "ms'";
            if(const auto status = session.exec(lockTimeout.c_str());
               status != HIPDNN_CACHE_STORE_OK)
            {
                return fail(status);
            }
            const auto key = bigEndian(lockKey(address.digest));
            if(const auto status = session.exec("SELECT pg_advisory_xact_lock($1::bigint)", {key});
               status != HIPDNN_CACHE_STORE_OK)
            {
                return fail(status);
            }

            const std::string_view ns(address.name_space, address.name_space_size);
            const std::string_view digest(reinterpret_cast<const char*>(address.digest),
                                          HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
            const std::string select
                = "SELECT value FROM " + _options.table + " WHERE namespace = $1 AND digest = $2";
            auto status = HIPDNN_CACHE_STORE_FAILED;
            const auto existing = session.run(select.c_str(), {ns, digest}, status);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return fail(status);
            }

            const bool hasExisting = PQntuples(existing.get()) > 0;
            const void* existingData = hasExisting ? PQgetvalue(existing.get(), 0, 0) : nullptr;
            const size_t existingSize
                = hasExisting ? static_cast<size_t>(PQgetlength(existing.get(), 0, 0)) : 0U;

            const void* nextData = nullptr;
            size_t nextSize = 0;
            const int decision = resolve(resolveContext,
                                         hasExisting ? 1 : 0,
                                         existingData,
                                         existingSize,
                                         &nextData,
                                         &nextSize);
            if(decision < 0)
            {
                return fail(HIPDNN_CACHE_STORE_FAILED);
            }
            if(decision > 0)
            {
                const std::string upsert
                    = "INSERT INTO " + _options.table
                      + " (namespace, digest, pinned, value, size) VALUES ($1, $2, $3, $4, $5)"
                        " ON CONFLICT (namespace, digest) DO UPDATE SET value = EXCLUDED.value,"
                        " pinned = EXCLUDED.pinned, size = EXCLUDED.size,"
                        " last_use = EXCLUDED.last_use";
                const char pinned = address.pinned != 0 ? 1 : 0;
                const auto size = bigEndian(static_cast<int64_t>(nextSize));
                const char emptyByte = 0;
                const char* payloadPtr = (nextData != nullptr && nextSize > 0)
                                             ? static_cast<const char*>(nextData)
                                             : &emptyByte;
                session.run(upsert.c_str(),
                            {ns,
                             digest,
                             std::string_view(&pinned, 1),
                             std::string_view(payloadPtr, nextSize),
                             size},
                            status);
                if(status != HIPDNN_CACHE_STORE_OK)
                {
                    return fail(status);
                }
            }
            if(const auto committed = session.exec("COMMIT"); committed != HIPDNN_CACHE_STORE_OK)
            {
                return fail(committed);
            }
            return HIPDNN_CACHE_STORE_OK;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    hipdnnCacheStoreStatus_t remove(const hipdnnCacheStoreAddress_t& address)
    {
        if(_readOnly.load())
        {
            return HIPDNN_CACHE_STORE_READ_ONLY;
        }
        try
        {
            Session session(*this, _options.writeTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            const std::string sql
                = "DELETE FROM " + _options.table + " WHERE namespace = $1 AND digest = $2";
            const std::string_view ns(address.name_space, address.name_space_size);
            const std::string_view digest(reinterpret_cast<const char*>(address.digest),
                                          HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
            auto status = HIPDNN_CACHE_STORE_FAILED;
            const auto result = session.run(sql.c_str(), {ns, digest}, status);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return result && isState(result.get(), UNDEFINED_TABLE) ? HIPDNN_CACHE_STORE_MISS
                                                                        : status;
            }
            return std::strcmp(PQcmdTuples(result.get()), "0") == 0 ? HIPDNN_CACHE_STORE_MISS
                                                                    : HIPDNN_CACHE_STORE_OK;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    void touch(const hipdnnCacheStoreAddress_t& address)
    {
        if(_readOnly.load())
        {
            return;
        }
        Digest d{};
        std::memcpy(d.data(), address.digest, HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
        if(t_justRefreshedByGet && *t_justRefreshedByGet == d)
        {
            t_justRefreshedByGet.reset();
            return;
        }
        try
        {
            Session session(*this, _options.callTimeout);
            if(!session.connected())
            {
                return;
            }
            const std::string sql = "UPDATE " + _options.table
                                    + " SET last_use = clock_timestamp()"
                                      " WHERE namespace = $1 AND digest = $2"
                                      " AND last_use < clock_timestamp() - interval '1 hour'";
            const std::string_view ns(address.name_space, address.name_space_size);
            const std::string_view digest(reinterpret_cast<const char*>(address.digest),
                                          HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
            auto ignored = HIPDNN_CACHE_STORE_FAILED;
            (void)session.run(sql.c_str(), {ns, digest}, ignored);
        }
        catch(...)
        {
            return;
        }
    }

    hipdnnCacheStoreStatus_t enumerate(const char* nameSpace,
                                       size_t nameSpaceSize,
                                       hipdnnCacheStoreEnumerateFn_t sink,
                                       void* enumerateContext)
    {
        try
        {
            Session session(*this, _options.longCallTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            const std::string sql
                = "SELECT digest FROM " + _options.table + " WHERE namespace = $1";
            const std::string_view ns(nameSpace, nameSpaceSize);
            auto status = HIPDNN_CACHE_STORE_FAILED;
            const auto result = session.run(sql.c_str(), {ns}, status);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return result && isState(result.get(), UNDEFINED_TABLE) ? HIPDNN_CACHE_STORE_OK
                                                                        : status;
            }
            const int rows = PQntuples(result.get());
            for(int row = 0; row < rows; ++row)
            {
                if(PQgetlength(result.get(), row, 0)
                   != static_cast<int>(HIPDNN_CACHE_PLUGIN_DIGEST_BYTES))
                {
                    continue;
                }
                const auto* raw
                    = reinterpret_cast<const uint8_t*>(PQgetvalue(result.get(), row, 0));
                if(sink(enumerateContext, raw) == 0)
                {
                    return HIPDNN_CACHE_STORE_FAILED;
                }
            }
            return HIPDNN_CACHE_STORE_OK;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    hipdnnCacheStoreStatus_t usage(hipdnnCacheStoreUsage_t& out)
    {
        out = hipdnnCacheStoreUsage_t{};
        try
        {
            Session session(*this, _options.longCallTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            const std::string sql
                = "SELECT pinned, COALESCE(SUM(size), 0)::bigint, COUNT(*)::bigint"
                  " FROM "
                  + _options.table + " GROUP BY pinned";
            auto status = HIPDNN_CACHE_STORE_FAILED;
            const auto result = session.run(sql.c_str(), {}, status);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return result && isState(result.get(), UNDEFINED_TABLE) ? HIPDNN_CACHE_STORE_OK
                                                                        : status;
            }
            for(int row = 0; row < PQntuples(result.get()); ++row)
            {
                const bool pinned = *PQgetvalue(result.get(), row, 0) != 0;
                const auto bytes
                    = static_cast<uint64_t>(readBigEndian(PQgetvalue(result.get(), row, 1)));
                const auto entries
                    = static_cast<uint64_t>(readBigEndian(PQgetvalue(result.get(), row, 2)));
                (pinned ? out.pinned_bytes : out.rotating_bytes) = bytes;
                (pinned ? out.pinned_entries : out.rotating_entries) = entries;
            }
            return HIPDNN_CACHE_STORE_OK;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    hipdnnCacheStoreStatus_t prune(const hipdnnCacheStorePruneTarget_t& target,
                                   hipdnnCacheStorePruneResult_t& result)
    {
        result = hipdnnCacheStorePruneResult_t{};
        if(_readOnly.load())
        {
            return HIPDNN_CACHE_STORE_READ_ONLY;
        }
        try
        {
            Session session(*this, _options.longCallTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            const auto fail = [&session](hipdnnCacheStoreStatus_t status) {
                session.discard();
                return status;
            };
            if(const auto status = session.exec("BEGIN"); status != HIPDNN_CACHE_STORE_OK)
            {
                return fail(status);
            }
            auto status = HIPDNN_CACHE_STORE_FAILED;
            const auto locked = session.run(
                "SELECT pg_try_advisory_xact_lock(7234617306354239525)", {}, status, false);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return fail(status);
            }
            if(std::strcmp(PQgetvalue(locked.get(), 0, 0), "t") != 0)
            {
                session.exec("ROLLBACK");
                return HIPDNN_CACHE_STORE_TIMEOUT;
            }

            const auto& t = _options.table;
            const std::string sql
                = "WITH ranked AS ("
                  " SELECT namespace, digest, pinned, size,"
                  "  SUM(size) OVER (PARTITION BY pinned ORDER BY last_use DESC, digest"
                  "   ROWS UNBOUNDED PRECEDING) AS class_bytes,"
                  "  ROW_NUMBER() OVER (PARTITION BY pinned ORDER BY last_use DESC, digest)"
                  "   AS class_entries"
                  " FROM "
                  + t
                  + "),"
                    " kept_pinned AS ("
                    " SELECT COALESCE(SUM(size), 0) AS bytes, COUNT(*) AS entries FROM ranked"
                    " WHERE pinned AND class_bytes <= $1::bigint AND class_entries <= $2::bigint),"
                    " doomed AS ("
                    " SELECT r.namespace, r.digest FROM ranked r, kept_pinned k"
                    " WHERE (r.pinned AND (r.class_bytes > $1::bigint OR r.class_entries > "
                    "$2::bigint))"
                    " OR (NOT r.pinned AND (r.class_bytes > GREATEST($3::bigint - k.bytes, 0)"
                    " OR r.class_entries > GREATEST($4::bigint - k.entries, 0))))"
                    " DELETE FROM "
                  + t
                  + " e USING doomed d WHERE e.namespace = d.namespace AND e.digest = d.digest"
                    " RETURNING e.size";
            const auto asBigint = [](uint64_t value) {
                constexpr auto MAX = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
                return bigEndian(static_cast<int64_t>(std::min(value, MAX)));
            };
            const auto pinnedBytes = asBigint(target.pinned_max_bytes);
            const auto pinnedEntries = asBigint(target.pinned_max_entries);
            const auto maxBytes = asBigint(target.max_bytes);
            const auto maxEntries = asBigint(target.max_entries);
            const auto deleted = session.run(
                sql.c_str(), {pinnedBytes, pinnedEntries, maxBytes, maxEntries}, status);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                if(deleted && isState(deleted.get(), UNDEFINED_TABLE))
                {
                    session.exec("ROLLBACK");
                    result.remaining_known = 1U;
                    return HIPDNN_CACHE_STORE_OK;
                }
                return fail(status);
            }
            const std::string remainingSql = "SELECT pinned, COALESCE(SUM(size), 0)::bigint,"
                                             " COUNT(*)::bigint FROM "
                                             + t + " GROUP BY pinned";
            const auto remaining = session.run(remainingSql.c_str(), {}, status);
            if(status != HIPDNN_CACHE_STORE_OK)
            {
                return fail(status);
            }
            if(const auto committed = session.exec("COMMIT"); committed != HIPDNN_CACHE_STORE_OK)
            {
                return fail(committed);
            }
            for(int row = 0; row < PQntuples(remaining.get()); ++row)
            {
                const bool pinned = *PQgetvalue(remaining.get(), row, 0) != 0;
                const auto bytes
                    = static_cast<uint64_t>(readBigEndian(PQgetvalue(remaining.get(), row, 1)));
                const auto entries
                    = static_cast<uint64_t>(readBigEndian(PQgetvalue(remaining.get(), row, 2)));
                (pinned ? result.remaining.pinned_bytes : result.remaining.rotating_bytes) = bytes;
                (pinned ? result.remaining.pinned_entries : result.remaining.rotating_entries)
                    = entries;
            }
            result.remaining_known = 1U;
            for(int row = 0; row < PQntuples(deleted.get()); ++row)
            {
                ++result.removed_entries;
                result.removed_bytes
                    += static_cast<uint64_t>(readBigEndian(PQgetvalue(deleted.get(), row, 0)));
            }
            return HIPDNN_CACHE_STORE_OK;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    hipdnnCacheStoreStatus_t clear()
    {
        if(_readOnly.load())
        {
            return HIPDNN_CACHE_STORE_READ_ONLY;
        }
        try
        {
            Session session(*this, _options.longCallTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            const std::string sql = "DELETE FROM " + _options.table;
            auto status = HIPDNN_CACHE_STORE_FAILED;
            const auto result = session.run(sql.c_str(), {}, status);
            if(status != HIPDNN_CACHE_STORE_OK && result && isState(result.get(), UNDEFINED_TABLE))
            {
                return HIPDNN_CACHE_STORE_OK;
            }
            return status;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

private:
    class Session
    {
    public:
        Session(PostgresPluginStore& store, std::chrono::milliseconds timeout)
            : _store(store)
            , _timeout(timeout)
        {
            _connection = store.acquire(Clock::now() + store._options.connectTimeout, _status);
            restartDeadline();
        }

        ~Session()
        {
            if(_connection && _healthy)
            {
                _store.release(std::move(_connection));
            }
        }

        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;

        bool connected() const
        {
            return _connection != nullptr;
        }

        hipdnnCacheStoreStatus_t connectStatus() const
        {
            return _status;
        }

        Result run(const char* sql,
                   const std::vector<std::string_view>& params,
                   hipdnnCacheStoreStatus_t& status,
                   bool binaryResult = true)
        {
            auto* connection = _connection.get();
            std::vector<const char*> values;
            std::vector<int> lengths;
            std::vector<int> formats;
            values.reserve(params.size());
            lengths.reserve(params.size());
            formats.reserve(params.size());
            for(const auto& param : params)
            {
                values.push_back(param.data());
                lengths.push_back(static_cast<int>(param.size()));
                formats.push_back(1);
            }
            if(PQsendQueryParams(connection,
                                 sql,
                                 static_cast<int>(params.size()),
                                 nullptr,
                                 values.data(),
                                 lengths.data(),
                                 formats.data(),
                                 binaryResult ? 1 : 0)
               == 0)
            {
                return broken(status);
            }
            while(true)
            {
                const int flushed = PQflush(connection);
                if(flushed == 0)
                {
                    break;
                }
                if(flushed < 0 || !waitSocket(connection, POLLOUT, _deadline))
                {
                    return flushed < 0 ? broken(status) : timedOut(status);
                }
            }
            while(PQisBusy(connection) != 0)
            {
                if(!waitSocket(connection, POLLIN, _deadline))
                {
                    return timedOut(status);
                }
                if(PQconsumeInput(connection) == 0)
                {
                    return broken(status);
                }
            }
            Result last;
            while(auto* next = PQgetResult(connection))
            {
                last.reset(next);
            }
            if(!last)
            {
                return broken(status);
            }
            const auto resultStatus = PQresultStatus(last.get());
            if(resultStatus == PGRES_COMMAND_OK || resultStatus == PGRES_TUPLES_OK)
            {
                status = HIPDNN_CACHE_STORE_OK;
                return last;
            }
            if(isState(last.get(), LOCK_NOT_AVAILABLE) || isState(last.get(), QUERY_CANCELED))
            {
                status = HIPDNN_CACHE_STORE_TIMEOUT;
            }
            else if(isState(last.get(), INSUFFICIENT_PRIVILEGE)
                    || isState(last.get(), READ_ONLY_TRANSACTION))
            {
                _store._readOnly = true;
                status = HIPDNN_CACHE_STORE_READ_ONLY;
            }
            else
            {
                status = HIPDNN_CACHE_STORE_FAILED;
            }
            if(PQstatus(connection) != CONNECTION_OK)
            {
                _healthy = false;
            }
            return last;
        }

        hipdnnCacheStoreStatus_t exec(const char* sql,
                                      const std::vector<std::string_view>& params = {})
        {
            auto status = HIPDNN_CACHE_STORE_FAILED;
            run(sql, params, status);
            return status;
        }

        void discard()
        {
            _healthy = false;
        }

        void restartDeadline(std::chrono::milliseconds timeout)
        {
            _deadline = Clock::now() + timeout;
        }

        void restartDeadline()
        {
            restartDeadline(_timeout);
        }

    private:
        Result broken(hipdnnCacheStoreStatus_t& status)
        {
            _healthy = false;
            status = HIPDNN_CACHE_STORE_FAILED;
            return {};
        }

        Result timedOut(hipdnnCacheStoreStatus_t& status)
        {
            _healthy = false;
            status = HIPDNN_CACHE_STORE_TIMEOUT;
            return {};
        }

        PostgresPluginStore& _store;
        std::chrono::milliseconds _timeout;
        Clock::time_point _deadline;
        Connection _connection;
        hipdnnCacheStoreStatus_t _status = HIPDNN_CACHE_STORE_FAILED;
        bool _healthy = true;
    };

    Connection acquire(Clock::time_point deadline, hipdnnCacheStoreStatus_t& status)
    {
        if(!isValidTable(_options.table))
        {
            status = HIPDNN_CACHE_STORE_FAILED;
            return {};
        }
        {
            const std::lock_guard<std::mutex> lock(_poolMutex);
            if(!_idle.empty())
            {
                auto connection = std::move(_idle.back());
                _idle.pop_back();
                status = HIPDNN_CACHE_STORE_OK;
                return connection;
            }
        }

        const std::string serverOptions
            = "-c statement_timeout=" + std::to_string(_options.longCallTimeout.count());
        const std::array<const char*, 3> keywords{"dbname", "options", nullptr};
        const std::array<const char*, 3> values{
            _options.conninfo.c_str(), serverOptions.c_str(), nullptr};
        Connection connection(PQconnectStartParams(keywords.data(), values.data(), 1));
        auto* raw = connection.get();
        if(raw == nullptr || PQstatus(raw) == CONNECTION_BAD)
        {
            status = HIPDNN_CACHE_STORE_FAILED;
            return {};
        }
        auto polling = PGRES_POLLING_WRITING;
        while(polling != PGRES_POLLING_OK)
        {
            if(polling == PGRES_POLLING_FAILED)
            {
                status = HIPDNN_CACHE_STORE_FAILED;
                return {};
            }
            const short events = polling == PGRES_POLLING_READING ? POLLIN : POLLOUT;
            if(!waitSocket(raw, events, deadline))
            {
                status = HIPDNN_CACHE_STORE_TIMEOUT;
                return {};
            }
            polling = PQconnectPoll(raw);
        }
        PQsetNoticeProcessor(raw, [](void*, const char*) {}, nullptr);
        if(PQsetnonblocking(raw, 1) != 0)
        {
            status = HIPDNN_CACHE_STORE_FAILED;
            return {};
        }
        status = HIPDNN_CACHE_STORE_OK;
        return connection;
    }

    void release(Connection connection)
    {
        if(PQstatus(connection.get()) != CONNECTION_OK
           || PQtransactionStatus(connection.get()) != PQTRANS_IDLE)
        {
            return;
        }
        const std::lock_guard<std::mutex> lock(_poolMutex);
        if(_idle.size() < _options.maxIdleConnections)
        {
            _idle.push_back(std::move(connection));
        }
    }

    hipdnnCacheStoreStatus_t ensureTable(Session& session)
    {
        if(_tableReady.load())
        {
            return HIPDNN_CACHE_STORE_OK;
        }
        session.restartDeadline(_options.longCallTimeout);
        const auto& table = _options.table;
        const std::string create = "CREATE TABLE IF NOT EXISTS " + table
                                   + " (namespace text NOT NULL, digest bytea NOT NULL,"
                                     " pinned boolean NOT NULL, value bytea NOT NULL,"
                                     " size bigint NOT NULL,"
                                     " last_use timestamptz NOT NULL DEFAULT clock_timestamp(),"
                                     " PRIMARY KEY (namespace, digest))";
        const auto fail = [&session](hipdnnCacheStoreStatus_t status) {
            session.discard();
            return status;
        };
        if(const auto status = session.exec("BEGIN"); status != HIPDNN_CACHE_STORE_OK)
        {
            return fail(status);
        }
        if(const auto status = session.exec("SELECT pg_advisory_xact_lock(7234617306354239526)");
           status != HIPDNN_CACHE_STORE_OK)
        {
            return fail(status);
        }
        if(const auto status = session.exec(create.c_str()); status != HIPDNN_CACHE_STORE_OK)
        {
            return fail(status);
        }
        const std::string index
            = "CREATE INDEX IF NOT EXISTS " + table + "_lru ON " + table + " (pinned, last_use)";
        if(const auto status = session.exec(index.c_str()); status != HIPDNN_CACHE_STORE_OK)
        {
            return fail(status);
        }
        if(const auto status = session.exec("COMMIT"); status != HIPDNN_CACHE_STORE_OK)
        {
            return fail(status);
        }
        _tableReady = true;
        session.restartDeadline();
        return HIPDNN_CACHE_STORE_OK;
    }

    hipdnnCacheStoreStatus_t dropTable()
    {
        try
        {
            Session session(*this, _options.longCallTimeout);
            if(!session.connected())
            {
                return session.connectStatus();
            }
            const std::string sql = "DROP TABLE IF EXISTS " + _options.table;
            const auto status = session.exec(sql.c_str());
            _tableReady = false;
            return status;
        }
        catch(...)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }

    StoreOptions _options;
    std::string _description;
    std::mutex _poolMutex;
    std::vector<Connection> _idle;
    std::atomic<bool> _tableReady{false};
    std::atomic<bool> _readOnly{false};
};

// C-ABI entry callbacks forwarding to PostgresPluginStore.

hipdnnCacheStoreStatus_t
    pgGet(void* userData, const hipdnnCacheStoreAddress_t* address, hipdnnCacheStoreValue_t* out)
{
    return static_cast<PostgresPluginStore*>(userData)->get(*address, *out);
}

void pgRelease(void* /*userData*/, void* releaseContext)
{
    PostgresPluginStore::releaseValue(releaseContext);
}

hipdnnCacheStoreStatus_t pgPut(void* userData,
                               const hipdnnCacheStoreAddress_t* address,
                               const void* data,
                               size_t size,
                               hipdnnCacheStorePutMode_t mode)
{
    return static_cast<PostgresPluginStore*>(userData)->put(*address, data, size, mode);
}

hipdnnCacheStoreStatus_t pgRemove(void* userData, const hipdnnCacheStoreAddress_t* address)
{
    return static_cast<PostgresPluginStore*>(userData)->remove(*address);
}

void pgDestroy(void* userData)
{
    delete static_cast<PostgresPluginStore*>(userData);
}

hipdnnCacheStoreStatus_t pgMerge(void* userData,
                                 const hipdnnCacheStoreAddress_t* address,
                                 hipdnnCacheStoreMergeResolveFn_t resolve,
                                 void* resolveContext)
{
    return static_cast<PostgresPluginStore*>(userData)->merge(*address, resolve, resolveContext);
}

void pgTouch(void* userData, const hipdnnCacheStoreAddress_t* address)
{
    static_cast<PostgresPluginStore*>(userData)->touch(*address);
}

hipdnnCacheStoreStatus_t pgEnumerate(void* userData,
                                     const char* nameSpace,
                                     size_t nameSpaceSize,
                                     hipdnnCacheStoreEnumerateFn_t sink,
                                     void* enumerateContext)
{
    return static_cast<PostgresPluginStore*>(userData)->enumerate(
        nameSpace, nameSpaceSize, sink, enumerateContext);
}

hipdnnCacheStoreStatus_t pgUsage(void* userData, hipdnnCacheStoreUsage_t* out)
{
    return static_cast<PostgresPluginStore*>(userData)->usage(*out);
}

hipdnnCacheStoreStatus_t pgPrune(void* userData,
                                 const hipdnnCacheStorePruneTarget_t* target,
                                 hipdnnCacheStorePruneResult_t* result)
{
    return static_cast<PostgresPluginStore*>(userData)->prune(*target, *result);
}

hipdnnCacheStoreStatus_t pgClear(void* userData)
{
    return static_cast<PostgresPluginStore*>(userData)->clear();
}

const char* pgDescribe(void* userData)
{
    return static_cast<PostgresPluginStore*>(userData)->describe();
}

} // namespace

extern "C" {

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetName(const char** name)
{
    if(name == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *name = "hipdnn_cache_postgres";
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetVersion(const char** version)
{
    if(version == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *version = "1.0.0";
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetApiVersion(const char** version)
{
    if(version == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *version = "1.2.0";
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetType(hipdnnPluginType_t* type)
{
    if(type == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *type = HIPDNN_PLUGIN_TYPE_CACHE;
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT void hipdnnPluginGetLastErrorString(const char** errorStr)
{
    if(errorStr != nullptr)
    {
        *errorStr = t_lastError.c_str();
    }
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginSetLoggingCallback(hipdnnCallback_t /*cb*/)
{
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginSetLogLevel(hipdnnSeverity_t /*level*/)
{
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnCachePluginGetSchemes(const char** schemes)
{
    if(schemes == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *schemes = "postgresql;postgres";
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnCachePluginOpen(const char* url,
                                                                int writable,
                                                                hipdnnCacheStoreTable_t* table)
{
    if(url == nullptr || table == nullptr || table->struct_size < sizeof(hipdnnCacheStoreTable_t))
    {
        t_lastError = "invalid url or undersized table";
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }

    StoreOptions options;
    if(!parseUrlOptions(url, writable != 0, options))
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }

    std::unique_ptr<PostgresPluginStore> store;
    try
    {
        store = std::make_unique<PostgresPluginStore>(std::move(options));
    }
    catch(const std::bad_alloc&)
    {
        t_lastError = "out of memory";
        return HIPDNN_PLUGIN_STATUS_ALLOC_FAILED;
    }
    catch(...)
    {
        t_lastError = "failed to construct PostgreSQL store";
        return HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR;
    }

    uint32_t caps = HIPDNN_CACHE_STORE_CAP_PERSISTENT | HIPDNN_CACHE_STORE_CAP_SHARED_READ_SAFE
                    | HIPDNN_CACHE_STORE_CAP_SHARED_WRITE_SAFE | HIPDNN_CACHE_STORE_CAP_ENUMERABLE
                    | HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE;
    if(writable != 0)
    {
        caps |= HIPDNN_CACHE_STORE_CAP_WRITABLE;
    }

    std::memset(table, 0, sizeof(*table));
    table->struct_size = sizeof(*table);
    table->version = HIPDNN_CACHE_STORE_TABLE_VERSION;
    table->user_data = store.release();
    table->capabilities = caps;
    table->get = &pgGet;
    table->release = &pgRelease;
    table->put = &pgPut;
    table->remove = &pgRemove;
    table->destroy = &pgDestroy;
    table->merge = &pgMerge;
    table->touch = &pgTouch;
    table->enumerate = &pgEnumerate;
    table->usage = &pgUsage;
    table->prune = &pgPrune;
    table->clear = &pgClear;
    table->describe = &pgDescribe;
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

} // extern "C"
