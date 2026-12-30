// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "tuning_overlay_test.hpp"
#include "TuningCacheStore.hpp"
#include "client_process.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <sstream>
#include <string>

using namespace TensileLite;

namespace
{
    const TuningRowTypes kHalfTypes{"f16_r", "f16_r", "f16_r", "f16_r", "f32_r"};
    const std::string    kStamp = "test-build";
    constexpr uint64_t   kUid   = std::numeric_limits<uint64_t>::max();

    ProblemOverride problem()
    {
        ProblemOverride key;
        key.m = key.colStrideA = key.colStrideC = key.colStrideD = 64;
        key.n = key.k = key.colStrideB = 128;
        key.batchSize                  = 1;
        key.archName                   = "gfx942";
        key.cuCount                    = 304;
        key.inputTypeA = key.inputTypeB = key.outputTypeC = key.outputTypeD
            = rocisa::DataType::Half;
        key.computeType = rocisa::DataType::Float;
        return key;
    }

    TuningOverlay winner()
    {
        TuningOverlay edit;
        edit.solutionUid       = kUid;
        edit.setting           = {0, kTunableParameters.front().minimum};
        edit.measurementSha256 = std::string(64, 'a');
        edit.baselineMedianUs  = 10;
        edit.editedMedianUs    = 9.123456789012345;
        edit.noiseFloorPct     = 1;
        edit.dispersionLog     = 0.02;
        return edit;
    }

    TunedEntry cacheEntry(const TuningOverlay& edit = winner())
    {
        TunedEntry entry;
        entry.solutionIndex = 17;
        entry.kernelName    = "original";
        entry.solutionName  = "solution";
        entry.schemaVersion = TuningSchemaVersion::V1;
        entry.budgetMs      = 0;
        entry.winnerTimeUs  = edit.editedMedianUs;
        entry.overlay       = std::make_shared<TuningOverlay>(edit);
        return entry;
    }

    std::string writeRow(const TunedEntry& entry = cacheEntry())
    {
        return formatTuningRow(problem(), kHalfTypes, entry, kStamp);
    }

    TunedEntry readRow(const std::string&     csv,
                       bool                   enabled = true,
                       const std::string&     stamp   = kStamp,
                       const ProblemOverride& key     = problem())
    {
        OverrideMap        map;
        std::istringstream input(csv);
        EXPECT_EQ(loadTuningRows(input, map, stamp, enabled).accepted, 1u);
        const auto found = map.find(key);
        EXPECT_EQ(found.size(), 1u);
        return found.empty() ? TunedEntry{} : found.front();
    }

    using Cells = std::map<std::string, std::string>;

    Cells cellsOf(const std::string& csv)
    {
        const auto         newline = csv.find('\n');
        std::istringstream header(csv.substr(0, newline));
        std::istringstream values(csv.substr(newline + 1, csv.size() - newline - 2));
        header >> std::ws;
        Cells row;
        for(std::string name; std::getline(header, name, ',');)
            EXPECT_TRUE(std::getline(values, row[name], ',')) << name;
        return row;
    }

    // A recomputed checksum lets malformed data reach the field checks. The
    // original checksum tests whether an otherwise valid change is detected.
    std::string csvOf(const Cells& row, bool recompute)
    {
        std::ostringstream header, values;
        values.imbue(std::locale::classic());
        uint64_t checksum = 0xcbf29ce484222325ULL;
        for(const auto& [name, value] : row)
        {
            if(name == "overlay_checksum")
                continue;
            header << name << ',';
            values << value << ',';
            for(unsigned char byte : name + '\0' + value + '\0')
                checksum = (checksum ^ byte) * 0x100000001b3ULL;
        }
        header << "overlay_checksum";
        if(recompute)
            values << std::hex << std::setfill('0') << std::setw(16) << checksum;
        else
            values << row.at("overlay_checksum");
        return header.str() + '\n' + values.str() + '\n';
    }

    TEST(OverlayTuningStore, ReadsTheKintsugiExport)
    {
        auto key = problem();
        key.m = key.n = key.k = 2048;
        key.colStrideA = key.colStrideB = key.colStrideC = key.colStrideD = 2048;
        key.computeInputTypeA = key.computeInputTypeB = static_cast<int32_t>(key.inputTypeA);
        key.epilogue                                  = 1;
        key.biasType = key.auxType = 2;
        key.archName               = "gfx1201";
        key.cuCount                = 32;

        const auto row   = cellsOf(kOverlayCsv);
        const auto entry = readRow(kOverlayCsv, true, "fixture-build", key);
        ASSERT_TRUE(entry.overlay);
        EXPECT_EQ(entry.schemaVersion, TuningSchemaVersion::V1);
        EXPECT_EQ(entry.solutionIndex, 10710);
        EXPECT_EQ(entry.kernelName, row.at("kernel_name"));
        EXPECT_FALSE(entry.solutionName);
        EXPECT_EQ(entry.requiredWorkspaceBytes, 0u);

        const auto& edit = *entry.overlay;
        EXPECT_EQ(edit.solutionUid, 849798722102ULL);
        EXPECT_EQ(edit.baselineMedianUs, 10.0);
        EXPECT_EQ(edit.editedMedianUs, 9.0);
        EXPECT_EQ(edit.noiseFloorPct, 1.0);
        EXPECT_EQ(edit.dispersionLog, 0.0);
        EXPECT_EQ(edit.measurementSha256, row.at("measurement_sha256"));
        EXPECT_FALSE(edit.bitwiseOk.has_value());
        ASSERT_LT(edit.setting.parameter, kTunableParameters.size());
        EXPECT_EQ(row.at(kTunableParameters[edit.setting.parameter].cacheColumn), "1");
        EXPECT_EQ(edit.setting.value, 1);
        EXPECT_FALSE(readRow(kOverlayCsv, false, "fixture-build", key).overlay);
    }

    TEST(OverlayTuningStore, RequiresExplicitOptInToReadOnlyCache)
    {
        using hipblaslt_clients::ScopedEnv;
        ScopedEnv mode("HIPBLASLT_TUNING_MODE", "cache");
        ScopedEnv path("HIPBLASLT_TUNING_CACHE_PATH", "unused");
        for(const char* value : {static_cast<const char*>(nullptr), "", "0", "true", "01", "1 "})
        {
            ScopedEnv disabled("HIPBLASLT_TUNING_OVERLAY", value);
            EXPECT_FALSE(TuningModeConfig::fromEnvironment(false).overlayEnabled);
        }
        ScopedEnv enabled("HIPBLASLT_TUNING_OVERLAY", "1");
        EXPECT_TRUE(TuningModeConfig::fromEnvironment(false).overlayEnabled);
        EXPECT_FALSE(TuningModeConfig::fromEnvironment(true).overlayEnabled);
        for(const char* other : {"off", "tune", "online", "unknown"})
        {
            ScopedEnv otherMode("HIPBLASLT_TUNING_MODE", other);
            EXPECT_FALSE(TuningModeConfig::fromEnvironment(false).overlayEnabled) << other;
        }
        ScopedEnv emptyPath("HIPBLASLT_TUNING_CACHE_PATH", "");
        EXPECT_FALSE(TuningModeConfig::fromEnvironment(false).overlayEnabled);
    }

    TEST(OverlayTuningStore, DisabledReaderKeepsTheIncumbent)
    {
        const auto csv   = writeRow();
        const auto entry = readRow(csv, false);
        EXPECT_FALSE(entry.overlay);
        EXPECT_TRUE(entry.sameIdentity(cacheEntry()));
        EXPECT_EQ(entry.winnerTimeUs, winner().editedMedianUs);
        EXPECT_FALSE(entry.search);

        auto search     = cacheEntry();
        search.search   = TuningSearch{};
        const auto bare = writeRow(search);
        search.overlay.reset();
        EXPECT_EQ(bare, writeRow(search));
        EXPECT_EQ(cellsOf(bare).count("overlay_schema"), 0u);
        EXPECT_FALSE(readRow(bare).overlay);
    }

    TEST(OverlayTuningStore, LoadedCountReflectsTheLastRowForEachIncumbent)
    {
        const auto edited = writeRow();
        auto       plain  = cacheEntry();
        plain.overlay.reset();
        OverrideMap map;
        const auto  load = [&](const std::string& csv, bool enabled = true) {
            std::istringstream input(csv);
            loadTuningRows(input, map, kStamp, enabled);
            return map.overlayCount();
        };
        EXPECT_EQ(load(edited, false), 0u);
        EXPECT_EQ(load(edited + edited), 1u);
        auto other          = cacheEntry();
        other.solutionIndex = 42;
        EXPECT_EQ(load(writeRow(other)), 2u);
        EXPECT_EQ(load(writeRow(plain)), 1u);
        auto invalid             = cellsOf(writeRow(other));
        invalid.at("bitwise_ok") = "0";
        EXPECT_EQ(load(csvOf(invalid, true)), 0u);
        EXPECT_EQ(map.size(), 2u);
    }

    TEST(OverlayTuningStore, RoundTripsOnlyOneParameterAtBothLimits)
    {
        for(size_t index = 0; index < kTunableParameters.size(); ++index)
        {
            const auto& parameter = kTunableParameters[index];
            SCOPED_TRACE(parameter.name);
            for(int value : {parameter.minimum, parameter.maximum})
            {
                auto edit    = winner();
                edit.setting = {index, value};
                if(value == parameter.maximum)
                    edit.bitwiseOk = true;
                const auto csv   = writeRow(cacheEntry(edit));
                const auto cells = cellsOf(csv);
                EXPECT_EQ(cells.at("schema_version"), "1");
                EXPECT_EQ(cells.at("overlay_schema"), "1");
                EXPECT_EQ(cells.count("search_workspace"), 0u);
                for(const auto& other : kTunableParameters)
                    EXPECT_EQ(cells.at(other.cacheColumn),
                              &other == &parameter ? std::to_string(value) : "");
                const auto entry = readRow(csv);
                ASSERT_TRUE(entry.overlay);
                EXPECT_TRUE(entry.sameIdentity(cacheEntry()));
                EXPECT_EQ(entry.overlay->setting.parameter, index);
                EXPECT_EQ(entry.overlay->setting.value, value);
                EXPECT_EQ(entry.overlay->solutionUid, kUid);
                EXPECT_EQ(entry.overlay->bitwiseOk, edit.bitwiseOk);
                EXPECT_EQ(entry.overlay->editedMedianUs, edit.editedMedianUs);
                EXPECT_EQ(writeRow(entry), csv);
            }
        }
    }

    TEST(OverlayTuningStore, ProbeAndLaunchSetOnlyTheSupportedParameter)
    {
        static_assert(std::size(kBindings) == kTunableParameters.size());
        for(size_t index = 0; index < kTunableParameters.size(); ++index)
        {
            const auto& parameter = kTunableParameters[index];
            SCOPED_TRACE(parameter.name);
            TestSupport args;
            args.*kBindings[index].enabled = true;
            const auto support             = tuningSupport(args);
            for(int value :
                {parameter.minimum, (parameter.minimum + parameter.maximum) / 2, parameter.maximum})
            {
                const TuningOverride setting{index, value};
                const auto           probe = setting.asTuning<TestTuning>();
                TestTuning           params;
                setting.applyTo(params);
                for(size_t other = 0; other < std::size(kBindings); ++other)
                {
                    EXPECT_EQ(support[other], other == index);
                    EXPECT_EQ(probe.*kBindings[other].value, other == index ? value : 0);
                    EXPECT_EQ(params.*kBindings[other].value, other == index ? value : 0);
                }
            }
        }
    }

    TEST(OverlayTuningStore, RejectsMissingCombinedAndOutOfRangeSettings)
    {
        auto empty = cellsOf(writeRow());
        empty.at(kTunableParameters.front().cacheColumn).clear();
        EXPECT_FALSE(readRow(csvOf(empty, true)).overlay);
        for(const auto& parameter : kTunableParameters)
        {
            SCOPED_TRACE(parameter.name);
            auto row = empty;
            for(const auto& invalid : {std::to_string(parameter.minimum - 1),
                                       std::to_string(int64_t(parameter.maximum) + 1),
                                       std::string("65537"),
                                       std::string("1junk")})
            {
                row.at(parameter.cacheColumn) = invalid;
                EXPECT_FALSE(readRow(csvOf(row, true)).overlay) << invalid;
            }
            row.at(parameter.cacheColumn) = std::to_string(parameter.minimum);
            for(const auto& other : kTunableParameters)
            {
                if(&other == &parameter)
                    continue;
                auto changed = row;
                changed.erase(other.cacheColumn);
                EXPECT_FALSE(readRow(csvOf(changed, true)).overlay);
                changed[other.cacheColumn] = std::to_string(other.minimum);
                EXPECT_FALSE(readRow(csvOf(changed, true)).overlay);
                changed[other.cacheColumn] = "0";
                EXPECT_FALSE(readRow(csvOf(changed, true)).overlay);
            }
        }
    }

    TEST(OverlayTuningStore, RequiresExactNonemptyRowBuildStamp)
    {
        const auto csv = writeRow();
        EXPECT_TRUE(readRow(csv, true, kStamp).overlay);
        for(const auto& stamp : {std::string{}, kStamp.substr(0, 8), kStamp + "-other"})
            EXPECT_FALSE(readRow(csv, true, stamp).overlay);
        auto row              = cellsOf(csv);
        row.at("git_version") = kStamp.substr(0, 8);
        EXPECT_FALSE(readRow(csvOf(row, true)).overlay);
        row.at("git_version").clear();
        EXPECT_FALSE(readRow(csvOf(row, true), true, "").overlay);
        EXPECT_FALSE(readRow("Git Version: " + kStamp + "\n" + csvOf(row, true)).overlay);
        row.erase("git_version");
        EXPECT_FALSE(readRow("Git Version: " + kStamp + "\n" + csvOf(row, true)).overlay);
    }

    TEST(OverlayTuningStore, ProbeCanRecordOnlyTheKernelName)
    {
        auto entry = cacheEntry();
        entry.solutionName.reset();
        const auto loaded = readRow(writeRow(entry));
        EXPECT_TRUE(loaded.sameIdentity(entry));
        EXPECT_TRUE(loaded.overlay);

        auto row = cellsOf(writeRow());
        row.at("kernel_name").clear();
        EXPECT_FALSE(readRow(csvOf(row, true)).overlay);
    }

    TEST(OverlayTuningStore, RequiresGainAboveBothMargins)
    {
        auto edit          = winner();
        edit.dispersionLog = -std::log(edit.editedMedianUs / edit.baselineMedianUs);
        EXPECT_FALSE(edit.valid());
        edit.dispersionLog    = 0;
        edit.baselineMedianUs = 100;
        edit.editedMedianUs   = 99;
        EXPECT_FALSE(edit.valid());
        edit.editedMedianUs = 98;
        EXPECT_TRUE(edit.valid());
        edit.bitwiseOk = false;
        EXPECT_FALSE(edit.valid());
    }

    TEST(OverlayTuningStore, InvalidMeasurementKeepsOrdinaryRowEvenWithCorrectChecksum)
    {
        const auto cells = cellsOf(writeRow());
        ASSERT_TRUE(readRow(csvOf(cells, true)).overlay);
        for(const auto& [column, value] : Cells{{"overlay_schema", "2"},
                                                {"solution_uid", "18446744073709551616"},
                                                {"measurement_sha256", std::string(64, 'x')},
                                                {"verifier", "fixture"},
                                                {"baseline_median_us", "nan"},
                                                {"edited_median_us", "9.0"},
                                                {"us", "9"},
                                                {"noise_floor_pct", "1junk"},
                                                {"dispersion_log", "1.5"},
                                                {"bitwise_ok", "0"}})
        {
            SCOPED_TRACE(column);
            auto row            = cells;
            row.at(column)      = value;
            const auto fallback = readRow(csvOf(row, true));
            EXPECT_FALSE(fallback.overlay);
            EXPECT_TRUE(fallback.sameIdentity(cacheEntry()));
        }
    }

    TEST(OverlayTuningStore, RequiresAnUnambiguousPeerOutputFlag)
    {
        auto row = cellsOf(writeRow());
        row.erase("peerD");
        EXPECT_FALSE(readRow(csvOf(row, true)).overlay);

        // Ordinary rows treat any nonzero number as true. The overlay needs a boolean.
        auto key     = problem();
        key.hasPeerD = true;
        row["peerD"] = "2";
        EXPECT_FALSE(readRow(csvOf(row, true), true, kStamp, key).overlay);
        row["peerD"] = "1";
        EXPECT_TRUE(readRow(csvOf(row, true), true, kStamp, key).overlay);
    }

    TEST(OverlayTuningStore, ChecksumCoversKeyIdentityAndEvidence)
    {
        const auto cells = cellsOf(writeRow());
        ASSERT_TRUE(readRow(csvOf(cells, false)).overlay);
        for(const auto& [column, value] : Cells{{"solution_uid", "1"},
                                                {"solution_index", "18"},
                                                {"kernel_name", "other"},
                                                {"solution_name", "new"},
                                                {"required_workspace", "64"},
                                                {"measurement_sha256", std::string(64, 'd')},
                                                {"baseline_median_us", "11"},
                                                {"noise_floor_pct", "2"},
                                                {"dispersion_log", "0"},
                                                {"bitwise_ok", "1"}})
        {
            SCOPED_TRACE(column);
            auto row       = cells;
            row.at(column) = value;
            auto csv       = csvOf(row, false);
            auto fallback  = readRow(csv);
            EXPECT_FALSE(fallback.overlay);
            EXPECT_TRUE(fallback.sameIdentity(readRow(csv, false)));
        }
        auto row    = cells;
        auto key    = problem();
        key.m       = 32;
        row.at("m") = "32";
        EXPECT_FALSE(readRow(csvOf(row, false), true, kStamp, key).overlay);
    }

    TEST(OverlayTuningStore, ChecksTheOriginalCellsBeforeCacheNormalization)
    {
        const auto csv  = writeRow();
        auto       crlf = csv;
        crlf.insert(crlf.find('\n'), "\r");
        crlf.insert(crlf.size() - 1, "\r");
        ASSERT_TRUE(readRow(crlf).overlay);

        auto padded = csv;
        padded.insert(padded.find(kStamp), " ");
        EXPECT_FALSE(readRow(padded).overlay);

        auto extra = csv;
        extra.insert(extra.find('\n'), ",");
        extra.insert(extra.size() - 1, ",");
        EXPECT_FALSE(readRow(extra).overlay);

        auto duplicate = csv;
        duplicate.insert(duplicate.find('\n'), ",git_version");
        duplicate.insert(duplicate.size() - 1, "," + kStamp);
        EXPECT_FALSE(readRow(duplicate).overlay);

        auto embedded = cellsOf(csv);
        embedded.at("kernel_name").push_back('\0');
        EXPECT_FALSE(readRow(csvOf(embedded, true)).overlay);
    }

    TEST(OverlayTuningStore, ApprovalRequiresMatchingSolutionAndWorkspaceAtLaunch)
    {
        const auto       entry = readRow(writeRow());
        ValidatedOverlay approval;
        TuningSupport    support{};
        support.fill(true);
        const auto launch = [&] {
            return approval.forLaunch(problem(), 17, "original", kUid, kUid, support, 16);
        };
        EXPECT_FALSE(launch());
        EXPECT_FALSE(approval.bind(problem(), entry, kUid, 0, 16, 15));
        EXPECT_FALSE(approval.bind(problem(), entry, kUid - 1, 0, 16, 16));
        ASSERT_EQ(approval.bind(problem(), entry, kUid, 0, 16, 16), 16u);
        ASSERT_TRUE(launch());
        EXPECT_EQ(launch()->parameter, entry.overlay->setting.parameter);
        EXPECT_EQ(launch()->value, entry.overlay->setting.value);
        EXPECT_FALSE(approval.forLaunch(problem(), 17, "original", 0, kUid, support, 16));
        EXPECT_FALSE(approval.forLaunch(problem(), 17, "original", kUid, kUid - 1, support, 16));
        EXPECT_FALSE(approval.forLaunch(problem(), 17, "original", kUid - 1, kUid, support, 16));
        EXPECT_FALSE(approval.forLaunch(problem(), 18, "original", kUid, kUid, support, 16));
        EXPECT_FALSE(approval.forLaunch(problem(), 17, "other", kUid, kUid, support, 16));
        EXPECT_FALSE(approval.forLaunch(problem(), 17, "original", kUid, kUid, support, 15));
        auto changed                  = problem();
        changed.uniformSummationOrder = 1;
        EXPECT_FALSE(approval.forLaunch(changed, 17, "original", kUid, kUid, support, 16));

        auto copy = approval;
        approval.reset();
        EXPECT_FALSE(launch());
        EXPECT_TRUE(copy);
        EXPECT_FALSE(copy.bind(problem(), readRow(writeRow(), false), kUid, 0, 16, 16));
        EXPECT_FALSE(copy);
    }

    TEST(OverlayTuningStore, MatchesTheMeasuredDeviceRatherThanOneFixedArchitecture)
    {
        auto key               = problem();
        key.archName           = "gfx1201";
        key.cuCount            = 64;
        const auto       csv   = formatTuningRow(key, kHalfTypes, cacheEntry(), kStamp);
        const auto       entry = readRow(csv, true, kStamp, key);
        ValidatedOverlay approval;
        ASSERT_EQ(approval.bind(key, entry, kUid, 0, 0, 0), 0u);
        TuningSupport support{};
        support.fill(true);
        const auto matches = [&] {
            return approval.forLaunch(key, 17, "original", kUid, kUid, support, 0) != nullptr;
        };
        EXPECT_TRUE(matches());
        --key.cuCount;
        EXPECT_FALSE(matches());
        ++key.cuCount;
        key.archName = "gfx1200";
        EXPECT_FALSE(matches());
    }

    TEST(OverlayTuningStore, ReservesWorkspaceForBothTheIncumbentAndTheEdit)
    {
        auto recorded                   = cacheEntry();
        recorded.requiredWorkspaceBytes = 64;
        const auto       entry          = readRow(writeRow(recorded));
        ValidatedOverlay approval;
        EXPECT_EQ(approval.bind(problem(), entry, kUid, 64, 32, 64), 64u);
        EXPECT_FALSE(approval.bind(problem(), entry, kUid, 64, 32, 63));
        EXPECT_FALSE(approval);
        EXPECT_EQ(approval.bind(problem(), entry, kUid, 64, 128, 128), 128u);
        EXPECT_FALSE(approval.bind(problem(), entry, kUid, 64, 128, 127));
        EXPECT_FALSE(approval);

        // Having enough space cannot fix a mismatch with the measured kernel.
        EXPECT_FALSE(approval.bind(problem(), entry, kUid, 32, 128, 128));
        EXPECT_FALSE(approval.bind(problem(), entry, kUid, 96, 128, 128));
    }

    TEST(OverlayTuningStore, RejectsIncompleteOrInvalidBindings)
    {
        ValidatedOverlay approval;
        const auto       bind = [&](const TunedEntry& entry) {
            return approval.bind(problem(), entry, kUid, 0, 0, 0);
        };
        EXPECT_EQ(bind(cacheEntry()), 0u);
        auto edit              = winner();
        edit.setting.parameter = kTunableParameters.size();
        EXPECT_FALSE(bind(cacheEntry(edit)));
        EXPECT_FALSE(approval);
        auto entry = cacheEntry();
        entry.kernelName.reset();
        EXPECT_FALSE(bind(entry));
        entry               = cacheEntry();
        entry.schemaVersion = TuningSchemaVersion::Legacy;
        EXPECT_FALSE(bind(entry));
        entry               = cacheEntry();
        entry.solutionIndex = -1;
        EXPECT_FALSE(bind(entry));
    }

    TEST(OverlayTuningStore, OnlyTheEditedParameterNeedsSupport)
    {
        for(size_t index = 0; index < kTunableParameters.size(); ++index)
        {
            const auto& parameter = kTunableParameters[index];
            SCOPED_TRACE(parameter.name);
            auto edit    = winner();
            edit.setting = {index, parameter.minimum};
            ValidatedOverlay approval;
            ASSERT_EQ(approval.bind(problem(), cacheEntry(edit), kUid, 0, 0, 0), 0u);
            TuningSupport support{};
            support[index] = true;
            EXPECT_TRUE(approval.forLaunch(problem(), 17, "original", kUid, kUid, support, 0));
            support.fill(true);
            support[index] = false;
            EXPECT_FALSE(approval.forLaunch(problem(), 17, "original", kUid, kUid, support, 0));
        }
    }

    TEST(OverlayTuningStore, AppliesOnlyToTheMeasuredScalarProfile)
    {
        const float one = 1, zero = 0;
        EXPECT_TRUE(ValidatedOverlay::matchesProfile(&one, &zero, false, true));
        EXPECT_FALSE(ValidatedOverlay::matchesProfile(&one, &zero, false, false));
        EXPECT_FALSE(ValidatedOverlay::matchesProfile(&one, &zero, true, true));
        EXPECT_FALSE(ValidatedOverlay::matchesProfile(&zero, &zero, false, true));
        EXPECT_FALSE(ValidatedOverlay::matchesProfile(&one, &one, false, true));
        EXPECT_FALSE(ValidatedOverlay::matchesProfile(nullptr, &zero, false, true));
        EXPECT_FALSE(ValidatedOverlay::matchesProfile(&one, nullptr, false, true));
    }

    TEST(OverlayTuningStore, PreservesFullKeyWithFnuzOutputs)
    {
        auto key              = problem();
        key.inputTypeA        = rocisa::DataType::BFloat8_fnuz;
        key.inputTypeB        = rocisa::DataType::Float8_fnuz;
        key.computeInputTypeA = static_cast<int32_t>(key.inputTypeA);
        key.computeInputTypeB = static_cast<int32_t>(key.inputTypeB);
        key.epilogue          = 4;
        key.hasBias = key.hasScaleA = key.hasScaleB = key.hasScaleC = key.hasScaleD = true;
        key.scaleAFormat = key.scaleBFormat = 1;
        key.uniformSummationOrder           = 1;
        for(auto output : {rocisa::DataType::Float8_fnuz, rocisa::DataType::BFloat8_fnuz})
        {
            const bool  fp8  = output == rocisa::DataType::Float8_fnuz;
            const auto* name = fp8 ? "f8_fnuz_r" : "bf8_fnuz_r";
            key.outputTypeC = key.outputTypeD = output;
            key.auxType                       = fp8 ? 1000 : 1001;
            const TuningRowTypes types{"bf8_fnuz_r", "f8_fnuz_r", name, name, "f32_r"};
            const auto           csv = formatTuningRow(key, types, cacheEntry(), kStamp);
            for(bool enabled : {false, true})
            {
                const auto entry = readRow(csv, enabled, kStamp, key);
                EXPECT_TRUE(entry.sameIdentity(cacheEntry()));
                ASSERT_EQ(bool(entry.overlay), enabled);
                if(enabled)
                    EXPECT_EQ(entry.overlay->solutionUid, kUid);
            }
        }
    }
} // namespace
