// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <string>
#include <unordered_map>
#include <unordered_set>

using namespace hipdnn_data_sdk::utilities;

namespace test_macro_expansion
{
HIPDNN_REGISTER_ENGINE(TEST_MACRO_SINGLE_ARG_ENGINE)

HIPDNN_REGISTER_ENGINE(TEST_MACRO_DUAL_ARG_ENGINE, "CustomDisplayName")

HIPDNN_REGISTER_ENGINE(TEST_MACRO_MATCHING_ARGS_ENGINE, "TEST_MACRO_MATCHING_ARGS_ENGINE")
} // namespace test_macro_expansion

class TestEngineNames : public ::testing::Test
{
};

TEST_F(TestEngineNames, MacroGeneratesCorrectConstants)
{
    EXPECT_STREQ(MIOPEN_ENGINE_NAME, "MIOPEN_ENGINE");
    EXPECT_STREQ(HIPBLASLT_ENGINE_NAME, "HIPBLASLT_ENGINE");

    EXPECT_EQ(MIOPEN_ENGINE_ID, engineNameToId("MIOPEN_ENGINE"));
    EXPECT_EQ(HIPBLASLT_ENGINE_ID, engineNameToId("HIPBLASLT_ENGINE"));
}

TEST_F(TestEngineNames, EngineIdToNameMappingConsistent)
{
    const auto& idToName = getEngineIdToNameMap();

    for(const auto& [id, name] : idToName)
    {
        const auto calculatedId = engineNameToId(name);
        EXPECT_EQ(id, calculatedId)
            << "ID mismatch for engine: " << name << " (stored: 0x" << std::hex << id
            << ", calculated: 0x" << calculatedId << std::dec << ")";
    }
}

TEST_F(TestEngineNames, IsEngineNameRegistered)
{
    EXPECT_TRUE(isEngineNameRegistered(MIOPEN_ENGINE_NAME));
    EXPECT_TRUE(isEngineNameRegistered(HIPBLASLT_ENGINE_NAME));

    EXPECT_FALSE(isEngineNameRegistered("UNKNOWN_ENGINE"));
    EXPECT_FALSE(isEngineNameRegistered("NOT_REGISTERED"));
    EXPECT_FALSE(isEngineNameRegistered(""));
}

TEST_F(TestEngineNames, GetEngineNameFromId)
{
    EXPECT_EQ(getEngineNameFromId(MIOPEN_ENGINE_ID), "MIOPEN_ENGINE");
    EXPECT_EQ(getEngineNameFromId(HIPBLASLT_ENGINE_ID), "HIPBLASLT_ENGINE");

    const int64_t nonExistentId = 0xDEADBEEF;
    EXPECT_THROW(getEngineNameFromId(nonExistentId), std::out_of_range);
}

TEST_F(TestEngineNames, TryGetEngineNameFromIdReturnsTheRegisteredName)
{
    const auto name = tryGetEngineNameFromId(HIP_MLOPS_ENGINE_ID);
    ASSERT_TRUE(name.has_value());
    EXPECT_EQ(*name, "HIP_MLOPS_ENGINE");
}

TEST_F(TestEngineNames, TryGetEngineNameFromIdReturnsNoValueForAnUnregisteredId)
{
    const int64_t unregisteredId = engineNameToId("TEST_TRY_GET_UNREGISTERED_ENGINE");
    ASSERT_FALSE(isEngineNameRegistered("TEST_TRY_GET_UNREGISTERED_ENGINE"));

    EXPECT_FALSE(tryGetEngineNameFromId(unregisteredId).has_value());
}

TEST_F(TestEngineNames, GetEngineNameFromIdReportsTheHexIdInTheThrownMessage)
{
    const int64_t unregisteredId = engineNameToId("TEST_THROWN_MESSAGE_UNREGISTERED_ENGINE");
    ASSERT_FALSE(isEngineNameRegistered("TEST_THROWN_MESSAGE_UNREGISTERED_ENGINE"));

    try
    {
        getEngineNameFromId(unregisteredId);
        FAIL() << "Expected std::out_of_range for an unregistered engine ID";
    }
    catch(const std::out_of_range& error)
    {
        const std::string message{error.what()};
        EXPECT_NE(message.find(formatEngineIdHex(unregisteredId)), std::string::npos)
            << "Message does not contain the hex ID: " << message;
    }
}

TEST_F(TestEngineNames, EngineNameOrHexReturnsTheRegisteredName)
{
    EXPECT_EQ(engineNameOrHex(MIOPEN_ENGINE_ID), "MIOPEN_ENGINE");
    EXPECT_EQ(engineNameOrHex(HIP_MLOPS_ENGINE_ID), "HIP_MLOPS_ENGINE");
}

TEST_F(TestEngineNames, EngineNameOrHexReturnsTheHexIdForAnUnregisteredId)
{
    const int64_t unregisteredId = engineNameToId("TEST_NAME_OR_HEX_UNREGISTERED_ENGINE");
    ASSERT_FALSE(isEngineNameRegistered("TEST_NAME_OR_HEX_UNREGISTERED_ENGINE"));

    EXPECT_EQ(engineNameOrHex(unregisteredId), formatEngineIdHex(unregisteredId));
}

TEST_F(TestEngineNames, RegisteredRocKEEngineHasStableNameAndId)
{
    EXPECT_STREQ(ROCKE_ENGINE_NAME, "ROCKE_ENGINE");
    EXPECT_EQ(ROCKE_ENGINE_ID, engineNameToId("ROCKE_ENGINE"));
    EXPECT_TRUE(isEngineNameRegistered(ROCKE_ENGINE_NAME));
    EXPECT_EQ(getEngineNameFromId(ROCKE_ENGINE_ID), "ROCKE_ENGINE");
}

TEST_F(TestEngineNames, EngineCountMatches)
{
    const auto& allEngines = getAllEngineNames();
    const auto& idToName = getEngineIdToNameMap();

    EXPECT_EQ(allEngines.size(), idToName.size())
        << "Mismatch between getAllEngineNames and getEngineIdToNameMap sizes";

    for(const auto& name : allEngines)
    {
        const auto id = engineNameToId(name);
        EXPECT_NE(idToName.find(id), idToName.end())
            << "Engine '" << name << "' is in getAllEngineNames but not in getEngineIdToNameMap";
    }
}

TEST_F(TestEngineNames, RegistrarSucceedsForNewUniqueName)
{
    EXPECT_NO_THROW(EngineRegistrar{"TEST_UNIQUE_ENGINE_FOR_REGISTRAR"});

    EXPECT_TRUE(isEngineNameRegistered("TEST_UNIQUE_ENGINE_FOR_REGISTRAR"));
    const auto id = engineNameToId("TEST_UNIQUE_ENGINE_FOR_REGISTRAR");
    EXPECT_EQ(getEngineNameFromId(id), "TEST_UNIQUE_ENGINE_FOR_REGISTRAR");
}

TEST_F(TestEngineNames, RegistrarThrowsOnDuplicateName)
{
    const std::string_view miopenName{MIOPEN_ENGINE_NAME};
    EXPECT_THROW(EngineRegistrar{miopenName}, std::runtime_error);
}

TEST_F(TestEngineNames, RegistrarDetectsCollision)
{
    const auto collisionId = engineNameToId("COLLISION_TEST_ENGINE");
    detail::getMutableEngineIdToNameMap()[collisionId] = "SOME_OTHER_ENGINE";

    EXPECT_THROW(EngineRegistrar{"COLLISION_TEST_ENGINE"}, std::runtime_error);

    detail::getMutableEngineIdToNameMap().erase(collisionId);
}

TEST_F(TestEngineNames, EnsureAllEngineNameToIdsBehaveTheSame)
{
    {
        const auto engineIdCString = engineNameToId(MIOPEN_ENGINE_NAME);
        const auto engineIdString = engineNameToId(std::string(MIOPEN_ENGINE_NAME));
        const auto engineIdStringView = engineNameToId(std::string_view(MIOPEN_ENGINE_NAME));

        EXPECT_EQ(engineIdCString, engineIdString);
        EXPECT_EQ(engineIdCString, engineIdStringView);
    }

    {
        const auto engineIdCString = engineNameToId(HIPBLASLT_ENGINE_NAME);
        const auto engineIdString = engineNameToId(std::string(HIPBLASLT_ENGINE_NAME));
        const auto engineIdStringView = engineNameToId(std::string_view(HIPBLASLT_ENGINE_NAME));

        EXPECT_EQ(engineIdCString, engineIdString);
        EXPECT_EQ(engineIdCString, engineIdStringView);
    }
}

TEST_F(TestEngineNames, EngineNameOrIdParsesRegisteredName)
{
    EXPECT_EQ(engineNameOrIdToId(MIOPEN_ENGINE_NAME), MIOPEN_ENGINE_ID);
}

TEST_F(TestEngineNames, EngineNameOrIdPrefersRegisteredNumericName)
{
    [[maybe_unused]] static const EngineRegistrar s_numericEngine("8675309");

    EXPECT_TRUE(isEngineNameRegistered("8675309"));
    EXPECT_EQ(engineNameOrIdToId("8675309"), engineNameToId("8675309"));
    EXPECT_NE(engineNameOrIdToId("8675309"), 8675309);
}

TEST_F(TestEngineNames, EngineNameOrIdParsesDecimalId)
{
    EXPECT_EQ(engineNameOrIdToId("12345"), 12345);
    EXPECT_EQ(engineNameOrIdToId("-18"), -18);
}

TEST_F(TestEngineNames, EngineNameOrIdParsesPlusSignedDecimalId)
{
    EXPECT_EQ(engineNameOrIdToId("+12345"), 12345);
}

TEST_F(TestEngineNames, EngineNameOrIdTreatsBarePlusAsName)
{
    EXPECT_EQ(engineNameOrIdToId("+"), engineNameToId("+"));
}

TEST_F(TestEngineNames, EngineNameOrIdTreatsASecondSignAsName)
{
    EXPECT_EQ(engineNameOrIdToId("+-5"), engineNameToId("+-5"));
    EXPECT_NE(engineNameOrIdToId("+-5"), -5);
    EXPECT_EQ(engineNameOrIdToId("++5"), engineNameToId("++5"));
}

// Every string yields an ID: a hex token too wide for 64 bits names an engine rather
// than being rejected or truncated.
TEST_F(TestEngineNames, EngineNameOrIdHashesAnOverflowingHexIdAsName)
{
    EXPECT_EQ(engineNameOrIdToId("0x1FFFFFFFFFFFFFFFF"), engineNameToId("0x1FFFFFFFFFFFFFFFF"));
}

TEST_F(TestEngineNames, EngineNameOrIdParsesHexId)
{
    EXPECT_EQ(engineNameOrIdToId("0x0000000000003039"), 12345);
    EXPECT_EQ(engineNameOrIdToId("0xffffffffffffffee"), -18);
}

TEST_F(TestEngineNames, EngineNameOrIdTreatsLeadingWhitespaceAsName)
{
    EXPECT_EQ(engineNameOrIdToId(" 12345"), engineNameToId(" 12345"));
    EXPECT_NE(engineNameOrIdToId(" 12345"), 12345);
}

TEST_F(TestEngineNames, MacroSingleArgGeneratesCorrectName)
{
    EXPECT_STREQ(test_macro_expansion::TEST_MACRO_SINGLE_ARG_ENGINE_NAME,
                 "TEST_MACRO_SINGLE_ARG_ENGINE");
}

TEST_F(TestEngineNames, MacroSingleArgGeneratesCorrectId)
{
    EXPECT_EQ(test_macro_expansion::TEST_MACRO_SINGLE_ARG_ENGINE_ID,
              engineNameToId("TEST_MACRO_SINGLE_ARG_ENGINE"));
}

TEST_F(TestEngineNames, MacroSingleArgRegistersEngine)
{
    EXPECT_TRUE(isEngineNameRegistered("TEST_MACRO_SINGLE_ARG_ENGINE"));
    EXPECT_EQ(getEngineNameFromId(test_macro_expansion::TEST_MACRO_SINGLE_ARG_ENGINE_ID),
              "TEST_MACRO_SINGLE_ARG_ENGINE");
}

TEST_F(TestEngineNames, MacroDualArgGeneratesCorrectName)
{
    EXPECT_STREQ(test_macro_expansion::TEST_MACRO_DUAL_ARG_ENGINE_NAME, "CustomDisplayName");
}

TEST_F(TestEngineNames, MacroDualArgGeneratesCorrectId)
{
    EXPECT_EQ(test_macro_expansion::TEST_MACRO_DUAL_ARG_ENGINE_ID,
              engineNameToId("CustomDisplayName"));
    EXPECT_NE(test_macro_expansion::TEST_MACRO_DUAL_ARG_ENGINE_ID,
              engineNameToId("TEST_MACRO_DUAL_ARG_ENGINE"));
}

TEST_F(TestEngineNames, MacroDualArgRegistersWithDisplayName)
{
    EXPECT_TRUE(isEngineNameRegistered("CustomDisplayName"));
    EXPECT_FALSE(isEngineNameRegistered("TEST_MACRO_DUAL_ARG_ENGINE"));
    EXPECT_EQ(getEngineNameFromId(test_macro_expansion::TEST_MACRO_DUAL_ARG_ENGINE_ID),
              "CustomDisplayName");
}

TEST_F(TestEngineNames, EngineNameOrIdToIdParsesPositiveDecimal)
{
    EXPECT_EQ(engineNameOrIdToId("12345"), 12345);
}

TEST_F(TestEngineNames, EngineNameOrIdToIdRecoversNegativeIdFromSignedHex)
{
    // The frontend serializes an unregistered negative ID (e.g. test plugin -18)
    // as two's-complement unsigned hex. strtoull + reinterpret must recover -18.
    EXPECT_EQ(engineNameOrIdToId("0xffffffffffffffee"), static_cast<int64_t>(-18));
}

TEST_F(TestEngineNames, EngineNameOrIdToIdParsesPositiveHex)
{
    EXPECT_EQ(engineNameOrIdToId("0x10"), 16);
    EXPECT_EQ(engineNameOrIdToId("0X1A2B"), 0x1A2B);
}

TEST_F(TestEngineNames, EngineNameOrIdToIdParsesPlainDecimalNegative)
{
    EXPECT_EQ(engineNameOrIdToId("-18"), static_cast<int64_t>(-18));
}

TEST_F(TestEngineNames, EngineNameOrIdToIdHashesOrdinaryName)
{
    EXPECT_EQ(engineNameOrIdToId("MIOPEN_ENGINE"), engineNameToId("MIOPEN_ENGINE"));
}

TEST_F(TestEngineNames, EngineNameOrIdToIdTreatsWhitespaceAsNameCharacter)
{
    // Whitespace is a valid name character: a string is only treated as numeric
    // when it parses fully with no whitespace anywhere. Leading, trailing, and
    // internal whitespace all force the FNV-1a name path (matching engineNameToId
    // on the untrimmed string), and an all-whitespace or empty string is a name.
    EXPECT_EQ(engineNameOrIdToId(" 123"), engineNameToId(" 123"));
    EXPECT_EQ(engineNameOrIdToId("\t123"), engineNameToId("\t123"));
    EXPECT_EQ(engineNameOrIdToId("\n123"), engineNameToId("\n123"));
    EXPECT_EQ(engineNameOrIdToId("123 "), engineNameToId("123 "));
    EXPECT_EQ(engineNameOrIdToId("1 2 3"), engineNameToId("1 2 3"));
    EXPECT_EQ(engineNameOrIdToId("   "), engineNameToId("   "));
    EXPECT_EQ(engineNameOrIdToId(""), engineNameToId(""));
}

TEST_F(TestEngineNames, MacroMatchingArgsEquivalentToSingleArg)
{
    EXPECT_STREQ(test_macro_expansion::TEST_MACRO_MATCHING_ARGS_ENGINE_NAME,
                 "TEST_MACRO_MATCHING_ARGS_ENGINE");
    EXPECT_EQ(test_macro_expansion::TEST_MACRO_MATCHING_ARGS_ENGINE_ID,
              engineNameToId("TEST_MACRO_MATCHING_ARGS_ENGINE"));
    EXPECT_TRUE(isEngineNameRegistered("TEST_MACRO_MATCHING_ARGS_ENGINE"));
}
