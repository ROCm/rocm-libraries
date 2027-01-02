// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/Tensile.hpp>
#ifdef TENSILE_YAML
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/Serialization.hpp>
#include <llvm/Support/YAMLParser.h>
#include <llvm/Support/YAMLTraits.h>
#else
#include <Tensile/msgpack/MessagePack.hpp>
#endif

#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef TENSILE_YAML
namespace
{
    // LLVM YAML's document operators accept mappings and sequences. Wrap
    // scalar fixture values so LLVM also handles their quoting and parsing.
    template <typename T>
    struct YamlScalar
    {
        T value;
    };
}

namespace llvm::yaml
{
    template <typename T>
    struct MappingTraits<YamlScalar<T>>
    {
        static void mapping(IO& io, YamlScalar<T>& scalar)
        {
            io.mapRequired("value", scalar.value);
        }
    };
}

namespace
{
    struct YamlValue
    {
        std::string text;

        template <typename T>
        T as() const
        {
            YamlScalar<T> scalar{};
            std::string document = "{value: " + text + "}";
            llvm::yaml::Input reader(document);
            reader >> scalar;
            if(reader.error())
                throw std::runtime_error(reader.error().message());
            return scalar.value;
        }
    };

    template <typename T>
    YamlValue yamlObject(const T& value)
    {
        YamlScalar<T> scalar{value};
        std::string text;
        {
            llvm::raw_string_ostream stream(text);
            llvm::yaml::Output writer(stream);
            writer << scalar;
        }
        llvm::SourceMgr source;
        llvm::yaml::Stream stream(text, source);
        auto* mapping = llvm::cast<llvm::yaml::MappingNode>(stream.begin()->getRoot());
        auto* node = llvm::cast<llvm::yaml::ScalarNode>(mapping->begin()->getValue());
        return {node->getRawValue().str()};
    }

    YamlValue yamlObject(const YamlValue& value)
    {
        return value;
    }

    YamlValue yamlObject(const std::map<std::string, YamlValue>& fields)
    {
        std::string text = "{";
        for(const auto& [key, value] : fields)
            text += yamlObject(key).text + ": " + value.text + ", ";
        return {text + "}"};
    }

    template <typename T>
    YamlValue yamlObject(const std::vector<T>& values)
    {
        std::string text = "[";
        for(const auto& value : values)
            text += yamlObject(value).text + ", ";
        return {text + "]"};
    }
}
#endif

namespace TensileLite::Serialization
{
    // Record production mapping output as editable fixture fields. MessagePack
    // has an input adapter only; both backends round-trip these fields through
    // their production readers without duplicating the policy serializer.
    struct PolicyMappingOutput
    {
#ifdef TENSILE_YAML
        using Object = YamlValue;
#else
        using Object = msgpack::object;
        msgpack::zone& zone;
#endif
        std::map<std::string, Object> fields;
        Object scalar;

        template <typename T>
        Object object(const T& value)
        {
#ifdef TENSILE_YAML
            return yamlObject(value);
#else
            return msgpack::object(value, zone);
#endif
        }

        PolicyMappingOutput nested()
        {
#ifdef TENSILE_YAML
            return {};
#else
            return {zone};
#endif
        }

        template <typename T>
        Object encode(T& value);

        template <typename T>
        Object encode(vector3<T>& value)
        {
            std::array<T, 3> elements{value.x, value.y, value.z};
            return encode(elements);
        }

        template <typename T, size_t N>
        Object encode(std::array<T, N>& values)
        {
            std::vector<Object> elements;
            for(auto& value : values)
                elements.push_back(encode(value));
            return object(elements);
        }

        template <typename T>
        Object encode(std::vector<T>& values)
        {
            std::vector<Object> elements;
            for(auto& value : values)
                elements.push_back(encode(value));
            return object(elements);
        }
    };

    template <>
    struct IOTraits<PolicyMappingOutput>
    {
        template <typename T>
        static void mapRequired(PolicyMappingOutput& io, const char* key, T& value)
        {
            io.fields[key] = io.encode(value);
        }

        template <typename T>
        static void mapOptional(PolicyMappingOutput& io, const char* key, T& value)
        {
            mapRequired(io, key, value);
        }

        /// Mirrors the production outputs: a value equal to the one an absent
        /// key would produce is not recorded, so the fixture carries the same
        /// keys a written document would.
        template <typename T>
        static void mapOptional(PolicyMappingOutput& io,
                                const char*          key,
                                T&                   value,
                                T const&             defaultValue)
        {
            if(value == defaultValue)
                return;
            mapRequired(io, key, value);
        }

        static bool outputting(PolicyMappingOutput&)
        {
            return true;
        }
        static bool hasKey(PolicyMappingOutput& io, const char* key)
        {
            return io.fields.count(key) != 0;
        }

        template <typename T>
        static void enumCase(PolicyMappingOutput& io, T& value, const char* key, T expected)
        {
            if(value == expected)
                io.scalar = io.object(std::string(key));
        }
    };

    template <typename T>
    PolicyMappingOutput::Object PolicyMappingOutput::encode(T& value)
    {
        if constexpr(has_EmptyMappingTraits<T, PolicyMappingOutput>::value)
        {
            auto child = nested();
            MappingTraits<T, PolicyMappingOutput>::mapping(child, value);
            return object(child.fields);
        }
        else if constexpr(has_EnumTraits<T, PolicyMappingOutput>::value)
        {
            auto child = nested();
            EnumTraits<T, PolicyMappingOutput>::enumeration(child, value);
            return child.scalar;
        }
        else
        {
            return object(value);
        }
    }
}

namespace
{
    using namespace TensileLite;
    using ObjectMap = std::map<std::string, Serialization::PolicyMappingOutput::Object>;

    struct PolicyCase
    {
        const char* strategy;
        const char* assignment;
        int         legacyMode;
        int         legacyForceDP;
    };

    const std::array<PolicyCase, 5> policies{{
        {"None", "StaticGrid", 0, 0},
        {"DataParallel", "StaticGrid", 3, 1},
        {"StreamK", "StaticGrid", 3, 0},
        {"StreamK", "DynamicWorkQueue", 4, 0},
        {"StreamK", "Hybrid", 5, 0},
    }};

    TEST(PersistentExecutionPolicyTest, NonPersistentAssignmentsDoNotActivateSchedulingOrDataParallelArgsV1)
    {
        for(auto assignment : {StreamK::WorkAssignment::StaticGrid,
                               StreamK::WorkAssignment::DynamicWorkQueue,
                               StreamK::WorkAssignment::Hybrid})
        {
            ContractionSolution solution;
            solution.sizeMapping.workAssignment = assignment;
            solution.internalArgsSupport.version = 3;
            EXPECT_NO_THROW(solution.validatePersistentLoopArgs());
            EXPECT_FALSE(solution.sizeMapping.hasStaticAssignment());
            EXPECT_FALSE(solution.sizeMapping.hasDynamicAssignment());
            EXPECT_FALSE(solution.sizeMapping.hasHybridAssignment());
            solution.internalArgsSupport.persistentLoopArgsVersion = 1;
            EXPECT_THROW(solution.validatePersistentLoopArgs(), std::runtime_error);
        }
    }

    class PersistentExecutionPolicySerializationTest : public ::testing::Test
    {
    protected:
#ifndef TENSILE_YAML
        msgpack::zone zone;
#endif
        std::filesystem::path temporaryDirectory;
        ObjectMap     size;
        ObjectMap     internalArgs;
        ObjectMap     problem;
        ObjectMap     custom;
        ObjectMap     solutionExtras;

#ifdef TENSILE_YAML
        template <typename T>
        YamlValue object(const T& value)
        {
            return yamlObject(value);
        }

        std::vector<uint8_t> libraryBytes(const ObjectMap& library)
        {
            auto text = object(library).text;
            return {text.begin(), text.end()};
        }
#else
        template <typename T>
        msgpack::object object(const T& value)
        {
            return msgpack::object(value, zone);
        }

        template <typename T>
        void input(const ObjectMap& fields, T& value)
        {
            msgpack::sbuffer packed;
            msgpack::pack(packed, fields);
            auto unpacked = msgpack::unpack(packed.data(), packed.size());
            Serialization::MessagePackInput reader(unpacked.get());
            reader.input(value);
            if(!reader.error.empty())
                throw std::runtime_error(reader.error.front());
        }

        std::vector<uint8_t> libraryBytes(const ObjectMap& library)
        {
            msgpack::sbuffer packed;
            msgpack::pack(packed, library);
            return {packed.data(), packed.data() + packed.size()};
        }
#endif

        template <typename T>
        ObjectMap output(T& value)
        {
#ifdef TENSILE_YAML
            Serialization::PolicyMappingOutput writer{};
#else
            Serialization::PolicyMappingOutput writer{zone};
#endif
            Serialization::MappingTraits<T, Serialization::PolicyMappingOutput>::mapping(writer, value);
            return writer.fields;
        }

        SizeMapping readSize()
        {
#ifdef TENSILE_YAML
            // Keep decoding inside the public host API: the broad LLVM YAML
            // traits also instantiate unrelated private host registrations.
            return readSolution()->sizeMapping;
#else
            SizeMapping value{};
            input(size, value);
            return value;
#endif
        }

        enum class LibraryInput
        {
            File,
            Data,
            Preload
        };

        std::shared_ptr<ContractionSolution> readSolution(LibraryInput input = LibraryInput::File)
        {
            auto predicate
                = object(ObjectMap{{"type", object(Predicates::True<Hardware>::Type())}});
            ObjectMap        fields{{"name", object(std::string("legacy_solution_SK3_DP1"))},
                                    {"kernelName", object(std::string("prebuilt_kernel_SK3_DP1"))},
                                    {"index", object(17)},
                                    {"hardwarePredicate", predicate},
                                    {"problemPredicate", predicate},
                                    {"taskPredicate", predicate},
                                    {"debugKernel", object(false)},
                                    {"sizeMapping", object(size)},
                                    {"internalArgsSupport", object(internalArgs)},
                                    {"customKernel", object(custom)},
                                    {"problemType", object(problem)}};
            for(const auto& [key, value] : solutionExtras)
                fields[key] = value;
            ObjectMap        library{{"solutions", object(std::vector<ObjectMap>{fields})},
                                     {"library",
                                      object(ObjectMap{{"type", object(std::string("Single"))},
                                                       {"index", object(17)}})}};
            auto bytes = libraryBytes(library);
            auto path = temporaryDirectory / "policy-library";
            std::ofstream file;
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.open(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
            file.close();
            std::shared_ptr<SolutionLibrary<ContractionProblemGemm, ContractionSolution>> loaded;
            switch(input)
            {
            case LibraryInput::File:
                loaded
                    = LoadLibraryFile<ContractionProblemGemm, ContractionSolution>(path.string());
                break;
            case LibraryInput::Data:
                loaded = LoadLibraryData<ContractionProblemGemm, ContractionSolution>(bytes);
                break;
            case LibraryInput::Preload:
                loaded = LoadLibraryFilePreload<ContractionProblemGemm, ContractionSolution>(
                    path.string(), {});
                break;
            }
            auto master = std::dynamic_pointer_cast<MasterContractionLibrary>(loaded);
            if(!master)
                throw std::runtime_error("Persistent policy library failed to deserialize");
            return master->solutions.at(17);
        }

        void canonical(const PolicyCase& policy)
        {
            size["tileProcessingStrategy"] = object(std::string(policy.strategy));
            size["workAssignment"]         = object(std::string(policy.assignment));
        }

        void legacy(const PolicyCase& policy)
        {
            size.erase("tileProcessingStrategy");
            size.erase("workAssignment");
            size["streamK"]            = object(policy.legacyMode);
            size["streamKForceDPOnly"] = object(policy.legacyForceDP);
        }

        /// A selector equal to what an absent key means is not written at all,
        /// so presence is only required of the other values.
        void expectSelector(const char* key, const char* value, const char* absent)
        {
            if(std::string(value) == absent)
                EXPECT_EQ(size.count(key), 0u) << key << " means " << absent << " when absent";
            else
                EXPECT_EQ(size.at(key).template as<std::string>(), value);
        }

        void expectPolicy(const SizeMapping& value, const PolicyCase& policy)
        {
            EXPECT_EQ(std::string(toString(value.tileProcessingStrategy)), policy.strategy);
            EXPECT_EQ(std::string(toString(value.workAssignment)), policy.assignment);
        }

        void SetUp() override
        {
            std::random_device random;
            auto directory = std::filesystem::temp_directory_path()
                             / ("tensilelite-policy-" + std::to_string(random()) + "-"
                                + std::to_string(random()));
            ASSERT_TRUE(std::filesystem::create_directory(directory));
            temporaryDirectory = directory;

            SizeMapping defaults{};
            defaults.waveNum           = 4;
            defaults.workGroupSize     = {256, 1, 1};
            defaults.threadTile        = {4, 4, 1};
            defaults.macroTile         = {64, 64, 1};
            defaults.matrixInstruction = {16, 16, 4, 1};
            defaults.waveGroup         = {2, 2};
            size                       = output(defaults);
            ContractionSolution::InternalArgsSupport args;
            internalArgs = output(args);
            ContractionSolution::ProblemType type;
            type.operationIdentifier = "Contraction_l_Ailk_Bljk_Cijk_Dijk";
            problem                  = output(type);
            CustomKernel kernel;
            custom = output(kernel);
        }

        void configureSpatialCustomDescriptor()
        {
            canonical(policies[2]);
            size["clusterDim"] = object(std::vector<size_t>{2, 1, 1});
            size["workGroup"] = object(std::vector<size_t>{32, 4, 1});
            size["macroTile"] = object(std::vector<size_t>{128, 128, 1});
            size["depthU"] = object(64);
            size["workspaceSizePerElemC"] = object(4);
            internalArgs["version"] = object(3);
            internalArgs["persistentLoopArgsVersion"] = object(2);
            CustomKernel descriptor;
            descriptor.name = "streamk_v2";
            descriptor.macrotile = {128, 128, 64};
            descriptor.threads = {128, 1, 1};
            descriptor.workspaceType = CustomWorkspaceType::StreamKWithReduction;
            descriptor.workspaceSizePerElemC = 4;
            descriptor.grid = {CustomGridSize::PersistentGrid, CustomGridSize::One,
                               CustomGridSize::One};
            descriptor.args = {
                {CustomArgType::address, CustomArgSemantic::AddressFlags},
                {CustomArgType::uint32, CustomArgSemantic::ItersPerTile},
                {CustomArgType::uint32, CustomArgSemantic::MagicNumberItersPerTile},
                {CustomArgType::uint32, CustomArgSemantic::MagicShiftItersPerTile},
                {CustomArgType::uint32, CustomArgSemantic::SKItersPerWG},
                {CustomArgType::uint32, CustomArgSemantic::SKGrid},
                {CustomArgType::uint32, CustomArgSemantic::SKTilesAndSplit},
                {CustomArgType::address, CustomArgSemantic::AddressWorkspace}};
            custom = output(descriptor);
        }

        void TearDown() override
        {
            if(!temporaryDirectory.empty())
            {
                std::error_code error;
                std::filesystem::remove_all(temporaryDirectory, error);
                EXPECT_FALSE(error) << error.message();
            }
        }
    };

    class PersistentExecutionPolicyRoundTripTest
        : public PersistentExecutionPolicySerializationTest,
          public ::testing::WithParamInterface<PolicyCase>
    {
    };

    TEST_F(PersistentExecutionPolicySerializationTest, PublicLoadersPreservePersistentPolicy)
    {
        canonical(policies.back());
        for(auto input : {LibraryInput::File, LibraryInput::Data, LibraryInput::Preload})
        {
            SCOPED_TRACE(static_cast<int>(input));
            auto solution = readSolution(input);
            ASSERT_NE(solution, nullptr);
            expectPolicy(solution->sizeMapping, policies.back());
            EXPECT_EQ(solution->kernelName, "prebuilt_kernel_SK3_DP1");
        }
    }

    TEST_P(PersistentExecutionPolicyRoundTripTest, CanonicalSelectorsRoundTrip)
    {
        canonical(GetParam());
        auto decoded = readSize();
        expectPolicy(decoded, GetParam());
        size = output(decoded);
        expectSelector("tileProcessingStrategy", GetParam().strategy, "None");
        expectSelector("workAssignment", GetParam().assignment, "StaticGrid");
        EXPECT_EQ(size.count("streamK"), 0u);
        EXPECT_EQ(size.count("streamKForceDPOnly"), 0u);
        expectPolicy(readSize(), GetParam());
    }

    TEST_P(PersistentExecutionPolicyRoundTripTest, LegacySelectorsEmitCanonicalSelectors)
    {
        legacy(GetParam());
        auto decoded = readSize();
        expectPolicy(decoded, GetParam());
        size = output(decoded);
        EXPECT_EQ(size.count("streamK"), 0u);
        EXPECT_EQ(size.count("streamKForceDPOnly"), 0u);
        expectPolicy(readSize(), GetParam());
    }

    TEST_P(PersistentExecutionPolicyRoundTripTest, ConsistentMixedSelectorsAreAccepted)
    {
        legacy(GetParam());
        canonical(GetParam());
        expectPolicy(readSize(), GetParam());
    }

    INSTANTIATE_TEST_SUITE_P(SupportedPolicies,
                             PersistentExecutionPolicyRoundTripTest,
                             ::testing::ValuesIn(policies),
                             [](const ::testing::TestParamInfo<PolicyCase>& info) {
                                 return std::string(info.param.strategy) + info.param.assignment;
                             });

    TEST_F(PersistentExecutionPolicySerializationTest,
           DeviceScalarAlphaCapabilityRoundTripsOnlyInProblemType)
    {
        for(int mode : {0, 1, 2, 3, 5, 6, 7})
        {
            SCOPED_TRACE(mode);
            problem["useScaleAlphaVec"] = object(mode);
            auto decoded = readSolution();
            EXPECT_EQ(decoded->problemType.useScaleAlphaVec, mode);
            internalArgs = output(decoded->internalArgsSupport);
            EXPECT_EQ(internalArgs.count("deviceScalarAlpha"), 0u);
            problem = output(decoded->problemType);
            EXPECT_EQ(readSolution()->problemType.useScaleAlphaVec, mode);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, OmittedSelectorsDefaultToNonPersistent)
    {
        size.erase("tileProcessingStrategy");
        size.erase("workAssignment");
        expectPolicy(readSize(), policies[0]);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, OmittedTemporalHintsKeepLegacyNonTemporal)
    {
        size.erase("temporalHintA");
        size.erase("temporalHintB");
        size.erase("hasTemporalHint");
        size["nonTemporalA"] = object(4);
        size["nonTemporalB"] = object(0);

        auto decoded = readSize();
        EXPECT_EQ(decoded.temporalHintA, 0);
        EXPECT_EQ(decoded.temporalHintB, 0);
        EXPECT_FALSE(decoded.hasTemporalHint);
        EXPECT_EQ(decoded.nonTemporalA, 4);
        EXPECT_EQ(decoded.cacheHintA(), 4);
        EXPECT_EQ(decoded.cacheHintB(), 0);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, TemporalHintsRoundTripAndOverrideLegacy)
    {
        size["hasTemporalHint"] = object(true);
        size["temporalHintA"]   = object(3);
        size["temporalHintB"]   = object(1);
        size["nonTemporalA"]    = object(0);
        size["nonTemporalB"]    = object(4);

        auto decoded = readSize();
        EXPECT_TRUE(decoded.hasTemporalHint);
        EXPECT_EQ(decoded.temporalHintA, 3);
        EXPECT_EQ(decoded.temporalHintB, 1);
        EXPECT_EQ(decoded.cacheHintA(), 4);
        EXPECT_EQ(decoded.cacheHintB(), 4);

        size       = output(decoded);
        auto again = readSize();
        EXPECT_TRUE(again.hasTemporalHint);
        EXPECT_EQ(again.temporalHintA, 3);
        EXPECT_EQ(again.temporalHintB, 1);
        EXPECT_EQ(again.cacheHintA(), 4);
        EXPECT_EQ(again.cacheHintB(), 4);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, ConflictingMixedSelectorsAreRejected)
    {
        for(const auto& old : policies)
            for(const auto& requested : policies)
            {
                if(&old == &requested)
                    continue;
                SCOPED_TRACE(std::string(old.strategy) + old.assignment + " to "
                             + requested.strategy + requested.assignment);
                legacy(old);
                canonical(requested);
                EXPECT_THROW(readSize(), std::runtime_error);
            }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, InvalidLegacyModesAreRejected)
    {
        legacy(policies[0]);
        for(int mode : {-2, -1, 1, 2, 6})
        {
            SCOPED_TRACE(mode);
            size["streamK"] = object(mode);
            EXPECT_THROW(readSize(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, ForceDPRequiresNonAtomicStaticStreamK)
    {
        for(int mode : {0, 4, 5})
        {
            SCOPED_TRACE(mode);
            legacy(policies[1]);
            size["streamK"] = object(mode);
            EXPECT_THROW(readSize(), std::runtime_error);
        }
        legacy(policies[1]);
        size.erase("streamK");
        EXPECT_THROW(readSize(), std::runtime_error);
        legacy(policies[1]);
        size["streamKAtomic"] = object(1);
        EXPECT_THROW(readSize(), std::runtime_error);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, InvalidForceDPValuesAreRejected)
    {
        legacy(policies[2]);
        for(int force : {-1, 2})
        {
            size["streamKForceDPOnly"] = object(force);
            EXPECT_THROW(readSize(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, DataParallelRequiresStaticAssignment)
    {
        canonical(policies[1]);
        for(auto assignment : {"DynamicWorkQueue", "Hybrid"})
        {
            size["workAssignment"] = object(std::string(assignment));
            EXPECT_THROW(readSize(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, NonPersistentAssignmentsAreInactive)
    {
        for(bool withLegacy : {false, true})
            for(bool withStrategy : {false, true})
                for(auto assignment : {"StaticGrid", "DynamicWorkQueue", "Hybrid"})
                {
                    SCOPED_TRACE(assignment);
                    if(withLegacy)
                        legacy(policies[0]);
                    if(withStrategy)
                        canonical(policies[0]);
                    else
                        size.erase("tileProcessingStrategy");
                    size["workAssignment"] = object(std::string(assignment));
                    auto decoded = readSize();
                    expectPolicy(decoded, policies[0]);
                    EXPECT_FALSE(decoded.isPersistent());
                    EXPECT_FALSE(decoded.hasStaticAssignment());
                    EXPECT_FALSE(decoded.hasDynamicAssignment());
                    EXPECT_FALSE(decoded.hasHybridAssignment());
                    size = output(decoded);
                    expectPolicy(readSize(), policies[0]);
                }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, InvalidInactiveAssignmentNamesAreRejected)
    {
        for(bool withLegacy : {false, true})
            for(auto invalid : {"", "Bogus", "hybrid"})
            {
                if(withLegacy)
                    legacy(policies[0]);
                canonical(policies[0]);
                size["workAssignment"] = object(std::string(invalid));
                EXPECT_THROW(readSize(), std::runtime_error);
            }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, InvalidCanonicalNamesAreRejected)
    {
        for(auto invalid : {"", "Bogus", "streamk"})
        {
            canonical(policies[2]);
            size["tileProcessingStrategy"] = object(std::string(invalid));
            EXPECT_THROW(readSize(), std::runtime_error);
            canonical(policies[2]);
            size["workAssignment"] = object(std::string(invalid));
            EXPECT_THROW(readSize(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, AtomicRequiresStreamK)
    {
        size["streamKAtomic"] = object(1);
        for(const auto& policy : policies)
        {
            canonical(policy);
            if(std::string(policy.strategy) == "StreamK")
                EXPECT_NO_THROW(readSize());
            else
                EXPECT_THROW(readSize(), std::runtime_error);
        }
        canonical(policies[2]);
        for(int atomic : {-1, 2})
        {
            size["streamKAtomic"] = object(atomic);
            EXPECT_THROW(readSize(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, LegacyOffClearsInactiveAtomicOption)
    {
        legacy(policies[0]);
        size["streamKAtomic"] = object(1);
        auto decoded          = readSize();
        expectPolicy(decoded, policies[0]);
        EXPECT_EQ(decoded.streamKAtomic, 0);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, MissingArgumentLayoutVersionDefaultsToZero)
    {
        internalArgs.erase("persistentLoopArgsVersion");
        for(const auto& policy : policies)
        {
            canonical(policy);
            EXPECT_EQ(readSolution()->internalArgsSupport.persistentLoopArgsVersion, 0);
        }
    }

    // Prebuilt metadata written before SolutionUID existed has no solutionUid key.
    TEST_F(PersistentExecutionPolicySerializationTest, MissingSolutionUidDefaultsToZero)
    {
        canonical(policies[0]);
        EXPECT_EQ(readSolution()->solutionUid, 0u);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, SolutionUidKeepsFullWidth)
    {
        canonical(policies[0]);
        for(uint64_t uid : {uint64_t{1}, uint64_t{1} << 32, std::numeric_limits<uint64_t>::max()})
        {
            SCOPED_TRACE(uid);
            solutionExtras["solutionUid"] = object(uid);
            EXPECT_EQ(readSolution()->solutionUid, uid);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, OccupancyProbeRoundTrips)
    {
        canonical(policies[4]);
        ContractionSolution::InternalArgsSupport args;
        args.occupancyProbe = true;
        internalArgs        = output(args);
        EXPECT_TRUE(readSolution()->internalArgsSupport.occupancyProbe);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, MissingOccupancyProbeDefaultsToFalse)
    {
        canonical(policies[4]);
        internalArgs.erase("occupancyProbe");
        EXPECT_FALSE(readSolution()->internalArgsSupport.occupancyProbe);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, ArgumentLayoutV1RequiresDataParallel)
    {
        internalArgs["persistentLoopArgsVersion"] = object(1);
        internalArgs["version"]                   = object(3);
        for(const auto& policy : policies)
        {
            canonical(policy);
            if(std::string(policy.strategy) == "DataParallel")
                EXPECT_EQ(readSolution()->internalArgsSupport.persistentLoopArgsVersion, 1);
            else
                EXPECT_THROW(readSolution(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, ArgumentLayoutV1RequiresOuterProtocolThree)
    {
        canonical(policies[1]);
        internalArgs["persistentLoopArgsVersion"] = object(1);
        for(int version : {0, 1, 2})
        {
            SCOPED_TRACE(version);
            internalArgs["version"] = object(version);
            EXPECT_THROW(readSolution(), std::runtime_error);
        }
        internalArgs["version"] = object(3);
        auto decoded = readSolution();
        EXPECT_EQ(decoded->internalArgsSupport.version, 3);
        EXPECT_EQ(decoded->internalArgsSupport.persistentLoopArgsVersion, 1);
    }

    TEST_F(PersistentExecutionPolicySerializationTest, UnknownArgumentLayoutVersionsAreRejected)
    {
        canonical(policies[1]);
        internalArgs["version"] = object(3);
        for(int version : {-1, 2, 10})
        {
            internalArgs["persistentLoopArgsVersion"] = object(version);
            EXPECT_THROW(readSolution(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, InvalidDataParallelDescriptorRejectedOnLoad)
    {
        canonical(policies[1]);
        internalArgs["version"] = object(3);
        internalArgs["persistentLoopArgsVersion"] = object(1);
        CustomKernel descriptor;
        descriptor.name = "data_parallel_v1";
        descriptor.macrotile = {128, 128, 64};
        descriptor.threads = {256, 1, 1};
        descriptor.grid = {CustomGridSize::PersistentGrid, CustomGridSize::One, CustomGridSize::One};
        descriptor.args = {{CustomArgType::uint32, CustomArgSemantic::ItersPerTile},
                           {CustomArgType::uint32, CustomArgSemantic::PersistentGrid}};
        for(bool generated : {false, true})
        {
            SCOPED_TRACE(generated);
            descriptor.generated = generated;
            custom = output(descriptor);
            ASSERT_NO_THROW(readSolution());

            auto invalid = descriptor;
            invalid.args[1].type = CustomArgType::uint64;
            custom = output(invalid);
            EXPECT_THROW(readSolution(), std::runtime_error);

            invalid = descriptor;
            invalid.args[1].semantic = CustomArgSemantic::SKGrid;
            custom = output(invalid);
            EXPECT_THROW(readSolution(), std::runtime_error);

            invalid = descriptor;
            invalid.args.push_back({CustomArgType::address, CustomArgSemantic::Synchronizer});
            custom = output(invalid);
            EXPECT_THROW(readSolution(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, DynamicCapabilitiesRoundTripAndDefaultToFalse)
    {
        using Support = ContractionSolution::InternalArgsSupport;
        struct Capability
        {
            char const* key;
            bool Support::* member;
        };
        for(auto const& c : {Capability{"arrivalFixup", &Support::arrivalFixup},
                             Capability{"dynamicUnevenParts", &Support::dynamicUnevenParts}})
        {
            SCOPED_TRACE(c.key);
            canonical(policies[4]);
            internalArgs[c.key] = object(true);
            auto loaded         = readSolution();
            EXPECT_TRUE(loaded->internalArgsSupport.*c.member);
            internalArgs = output(loaded->internalArgsSupport);
            EXPECT_TRUE(readSolution()->internalArgsSupport.*c.member);

            // Older logic files omit the field: off.
            internalArgs.erase(c.key);
            EXPECT_FALSE(readSolution()->internalArgsSupport.*c.member);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, PrebuiltLegacyMetadataIsPreserved)
    {
        legacy(policies[1]);
        internalArgs.erase("persistentLoopArgsVersion");
        internalArgs["version"]           = object(2);
        internalArgs["perTileExtraIters"] = object(true);
        internalArgs["useUniversalArgs"]  = object(false);
        CustomKernel descriptor;
        descriptor.name      = "prebuilt_kernel_SK3_DP1";
        descriptor.generated = true;
        descriptor.macrotile = {128, 64, 1};
        descriptor.threads   = {256, 1, 1};
        descriptor.grid
            = {CustomGridSize::StreamKWithBatch, CustomGridSize::One, CustomGridSize::One};
        descriptor.args = {{CustomArgType::uint32, CustomArgSemantic::ItersPerTile, 0, 0},
                           {CustomArgType::uint32, CustomArgSemantic::SKItersPerWG, 0, 0},
                           {CustomArgType::uint32, CustomArgSemantic::SKGrid, 0, 0},
                           {CustomArgType::uint32, CustomArgSemantic::SKTilesAndSplit, 0, 0},
                           {CustomArgType::address, CustomArgSemantic::AddressD, 8, 3}};
        custom          = output(descriptor);
        auto loaded     = readSolution();
        expectPolicy(loaded->sizeMapping, policies[1]);
        EXPECT_EQ(loaded->solutionName, "legacy_solution_SK3_DP1");
        EXPECT_EQ(loaded->kernelName, "prebuilt_kernel_SK3_DP1");
        EXPECT_EQ(loaded->index, 17);
        EXPECT_EQ(loaded->internalArgsSupport.version, 2);
        EXPECT_EQ(loaded->internalArgsSupport.persistentLoopArgsVersion, 0);
        EXPECT_TRUE(loaded->internalArgsSupport.perTileExtraIters);
        EXPECT_FALSE(loaded->internalArgsSupport.useUniversalArgs);
        EXPECT_EQ(loaded->customKernel.name, descriptor.name);
        EXPECT_TRUE(loaded->customKernel.generated);
        EXPECT_EQ(loaded->customKernel.grid.x, CustomGridSize::StreamKWithBatch);
        EXPECT_EQ(loaded->customKernel.grid.y, CustomGridSize::One);
        EXPECT_EQ(loaded->customKernel.grid.z, CustomGridSize::One);
        EXPECT_EQ(loaded->customKernel.macrotile.x, 128u);
        EXPECT_EQ(loaded->customKernel.macrotile.y, 64u);
        EXPECT_EQ(loaded->customKernel.threads.x, 256u);
        ASSERT_EQ(loaded->customKernel.args.size(), descriptor.args.size());
        for(size_t i = 0; i < descriptor.args.size(); ++i)
        {
            EXPECT_EQ(loaded->customKernel.args[i].type, descriptor.args[i].type);
            EXPECT_EQ(loaded->customKernel.args[i].semantic, descriptor.args[i].semantic);
            EXPECT_EQ(loaded->customKernel.args[i].padding, descriptor.args[i].padding);
            EXPECT_EQ(loaded->customKernel.args[i].index, descriptor.args[i].index);
        }
        auto emittedDescriptor = output(loaded->customKernel);
        auto grid              = emittedDescriptor.at("grid").as<std::vector<std::string>>();
        EXPECT_EQ(grid, (std::vector<std::string>{"StreamKWithBatch", "One", "One"}));
    }
    TEST_F(PersistentExecutionPolicySerializationTest, SpatialCustomDescriptorLogicalWorkGroupRoundTrips)
    {
        configureSpatialCustomDescriptor();
        // WorkGroup is logical geometry; custom metadata describes the physical
        // launch [NumThreads, 1, 1]. Exercise every logical axis when flattening.
        for(const auto& shape : std::vector<std::vector<size_t>>{
                {32, 4, 1}, {16, 4, 2}, {128, 1, 1}})
        {
            SCOPED_TRACE(::testing::PrintToString(shape));
            size["workGroup"] = object(shape);
            for(int roundTrip = 0; roundTrip < 2; ++roundTrip)
            {
                auto loaded = readSolution();
                EXPECT_TRUE(loaded->usesStreamKSpatialCluster());
                EXPECT_FALSE(loaded->customKernel.generated);
                EXPECT_EQ(loaded->sizeMapping.workGroupSize.x, shape[0]);
                EXPECT_EQ(loaded->sizeMapping.workGroupSize.y, shape[1]);
                EXPECT_EQ(loaded->sizeMapping.workGroupSize.z, shape[2]);
                EXPECT_EQ(loaded->customKernel.threads.x, 128u);
                EXPECT_EQ(loaded->customKernel.threads.y, 1u);
                EXPECT_EQ(loaded->customKernel.threads.z, 1u);
                size = output(loaded->sizeMapping);
                custom = output(loaded->customKernel);
                internalArgs = output(loaded->internalArgsSupport);
            }
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, SpatialCustomDescriptorRejectsInvalidGeometry)
    {
        // Either unchecked logical multiplication would wrap to 128 threads.
        const size_t overflowing = std::numeric_limits<size_t>::max() / 2 + 65;
        for(const auto& [field, shape] : std::vector<std::pair<std::string, std::vector<size_t>>>{
                {"threads", {64, 1, 1}}, {"threads", {256, 1, 1}}, {"threads", {0, 1, 1}},
                {"threads", {128, 0, 1}}, {"threads", {128, 1, 0}},
                {"threads", {32, 4, 1}}, {"threads", {64, 1, 2}},
                {"workGroup", {0, 4, 1}}, {"workGroup", {32, 0, 1}},
                {"workGroup", {32, 4, 0}}, {"workGroup", {0, 1, 1}},
                {"workGroup", {overflowing, 2, 1}}, {"workGroup", {overflowing, 1, 2}}})
        {
            SCOPED_TRACE(::testing::Message() << field << ::testing::PrintToString(shape));
            configureSpatialCustomDescriptor();
            if(field == "workGroup" && (shape[0] == 0 || shape[1] == 0 || shape[2] == 0))
                custom["threads"] = object(std::vector<size_t>{0, 1, 1});
            (field == "threads" ? custom : size)[field] = object(shape);
            EXPECT_THROW(readSolution(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, SpatialCustomDescriptorRejectsMalformedAbi)
    {
        configureSpatialCustomDescriptor();
        const auto descriptor = readSolution()->customKernel;
        using Mutation = std::pair<const char*, void (*)(CustomKernel&)>;
        for(const auto& [name, mutate] : std::vector<Mutation>{
                {"missing word", [](auto& d) { d.args.erase(d.args.begin() + 1); }},
                {"duplicate word", [](auto& d) { d.args.push_back(d.args[1]); }},
                {"word order", [](auto& d) { std::swap(d.args[1], d.args[2]); }},
                {"word gap", [](auto& d) { d.args.insert(d.args.begin() + 2,
                    {CustomArgType::address, CustomArgSemantic::AddressBias}); }},
                {"word type", [](auto& d) { d.args[1].type = CustomArgType::uint64; }},
                {"word padding", [](auto& d) { d.args[1].padding = 4; }},
                {"missing flags", [](auto& d) { d.args.erase(d.args.begin()); }},
                {"duplicate flags", [](auto& d) { d.args.push_back(d.args.front()); }},
                {"missing workspace", [](auto& d) { d.args.pop_back(); }},
                {"duplicate workspace", [](auto& d) { d.args.push_back(d.args.back()); }},
                {"pointer type", [](auto& d) { d.args.front().type = CustomArgType::uint64; }},
                {"pointer padding", [](auto& d) { d.args.back().padding = 8; }},
                {"legacy scheduler", [](auto& d) { d.args.push_back(
                    {CustomArgType::uint32, CustomArgSemantic::PersistentGrid}); }},
                {"workspace kind", [](auto& d) { d.workspaceType = CustomWorkspaceType::None; }},
                {"empty element", [](auto& d) { d.workspaceSizePerElemC = 0; }},
                {"element mismatch", [](auto& d) { d.workspaceSizePerElemC = 8; }},
                {"macro tile M", [](auto& d) { d.macrotile.x = 64; }},
                {"macro tile N", [](auto& d) { d.macrotile.y = 64; }},
                {"depth U", [](auto& d) { d.macrotile.z = 32; }}})
        {
            SCOPED_TRACE(name);
            auto invalid = descriptor;
            mutate(invalid);
            custom = output(invalid);
            EXPECT_THROW(readSolution(), std::runtime_error);
        }
    }

    TEST_F(PersistentExecutionPolicySerializationTest, SpatialClusterVersionTwoRoundTrips)
    {
        canonical(policies[2]);
        size["clusterDim"] = object(std::vector<uint32_t>{2, 4, 1});
        auto legacy = readSolution();
        EXPECT_FALSE(legacy->usesStreamKSpatialCluster());
        EXPECT_EQ(legacy->internalArgsSupport.persistentLoopArgsVersion, 0);
        EXPECT_EQ(legacy->sizeMapping.clusterDim.x, 2u);
        EXPECT_EQ(legacy->sizeMapping.clusterDim.y, 4u);
        internalArgs["persistentLoopArgsVersion"] = object(2);
        for(int outer : {0, 1, 2})
        {
            internalArgs["version"] = object(outer);
            EXPECT_THROW(readSolution(), std::runtime_error);
        }
        internalArgs["version"] = object(3);
        auto decoded = readSolution();
        EXPECT_TRUE(decoded->usesStreamKSpatialCluster());
        EXPECT_EQ(decoded->sizeMapping.clusterDim.x, 2u);
        EXPECT_EQ(decoded->sizeMapping.clusterDim.y, 4u);
        EXPECT_EQ(decoded->internalArgsSupport.persistentLoopArgsVersion, 2);
        internalArgs = output(decoded->internalArgsSupport);
        size = output(decoded->sizeMapping);
        EXPECT_TRUE(readSolution()->usesStreamKSpatialCluster());
    }

    TEST_F(PersistentExecutionPolicySerializationTest, SpatialClusterLayoutRejectsInvalidPolicyAndShape)
    {
        internalArgs["persistentLoopArgsVersion"] = object(2);
        internalArgs["version"] = object(3);
        size["clusterDim"] = object(std::vector<uint32_t>{2, 1, 1});
        for(const auto& policy : policies)
        {
            SCOPED_TRACE(::testing::Message() << policy.strategy << '/' << policy.assignment);
            canonical(policy);
            if(std::string(policy.strategy) == "StreamK"
               && std::string(policy.assignment) == "StaticGrid")
                EXPECT_TRUE(readSolution()->usesStreamKSpatialCluster());
            else
                EXPECT_THROW(readSolution(), std::runtime_error);
        }
        canonical(policies[2]);
        for(uint32_t n : {2, 4, 8})
        {
            size["clusterDim"] = object(std::vector<uint32_t>{1, n, 1});
            EXPECT_TRUE(readSolution()->usesStreamKSpatialCluster());
        }
        for(const auto& shape : std::vector<std::vector<uint32_t>>{
                {1, 1, 1}, {1, 16, 1}, {3, 1, 1}, {16, 1, 1}, {4, 8, 1}, {2, 1, 2}})
        {
            size["clusterDim"] = object(shape);
            EXPECT_THROW(readSolution(), std::runtime_error);
        }
    }

}
