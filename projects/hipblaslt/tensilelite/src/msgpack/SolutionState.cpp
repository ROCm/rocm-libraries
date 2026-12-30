// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// ContractionProblemGemm declares `enum CONST`, a name the Windows SDK headers
// define as a macro, and msgpack.hpp reaches those headers. Every header that
// declares the enum therefore has to be seen before <msgpack.hpp>, which is why
// this block sits above the one holding SolutionState.hpp. clang-format sorts
// within an include block and preserves the order of the blocks themselves.
#include <Tensile/AMDGPUPredicates.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/ContractionTaskPredicates.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/KernelLanguageTypes.hpp>

#include <Tensile/msgpack/MessagePack.hpp>
#include <Tensile/msgpack/SolutionState.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace TensileLite
{
    namespace
    {
        using msgpack::type::object_type;

        using ProblemPredicate  = Predicates::Predicate<ContractionProblemGemm>;
        using TaskPredicate     = Predicates::Predicate<Task>;
        using HardwarePredicate = Predicates::Predicate<Hardware>;
        using AMDGPUPredicate   = Predicates::Predicate<AMDGPU>;

        // internalParameters["GlobalSplitUPGR"] in Tensile/Common/GlobalParameters.py.
        constexpr size_t GlobalSplitUPGR = 16;

        std::string_view view(msgpack::object const& object)
        {
            return {object.via.str.ptr, object.via.str.size};
        }

        bool isFloat(msgpack::object const& object)
        {
            return object.type == object_type::FLOAT32 || object.type == object_type::FLOAT64;
        }

        // One value of the state and where it sits, read with Python's semantics.
        class Value
        {
        public:
            Value(msgpack::object const& object, std::string path)
                : m_object(&object)
                , m_path(std::move(path))
            {
            }

            msgpack::object const& object() const
            {
                return *m_object;
            }

            std::string const& path() const
            {
                return m_path;
            }

            [[noreturn]] void fail(std::string const& what) const
            {
                throw std::runtime_error("Solution state " + (m_path.empty() ? "" : m_path + " ")
                                         + "is not " + what);
            }

            bool isNone() const
            {
                return m_object->type == object_type::NIL
                       || (m_object->type == object_type::STR && view(*m_object) == "null");
            }

            bool isNumber() const
            {
                switch(m_object->type)
                {
                case object_type::BOOLEAN:
                case object_type::POSITIVE_INTEGER:
                case object_type::NEGATIVE_INTEGER:
                    return true;
                default:
                    return isFloat(*m_object);
                }
            }

            bool truthy() const
            {
                if(isNone())
                    return false;
                switch(m_object->type)
                {
                case object_type::BOOLEAN:
                    return m_object->via.boolean;
                case object_type::POSITIVE_INTEGER:
                    return m_object->via.u64 != 0;
                case object_type::NEGATIVE_INTEGER:
                    return true;
                case object_type::FLOAT32:
                case object_type::FLOAT64:
                    return m_object->via.f64 != 0;
                case object_type::STR:
                    return m_object->via.str.size != 0;
                case object_type::BIN:
                    return m_object->via.bin.size != 0;
                case object_type::ARRAY:
                    return m_object->via.array.size != 0;
                case object_type::MAP:
                    return m_object->via.map.size != 0;
                default:
                    return true;
                }
            }

            int64_t integer() const
            {
                switch(m_object->type)
                {
                case object_type::BOOLEAN:
                    return m_object->via.boolean ? 1 : 0;
                case object_type::POSITIVE_INTEGER:
                    if(m_object->via.u64 > uint64_t(std::numeric_limits<int64_t>::max()))
                        fail("a 64-bit integer");
                    return int64_t(m_object->via.u64);
                case object_type::NEGATIVE_INTEGER:
                    return m_object->via.i64;
                default:
                    fail("an integer");
                }
            }

            double number() const
            {
                if(!isNumber())
                    fail("a number");
                return isFloat(*m_object) ? m_object->via.f64 : double(integer());
            }

            std::string text() const
            {
                if(m_object->type == object_type::STR)
                    return std::string(view(*m_object));
                if(isFloat(*m_object) && m_object->via.f64 == 0)
                    return "";
                fail("a string");
            }

            bool isText(std::string_view text) const
            {
                return m_object->type == object_type::STR && view(*m_object) == text;
            }

            bool equals(double number) const
            {
                return isNumber() && this->number() == number;
            }

            std::vector<Value> list() const
            {
                if(m_object->type != object_type::ARRAY)
                    fail("a list");
                std::vector<Value> rv;
                rv.reserve(m_object->via.array.size);
                for(uint32_t i = 0; i < m_object->via.array.size; i++)
                    rv.emplace_back(m_object->via.array.ptr[i],
                                    m_path + "[" + std::to_string(i) + "]");
                return rv;
            }

            std::vector<int64_t> integers() const
            {
                std::vector<int64_t> rv;
                for(auto const& item : list())
                    rv.push_back(item.integer());
                return rv;
            }

            rocisa::DataType dataType() const
            {
                if(m_object->type == object_type::STR)
                {
                    // DataType(str) in Tensile/Common/DataType.py: the enum name or
                    // its abbreviation, in any case.
                    std::string name = lower(text());
                    for(int i = 0; i < static_cast<int>(rocisa::DataType::Count); i++)
                    {
                        auto type = static_cast<rocisa::DataType>(i);
                        if(lower(rocisa::toString(type)) == name
                           || lower(rocisa::TypeAbbrev(type)) == name)
                            return type;
                    }
                    fail("a data type");
                }
                auto value = integer();
                if(value < 0 || value >= static_cast<int64_t>(rocisa::DataType::Count))
                    fail("a data type");
                return static_cast<rocisa::DataType>(value);
            }

            static std::string lower(std::string text)
            {
                std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
                    return std::tolower(c);
                });
                return text;
            }

        private:
            msgpack::object const* m_object;
            std::string            m_path;
        };

        // A map of the state, keeping the stored order Python iterates it in.
        class Dict
        {
        public:
            explicit Dict(Value const& value)
                : m_path(value.path())
            {
                if(value.object().type != object_type::MAP)
                    value.fail("a map");
                auto const& map = value.object().via.map;
                for(uint32_t i = 0; i < map.size; i++)
                {
                    auto const& key = map.ptr[i].key;
                    if(key.type != object_type::STR)
                        value.fail("a map with string keys");
                    std::string name(view(key));
                    m_items.emplace_back(name, Value(map.ptr[i].val, child(name)));
                }
            }

            std::vector<std::pair<std::string, Value>> const& items() const
            {
                return m_items;
            }

            Value const* find(std::string_view key) const
            {
                for(auto const& item : m_items)
                    if(item.first == key)
                        return &item.second;
                return nullptr;
            }

            bool has(std::string_view key) const
            {
                return find(key) != nullptr;
            }

            Value const& operator[](std::string_view key) const
            {
                if(auto const* value = find(key))
                    return *value;
                throw std::runtime_error("Solution state has no " + child(std::string(key)));
            }

            Dict dict(std::string_view key) const
            {
                return Dict((*this)[key]);
            }

            int64_t integer(std::string_view key) const
            {
                return (*this)[key].integer();
            }

            int64_t integer(std::string_view key, int64_t fallback) const
            {
                auto const* value = find(key);
                return value ? value->integer() : fallback;
            }

            bool truthy(std::string_view key) const
            {
                return (*this)[key].truthy();
            }

            bool truthy(std::string_view key, bool fallback) const
            {
                auto const* value = find(key);
                return value ? value->truthy() : fallback;
            }

            std::string text(std::string_view key) const
            {
                return (*this)[key].text();
            }

            rocisa::DataType dataType(std::string_view key) const
            {
                return (*this)[key].dataType();
            }

        private:
            std::string child(std::string const& key) const
            {
                return m_path.empty() ? key : m_path + "." + key;
            }

            std::string                                m_path;
            std::vector<std::pair<std::string, Value>> m_items;
        };

        // Python's a / b, which raises on a zero divisor.
        double quotient(Value const& a, Value const& b)
        {
            if(b.number() == 0)
                b.fail("a nonzero divisor");
            return a.number() / b.number();
        }

        // Python's a // b on integers.
        int64_t floorQuotient(Value const& a, Value const& b)
        {
            auto numerator   = a.integer();
            auto denominator = b.integer();
            if(denominator == 0)
                b.fail("a nonzero divisor");
            auto rv = numerator / denominator;
            if(numerator % denominator != 0 && ((numerator < 0) != (denominator < 0)))
                rv--;
            return rv;
        }

        template <typename Enum, typename Name>
        Enum enumByName(Value const& value, int count, Name name, char const* what)
        {
            auto text = value.text();
            for(int i = 0; i < count; i++)
                if(name(static_cast<Enum>(i)) == text)
                    return static_cast<Enum>(i);
            value.fail(what);
        }

        // ActivationType.lookup in Tensile/Activation.py, in order.
        struct ActivationEntry
        {
            char const* name;
            bool        isGradient;
            // Half, Single, Double, BFloat16, Int8, Int16, Int32.
            std::array<bool, 7> can;
            bool                tensile;
            bool                hipblaslt;
        };

        constexpr ActivationEntry Activations[] = {
            {"none", false, {true, true, true, true, true, true, true}, true, true},
            {"abs", false, {true, true, true, true, false, false, true}, true, false},
            {"clippedrelu", false, {true, true, true, false, false, false, true}, true, false},
            {"gelu", false, {true, true, false, false, false, false, false}, true, true},
            {"leakyrelu", false, {true, true, true, false, false, false, true}, true, false},
            {"relu", false, {true, true, true, false, false, false, true}, true, true},
            {"sigmoid", false, {true, true, false, false, false, false, false}, true, true},
            {"tanh", false, {true, true, false, false, false, false, false}, true, false},
            {"dgelu", true, {false, true, false, false, false, false, false}, true, true},
            {"drelu", true, {false, true, false, false, false, false, false}, true, true},
            {"geluscaling", false, {true, true, false, false, false, false, false}, true, false},
            {"silu", false, {true, true, false, false, false, false, false}, true, true},
            {"swish", false, {true, true, false, false, false, false, false}, true, false},
            {"clamp", false, {true, true, true, false, false, false, true}, true, true},
            {"hipblaslt_all", false, {}, false, true},
            {"all", false, {}, true, true},
        };

        // ActivationType.lookupVeri.
        constexpr char const* VerificationActivation = "exp";

        ActivationEntry const* findActivation(std::string const& name)
        {
            for(auto const& entry : Activations)
                if(name == entry.name)
                    return &entry;
            return nullptr;
        }

        // ActivationType(value): the lower-case name.
        std::string activationName(Value const& value)
        {
            if(value.object().type != object_type::STR)
                value.fail("an activation type");
            auto name = Value::lower(value.text());
            if(!findActivation(name) && name != VerificationActivation)
                value.fail("an activation type");
            return name;
        }

        bool isAllActivations(std::string const& name)
        {
            return name == "all" || name == "hipblaslt_all";
        }

        bool typeAvailable(ActivationEntry const& entry, rocisa::DataType type)
        {
            return (type == rocisa::DataType::Half && entry.can[0])
                   || (type == rocisa::DataType::Float && entry.can[1])
                   || (type == rocisa::DataType::Double && entry.can[2])
                   || (type == rocisa::DataType::BFloat16 && entry.can[3])
                   || (type == rocisa::DataType::Int8 && entry.can[4])
                   || (type == rocisa::DataType::Int32 && entry.can[6]);
        }

        // The C++ activation an ActivationType state names, by its capitalize().
        ActivationType activationType(std::string const& name)
        {
            std::string capitalized = name;
            if(!capitalized.empty())
                capitalized[0] = std::toupper(static_cast<unsigned char>(capitalized[0]));
            for(int i = 0; i < static_cast<int>(ActivationType::Count); i++)
                if(ToString(static_cast<ActivationType>(i)) == capitalized)
                    return static_cast<ActivationType>(i);
            throw std::runtime_error("No activation type is named " + capitalized);
        }

        // ActivationType.getEnumStrList(dataType, supportedBy, exportType=...).
        std::vector<ActivationType>
            activationEnumList(rocisa::DataType type, bool all, bool gradientOnly)
        {
            std::vector<ActivationType> rv;
            for(auto const& entry : Activations)
            {
                if(gradientOnly ? !entry.isGradient : entry.isGradient)
                    continue;
                if(isAllActivations(entry.name))
                    continue;
                bool supported = entry.hipblaslt || (all && entry.tensile);
                if(typeAvailable(entry, type) && supported)
                    rv.push_back(activationType(entry.name));
            }
            return rv;
        }

        // DataType.numBytes() > 1.
        bool wideType(rocisa::DataType type)
        {
            return rocisa::dataTypeToBytes(type) > 1;
        }

        // list.sort() on a list of data types as the state spells them, then
        // DataType() on each.
        std::vector<rocisa::DataType> sortedDataTypes(Value const& value)
        {
            auto items = value.list();
            bool texts = !items.empty() && items.front().object().type == object_type::STR;
            for(auto const& item : items)
                if((item.object().type == object_type::STR) != texts)
                    value.fail("a list of data types of one kind");
            std::stable_sort(items.begin(), items.end(), [texts](Value const& a, Value const& b) {
                return texts ? a.text() < b.text() : a.number() < b.number();
            });
            std::vector<rocisa::DataType> rv;
            for(auto const& item : items)
                rv.push_back(item.dataType());
            return rv;
        }

        // sorted(set(types)).
        std::vector<rocisa::DataType> uniqueSorted(std::vector<rocisa::DataType> types)
        {
            std::sort(types.begin(), types.end());
            types.erase(std::unique(types.begin(), types.end()), types.end());
            return types;
        }

        // getBiasDataTypeListDefault in Tensile/SolutionStructs/Problem.py.
        std::vector<rocisa::DataType> biasDataTypeListDefault(Dict const& problem)
        {
            std::vector<rocisa::DataType> types;
            for(auto key : {"DataType", "ComputeDataType", "DestDataType"})
            {
                auto type = problem.dataType(key);
                if(wideType(type))
                    types.push_back(type);
            }
            return uniqueSorted(types);
        }

        // getGateResidualDataTypeListDefault in Tensile/SolutionStructs/Problem.py.
        std::vector<rocisa::DataType> gateResidualDataTypeListDefault(Dict const& problem)
        {
            return uniqueSorted(
                {problem.dataType("DataType"), problem.dataType("ComputeDataType")});
        }

        template <typename T>
        void assignSequence(Value const& value, T& target)
        {
            auto items = value.list();
            if(items.size() > 3)
                value.fail("a list of at most 3 values");
            using Element = decltype(target.x);
            if(items.size() > 0)
                target.x = static_cast<Element>(items[0].integer());
            if(items.size() > 1)
                target.y = static_cast<Element>(items[1].integer());
            if(items.size() > 2)
                target.z = static_cast<Element>(items[2].integer());
        }

        template <typename T, size_t N>
        void assignArray(Value const& value, std::array<T, N>& target)
        {
            auto items = value.list();
            if(items.size() > N)
                value.fail("a list of at most " + std::to_string(N) + " values");
            for(size_t i = 0; i < items.size(); i++)
                target[i] = static_cast<T>(items[i].integer());
        }

        template <typename P, typename V>
        std::shared_ptr<P> withValue(V value)
        {
            auto rv   = std::make_shared<P>();
            rv->value = std::move(value);
            return rv;
        }

        template <typename P, typename I, typename V>
        std::shared_ptr<P> withIndexValue(I index, V value)
        {
            auto rv   = std::make_shared<P>();
            rv->index = index;
            rv->value = std::move(value);
            return rv;
        }

        // Properties.Predicate.And.
        template <typename Object>
        std::shared_ptr<Predicates::Predicate<Object>>
            conjunction(std::vector<std::shared_ptr<Predicates::Predicate<Object>>> predicates)
        {
            if(predicates.empty())
                return std::make_shared<Predicates::True<Object>>();
            if(predicates.size() == 1)
                return predicates.front();
            return std::make_shared<Predicates::And<Object>>(predicates);
        }

        // Properties.Predicate.Or.
        template <typename Object>
        std::shared_ptr<Predicates::Predicate<Object>>
            disjunction(std::vector<std::shared_ptr<Predicates::Predicate<Object>>> predicates)
        {
            if(predicates.empty())
                return std::make_shared<Predicates::True<Object>>();
            if(predicates.size() == 1)
                return predicates.front();
            return std::make_shared<Predicates::Or<Object>>(predicates);
        }

        // Tensile/ExecutionPolicy.py.
        struct ExecutionPolicy
        {
            TileProcessingStrategy  strategy   = TileProcessingStrategy::None;
            StreamK::WorkAssignment assignment = StreamK::WorkAssignment::StaticGrid;

            bool persistent() const
            {
                return strategy != TileProcessingStrategy::None;
            }
            bool persistentDataParallel() const
            {
                return strategy == TileProcessingStrategy::DataParallel;
            }
            bool streamK() const
            {
                return strategy == TileProcessingStrategy::StreamK;
            }
        };

        // The selectors resolve_policy reads, by value.
        struct PolicySelectors
        {
            std::string  strategy       = "None";
            std::string  assignment     = "StaticGrid";
            Value const* persistentLoop = nullptr;
        };

        ExecutionPolicy resolvePolicy(PolicySelectors const& selectors)
        {
            ExecutionPolicy policy;
            try
            {
                policy.strategy = enumFromString<TileProcessingStrategy>(selectors.strategy);
            }
            catch(std::runtime_error const&)
            {
                throw std::runtime_error(
                    "TileProcessingStrategy must be 'None', DataParallel, or StreamK");
            }
            try
            {
                policy.assignment = parseWorkAssignment(selectors.assignment);
            }
            catch(std::runtime_error const&)
            {
                throw std::runtime_error(
                    "WorkAssignment must be StaticGrid, DynamicWorkQueue, or Hybrid");
            }
            if(policy.strategy == TileProcessingStrategy::None)
                policy.assignment = StreamK::WorkAssignment::StaticGrid;
            else if(policy.persistentDataParallel()
                    && policy.assignment != StreamK::WorkAssignment::StaticGrid)
                throw std::runtime_error(std::string(toString(policy.strategy))
                                         + " supports WorkAssignment=StaticGrid only");
            if(selectors.persistentLoop
               && !selectors.persistentLoop->equals(policy.persistent() ? 1 : 0))
                throw std::runtime_error(
                    "_PersistentLoop disagrees with the derived execution policy");
            return policy;
        }

        // ExecutionPolicy._policy, behind isPersistent and isStreamK. A derived
        // state has been through normalize_execution_policy, which replaces the
        // legacy selectors by TileProcessingStrategy and WorkAssignment.
        ExecutionPolicy policyOf(Dict const& state)
        {
            for(auto legacy : {"StreamK", "StreamKForceDPOnly", "PersistentLoop"})
                if(state.has(legacy))
                    throw std::runtime_error(std::string("Solution state has the legacy selector ")
                                             + legacy + "; derive it with the Python pipeline");
            PolicySelectors selectors;
            if(auto const* value = state.find("TileProcessingStrategy"))
                selectors.strategy = value->text();
            if(auto const* value = state.find("WorkAssignment"))
                selectors.assignment = value->text();
            selectors.persistentLoop = state.find("_PersistentLoop");
            return resolvePolicy(selectors);
        }

        // Contractions.ProblemType, with what its predicates read beyond the record.
        struct ProblemType
        {
            ContractionSolution::ProblemType     record;
            std::string                          activation;
            bool                                 batched = false;
            std::vector<int>                     scaleBlockSizesA;
            bool                                 scaleZeroPointA = false;
            ContractionProblemGemm::Int4Encoding int4EncodingA
                = ContractionProblemGemm::Int4Encoding::Signed;
        };

        // Contractions._operandIsPerInputMxType. FP8, BF8 (including fnuz),
        // FP6, BF6, and FP4. The packed F8B8 types are not in this set.
        bool perInputMxType(rocisa::DataType type)
        {
            switch(type)
            {
            case rocisa::DataType::Float8:
            case rocisa::DataType::Float8_fnuz:
            case rocisa::DataType::BFloat8:
            case rocisa::DataType::BFloat8_fnuz:
            case rocisa::DataType::Float6:
            case rocisa::DataType::BFloat6:
            case rocisa::DataType::Float4:
                return true;
            default:
                return false;
            }
        }

        // Contractions._computeInputsFromOperandTypes. Mixed MX operands whose
        // MAC inputs are still the DataType default take the operand types.
        void applyMixedMxComputeInputs(Dict const&                       d,
                                       rocisa::DataType                  srcType,
                                       ContractionSolution::ProblemType& record)
        {
            if(!d.has("DataTypeA") || !d.has("DataTypeB"))
                return;
            auto operandA = d.dataType("DataTypeA");
            auto operandB = d.dataType("DataTypeB");
            if(operandA == operandB)
                return;
            if(!perInputMxType(operandA) || !perInputMxType(operandB))
                return;
            if(record.computeInputTypeA != srcType || record.computeInputTypeB != srcType)
                return;
            if(srcType != operandA && srcType != operandB)
                return;
            record.computeInputTypeA = operandA;
            record.computeInputTypeB = operandB;
        }

        [[noreturn]] void inconsistentIndices()
        {
            throw std::runtime_error(
                "Solution state ProblemType index assignments are inconsistent");
        }

        // The operation identifier of a problem type, from the index layout of
        // one fully derived state.
        std::string operationIdentifier(Dict const& d)
        {
            struct Index
            {
                enum Kind
                {
                    Free,
                    Batch,
                    Bound
                } kind;
                bool                   isA = false;
                int64_t                i   = 0;
                int64_t                c   = 0;
                int64_t                d   = 0;
                std::optional<int64_t> a;
                std::optional<int64_t> b;
                bool                   aMirror = false;
                bool                   bMirror = false;
            };

            auto contains = [](std::vector<int64_t> const& list, int64_t value) {
                return std::find(list.begin(), list.end(), value) != list.end();
            };
            auto position = [](std::vector<int64_t> const& list, int64_t value) {
                return int64_t(std::find(list.begin(), list.end(), value) - list.begin());
            };

            auto total     = d.integer("TotalIndices");
            auto summation = d["IndicesSummation"].integers();
            auto mirrorA
                = d.has("MirrorDimsA") ? d["MirrorDimsA"].integers() : std::vector<int64_t>{};
            auto mirrorB
                = d.has("MirrorDimsB") ? d["MirrorDimsB"].integers() : std::vector<int64_t>{};
            auto numIndicesC = d.integer("NumIndicesC");
            auto batch       = d["IndicesBatch"].integers();
            auto free        = d["IndicesFree"].integers();
            auto assignA     = d["IndexAssignmentsA"].integers();
            auto assignB     = d["IndexAssignmentsB"].integers();
            if(total < 0 || numIndicesC < 0)
                inconsistentIndices();
            // Python names indices from 18 letters. A corrupt TotalIndices must
            // fail here, before the vector below allocates from it.
            if(total > 18 || numIndicesC + static_cast<int64_t>(summation.size()) > 18)
                inconsistentIndices();

            using IndexPtr = std::shared_ptr<Index>;
            std::vector<IndexPtr> indices(static_cast<size_t>(total));
            std::vector<IndexPtr> freeIndices, batchIndices, boundIndices;
            auto                  normalize = [&](int64_t i) {
                if(i < 0)
                    i += total;
                if(i < 0 || i >= total)
                    inconsistentIndices();
                return i;
            };
            auto slot = [&](int64_t i) -> IndexPtr& { return indices[normalize(i)]; };

            for(auto i : summation)
            {
                auto& dest = slot(i);
                // A repeated entry would replace the slot and leave the first
                // bound index with a and b unset.
                if(dest)
                    inconsistentIndices();
                auto bound     = std::make_shared<Index>(Index{Index::Bound});
                bound->aMirror = contains(mirrorA, i);
                bound->bMirror = contains(mirrorB, i);
                dest           = bound;
                boundIndices.push_back(bound);
            }
            for(int64_t i = 0; i < numIndicesC; i++)
            {
                auto& dest  = slot(i);
                auto  index = std::make_shared<Index>(Index{Index::Free});
                index->c = index->d = i;
                if(contains(batch, i))
                {
                    // A summation index that is also a batch index would be
                    // replaced here and left in boundIndices with a and b unset.
                    if(dest)
                        throw std::runtime_error(
                            "Solution state ProblemType index assignments are inconsistent: "
                            "summation index is also a batch index");
                    index->kind = Index::Batch;
                    dest        = index;
                    batchIndices.push_back(index);
                    continue;
                }
                if(!contains(free, i))
                    inconsistentIndices();
                // A summation index that is also a free C index would be
                // replaced here and left in boundIndices with a and b unset.
                if(dest)
                    throw std::runtime_error(
                        "Solution state ProblemType index assignments are inconsistent: "
                        "summation index is also a free index");
                if(contains(assignA, i))
                {
                    index->isA = true;
                    index->i   = position(assignA, i);
                }
                else if(contains(assignB, i))
                {
                    index->isA = false;
                    index->i   = position(assignB, i);
                }
                else
                {
                    throw std::runtime_error("free index " + std::to_string(i)
                                             + " not in ia or ib");
                }
                dest = index;
                freeIndices.push_back(index);
            }
            for(size_t ia = 0; ia < assignA.size(); ia++)
            {
                auto& index = slot(assignA[ia]);
                if(!index)
                    inconsistentIndices();
                index->a = int64_t(ia);
            }
            for(size_t ib = 0; ib < assignB.size(); ib++)
            {
                auto& index = slot(assignB[ib]);
                if(!index)
                    inconsistentIndices();
                index->b = int64_t(ib);
            }
            for(auto const& index : indices)
                if(!index || (index->kind != Index::Free && (!index->a || !index->b)))
                    inconsistentIndices();

            // Python names the indices from "ijklmnopqrstuvwxyz".
            if(numIndicesC + int64_t(boundIndices.size()) > 18)
                inconsistentIndices();

            ContractionProblemGemm::FreeIndices  frees;
            ContractionProblemGemm::BatchIndices batches;
            ContractionProblemGemm::BoundIndices bounds;
            for(auto const& index : freeIndices)
                frees.push_back({index->isA, size_t(index->i), size_t(index->c), size_t(index->d)});
            for(auto const& index : batchIndices)
                batches.push_back(
                    {size_t(*index->a), size_t(*index->b), size_t(index->c), size_t(index->d)});
            for(auto const& index : boundIndices)
            {
                // Not the free-index or batch-index rejection: those name the
                // list that collided. This only avoids reading an empty optional.
                if(!index->a || !index->b)
                    throw std::runtime_error("bound index is missing a or b");
                bounds.emplace_back(
                    size_t(*index->a), size_t(*index->b), index->aMirror, index->bMirror);
            }

            TensorOps aOps, bOps;
            if(d.truthy("ComplexConjugateA"))
                aOps.push_back(TensorOp::ComplexConjugate());
            if(d.truthy("ComplexConjugateB"))
                bOps.push_back(TensorOp::ComplexConjugate());
            // ContractionProblemGemm drops a conjugate of a real tensor, which
            // Python names whatever the type.
            auto const          type = rocisa::DataType::ComplexFloat;
            std::vector<size_t> sizes(numIndicesC + bounds.size() + 1, 1);
            try
            {
                return ContractionProblemGemm::FromIndexSizes(frees,
                                                              batches,
                                                              bounds,
                                                              sizes,
                                                              type,
                                                              {},
                                                              aOps,
                                                              type,
                                                              {},
                                                              bOps,
                                                              type,
                                                              {},
                                                              {},
                                                              type,
                                                              {},
                                                              {},
                                                              1.0)
                    .operationIdentifier();
            }
            catch(std::runtime_error const&)
            {
                inconsistentIndices();
            }
        }

        // Contractions.ProblemType.FromOriginalState reads FusedA2A as one of
        // Disabled, GemmA2A, A2AGemm or GemmRS, and a missing key as Disabled.
        FusedA2A fusedA2AMode(Dict const& d)
        {
            if(!d.has("FusedA2A"))
                return FusedA2A::Disabled;
            auto const name = d.text("FusedA2A");
            for(int i = 0; i < static_cast<int>(FusedA2A::Count); i++)
            {
                auto const mode = static_cast<FusedA2A>(i);
                if(ToString(mode) == name)
                    return mode;
            }
            throw std::runtime_error("FusedA2A must be Disabled, GemmA2A, A2AGemm or GemmRS");
        }

        // Contractions.ProblemType.FromOriginalState.
        ProblemType problemTypeFromState(Dict const& d)
        {
            ProblemType rv;
            auto&       record = rv.record;

            auto opIdentifier = operationIdentifier(d);

            auto srcType     = d.dataType("DataType");
            auto dstType     = d.has("DestDataType") ? d.dataType("DestDataType") : srcType;
            auto computeType = d.has("ComputeDataType") ? d.dataType("ComputeDataType") : dstType;

            record.transA = d.truthy("TransposeA");
            record.transB = d.truthy("TransposeB");

            record.computeInputTypeA = d.has("MacDataTypeA") ? d.dataType("MacDataTypeA") : srcType;
            record.computeInputTypeB = d.has("MacDataTypeB") ? d.dataType("MacDataTypeB") : srcType;
            record.aType = d.has("DataTypeA") ? d.dataType("DataTypeA") : record.computeInputTypeA;
            record.bType = d.has("DataTypeB") ? d.dataType("DataTypeB") : record.computeInputTypeB;

            auto either = [&](rocisa::DataType type) {
                return record.aType == type || record.bType == type;
            };
            if(either(rocisa::DataType::Float8BFloat8))
            {
                record.aType = rocisa::DataType::Float8;
                record.bType = rocisa::DataType::BFloat8;
            }
            else if(either(rocisa::DataType::Float8BFloat8_fnuz))
            {
                record.aType = rocisa::DataType::Float8_fnuz;
                record.bType = rocisa::DataType::BFloat8_fnuz;
            }
            else if(either(rocisa::DataType::BFloat8Float8))
            {
                record.aType = rocisa::DataType::BFloat8;
                record.bType = rocisa::DataType::Float8;
            }
            else if(either(rocisa::DataType::BFloat8Float8_fnuz))
            {
                record.aType = rocisa::DataType::BFloat8_fnuz;
                record.bType = rocisa::DataType::Float8_fnuz;
            }

            applyMixedMxComputeInputs(d, srcType, record);

            record.eType = d.has("DataTypeE") ? d.dataType("DataTypeE") : dstType;
            if(d.has("DataTypeAmaxD"))
                d.dataType("DataTypeAmaxD");

            record.cType       = dstType;
            record.dType       = dstType;
            record.computeType = computeType;

            record.highPrecisionAccumulate = d.truthy("HighPrecisionAccumulate", false);
            record.useInitialStridesAB     = d.truthy("UseInitialStridesAB", false);
            record.useInitialStridesCD     = d.truthy("UseInitialStridesCD", false);
            record.stridedBatched          = d.truthy("StridedBatched", true);
            record.groupedGemm             = d.truthy("GroupedGemm", false);
            record.useBeta                 = d.truthy("UseBeta", true);

            record.useBias = 0;
            if(d.has("UseBias"))
            {
                record.useBias               = d.integer("UseBias");
                record.biasDataTypeWhiteList = d.has("BiasDataTypeList")
                                                   ? sortedDataTypes(d["BiasDataTypeList"])
                                                   : biasDataTypeListDefault(d);
                if(auto const* biasSrc = d.find("BiasSrc"))
                {
                    static char const* const sources[] = {"A", "B", "C", "D"};
                    auto                     found     = std::find_if(std::begin(sources),
                                              std::end(sources),
                                              [&](char const* s) { return biasSrc->isText(s); });
                    if(found == std::end(sources))
                        biasSrc->fail("one of A, B, C and D");
                    record.biasSrcWhiteList = {int(found - std::begin(sources))};
                }
            }

            record.useE = d.truthy("UseE", false);

            record.useGateResidual = false;
            if(d.has("UseGateResidual"))
            {
                record.useGateResidual = d.truthy("UseGateResidual");
                record.gateResidualDataTypeWhiteList
                    = d.has("GateResidualDataTypeList")
                          ? sortedDataTypes(d["GateResidualDataTypeList"])
                          : gateResidualDataTypeListDefault(d);
            }

            record.useGradient = d.truthy("Gradient", false);
            record.outputAmaxD = d.truthy("OutputAmaxD", false);
            record.outputPeerD = d.truthy("OutputPeerD", false);
            record.useScaleAB  = d.has("UseScaleAB") ? d.text("UseScaleAB") : "";

            // Contractions.ProblemType.FromOriginalState group-scale checks.
            if(d.has("ScaleBlockSizesA"))
            {
                auto groups = d["ScaleBlockSizesA"];
                if(groups.object().type != object_type::ARRAY)
                    throw std::runtime_error("ScaleBlockSizesA must be a list of supported groups");
                for(auto const& group : groups.list())
                {
                    auto size = group.integer();
                    if(size != 32 && size != 64 && size != 128)
                        throw std::runtime_error("ScaleBlockSizesA entries must be 32, 64 or 128");
                    if(std::find(rv.scaleBlockSizesA.begin(), rv.scaleBlockSizesA.end(), int(size))
                       == rv.scaleBlockSizesA.end())
                        rv.scaleBlockSizesA.push_back(int(size));
                }
                std::sort(rv.scaleBlockSizesA.begin(), rv.scaleBlockSizesA.end());
            }
            if(record.aType == rocisa::DataType::Int4 && rv.scaleBlockSizesA.empty())
                throw std::runtime_error("ScaleBlockSizesA must be non-empty for int4 A (W4A16)");
            if(!rv.scaleBlockSizesA.empty() && record.aType != rocisa::DataType::Int4)
                throw std::runtime_error("ScaleBlockSizesA requires int4 A");
            rv.scaleZeroPointA = d.truthy("ScaleZeroPointA", false);
            if(d.has("Int4EncodingA"))
            {
                auto encoding = d.text("Int4EncodingA");
                if(encoding == "Signed")
                    rv.int4EncodingA = ContractionProblemGemm::Int4Encoding::Signed;
                else if(encoding == "UnsignedBias8")
                    rv.int4EncodingA = ContractionProblemGemm::Int4Encoding::UnsignedBias8;
                else
                    throw std::runtime_error("Int4EncodingA must be Signed or UnsignedBias8");
            }

            record.useScaleCD       = d.truthy("UseScaleCD", false);
            record.useScaleAlphaVec = d.integer("UseScaleAlphaVec", 0);

            rv.batched = d.truthy("Batched");

            rv.activation = d.has("ActivationType") ? activationName(d["ActivationType"]) : "none";
            record.activationType            = activationType(rv.activation);
            record.activationArgLength       = getAdditionalArgNum(record.activationType);
            record.activationComputeDataType = d.dataType("ActivationComputeDataType");
            record.activationNoGuard         = d.truthy("ActivationNoGuard", false);
            record.sparse                    = d.integer("Sparse", 0);

            record.f32XdlMathOp
                = d.has("F32XdlMathOp") ? d.dataType("F32XdlMathOp") : rocisa::DataType::Float;

            record.supportDeviceUserArguments = d.truthy("SupportUserArgs", false);

            record.swizzleTensorA = d.truthy("SwizzleTensorA", false);
            record.swizzleTensorB = d.truthy("SwizzleTensorB", false);
            record.fusedA2A       = fusedA2AMode(d);

            record.mxBlockA     = d.integer("MXBlockA", 0);
            record.mxBlockB     = d.integer("MXBlockB", 0);
            record.mxBlockFreeA = d.integer("MXBlockFreeA", 1);
            record.mxBlockFreeB = d.integer("MXBlockFreeB", 1);
            record.mxTypeA
                = d.has("DataTypeMXSA") ? d.dataType("DataTypeMXSA") : rocisa::DataType::Float;
            record.mxTypeB
                = d.has("DataTypeMXSB") ? d.dataType("DataTypeMXSB") : rocisa::DataType::Float;

            record.metadataLayout     = d.integer("MetadataLayout", 0);
            record.stochasticRounding = d.truthy("StochasticRounding", false);

            record.operationIdentifier = opIdentifier;
            return rv;
        }

        // Contractions.ProblemType.predicates(True, True, True).
        std::vector<std::shared_ptr<ProblemPredicate>> problemTypePredicates(ProblemType const& pt)
        {
            using namespace Predicates::Contraction;
            auto const& r = pt.record;

            std::vector<std::shared_ptr<ProblemPredicate>> rv;
            rv.push_back(withValue<OperationIdentifierEqual>(r.operationIdentifier));
            if(!r.useBeta)
                rv.push_back(std::make_shared<BetaZero>());
            rv.push_back(withValue<BiasDataTypeWhiteList>(r.biasDataTypeWhiteList));
            rv.push_back(withValue<GateResidualDataTypeWhiteList>(r.gateResidualDataTypeWhiteList));
            rv.push_back(withValue<BiasSrcWhiteList>(r.biasSrcWhiteList));
            rv.push_back(withValue<AmaxDCheck>(r.outputAmaxD));
            rv.push_back(withValue<PeerDCheck>(r.outputPeerD));
            if(isAllActivations(pt.activation))
                rv.push_back(withValue<ActivationEnumWhiteList>(activationEnumList(
                    r.activationComputeDataType, pt.activation == "all", r.useGradient)));

            rv.push_back(withValue<TypesEqual>(std::array<rocisa::DataType, 6>{
                r.aType, r.bType, r.cType, r.dType, r.computeInputTypeA, r.computeInputTypeB}));
            rv.push_back(withValue<HighPrecisionAccumulateEqual>(r.highPrecisionAccumulate));
            rv.push_back(withValue<ActivationCheck>(r.activationType));
            rv.push_back(withValue<ActivationComputeTypeEqual>(r.activationComputeDataType));
            rv.push_back(withValue<ActivationNoGuardEqual>(r.activationNoGuard));
            rv.push_back(withValue<UseGradientEqual>(r.useGradient));
            rv.push_back(withValue<UseBiasCheck>(r.useBias));
            rv.push_back(withValue<UseEEqual>(r.useE));
            rv.push_back(withValue<UseGateResidualCheck>(r.useGateResidual));
            rv.push_back(withValue<DataTypeEEqual>(r.eType));
            rv.push_back(withValue<StridedBatchedEqual>(r.stridedBatched));
            rv.push_back(withValue<GroupedGemmEqual>(r.groupedGemm));
            rv.push_back(withValue<UseScaleABCheck>(r.useScaleAB));
            if(!pt.scaleBlockSizesA.empty())
            {
                if(pt.scaleBlockSizesA.size() == 1)
                    rv.push_back(withValue<ScaleBlockSizeA>(pt.scaleBlockSizesA.front()));
                else
                {
                    std::vector<std::shared_ptr<ProblemPredicate>> sizes;
                    for(auto group : pt.scaleBlockSizesA)
                        sizes.push_back(withValue<ScaleBlockSizeA>(group));
                    rv.push_back(disjunction(sizes));
                }
                rv.push_back(withValue<ScaleZeroPointA>(pt.scaleZeroPointA));
                rv.push_back(withValue<Int4EncodingA>(pt.int4EncodingA));
            }
            rv.push_back(withValue<UseScaleCDCheck>(r.useScaleCD));
            rv.push_back(withValue<UseScaleAlphaVecCheck>(r.useScaleAlphaVec));
            rv.push_back(withValue<Sparse>(r.sparse));
            // Mirrors ProblemType.predicates(): only sparse problem types carry a
            // metadata layout, so only they emit the predicate.
            if(r.sparse)
                rv.push_back(withValue<MetadataLayout>(r.metadataLayout));
            rv.push_back(withValue<F32XdlMathOpEqual>(r.f32XdlMathOp));
            rv.push_back(withValue<SupportDeviceUserArguments>(r.supportDeviceUserArguments));
            rv.push_back(withValue<SwizzleTensorA>(r.swizzleTensorA));
            rv.push_back(withValue<SwizzleTensorB>(r.swizzleTensorB));
            rv.push_back(withValue<FusedA2AEqual>(r.fusedA2A));
            if(r.fusedA2A != FusedA2A::Disabled && pt.batched)
                rv.push_back(withIndexValue<BatchSizeEqual>(size_t(0), size_t(1)));
            rv.push_back(withValue<MXBlockA>(r.mxBlockA));
            if(r.mxBlockA)
            {
                rv.push_back(withValue<DataTypeMXSA>(r.mxTypeA));
                rv.push_back(withValue<MXBlockFreeA>(r.mxBlockFreeA));
            }
            rv.push_back(withValue<MXBlockB>(r.mxBlockB));
            if(r.mxBlockB)
            {
                rv.push_back(withValue<DataTypeMXSB>(r.mxTypeB));
                rv.push_back(withValue<MXBlockFreeB>(r.mxBlockFreeB));
            }
            return rv;
        }

        // Contractions.ASSERT_DIM_MAP_PREDICATES. A value of -1 skips that index.
        bool isDimAssertKey(std::string const& key)
        {
            return key == "AssertSizeEqual" || key == "AssertSizeGreaterThan"
                   || key == "AssertSizeLessThan" || key == "AssertStrideAEqual"
                   || key == "AssertStrideBEqual" || key == "AssertStrideCEqual"
                   || key == "AssertStrideDEqual";
        }

        // Contractions.extractDimPredicate. One constraint is that predicate;
        // more than one is their conjunction. An empty map, or a map whose
        // values are all -1, contributes nothing.
        std::shared_ptr<ProblemPredicate> dimAssertPredicate(std::string const& key,
                                                             Value const&       value)
        {
            using namespace Predicates::Contraction;
            if(value.object().type != object_type::MAP)
                throw std::runtime_error(key + " must be a dict of {index: value}");

            auto make = [&](size_t index, size_t size) -> std::shared_ptr<ProblemPredicate> {
                if(key == "AssertSizeEqual")
                    return withIndexValue<SizeEqual>(index, size);
                if(key == "AssertSizeGreaterThan")
                    return withIndexValue<SizeGreaterThan>(index, size);
                if(key == "AssertSizeLessThan")
                    return withIndexValue<SizeLessThan>(index, size);
                if(key == "AssertStrideAEqual")
                    return withIndexValue<StrideAEqual>(index, size);
                if(key == "AssertStrideBEqual")
                    return withIndexValue<StrideBEqual>(index, size);
                if(key == "AssertStrideCEqual")
                    return withIndexValue<StrideCEqual>(index, size);
                if(key == "AssertStrideDEqual")
                    return withIndexValue<StrideDEqual>(index, size);
                throw std::runtime_error("Unknown assertion key: " + key);
            };

            std::vector<std::shared_ptr<ProblemPredicate>> predicates;
            auto const&                                    map = value.object().via.map;
            for(uint32_t i = 0; i < map.size; i++)
            {
                Value index(map.ptr[i].key, value.path() + " index");
                Value entry(map.ptr[i].val, value.path());
                if(index.object().type != object_type::POSITIVE_INTEGER
                   && index.object().type != object_type::NEGATIVE_INTEGER)
                    index.fail("an integer index");
                auto position = index.integer();
                if(position < 0)
                    index.fail("an index >= 0");
                if(entry.equals(-1))
                    continue;
                if(entry.object().type != object_type::POSITIVE_INTEGER
                   && entry.object().type != object_type::NEGATIVE_INTEGER)
                    entry.fail("an integer");
                auto size = entry.integer();
                if(size < 0)
                    entry.fail("a size >= 0");
                predicates.push_back(make(size_t(position), size_t(size)));
            }
            if(predicates.empty())
                return nullptr;
            return conjunction(predicates);
        }

        // Contractions.ProblemPredicate.FromOriginalKeyPair.
        std::shared_ptr<ProblemPredicate> problemPredicateFromKeyPair(std::string const& key,
                                                                      Value const&       value)
        {
            using namespace Predicates::Contraction;
            if(key == "AssertAIGreaterThanEqual")
                return value.number() > 0 ? withValue<AIGreaterThanEqual>(value.number()) : nullptr;
            if(key == "AssertAILessThanEqual")
                return value.number() > 0 ? withValue<AILessThanEqual>(value.number()) : nullptr;
            if(isDimAssertKey(key))
                return dimAssertPredicate(key, value);
            // Contractions.ASSERT_ALPHA_VALUE_NAMES.
            if(key == "AssertAlphaValue")
            {
                if(!value.equals(1))
                    value.fail("1, the only AssertAlphaValue");
                return withValue<AlphaValue>(ScalarValue::One);
            }

            auto endsWith = [&](std::string_view suffix) {
                return key.size() >= suffix.size()
                       && key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0;
            };
            if(endsWith("Multiple"))
            {
                if(value.equals(1))
                    return nullptr;
                if(key == "AssertFree0ElementMultiple")
                    return withIndexValue<Free0SizeMultiple>(size_t(0), size_t(value.integer()));
                if(key == "AssertFree1ElementMultiple")
                    return withIndexValue<Free1SizeMultiple>(size_t(0), size_t(value.integer()));
                if(key == "AssertSummationElementMultiple")
                    return withIndexValue<BoundSizeMultiple>(int64_t(-1), size_t(value.integer()));
                throw std::runtime_error("Unknown Multiple Value: " + key);
            }

            if(key.rfind("Assert", 0) == 0)
                throw std::runtime_error("Unknown assertion key: " + key);
            return nullptr;
        }

        // Contractions.mxScaleFormatId: a name it does not know is NoSwizzle.
        int mxScaleFormatId(Dict const& d)
        {
            auto const* value = d.find("MXScaleFormat");
            if(!value)
                return 0;
            if(value->isText("HostPreSwizzle"))
                return 1;
            if(value->isText("InMemorySwizzle"))
                return 2;
            if(value->isText("HostPreSwizzle128x4"))
                return 3;
            return 0;
        }

        // Contractions.ProblemPredicate.CompoundPredicates.
        std::vector<std::shared_ptr<ProblemPredicate>>
            compoundPredicates(Dict const& state, ProblemType const& problemType)
        {
            using namespace Predicates::Contraction;
            std::vector<std::shared_ptr<ProblemPredicate>> rv;
            auto const                                     problem = state.dict("ProblemType");

            if(state.has("BatchSizeEqual"))
                rv.push_back(withIndexValue<BatchSizeEqual>(
                    size_t(0), size_t(state.integer("BatchSizeEqual"))));

            if(state.has("SynchronizerSizeCheck") && state.truthy("SynchronizerSizeCheck"))
            {
                std::array<int, 6> value;
                value[0] = int(state.integer("MacroTile0"));
                value[1] = int(state.integer("MacroTile1"));
                if(state.truthy("EnableMatrixInstruction"))
                {
                    auto miWaveTile = state["MIWaveTile"].list();
                    if(miWaveTile.size() < 2)
                        state["MIWaveTile"].fail("a list of 2 values");
                    value[2] = int(miWaveTile[0].integer() * miWaveTile[1].integer());
                }
                else
                    value[2] = int(state.integer("ThreadTile0") * state.integer("ThreadTile1"));
                if(!state["NumElementsPerBatchStore"].equals(0))
                    value[3] = int(
                        quotient(state["NumElementsPerThread"], state["NumElementsPerBatchStore"]));
                else
                    value[3] = int(state.integer("NumElementsPerThread"));
                value[4] = int(std::ceil(quotient(state["NumThreads"], state["WavefrontSize"])));
                value[5] = int(state.integer("GlobalSplitU"));
                rv.push_back(withIndexValue<SynchronizerSizeCheck>(size_t(0), value));
            }

            if(state.dict("InternalSupportParams").integer("KernArgsVersion") >= 1
               && !policyOf(state).persistent())
                rv.push_back(withIndexValue<WorkgroupNumberCheck>(
                    size_t(0),
                    std::array<int, 3>{int(state.integer("MacroTile0")),
                                       int(state.integer("MacroTile1")),
                                       int(state.integer("GlobalSplitU"))}));

            if(problemType.record.aType != rocisa::DataType::Int8x4)
            {
                auto minFree0
                    = problem.truthy("TLUA") ? state.integer("GlobalReadVectorWidthA") : 1;
                auto minFree1
                    = problem.truthy("TLUB") ? state.integer("GlobalReadVectorWidthB") : 1;
                rv.push_back(withValue<LeadingFree0SizesGreaterOrEqual>(size_t(minFree0)));
                rv.push_back(withValue<LeadingFree1SizesGreaterOrEqual>(size_t(minFree1)));
            }

            if(state["PackedC0IndicesX"].list().size() > 1)
                rv.push_back(std::make_shared<CDStridesEqual>());

            if(state.has("KernelLanguage"))
                rv.push_back(withValue<KernelLanguageCompatible>(enumByName<KernelLanguage>(
                    state["KernelLanguage"],
                    static_cast<int>(KernelLanguage::Count),
                    [](KernelLanguage k) { return KernelLanguageTypeInfo::Get(k).name; },
                    "a kernel language")));

            if(state.has("GlobalSplitU")
               && (state["GlobalSplitU"].number() > 1 || state["GlobalSplitU"].equals(-1)))
            {
                if(!state.has("_GlobalAccumulation")
                   || !state["_GlobalAccumulation"].isText("MultipleBuffer"))
                    rv.push_back(withValue<DeterministicModeEqual>(false));
            }

            if(policyOf(state).streamK() && state.has("StreamKAtomic")
               && state["StreamKAtomic"].equals(1))
                rv.push_back(withValue<DeterministicModeEqual>(false));

            bool bufferLoad = state.has("BufferLoad") && state["BufferLoad"].equals(1);
            if(bufferLoad)
            {
                bool tlua      = problem.truthy("TLUA");
                bool tlub      = problem.truthy("TLUB");
                bool mayShiftA = tlua
                                 && state["AssertFree0ElementMultiple"].number()
                                        < state["GlobalReadVectorWidthA"].number();
                bool mayShiftB = tlub
                                 && state["AssertFree1ElementMultiple"].number()
                                        < state["GlobalReadVectorWidthB"].number();
                BufferLoadCheckPacket packet;
                packet.shiftPtrElemB = mayShiftB ? state.integer("GlobalReadVectorWidthB") : 0;
                packet.shiftPtrElemA = mayShiftA ? state.integer("GlobalReadVectorWidthA") : 0;
                packet.depthUorMT1   = tlub ? state.integer("DepthU") : state.integer("MacroTile1");
                packet.depthUorMT0   = tlua ? state.integer("DepthU") : state.integer("MacroTile0");
                rv.push_back(withValue<BufferLoadOffsetLimitCheck>(packet));
            }

            if(bufferLoad)
                rv.push_back(withValue<BufferLoadOffsetLimitCheck_Beta>(
                    size_t(state.integer("MacroTile1"))));

            if(state.has("BufferStore") && state["BufferStore"].equals(1))
                rv.push_back(
                    withValue<BufferStoreOffsetLimitCheck>(size_t(state.integer("MacroTile1"))));

            if(state.has("PrefetchGL2") && state["PrefetchGL2"].number() > 0
               && state.truthy("PrefetchGL2SAddr", false))
            {
                std::vector<int64_t> clusterDim{1, 1};
                if(auto const* dim = state.find("ClusterDim"))
                    clusterDim = dim->integers();
                if(clusterDim.size() < 2)
                    state["ClusterDim"].fail("a list of 2 values");
                // Python's problemType.get(key, fallback) or fallback.
                auto orFallback = [&problem](char const* key, int64_t fallback) {
                    auto const* value = problem.find(key);
                    return value && value->truthy() ? value->integer() : fallback;
                };
                auto const depthU   = state.integer("DepthU");
                bool const metadata = state.truthy("enableTDMMetadata", false);

                GL2PrefetchSAddrCheckPacket packet;
                packet.tluA           = problem.truthy("TLUA");
                packet.tluB           = problem.truthy("TLUB");
                packet.depthUA        = state.integer("_DepthUA", depthU);
                packet.depthUB        = state.integer("_DepthUB", depthU);
                packet.clusterMT0     = state.integer("MacroTile0") * clusterDim[0];
                packet.clusterMT1     = state.integer("MacroTile1") * clusterDim[1];
                packet.depthU         = depthU;
                packet.matrixInstK    = state.integer("MatrixInstK", 0);
                packet.mxBlockA       = orFallback("MXBlockA", 0);
                packet.mxBlockB       = orFallback("MXBlockB", 0);
                packet.mxBlockFreeA   = std::max<int64_t>(1, orFallback("MXBlockFreeA", 1));
                packet.mxBlockFreeB   = std::max<int64_t>(1, orFallback("MXBlockFreeB", 1));
                packet.metadata       = metadata;
                packet.tluMetadata    = metadata && problem.truthy("TLUMetadata", false);
                packet.depthUMetadata = metadata ? state.integer("_DepthUMetadata", depthU) : 0;
                packet.clusterMTMetadata
                    = metadata ? state.integer("MacroTileMetadata")
                                     * clusterDim[problem.integer("Sparse", 0) == 2 ? 1 : 0]
                               : 0;
                rv.push_back(withValue<GL2PrefetchSAddrOffsetLimitCheck>(packet));
            }

            if(state.has("_GlobalAccumulation") && !state["_GlobalAccumulation"].isNone()
               && !policyOf(state).persistent())
                rv.push_back(withValue<GlobalSplitUCheckMinK>(
                    std::array<int, 2>{32, int(state.integer("GlobalSplitU"))}));

            if(state.has("WorkGroupMappingXCC") && state.has("WorkGroupMappingXCCGroup"))
            {
                // Value only. Construction does not call hipGetDevice; the first
                // evaluation does. The test constructor freezes a count of 0
                // and then rejects every kernel.
                rv.push_back(std::make_shared<WorkgroupMappingXCCCheck>(
                    std::array<int, 2>{int(state.integer("WorkGroupMappingXCC")),
                                       int(state.integer("WorkGroupMappingXCCGroup"))}));
            }

            if(problem.truthy("SwizzleTensorA"))
                rv.push_back(withValue<SwizzleTensorA>(true));

            if(problem.truthy("SwizzleTensorB"))
                rv.push_back(withValue<SwizzleTensorB>(true));

            if(problemType.record.mxBlockA || problemType.record.mxBlockB)
                rv.push_back(withValue<MXScaleFormatEquals>(mxScaleFormatId(state)));

            // SDMA_COPY_FIELD_BITS_* in Tensile/Common/Constants.py.
            if(problemType.record.fusedA2A == FusedA2A::GemmA2A)
            {
                auto const isa     = state["ISA"].list();
                bool const gfx1250 = isa[0].integer() == 12 && isa[1].integer() == 5;
                rv.push_back(withValue<GemmA2AShape>(std::array<int64_t, 3>{
                    state.integer("MacroTile0"), gfx1250 ? 16 : 19, gfx1250 ? 16 : 14}));
            }
            else if(problemType.record.fusedA2A == FusedA2A::GemmRS)
            {
                std::vector<int64_t> clusterDim{1, 1};
                if(auto const* dim = state.find("ClusterDim"))
                    clusterDim = dim->integers();
                if(clusterDim.size() < 2)
                    state["ClusterDim"].fail("a list of 2 values");
                rv.push_back(
                    withValue<GemmRSShape>(std::array<int64_t, 6>{state.integer("MacroTile0"),
                                                                  state.integer("MacroTile1"),
                                                                  clusterDim[0],
                                                                  clusterDim[1],
                                                                  16,
                                                                  16}));
            }

            // Exact-size custom kernels record the M/N/K window they won.
            if(auto const* bounds = state.find("CustomKernelSizePredicate"))
            {
                for(auto const& boundValue : bounds->list())
                {
                    Dict bound(boundValue);
                    auto tag   = bound.text("tag");
                    auto index = size_t(bound.integer("index"));
                    auto value = size_t(bound.integer("value"));
                    if(tag == "SizeGreaterThan")
                        rv.push_back(withIndexValue<SizeGreaterThan>(index, value));
                    else if(tag == "SizeLessThan")
                        rv.push_back(withIndexValue<SizeLessThan>(index, value));
                    else if(tag == "SizeEqual")
                        rv.push_back(withIndexValue<SizeEqual>(index, value));
                    else
                        throw std::runtime_error("Unknown CustomKernelSizePredicate tag: " + tag);
                }
            }

            if(state.truthy("ReuseAcrossPersistent", false))
            {
                auto kIdx   = size_t(problem.integer("NumIndicesC"));
                auto kTiles = state.integer("_RAPNumResidentKTiles");
                auto depthU = state.integer("DepthU");
                rv.push_back(withIndexValue<SizeGreaterThan>(kIdx, size_t(0)));
                rv.push_back(withIndexValue<SizeLessThan>(kIdx, size_t(kTiles * depthU + 1)));
            }

            // After the custom-size and ReuseAcrossPersistent predicates, matching
            // CompoundPredicates. A2ASubRounds has no default: Python indexes the key.
            if(problemType.record.fusedA2A == FusedA2A::A2AGemm)
                rv.push_back(withValue<A2AGemmShape>(state.integer("DepthU")
                                                     * state.integer("A2ASubRounds")));

            return rv;
        }

        // Contractions.ProblemPredicate.FromOriginalState.
        std::shared_ptr<ProblemPredicate> problemPredicateFromState(Dict const&        d,
                                                                    ProblemType const& problemType)
        {
            auto problemTypePreds = problemTypePredicates(problemType);
            auto compoundPreds    = compoundPredicates(d, problemType);

            std::vector<std::shared_ptr<ProblemPredicate>> predicates;
            for(auto const& item : d.items())
                if(auto predicate = problemPredicateFromKeyPair(item.first, item.second))
                    predicates.push_back(predicate);
            predicates.insert(predicates.end(), problemTypePreds.begin(), problemTypePreds.end());
            predicates.insert(predicates.end(), compoundPreds.begin(), compoundPreds.end());
            return conjunction(predicates);
        }

        // Contractions.TaskPredicate.FromOriginalState.
        std::shared_ptr<TaskPredicate> taskPredicateFromState(Dict const& d)
        {
            std::vector<std::shared_ptr<TaskPredicate>> predicates;
            for(auto const& item : d.items())
                if(item.first == "_WorkspaceSizePerElemC" && item.second.number() > 0)
                    predicates.push_back(
                        std::make_shared<Predicates::Contraction::WorkspaceCheck>());
            if(!policyOf(d).persistent())
                predicates.push_back(std::make_shared<Predicates::Contraction::LaunchLimits>());
            return conjunction(predicates);
        }

        // Hardware.HardwarePredicate._createPciChipIdPredicate.
        std::shared_ptr<AMDGPUPredicate> pciChipIdPredicate(Value const* deviceNames)
        {
            std::vector<Value> names;
            if(deviceNames && !deviceNames->isNone())
            {
                if(deviceNames->object().type == object_type::STR)
                    names.push_back(*deviceNames);
                else if(deviceNames->truthy())
                    names = deviceNames->list();
            }

            static std::regex const                       deviceName("^Device\\s+([0-9a-fA-F]+)$");
            std::vector<std::shared_ptr<AMDGPUPredicate>> predicates;
            for(auto const& name : names)
            {
                if(name.isNone())
                    continue;
                auto        text  = name.text();
                auto        first = text.find_first_not_of(" \t\n\r\f\v");
                auto        last  = text.find_last_not_of(" \t\n\r\f\v");
                std::string stripped
                    = first == std::string::npos ? "" : text.substr(first, last - first + 1);
                std::smatch match;
                if(!std::regex_match(stripped, match, deviceName))
                    throw std::runtime_error("Invalid device name format: '" + text
                                             + "', expected 'Device XXXX'");
                // Python matches the id's text against 4-digit ids, so a
                // zero-padded id names no chip.
                auto chipId = match[1].str();
                if(chipId.size() != 4)
                    continue;
                auto id = int(std::stoi(chipId, nullptr, 16));
                if(!ChipIdRegistry::isKnownChipId(id))
                    continue;
                predicates.push_back(std::make_shared<Predicates::GPU::PciChipIdEqual>(id));
            }
            if(predicates.empty())
                return nullptr;
            return disjunction(predicates);
        }

        // Hardware.HardwarePredicate.FromHardware.
        std::shared_ptr<HardwarePredicate>
            hardwarePredicate(Value const& isaValue, Value const* cuCount, Value const* deviceNames)
        {
            auto isa = isaValue.list();
            if(isa.size() < 3)
                isaValue.fail("an ISA version");
            auto               stepping = isa[2].integer();
            std::ostringstream step;
            if(stepping < 0)
                step << '-';
            step << std::hex << (stepping < 0 ? -uint64_t(stepping) : uint64_t(stepping));
            auto gfxArch = "gfx" + std::to_string(isa[0].integer())
                           + std::to_string(isa[1].integer()) + step.str();

            auto processor = AMDGPU::toProcessor(gfxArch);
            if(AMDGPU::toString(processor) != gfxArch)
                throw std::runtime_error("Solution state ISA names an unknown processor "
                                         + gfxArch);

            std::vector<std::shared_ptr<AMDGPUPredicate>> props;
            props.push_back(std::make_shared<Predicates::GPU::ProcessorEqual>(processor));
            if(cuCount && !cuCount->isNone())
                props.push_back(
                    std::make_shared<Predicates::GPU::CUCountEqual>(int(cuCount->integer())));
            if(ChipIdRegistry::supportsChipIdPredicate(processor))
                if(auto pciChipId = pciChipIdPredicate(deviceNames))
                    props.push_back(pciChipId);

            return std::make_shared<Predicates::IsSubclass<Hardware, AMDGPU>>(
                props.size() == 1 ? props.front() : conjunction(props));
        }

        // KernelWriterConversionAsm.supportsProblemType, with every bias type supported
        // (asmGlobalSplitUPGR): the problem types whose PostGSU kernels are all assembly,
        // as the library builds them (PostGSUKernelLanguage Assembly, the default).
        bool asmPostGsuProblemType(Dict const& pt)
        {
            if(pt.truthy("UseE", false) || pt.truthy("UseScaleAB", false)
               || pt.truthy("UseScaleCD", false) || pt.truthy("UseGateResidual", false)
               || pt.truthy("Gradient", false))
                return false;
            auto useBias          = pt.integer("UseBias", 0);
            auto useScaleAlphaVec = pt.integer("UseScaleAlphaVec", 0);
            if((useBias != 0 && useBias != 1) || (useScaleAlphaVec != 0 && useScaleAlphaVec != 1))
                return false;
            auto activation
                = pt.has("ActivationType") ? activationName(pt["ActivationType"]) : "none";
            if(activation != "none"
               && (activation != "hipblaslt_all"
                   || pt.dataType("ActivationComputeDataType") != rocisa::DataType::Float))
                return false;
            auto type = pt.dataType("DataType");
            if(type == rocisa::DataType::Int8 || type == rocisa::DataType::Int32
               || type == rocisa::DataType::Double || DataTypeInfo::Get(type).isComplex)
                return false;
            if(pt.dataType("ComputeDataType") != rocisa::DataType::Float
               || pt.dataType("DestDataType") != rocisa::DataType::BFloat16)
                return false;
            if(!pt.truthy("StridedBatched", true) || pt.integer("NumIndicesC") != 3
               || pt.truthy("UseInitialStridesCD", false) || pt.truthy("StochasticRounding", false))
                return false;
            if(useBias)
            {
                auto biasTypes = pt.has("BiasDataTypeList")
                                     ? sortedDataTypes(pt["BiasDataTypeList"])
                                     : biasDataTypeListDefault(pt);
                for(auto biasType : biasTypes)
                    if(biasType != rocisa::DataType::Float
                       && biasType != rocisa::DataType::BFloat16)
                        return false;
            }
            return true;
        }

        // KernelWriterConversionAsm.solutionGlobalSplitUPGR: 64 where the PostGSU kernels
        // of a solution are the MultipleBuffer ones and all assembly (gfx1250), else
        // GlobalSplitUPGR.
        size_t solutionGlobalSplitUPGR(Dict const& d)
        {
            constexpr size_t AsmGlobalSplitUPGR = 64;
            bool             multipleBuffer     = false;
            if(auto const* algorithm = d.find("GlobalSplitUAlgorithm"))
            {
                if(algorithm->isText("MultipleBufferSingleKernel"))
                    multipleBuffer = d.integer("AdaptiveGemmGSUA", 0) != 0;
                else
                    multipleBuffer = algorithm->object().type == object_type::STR
                                     && !algorithm->isText("SingleBuffer")
                                     && !algorithm->isText("AtomicDest");
            }
            if(!multipleBuffer || d["ISA"].integers() != std::vector<int64_t>{12, 5, 0}
               || !asmPostGsuProblemType(d.dict("ProblemType")))
                return GlobalSplitUPGR;
            return AsmGlobalSplitUPGR;
        }

        // Contractions.SizeMapping.FromOriginalState.
        SizeMapping sizeMappingFromState(Dict const& d, SizeMapping s)
        {
            auto policy = policyOf(d);
            auto prefetchAcrossPersistent
                = policy.persistent() ? d.integer("PrefetchAcrossPersistent", 0) : 0;

            int         globalAccum  = 0;
            auto const& accumulation = d["_GlobalAccumulation"];
            if(accumulation.isText("SingleBuffer"))
                globalAccum = 1;
            if(accumulation.isText("MultipleBuffer"))
                globalAccum = 2;
            if(accumulation.isText("MultipleBufferSingleKernel"))
                globalAccum = 3;
            if(accumulation.isText("PartialsBuffer"))
                globalAccum = 4;
            auto pgr = int64_t(d["PrefetchGlobalRead"].number());

            double tile;
            if(d.truthy("EnableMatrixInstruction"))
            {
                auto miWaveTile = d["MIWaveTile"].list();
                if(miWaveTile.size() < 2)
                    d["MIWaveTile"].fail("a list of 2 values");
                tile = miWaveTile[0].number() * miWaveTile[1].number();
            }
            else
                tile = d["ThreadTile0"].number() * d["ThreadTile1"].number();
            double elements              = !d["NumElementsPerBatchStore"].equals(0)
                                               ? std::ceil(quotient(d["NumElementsPerThread"],
                                                       d["NumElementsPerBatchStore"]))
                                               : d["NumElementsPerThread"].number();
            double waves                 = std::ceil(quotient(d["NumThreads"], d["WavefrontSize"]));
            auto   synchronizerSizePerWG = std::ceil(tile * elements * waves);

            auto workGroupMapping = [&]() -> int {
                if(d["SpaceFillingAlgo"].list().empty())
                    return int(d.integer("WorkGroupMapping"));
                // convertSFCWGMListToHex: [[M1, N1], [M2, N2]] packed from the
                // low byte up as M1, N1, M2, N2, read back as a signed int.
                uint64_t output = 0;
                auto     levels = d["SFCWGM"].list();
                for(size_t idx = 0; idx < levels.size(); idx++)
                {
                    auto dims = levels[idx].list();
                    if(dims.size() < 2)
                        levels[idx].fail("a list of 2 values");
                    if(16 * idx < 32)
                        output |= uint64_t(dims[0].integer()) << (16 * idx);
                    if(8 + 16 * idx < 32)
                        output |= uint64_t(dims[1].integer()) << (8 + 16 * idx);
                }
                return static_cast<int32_t>(static_cast<uint32_t>(output & 0xFFFFFFFF));
            };

            bool dtva = d.truthy("DirectToVgprA");
            bool dtvb = d.truthy("DirectToVgprB");
            bool dtlA = d.truthy("DirectToLdsA");
            bool dtlB = d.truthy("DirectToLdsB");

            s.waveNum = floorQuotient(d["NumThreads"], d["WavefrontSize"]);
            assignSequence(d["WorkGroup"], s.workGroupSize);
            s.macroTile  = dim3(d.integer("MacroTile0"), d.integer("MacroTile1"), 1);
            s.threadTile = dim3(0, 0, 0);
            assignSequence(d["ThreadTile"], s.threadTile);
            assignArray(d["MatrixInstruction"], s.matrixInstruction);
            s.grvwA              = d.integer("GlobalReadVectorWidthA");
            s.grvwB              = d.integer("GlobalReadVectorWidthB");
            s.gwvwC              = d.integer("StoreVectorWidth");
            s.gwvwD              = d.integer("StoreVectorWidth");
            s.workGroupMapping   = workGroupMapping();
            s.staggerU           = d.integer("StaggerU", 0);
            s.staggerUMapping    = d.integer("StaggerUMapping", 0);
            s.depthU             = d.integer("DepthU");
            s.globalSplitUPGR    = solutionGlobalSplitUPGR(d);
            s.globalSplitU       = int16_t(d.integer("GlobalSplitU"));
            s.staggerStrideShift = d.integer("_staggerStrideShift", 0);
            s.packBatchDims      = 0;

            s.tileProcessingStrategy   = policy.strategy;
            s.workAssignment           = policy.assignment;
            s.streamKAtomic            = int(d.integer("StreamKAtomic", 0));
            s.prefetchAcrossPersistent = int(prefetchAcrossPersistent);
            s.magicDivAlg              = int(d.integer("MagicDivAlg", 1));
            s.sourceKernel             = d["KernelLanguage"].isText("Source");
            s.globalAccumulation       = globalAccum;
            s.adaptiveGemm             = int(d.integer("AdaptiveGemm", 0));
            s.adaptiveGemmGSUA         = int(d.integer("AdaptiveGemmGSUA", 0));
            s.workspaceSizePerElemC    = d.integer("_WorkspaceSizePerElemC");
            s.workspaceSizePerElemBias = d.integer("_WorkspaceSizePerElemBias");
            s.a2aSubRounds             = int(d.integer("A2ASubRounds", 1));
            s.activationFused          = d.truthy("ActivationFused");
            s.workGroupMappingXCC      = int(d.integer("WorkGroupMappingXCC"));
            s.workGroupMappingXCCGroup = int(d.integer("WorkGroupMappingXCCGroup"));
            s.globalSplitUCoalesced    = d.truthy("GlobalSplitUCoalesced");
            s.globalSplitUWorkGroupMappingRoundRobin
                = d.truthy("GlobalSplitUWorkGroupMappingRoundRobin");

            s.CUOccupancy              = int(d.integer("CUOccupancy"));
            s.PrefetchGlobalRead       = int(pgr);
            s.MathClocksUnrolledLoop   = int(d.integer("MathClocksUnrolledLoop"));
            s.synchronizerSizePerWG    = size_t(synchronizerSizePerWG);
            s.nonTemporalA             = int(d.integer("NonTemporalA"));
            s.nonTemporalB             = int(d.integer("NonTemporalB"));
            s.temporalHintA            = int(d.integer("TemporalHintA", 0));
            s.temporalHintB            = int(d.integer("TemporalHintB", 0));
            s.temporalHintD            = int(d.integer("TemporalHintD", 0));
            s.hasTemporalHint          = d.truthy("_HasTemporalHint", false);
            s.adaptiveGemmNTAB         = int(d.integer("AdaptiveGemmNTAB", 0));
            s.customMainLoopScheduling = int(d.integer("UseCustomMainLoopSchedule"));
            s.useSubtileImpl           = d.truthy("UseSubtileImpl", false);

            s.NonTemporalD                  = int(d.integer("NonTemporalD"));
            s.WaveSeparateGlobalReadA       = int(d.integer("WaveSeparateGlobalReadA"));
            s.WaveSeparateGlobalReadB       = int(d.integer("WaveSeparateGlobalReadB"));
            s.UnrollLoopSwapGlobalReadOrder = int(d.integer("UnrollLoopSwapGlobalReadOrder"));
            s.DirectToVgprA                 = dtva;
            s.DirectToVgprB                 = dtvb;
            s.NumLoadsCoalescedA            = int(d.integer("NumLoadsCoalescedA"));
            s.NumLoadsCoalescedB            = int(d.integer("NumLoadsCoalescedB"));
            assignArray(d["MIWaveGroup"], s.waveGroup);
            s.VectorWidthA    = int(d.integer("VectorWidthA"));
            s.VectorWidthB    = int(d.integer("VectorWidthB"));
            s.LocalSplitU     = int(d.integer("LocalSplitU"));
            s.DirectToLdsA    = dtlA;
            s.DirectToLdsB    = dtlB;
            s.WavefrontSize   = int(d.integer("WavefrontSize"));
            s.OneLDSBuffer    = d.integer("1LDSBuffer", 0) == 1;
            s.SourceSwap      = d.truthy("SourceSwap", false);
            s.UnrollMajorLDSA = d.has("UnrollMajorLDSA") ? int(d.truthy("UnrollMajorLDSA")) : -1;
            s.UnrollMajorLDSB = d.has("UnrollMajorLDSB") ? int(d.truthy("UnrollMajorLDSB")) : -1;
            s.enableLDSTrA    = d.truthy("enableLDSTrA", false);
            s.enableLDSTrB    = d.truthy("enableLDSTrB", false);
            s.BufferLoad      = !d.has("BufferLoad") || d.truthy("BufferLoad");
            s.BufferStore     = !d.has("BufferStore") || d.truthy("BufferStore");
            s.expertSchedulingMode = int(d.integer("ExpertSchedulingMode", 0));
            s.PrefetchLocalRead    = int(d.integer("PrefetchLocalRead", 1));
            s.HalfPLR              = int(d.integer("HalfPLR", 0));
            s.PrefetchGL2          = int(d.integer("PrefetchGL2", 0));
            s.TDMInst              = int(d.integer("TDMInst", 0));
            s.TDMFuse              = int(d.integer("TDMFuse", 0));
            s.Multicast            = int(d.truthy("Multicast", false));
            assignSequence(d["ClusterDim"], s.clusterDim);
            // Rejects the StreamKAtomic of a state that is not StreamK.
            s.validateExecutionPolicy();
            return s;
        }

        // Contractions.InternalArgsSupport.FromOriginalState.
        ContractionSolution::InternalArgsSupport internalArgsSupportFromState(Dict const& d)
        {
            auto isp    = d.dict("InternalSupportParams");
            bool useSFC = isp.truthy("UseSFC")
                          || (d.has("SpaceFillingAlgo") && !d["SpaceFillingAlgo"].list().empty());
            ContractionSolution::InternalArgsSupport rv;
            rv.version                   = isp.integer("KernArgsVersion");
            rv.persistentLoopArgsVersion = isp.integer("PersistentLoopArgsVersion", 0);
            rv.gsu                       = isp.truthy("SupportUserGSU");
            rv.wgm                       = isp.truthy("SupportCustomWGM");
            rv.staggerU                  = isp.truthy("SupportCustomStaggerU");
            rv.perTileExtraIters         = isp.truthy("SupportStreamKPerTileExtraIters", false);
            rv.arrivalFixup              = isp.truthy("SupportStreamKArrivalFixup", false);
            rv.dynamicUnevenParts        = isp.truthy("SupportStreamKDynamicUnevenParts", false);
            rv.dynamicParallel           = isp.truthy("SupportStreamKDynamicParallel", false);
            rv.occupancyProbe            = isp.truthy("SupportOccupancyProbe", false);
            rv.pureGemmArgBit            = isp.truthy("SupportPureGemmArgBit", false);
            rv.groupedNativeArgs         = isp.truthy("SupportGroupedNativeArgs", false);
            rv.useUniversalArgs          = isp.truthy("UseUniversalArgs");
            rv.useSFC                    = useSFC;
            return rv;
        }

        // Contractions.CustomKernel.FromOriginalState copies the block into the
        // record, so it is read as the library reads the record's customKernel.
        CustomKernel customKernelFromState(Value const& value)
        {
            Dict d(value);
            for(auto key : {"name", "args", "macrotile", "threads", "grid"})
                (void)d[key];
            CustomKernel                    rv;
            Serialization::MessagePackInput io(value.object());
            try
            {
                io.input(rv);
            }
            catch(msgpack::type_error const&)
            {
                value.fail("a custom kernel the library can read");
            }
            if(!io.error.empty())
                value.fail("a custom kernel the library can read: " + io.error.front());
            return rv;
        }

        // SolutionIdGen.decode_solution_uid: 0u or 0U, then base62 digits
        // (0-9, A-Z, a-z) with no leading zero, in uint64 range.
        uint64_t solutionUidFromState(Value const& value)
        {
            char const* form = "a SolutionUID: 0u and base62 digits without a leading zero";
            if(value.object().type != object_type::STR)
                value.fail(form);
            auto const text = view(value.object());
            if(text.size() < 3 || text[0] != '0' || (text[1] != 'u' && text[1] != 'U'))
                value.fail(form);
            auto const digits = text.substr(2);
            if(digits.size() > 1 && digits[0] == '0')
                value.fail(form);

            uint64_t rv = 0;
            for(char c : digits)
            {
                uint64_t digit = 0;
                if(c >= '0' && c <= '9')
                    digit = uint64_t(c - '0');
                else if(c >= 'A' && c <= 'Z')
                    digit = uint64_t(c - 'A') + 10;
                else if(c >= 'a' && c <= 'z')
                    digit = uint64_t(c - 'a') + 36;
                else
                    value.fail(form);
                if(rv > (std::numeric_limits<uint64_t>::max() - digit) / 62)
                    value.fail("a SolutionUID in uint64 range");
                rv = rv * 62 + digit;
            }
            return rv;
        }
    } // namespace

    std::shared_ptr<ContractionSolution> solutionFromState(msgpack::object const& state)
    {
        Dict d{Value(state, "")};
        auto rv = std::make_shared<ContractionSolution>();

        if(d.has("SolutionNameMin"))
            rv->solutionName = d.text("SolutionNameMin");
        if(d.has("KernelNameMin"))
            rv->kernelName = d.text("KernelNameMin");

        auto problemType = problemTypeFromState(d.dict("ProblemType"));
        rv->problemType  = problemType.record;

        rv->problemType.mxScaleFormat = mxScaleFormatId(d);

        rv->problemPredicate = problemPredicateFromState(d, problemType);
        rv->taskPredicate    = taskPredicateFromState(d);

        if(d.has("DebugKernel"))
            rv->debugKernel = d.truthy("DebugKernel");

        if(d.has("SolutionIndex"))
            rv->index = d.integer("SolutionIndex");

        rv->libraryLogicIndex = d.integer("SolutionIndex", -1);

        if(auto const* uid = d.find("SolutionUID"))
            rv->solutionUid = solutionUidFromState(*uid);

        rv->sizeMapping = sizeMappingFromState(d, rv->sizeMapping);
        if(d.has("CustomKernel"))
            rv->customKernel = customKernelFromState(d["CustomKernel"]);

        rv->internalArgsSupport = internalArgsSupportFromState(d);
        rv->validatePersistentLoopArgs();

        if(auto const* ideals = d.find("Ideals"))
        {
            if(ideals->object().type != object_type::MAP)
                ideals->fail("a map");
            auto const& map = ideals->object().via.map;
            for(uint32_t i = 0; i < map.size; i++)
            {
                Value key(map.ptr[i].key, "Ideals key");
                Value value(map.ptr[i].val, "Ideals value");
                int   index = 0;
                if(key.object().type == object_type::STR)
                {
                    auto const text   = key.text();
                    auto const first  = text.data();
                    auto const last   = first + text.size();
                    int        parsed = 0;
                    auto const conv   = std::from_chars(first, last, parsed);
                    if(conv.ec == std::errc::result_out_of_range)
                        throw std::runtime_error("Ideals key is out of range: " + text);
                    if(conv.ec != std::errc{} || conv.ptr != last)
                        throw std::runtime_error("Ideals key is not an integer: " + text);
                    index = parsed;
                }
                else
                {
                    auto const wide = key.integer();
                    if(wide < std::numeric_limits<int>::min()
                       || wide > std::numeric_limits<int>::max())
                        throw std::runtime_error("Ideals key is out of range: "
                                                 + std::to_string(wide));
                    index = static_cast<int>(wide);
                }
                rv->ideals[index] = value.number();
            }
        }

        if(auto const* linearModel = d.find("LinearModel"))
        {
            Dict model(*linearModel);
            if(auto const* value = model.find("slope"))
                rv->linearModel.slope = value->number();
            if(auto const* value = model.find("intercept"))
                rv->linearModel.intercept = value->number();
            if(auto const* value = model.find("max"))
                rv->linearModel.max = value->number();
        }

        rv->hardwarePredicate
            = hardwarePredicate(d["ISA"], d.find("CUCount"), d.find("DeviceNames"));

        return rv;
    }
} // namespace TensileLite
