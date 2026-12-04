// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/ra/RegisterAllocationConfig.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/support/PassArguments.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRules.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRulesRegistry.hpp"
#include "stinkytofu/transforms/asm/ra/AllocatorRegistry.hpp"

namespace stinkytofu {
namespace {

using Mode = RegisterAllocationMode;
using Unbankable = RegisterAllocationOptions::UnbankableOperands;
using Quadrant = RegisterAllocationOptions::Quadrant;
using Occupancy = RegisterAllocationOptions::Occupancy;
using Matrix = RegisterAllocationOptions::Matrix;
using Split = RegisterAllocationOptions::Split;

// What a kernel gets for every key its configuration does not name: both
// classes; the compacting chain; matrix operands placed by shape, pinned when
// that is refused (and pinned outright when the configuration names a matrix
// rule or sets every rule at once); other VGPR banks at a refusal; and every
// split that is built. Allocating as many kernels as possible comes first. The
// canonical spelling leaves these out.
RegisterAllocationOptions kernelDefaults() {
    RegisterAllocationOptions options;
    options.allocate = RegClassSet::all();
    options.allocator = "greedy-compact+greedy-compact-largest+greedy-compact-program";
    options.matrix = Matrix::Auto;
    options.quadrant = Quadrant::Auto;
    options.split = Split::All;
    return options;
}

// The values of each key that takes one of a few names, in the order an error
// lists them.
constexpr std::array kUnbankables{Unbankable::Hold, Unbankable::Allocate, Unbankable::Auto};
constexpr std::array kQuadrants{Quadrant::Any, Quadrant::Prefer, Quadrant::Plan, Quadrant::Auto};
constexpr std::array kOccupancies{Occupancy::First, Occupancy::Best};
constexpr std::array kMatrices{Matrix::Pin, Matrix::Accumulators, Matrix::Shape, Matrix::Auto};
constexpr std::array kSplits{Split::Off, Split::Report, Split::Merges, Split::All};

/// \p candidates' names as an error lists them: "a, b or c".
template <typename Enum, size_t N>
std::string namesOf(const std::array<Enum, N>& candidates, const char* (*name)(Enum)) {
    std::string text;
    for (size_t i = 0; i < N; ++i) {
        if (i > 0) text += i + 1 == N ? " or " : ", ";
        text += name(candidates[i]);
    }
    return text;
}

std::string_view trimmed(std::string_view text) {
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

/// The words of a value joined with '+', blanks around each word dropped as
/// around every other word, and empty words with them.
std::vector<std::string> plusList(std::string_view value) {
    std::vector<std::string> words;
    for (const std::string& item : splitList(value, '+')) {
        const std::string_view word = trimmed(item);
        if (!word.empty()) words.emplace_back(word);
    }
    return words;
}

std::optional<Mode> modeNamed(std::string_view word) {
    if (word == "off" || word == "0") return Mode::Off;
    if (word == "shadow" || word == "1") return Mode::Shadow;
    if (word == "apply" || word == "2") return Mode::Apply;
    if (word == "force" || word == "3") return Mode::Force;
    return std::nullopt;
}

std::string classesName(RegClassSet classes) {
    std::string text;
    if (classes.contains(RegType::V)) text += "v";
    if (classes.contains(RegType::S)) text += "s";
    return text;
}

std::string heldRangeName(const AllocationScope::HeldRange& range) {
    std::string text = regTypeToString(range.regClass) + std::to_string(range.start);
    if (range.end != range.start) text += ":" + std::to_string(range.end);
    return text;
}

std::string joined(const std::vector<std::string>& items, const char* separator) {
    std::string text;
    for (const std::string& item : items) {
        if (!text.empty()) text += separator;
        text += item;
    }
    return text;
}

std::vector<std::string> sortedUnique(std::vector<std::string> items) {
    std::sort(items.begin(), items.end());
    items.erase(std::unique(items.begin(), items.end()), items.end());
    return items;
}

/// Every name in \p chain is registered, or a message naming the first that is not.
std::optional<std::string> unregisteredAllocator(const std::vector<std::string>& chain) {
    AllocatorRegistry::registerAllAllocators();
    const std::vector<std::string> names = AllocatorRegistry::registeredAllocatorNames();
    for (const std::string& name : chain) {
        if (std::find(names.begin(), names.end(), name) != names.end()) continue;
        return "allocator '" + name + "' is not registered; registered: " + joined(names, ", ");
    }
    return std::nullopt;
}

/// The rules \p rules forces by name that some architecture tags with a
/// matrix role, which a matrix placement other than the pin sets itself.
/// Checked here as well as against the kernel's own table, so TensileLite
/// refuses the configuration when it validates the YAML.
std::vector<std::string> namedMatrixRules(const RuleOverrides& rules) {
    const std::vector<std::string> tagged = AllocationRulesRegistry::matrixRuleNames();
    std::vector<std::string> named;
    for (const std::vector<std::string>* listed : {&rules.activate, &rules.disable}) {
        for (const std::string& name : *listed) {
            if (std::binary_search(tagged.begin(), tagged.end(), name)) named.push_back(name);
        }
    }
    return sortedUnique(std::move(named));
}

/// The words in \p rules that set every rule at once, the matrix rules
/// included, as the configuration spells them.
std::vector<std::string> wholeTableWords(const RuleOverrides& rules) {
    std::vector<std::string> words;
    if (rules.activateAll) words.push_back("rules=all");
    if (rules.disableAll) words.push_back("noRules");
    if (rules.auditAll) words.push_back("ruleAudit");
    return words;
}

/// Whether \p rules sets a matrix rule, by name or with every rule at once.
bool setsMatrixRules(const RuleOverrides& rules) {
    return !namedMatrixRules(rules).empty() || !wholeTableWords(rules).empty();
}

/// Keys that only shape diagnostics. stinkytofu-opt takes them; for a kernel
/// the pipeline chooses its own.
bool isToolOnlyKey(std::string_view key) {
    return key == "report" || key == "emitRegisterMap" || key == "emitSymbolBreadcrumbs" ||
           key == "dumpBlocks";
}

/// What the counts take, as an error says it.
constexpr const char* kCountFrom0 = "a whole number from 0 to 999999999";
constexpr const char* kCountFrom1 = "a whole number from 1 to 999999999";

/// \p text as a whole number of at most nine digits after any leading zeros,
/// so it cannot wrap, or nullopt.
std::optional<uint32_t> wholeCount(std::string_view text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string_view::npos)
        return std::nullopt;
    const size_t first = std::min(text.find_first_not_of('0'), text.size() - 1);
    const std::string_view digits = text.substr(first);
    if (digits.size() > 9) return std::nullopt;
    uint32_t count = 0;
    for (const char c : digits) count = count * 10 + static_cast<uint32_t>(c - '0');
    return count;
}

std::optional<uint32_t> positiveCount(std::string_view text) {
    const std::optional<uint32_t> count = wholeCount(text);
    if (count == 0) return std::nullopt;
    return count;
}

/// Set \p config's mode, and with it whether the pass writes the colouring.
void setModeOf(RegisterAllocationConfig& config, Mode mode) {
    config.mode = mode;
    config.options.applyToOperands = mode >= Mode::Apply;
}

}  // namespace

const char* unbankableOperandsName(Unbankable policy) {
    switch (policy) {
        case Unbankable::Hold:
            return "hold";
        case Unbankable::Allocate:
            return "allocate";
        case Unbankable::Auto:
            return "auto";
    }
    return "auto";
}

const char* matrixPlacementName(Matrix placement) {
    switch (placement) {
        case Matrix::Pin:
            return "pin";
        case Matrix::Accumulators:
            return "accumulators";
        case Matrix::Shape:
            return "shape";
        case Matrix::Auto:
            return "auto";
    }
    return "pin";
}

const char* quadrantName(Quadrant quadrant) {
    switch (quadrant) {
        case Quadrant::Any:
            return "any";
        case Quadrant::Prefer:
            return "prefer";
        case Quadrant::Plan:
            return "plan";
        case Quadrant::Auto:
            return "auto";
    }
    return "any";
}

const char* occupancyName(Occupancy occupancy) {
    return occupancy == Occupancy::Best ? "best" : "first";
}

const char* splitName(Split split) {
    switch (split) {
        case Split::Off:
            return "off";
        case Split::Report:
            return "report";
        case Split::Merges:
            return "merges";
        case Split::All:
            return "all";
    }
    return "off";
}

std::optional<RegClassSet> parseRegClasses(std::string_view spec) {
    RegClassSet classes;
    for (char c : spec) {
        switch (c) {
            case 'v':
                classes.add(RegType::V);
                break;
            case 's':
                classes.add(RegType::S);
                break;
            default:
                return std::nullopt;
        }
    }
    if (classes.empty()) return std::nullopt;
    return classes;
}

std::optional<AllocationScope::HeldRange> parseHeldRange(std::string_view spec) {
    if (spec.size() < 2) return std::nullopt;
    RegType type = RegType::UNKNOWN;
    if (spec[0] == 's')
        type = RegType::S;
    else if (spec[0] == 'v')
        type = RegType::V;
    else
        return std::nullopt;

    const std::string_view body = spec.substr(1);
    const size_t colon = body.find(':');
    if (colon == std::string_view::npos) {
        const std::optional<uint32_t> only = wholeCount(body);
        if (!only.has_value()) return std::nullopt;
        return AllocationScope::HeldRange{type, *only, *only};
    }

    const std::optional<uint32_t> start = wholeCount(body.substr(0, colon));
    const std::optional<uint32_t> end = wholeCount(body.substr(colon + 1));
    if (!start.has_value() || !end.has_value() || *end < *start) return std::nullopt;
    return AllocationScope::HeldRange{type, *start, *end};
}

Expected<RegisterAllocationConfig> parseRegisterAllocationConfig(
    const std::vector<std::string>& tokens, RegisterAllocationDialect dialect) {
    using Result = Expected<RegisterAllocationConfig>;
    const bool kernel = dialect == RegisterAllocationDialect::Kernel;

    RegisterAllocationConfig config;
    RegisterAllocationOptions& options = config.options;
    if (kernel) {
        config.mode = Mode::Off;
        options = kernelDefaults();
    } else {
        config.mode = Mode::Shadow;
        options.allocate = RegClassSet::only(RegType::V);
    }

    std::optional<std::string> modeWord;
    bool matrixNamed = false;
    const auto setMode = [&](Mode mode, std::string_view word) -> std::optional<std::string> {
        if (modeWord.has_value() && modeNamed(*modeWord) != mode)
            return "two modes: '" + *modeWord + "' and '" + std::string(word) + "'";
        modeWord = std::string(word);
        config.mode = mode;
        return std::nullopt;
    };

    for (const std::string& raw : tokens) {
        const std::string_view token = trimmed(raw);
        if (token.empty()) continue;
        const size_t equals = token.find('=');
        const std::string_view key = trimmed(token.substr(0, equals));
        const auto unknown = [&] {
            return Result::Error("unknown register allocation setting '" + std::string(token) +
                                 "'");
        };
        if (kernel && isToolOnlyKey(key)) {
            return Result::Error("'" + std::string(key) +
                                 "' is a stinkytofu-opt setting; for a kernel the pipeline "
                                 "chooses its diagnostics (StinkyTofuEnableRemarks, "
                                 "StinkyTofuRegisterAllocationDump)");
        }

        if (equals == std::string_view::npos) {
            if (const std::optional<Mode> mode = modeNamed(key)) {
                if (std::optional<std::string> problem = setMode(*mode, key))
                    return Result::Error(*problem);
                continue;
            }
            if (key == "noVerify") {
                options.verify = false;
            } else if (key == "noRules") {
                options.rules.disableAll = true;
            } else if (key == "ruleAudit") {
                options.rules.auditAll = true;
            } else if (key == "report") {
                options.report = true;
            } else if (key == "emitRegisterMap") {
                options.emitRegisterMap = true;
            } else if (key == "emitSymbolBreadcrumbs") {
                options.emitSymbolBreadcrumbs = true;
            } else {
                return unknown();
            }
            continue;
        }

        const std::string_view value = trimmed(token.substr(equals + 1));
        const auto badValue = [&](std::string_view accepted, std::string_view given) {
            return Result::Error("'" + std::string(key) + "' takes " + std::string(accepted) +
                                 ", not '" + std::string(given) + "'");
        };
        // Sets \p field to the candidate \p value names; otherwise the names the
        // key takes.
        const auto choose = [&](auto& field, const auto& candidates,
                                auto name) -> std::optional<std::string> {
            for (const auto candidate : candidates) {
                if (value != name(candidate)) continue;
                field = candidate;
                return std::nullopt;
            }
            return namesOf(candidates, name);
        };
        if (key == "mode") {
            const std::optional<Mode> mode = modeNamed(value);
            if (!mode.has_value()) return badValue("off, shadow, apply, force or 0..3", value);
            if (std::optional<std::string> problem = setMode(*mode, value))
                return Result::Error(*problem);
        } else if (key == "classes") {
            if (value == "auto") {
                options.allocate = RegClassSet::all();
                options.scalarsAlone = true;
            } else {
                const std::optional<RegClassSet> classes = parseRegClasses(value);
                if (!classes.has_value()) return badValue("s, v, vs or auto", value);
                options.allocate = *classes;
                options.scalarsAlone = false;
            }
        } else if (key == "allocator") {
            const std::vector<std::string> chain = plusList(value);
            if (chain.empty())
                return badValue("an allocator name, or several joined with '+'", value);
            if (std::optional<std::string> problem = unregisteredAllocator(chain))
                return Result::Error(*problem);
            options.allocator = joined(chain, "+");
        } else if (key == "unbankable") {
            if (const auto accepted =
                    choose(options.unbankableOperands, kUnbankables, unbankableOperandsName))
                return badValue(*accepted, value);
        } else if (key == "quadrant") {
            if (const auto accepted = choose(options.quadrant, kQuadrants, quadrantName))
                return badValue(*accepted, value);
        } else if (key == "occupancy") {
            if (const auto accepted = choose(options.occupancy, kOccupancies, occupancyName))
                return badValue(*accepted, value);
        } else if (key == "matrix") {
            matrixNamed = true;
            if (const auto accepted = choose(options.matrix, kMatrices, matrixPlacementName))
                return badValue(*accepted, value);
        } else if (key == "split") {
            if (value == "loops") {
                return Result::Error(
                    "'split=loops' is designed but not built yet; split=report says what "
                    "it would do");
            }
            if (const auto accepted = choose(options.split, kSplits, splitName))
                return badValue(*accepted, value);
        } else if (key == "splitRounds" || key == "splitCopies") {
            const std::optional<uint32_t> count = positiveCount(value);
            if (!count.has_value()) return badValue(kCountFrom1, value);
            (key == "splitRounds" ? options.splitRounds : options.splitCopies) = *count;
        } else if (key == "splitLoopCopies") {
            const std::optional<uint32_t> count = wholeCount(value);
            if (!count.has_value()) return badValue(kCountFrom0, value);
            options.splitLoopCopies = *count;
        } else if (key == "rules" || key == "noRule") {
            const std::vector<std::string> names = plusList(value);
            if (names.empty()) return badValue("rule names joined with '+'", value);
            for (const std::string& name : names) {
                if (key == "noRule" && name == "all") {
                    return Result::Error(
                        "'noRule=all' names no rule; noRules turns every rule off");
                }
                if (key == "noRule")
                    options.rules.disable.push_back(name);
                else if (name == "all")
                    options.rules.activateAll = true;
                else
                    options.rules.activate.push_back(name);
            }
        } else if (key == "pinReg") {
            const std::vector<std::string> ranges = plusList(value);
            if (ranges.empty())
                return badValue("registers such as s0 or s0:19, joined with '+'", value);
            for (const std::string& spec : ranges) {
                const std::optional<AllocationScope::HeldRange> range = parseHeldRange(spec);
                if (!range.has_value()) return badValue("registers such as s0 or s0:19", spec);
                options.pinRegisters.push_back(*range);
            }
        } else if (key == "regionEnd") {
            // The block's label, with or without the caret printed IR gives it,
            // so the canonical spelling, which drops the caret, names the same
            // block.
            const std::string_view label =
                trimmed(value.starts_with('^') ? value.substr(1) : value);
            if (label.empty() || label.starts_with('^') ||
                label.find_first_of(" \t") != std::string_view::npos)
                return badValue("a block label", value);
            options.regionEnd = std::string(label);
        } else if (key == "dumpBlocks") {
            if (value.empty()) return badValue("a path prefix", value);
            options.blockDumpPrefix = std::string(value);
        } else {
            return unknown();
        }
    }

    if (!kernel && config.mode == Mode::Off)
        return Result::Error("mode off runs no register allocation; leave the pass out instead");
    // The pass refuses these, and a kernel it refuses keeps the producer's
    // registers, so the configuration is refused where TensileLite reads it.
    if (const std::vector<std::string> both = AllocationRules::contradictoryNames(options.rules);
        !both.empty()) {
        return Result::Error("rules= and noRule= both name " + joined(sortedUnique(both), ", "));
    }
    // Setting a matrix rule, by name or with every rule at once, is the
    // spelling from before matrix=, which works under the pin, so a kernel
    // that does so keeps the pin unless it names a placement as well.
    const std::vector<std::string> namedRules = namedMatrixRules(options.rules);
    const std::vector<std::string> tableWords = wholeTableWords(options.rules);
    if (kernel && !matrixNamed && (!namedRules.empty() || !tableWords.empty()))
        options.matrix = Matrix::Pin;
    if (options.matrix != Matrix::Pin) {
        if (!namedRules.empty()) {
            return Result::Error(std::string("matrix=") + matrixPlacementName(options.matrix) +
                                 " sets the matrix rules itself, so rules= and noRule= cannot "
                                 "name " +
                                 joined(namedRules, ", "));
        }
        if (!tableWords.empty()) {
            return Result::Error(std::string("matrix=") + matrixPlacementName(options.matrix) +
                                 " sets the matrix rules itself, so it cannot be combined with " +
                                 joined(tableWords, " or "));
        }
    }
    setModeOf(config, config.mode);
    return config;
}

Expected<RegisterAllocationConfig> parseRegisterAllocationConfig(
    std::string_view text, RegisterAllocationDialect dialect) {
    return parseRegisterAllocationConfig(splitList(text, ','), dialect);
}

Expected<RegisterAllocationConfig> kernelRegisterAllocationConfig(int mode, std::string_view text) {
    Expected<RegisterAllocationConfig> config =
        parseRegisterAllocationConfig(text, RegisterAllocationDialect::Kernel);
    if (config.hasError()) return config;
    setModeOf(*config, static_cast<Mode>(std::clamp(mode, 0, 3)));
    return config;
}

std::string canonicalRegisterAllocationConfig(const RegisterAllocationConfig& config) {
    std::string mode = std::to_string(static_cast<int>(config.mode));
    if (config.mode == Mode::Off) return mode;

    const RegisterAllocationOptions& options = config.options;
    const RegisterAllocationOptions defaults = kernelDefaults();
    std::vector<std::string> words{mode};

    if (options.scalarsAlone != defaults.scalarsAlone || options.allocate != defaults.allocate) {
        words.push_back(options.scalarsAlone ? std::string("classes=auto")
                                             : "classes=" + classesName(options.allocate));
    }
    if (options.allocator != defaults.allocator) words.push_back("allocator=" + options.allocator);
    if (options.unbankableOperands != defaults.unbankableOperands)
        words.push_back(std::string("unbankable=") +
                        unbankableOperandsName(options.unbankableOperands));
    // A configuration that sets a matrix rule reads as the pin without saying so.
    const Matrix implied = setsMatrixRules(options.rules) ? Matrix::Pin : defaults.matrix;
    if (options.matrix != implied)
        words.push_back(std::string("matrix=") + matrixPlacementName(options.matrix));
    if (options.quadrant != defaults.quadrant)
        words.push_back(std::string("quadrant=") + quadrantName(options.quadrant));
    if (options.occupancy != defaults.occupancy)
        words.push_back(std::string("occupancy=") + occupancyName(options.occupancy));
    if (options.split != defaults.split)
        words.push_back(std::string("split=") + splitName(options.split));
    if (options.splitRounds != defaults.splitRounds)
        words.push_back("splitRounds=" + std::to_string(options.splitRounds));
    if (options.splitCopies != defaults.splitCopies)
        words.push_back("splitCopies=" + std::to_string(options.splitCopies));
    if (options.splitLoopCopies != defaults.splitLoopCopies)
        words.push_back("splitLoopCopies=" + std::to_string(options.splitLoopCopies));

    std::vector<std::string> activate = sortedUnique(options.rules.activate);
    if (options.rules.activateAll) activate.insert(activate.begin(), "all");
    if (!activate.empty()) words.push_back("rules=" + joined(activate, "+"));
    if (const std::vector<std::string> disable = sortedUnique(options.rules.disable);
        !disable.empty())
        words.push_back("noRule=" + joined(disable, "+"));
    if (options.rules.disableAll) words.push_back("noRules");
    if (options.rules.auditAll) words.push_back("ruleAudit");

    if (!options.pinRegisters.empty()) {
        std::vector<AllocationScope::HeldRange> ranges = options.pinRegisters;
        const auto key = [](const AllocationScope::HeldRange& range) {
            return std::tuple(regTypeToString(range.regClass), range.start, range.end);
        };
        std::sort(ranges.begin(), ranges.end(),
                  [&](const auto& a, const auto& b) { return key(a) < key(b); });
        // Ranges that overlap or touch hold the registers one range would.
        std::vector<AllocationScope::HeldRange> merged;
        for (const AllocationScope::HeldRange& range : ranges) {
            if (!merged.empty() && merged.back().regClass == range.regClass &&
                range.start <= merged.back().end + 1) {
                merged.back().end = std::max(merged.back().end, range.end);
                continue;
            }
            merged.push_back(range);
        }
        std::vector<std::string> names;
        names.reserve(merged.size());
        for (const AllocationScope::HeldRange& range : merged)
            names.push_back(heldRangeName(range));
        words.push_back("pinReg=" + joined(names, "+"));
    }
    if (!options.regionEnd.empty()) words.push_back("regionEnd=" + options.regionEnd);
    if (!options.verify) words.push_back("noVerify");
    return joined(words, ",");
}

bool kernelRewritesRegisters(int mode, std::string_view text, RegType regClass) {
    if (mode < static_cast<int>(Mode::Apply)) return false;
    const Expected<RegisterAllocationConfig> config = kernelRegisterAllocationConfig(mode, text);
    return !config.hasError() && config->options.allocate.contains(regClass);
}

}  // namespace stinkytofu
