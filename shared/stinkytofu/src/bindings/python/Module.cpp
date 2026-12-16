/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */
#include "stinkytofu/bindings/python/Module.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/pipeline/Backend.hpp"
#include "stinkytofu/pipeline/BackendRegistry.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmEmitter.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmPrinter.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterAllocationConfig.hpp"

namespace stinkytofu {
namespace {
/**
 * @brief Range of instructions that belongs to a group.
 * @note This is a helper struct to manage instruction groups.
 */
struct InstructionGroupRange {
    IntrusiveListIterator<IRBase> first; /**< The first instruction in the group */
    IntrusiveListIterator<IRBase> last;  /**< The last instruction in the group */

    InstructionGroupRange()
        : first(IntrusiveListIterator<IRBase>()), last(IntrusiveListIterator<IRBase>()) {}

    IntrusiveListIterator<IRBase> begin() const {
        return first;
    }

    IntrusiveListIterator<IRBase> end() const {
        return ++IntrusiveListIterator<IRBase>(last.getNodePtr());
    }
};

}  // anonymous namespace

struct StinkyAsmModule::Impl {
    std::string name;
    std::string outputName;  // If non-empty, used for cost file basename (full kernel name)
    std::string outputDir;   // If non-empty, cost file goes to outputDir/<kernel_name>/
    std::array<int, 3> arch;

    // This map maintains the defined group names and the range of instructions for each group.
    std::unordered_map<std::string, InstructionGroupRange> instructionGroups;

    Function function;
    std::vector<std::unique_ptr<Function>> callableFunctions;

    // Total instruction encoding size in bytes (for .amdhsa_inst_pref_size). -1 if not set.
    int64_t totalInstructionBytes = -1;

    // Plugin data: opaque key-value stores for pass plugins.
    std::unordered_map<std::string, int64_t> pluginDataI64;
    std::unordered_map<std::string, std::string> pluginDataStr;
    std::shared_ptr<const GirFrameContract> girFrameContract;

    // Per-module pass builder for plugin pass registration.
    PassBuilder passBuilder;

    Impl(const std::string& name, const std::array<int, 3>& arch) : name(name), arch(arch) {
        // Create a single BasicBlock to hold all instructions
        function.createBasicBlock("entry");
    }

    ~Impl() {
        // Function destructor will clean up BasicBlocks and their IRLists
        // The IRBases in the IRList will be deleted by the Function
    }
};

StinkyAsmModule::StinkyAsmModule(const std::string& name, const std::array<int, 3>& arch,
                                 const ModuleOptions& moduleOptions)
    : pImpl(std::make_unique<Impl>(name, arch)), moduleOptions(moduleOptions) {
    // Group endpoints are raw list nodes. Any pass may erase the instruction one lands on, and
    // nothing told us -- leaving a freed pointer whose `++` reads as "end of block", which a
    // region extractor then takes as licence to swallow the rest of the kernel. Slide the
    // endpoint onto a surviving neighbour instead: forward for a `first`, backward for a `last`.
    installEraseObserver();
}

/// The observer captures `this`, so it must be re-bound after a move and dropped before the
/// Function it lives on is destroyed -- otherwise an erase during teardown or on a moved-from
/// shell calls back into freed state.
void StinkyAsmModule::installEraseObserver() {
    pImpl->function.setEraseObserver([this](IRBase* node, IRBase* next, IRBase* prev) {
        retargetGroupEndpoint(node, next, prev);
    });
}

StinkyAsmModule::~StinkyAsmModule() {
    if (pImpl) pImpl->function.setEraseObserver(nullptr);
}

StinkyAsmModule::StinkyAsmModule(StinkyAsmModule&& other) noexcept
    : pImpl(std::move(other.pImpl)), moduleOptions(std::move(other.moduleOptions)) {
    if (pImpl) installEraseObserver();
}

StinkyAsmModule& StinkyAsmModule::operator=(StinkyAsmModule&& other) noexcept {
    if (this == &other) return *this;
    if (pImpl) pImpl->function.setEraseObserver(nullptr);
    pImpl = std::move(other.pImpl);
    moduleOptions = std::move(other.moduleOptions);
    if (pImpl) installEraseObserver();
    return *this;
}

std::string StinkyAsmModule::getName() const {
    return pImpl->name;
}

void StinkyAsmModule::setOutputName(const std::string& name) {
    pImpl->outputName = name;
}

std::string StinkyAsmModule::getOutputName() const {
    return pImpl->outputName;
}

void StinkyAsmModule::setOutputDir(const std::string& dir) {
    pImpl->outputDir = dir;
}

std::string StinkyAsmModule::getOutputDir() const {
    return pImpl->outputDir;
}

bool StinkyAsmModule::ModuleOptions::sgprsCompacted() const {
    return kernelRewritesRegisters(RegisterAllocation, RegisterAllocationConfig, RegType::S);
}

Expected<StinkyAsmModule::ModuleOptions::KeepAuthoredParts>
StinkyAsmModule::ModuleOptions::keepAuthored() const {
    using Parts = KeepAuthoredParts;
    static constexpr std::pair<std::string_view, bool Parts::*> kTokens[] = {
        {"nop", &Parts::nop}, {"mov", &Parts::mov}, {"reuse", &Parts::reuse}};
    Parts parts;
    std::string_view rest = KeepAuthored;
    while (true) {
        const size_t comma = rest.find(',');
        std::string_view token = rest.substr(0, comma);
        const size_t first = token.find_first_not_of(" \t");
        token = first == std::string_view::npos
                    ? std::string_view()
                    : token.substr(first, token.find_last_not_of(" \t") - first + 1);
        if (!token.empty()) {
            const auto* known =
                std::find_if(std::begin(kTokens), std::end(kTokens),
                             [&](const auto& entry) { return entry.first == token; });
            if (known == std::end(kTokens))
                return Expected<Parts>::Error("KeepAuthored: unknown token '" + std::string(token) +
                                              "' (known tokens: nop, mov, reuse)");
            parts.*(known->second) = true;
        }
        if (comma == std::string_view::npos) break;
        rest.remove_prefix(comma + 1);
    }
    return parts;
}

Expected<StinkyAsmModule::ModuleOptions::PipelineKind> StinkyAsmModule::ModuleOptions::pipeline()
    const {
    if (OptimizationPipeline.empty()) return PipelineKind::Full;
    if (OptimizationPipeline == "fmha-minimal") return PipelineKind::FmhaMinimal;
    return Expected<PipelineKind>::Error("OptimizationPipeline: unknown value '" +
                                         OptimizationPipeline + "' (known: '', 'fmha-minimal')");
}

std::string StinkyAsmModule::pipelineRefusal() const {
    const ModuleOptions& options = getModuleOptions();
    const auto kind = options.pipeline();
    if (kind.hasError()) return kind.getError();
    if (*kind == ModuleOptions::PipelineKind::Full) return {};

    // fmha-minimal runs two passes (the note on OptimizationPipeline). Each reason
    // below is a setting one of the dropped passes would honour, so running without
    // it would ignore the setting without an error.
    std::vector<std::string> reasons;
    const auto refuse = [&reasons](bool refused, std::string reason) {
        if (refused) reasons.push_back(std::move(reason));
    };
    refuse(options.OptLevel != 0,
           "OptLevel is " + std::to_string(options.OptLevel) + ", must be 0");
    refuse(options.EnableESM2, "EnableESM2 is set");
    refuse(options.RegisterAllocation != 0,
           "RegisterAllocation is " + std::to_string(options.RegisterAllocation) + ", must be 0");
    refuse(options.EnableWaitCntInsertion, "EnableWaitCntInsertion is set");
    const auto keep = options.keepAuthored();
    if (keep.hasError()) {
        reasons.push_back(keep.getError());
    } else {
        refuse(!(keep->nop && keep->mov && keep->reuse),
               "KeepAuthored is '" + options.KeepAuthored + "', must name nop, mov and reuse");
    }
    // Any non-empty configuration is refused, although at RegisterAllocation 0 only one that
    // does not parse adds a pass (one that reports it, RegisterAllocationPipeline.cpp).
    refuse(!options.RegisterAllocationConfig.empty(),
           "RegisterAllocationConfig is '" + options.RegisterAllocationConfig + "', must be empty");
    refuse(!options.CloneList.empty(), "CloneList is not empty");
    refuse(options.ClusterBarrier, "ClusterBarrier is set");
    refuse(options.TDMLoadWaveSync, "TDMLoadWaveSync is set");
    refuse(options.EnableSwInstructionPrefetchAbs, "EnableSwInstructionPrefetchAbs is set");
    refuse(options.EnableSwInstructionPrefetchRelStatic,
           "EnableSwInstructionPrefetchRelStatic is set");
    refuse(!options.RemoveInstructions.empty(),
           "RemoveInstructions is '" + options.RemoveInstructions + "', must be empty");
    refuse(options.RequiresXCntForVolatileVMEM, "RequiresXCntForVolatileVMEM is set");
    refuse(options.EnableXnackReplay, "EnableXnackReplay is set");
    // VerifyEach is wired only into the PassManagers configureStandardInstrumentations sets
    // up (ScopeAdaptor.hpp); this pipeline has none, so it would verify nothing.
    refuse(options.VerifyEach, "VerifyEach is set");
    // FlattenCalleesPass would put each callable function back into the entry at its
    // placement marker; without it emitAssembly prints the function after the entry.
    refuse(numFunctions() > 1, "the module has " + std::to_string(numFunctions() - 1) +
                                   " callable function(s) (FlattenCalleesPass does not run)");
    refuse(getPassBuilder().hasExtensionCallbacks(),
           "a pass is registered at an extension point (this pipeline has none)");
    const bool gfx1250 = getArch() == std::array<int, 3>{12, 5, 0};
    refuse(!gfx1250,
           "the architecture is " + BackendRegistry::makeArchKey(getArch()) + ", not gfx1250");
    if (reasons.empty()) return {};

    std::string message = "OptimizationPipeline 'fmha-minimal' refused: ";
    for (size_t i = 0; i < reasons.size(); ++i) message += (i == 0 ? "" : "; ") + reasons[i];
    // Unsetting the option runs the full gfx1250 pipeline on gfx1250 only.
    if (!gfx1250) return message + ".";
    return message + ". Unset OptimizationPipeline to run the full gfx1250 pipeline.";
}

std::array<int, 3> StinkyAsmModule::getArch() const {
    return pImpl->arch;
}

Function& StinkyAsmModule::getFunction() {
    return pImpl->function;
}

const Function& StinkyAsmModule::getFunction() const {
    return pImpl->function;
}

Function& StinkyAsmModule::createFunction(std::string_view name, bool isCallable) {
    if (name.empty()) {
        report_fatal_error("Cannot create a callable Function with an empty name");
    }
    if (getFunction(name) != nullptr) {
        report_fatal_error("Duplicate StinkyTofu Function name '" + std::string(name) +
                           "' (names must be unique within the module)");
    }
    auto& func =
        pImpl->callableFunctions.emplace_back(std::make_unique<Function>(std::string(name)));
    func->setIsCallable(isCallable);
    func->createBasicBlock("entry");
    return *func;
}

Function* StinkyAsmModule::getFunction(std::string_view name) {
    if (name.empty()) return &pImpl->function;
    for (auto& func : pImpl->callableFunctions) {
        if (func && func->getName() == name) return func.get();
    }
    return nullptr;
}

const Function* StinkyAsmModule::getFunction(std::string_view name) const {
    if (name.empty()) return &pImpl->function;
    for (const auto& func : pImpl->callableFunctions) {
        if (func && func->getName() == name) return func.get();
    }
    return nullptr;
}

std::vector<Function*> StinkyAsmModule::getFunctions() {
    std::vector<Function*> out;
    out.reserve(1 + pImpl->callableFunctions.size());
    out.push_back(&pImpl->function);
    for (auto& func : pImpl->callableFunctions) out.push_back(func.get());
    return out;
}

std::vector<const Function*> StinkyAsmModule::getFunctions() const {
    std::vector<const Function*> out;
    out.reserve(1 + pImpl->callableFunctions.size());
    out.push_back(&pImpl->function);
    for (const auto& func : pImpl->callableFunctions) out.push_back(func.get());
    return out;
}

size_t StinkyAsmModule::numFunctions() const {
    return 1 + pImpl->callableFunctions.size();
}

std::string StinkyAsmModule::emitAssembly() const {
    // Configure the emitter with default options
    stinkytofu::AsmEmitterOptions options;
    options.emitComments = true;
    options.emitCycleInfo = false;
    options.indent = 0;
    options.emitBlankLines = false;
    options.useSymbolicNames = true;  // Enable symbolic register names

    stinkytofu::StinkyAsmEmitter emitter(options);
    std::string result = emitter.emit(getFunction());
    for (const auto& callable : pImpl->callableFunctions) {
        if (callable) result += emitter.emit(*callable);
    }
    return result;
}

void StinkyAsmModule::runOptimizationPipeline() {
    Backend backend(*this);
    backend.runOptimization();
}

std::optional<uint64_t> StinkyAsmModule::getMetaDataU64(const std::string& key) const {
    return getFunction().getMetaData(key);
}

void StinkyAsmModule::setMetaDataU64(const std::string& key, uint64_t value) {
    getFunction().setMetaData(key, value);
}

void StinkyAsmModule::addGroup(const std::string& name) {
    if (pImpl->instructionGroups.find(name) != pImpl->instructionGroups.end()) {
        return;
    }
    pImpl->instructionGroups.emplace(name, InstructionGroupRange());
}

bool StinkyAsmModule::hasGroup(const std::string& name) const {
    return pImpl->instructionGroups.find(name) != pImpl->instructionGroups.end();
}

std::vector<std::string> StinkyAsmModule::invalidateGroupsInBlocks(
    const std::vector<BasicBlock*>& blocks) {
    if (blocks.empty()) return {};

    const std::unordered_set<const BasicBlock*> dying(blocks.begin(), blocks.end());
    std::vector<std::string> cleared;

    for (auto& [groupName, range] : pImpl->instructionGroups) {
        if (range.first == IntrusiveListIterator<IRBase>()) continue;

        // A boundary listed in no block at all is already unusable, so it counts
        // as dying too.
        const IRBase* first = range.first.getNodePtr();
        const IRBase* last = range.last.getNodePtr();
        const BasicBlock* firstBB = first != nullptr ? first->getParent() : nullptr;
        const BasicBlock* lastBB = last != nullptr ? last->getParent() : nullptr;
        const bool firstSurvives = firstBB != nullptr && !dying.contains(firstBB);
        const bool lastSurvives = lastBB != nullptr && !dying.contains(lastBB);
        if (firstSurvives && lastSurvives) continue;

        range.first = IntrusiveListIterator<IRBase>();
        range.last = IntrusiveListIterator<IRBase>();
        cleared.push_back(groupName);
    }

    // instructionGroups is unordered, so sort what little comes out of it rather
    // than the whole name list: callers report these and want a stable order.
    std::sort(cleared.begin(), cleared.end());
    return cleared;
}

std::optional<std::pair<IntrusiveListIterator<IRBase>, IntrusiveListIterator<IRBase>>>
StinkyAsmModule::findGroupRange(const std::string& groupName) const {
    if (!hasGroup(groupName)) {
        return std::nullopt;
    }

    const auto& range = pImpl->instructionGroups.at(groupName);
    // Return nullopt if the group was registered but never populated
    if (range.first == IntrusiveListIterator<IRBase>()) {
        return std::nullopt;
    }

    return std::make_optional(std::make_pair(range.begin(), range.end()));
}

void StinkyAsmModule::updateInstructionGroups(const std::vector<const std::string*>& groups,
                                              size_t instsCountBefore) {
    for (const auto& groupName : groups) {
        if (hasGroup(*groupName)) {
            BasicBlock& bb = *getFunction().getEntryBlock();
            auto newInstructionCount = bb.size() - instsCountBefore;
            auto& groupRange = pImpl->instructionGroups.at(*groupName);
            if (groupRange.first == IntrusiveListIterator<IRBase>()) {
                auto it = bb.rbegin();
                for (size_t i = 1; i < newInstructionCount; ++i) {
                    it++;
                }
                groupRange.first = IntrusiveListIterator<IRBase>(it.getNodePtr());
            }

            groupRange.last = IntrusiveListIterator<IRBase>(bb.rbegin().getNodePtr());
        }
    }
}

void StinkyAsmModule::setGroupRange(const std::string& groupName,
                                    IntrusiveListIterator<IRBase> first,
                                    IntrusiveListIterator<IRBase> last) {
    if (!hasGroup(groupName)) return;
    auto& groupRange = pImpl->instructionGroups.at(groupName);
    groupRange.first = first;
    groupRange.last = last;
}

void StinkyAsmModule::retargetGroupEndpoint(IRBase* from, IRBase* ifFirst, IRBase* ifLast) {
    if (!from) return;
    for (auto& entry : pImpl->instructionGroups) {
        auto& range = entry.second;
        const bool firstMatch = range.first.getNodePtr() == from;
        const bool lastMatch = range.last.getNodePtr() == from;
        if (!firstMatch && !lastMatch) continue;
        if (firstMatch && lastMatch) {
            IRBase* repl = ifFirst ? ifFirst : ifLast;
            if (!repl) continue;
            range.first = IntrusiveListIterator<IRBase>(repl);
            range.last = IntrusiveListIterator<IRBase>(repl);
            continue;
        }
        if (firstMatch && ifFirst) {
            range.first = IntrusiveListIterator<IRBase>(ifFirst);
        }
        if (lastMatch && ifLast) {
            range.last = IntrusiveListIterator<IRBase>(ifLast);
        }
    }
}

bool StinkyAsmModule::isGroupEndpoint(const IRBase* node) const {
    if (!node) return false;
    for (const auto& [groupName, range] : pImpl->instructionGroups) {
        (void)groupName;
        if (range.first.getNodePtr() == node || range.last.getNodePtr() == node) return true;
    }
    return false;
}

const StinkyAsmModule::ModuleOptions& StinkyAsmModule::getModuleOptions() const {
    return this->moduleOptions;
}

void StinkyAsmModule::setModuleOptions(const ModuleOptions& moduleOptions) {
    this->moduleOptions = moduleOptions;
}

void StinkyAsmModule::setTotalInstructionBytes(int64_t totalBytes) {
    pImpl->totalInstructionBytes = totalBytes;
}

int64_t StinkyAsmModule::getTotalInstructionBytes() const {
    return pImpl->totalInstructionBytes;
}

void StinkyAsmModule::setPluginDataI64(const std::string& key, int64_t value) {
    pImpl->pluginDataI64[key] = value;
}

int64_t StinkyAsmModule::getPluginDataI64(const std::string& key, int64_t defaultVal) const {
    auto it = pImpl->pluginDataI64.find(key);
    return it != pImpl->pluginDataI64.end() ? it->second : defaultVal;
}

void StinkyAsmModule::setGirFrameContract(std::shared_ptr<const GirFrameContract> contract) {
    pImpl->girFrameContract = std::move(contract);
}

std::shared_ptr<const GirFrameContract> StinkyAsmModule::getGirFrameContract() const {
    return pImpl->girFrameContract;
}

void StinkyAsmModule::setPluginDataStr(const std::string& key, const std::string& value) {
    pImpl->pluginDataStr[key] = value;
}

std::string StinkyAsmModule::getPluginDataStr(const std::string& key,
                                              const std::string& defaultVal) const {
    auto it = pImpl->pluginDataStr.find(key);
    return it != pImpl->pluginDataStr.end() ? it->second : defaultVal;
}

PassBuilder& StinkyAsmModule::getPassBuilder() {
    return pImpl->passBuilder;
}

const PassBuilder& StinkyAsmModule::getPassBuilder() const {
    return pImpl->passBuilder;
}

}  // namespace stinkytofu
