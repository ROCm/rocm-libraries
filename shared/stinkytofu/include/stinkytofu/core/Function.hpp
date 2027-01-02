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
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Types.hpp"

namespace stinkytofu {
class SSAArena;

// Function holds a list of BasicBlocks.
//
// This represents a function/kernel in the StinkyTofu IR.
// BasicBlocks are organized as an intrusive list and can be
// traversed in program order.
class STINKYTOFU_EXPORT Function {
   private:
    std::string name;
    // Arena is declared before the block list so blocks (and their SSA
    // operands) are destroyed first, then values.
    std::unique_ptr<SSAArena> ssaArena_;
    BasicBlockList basicBlocks;  // List parent is this so BasicBlock::getParent() works
    GemmTileConfig gemmConfig;
    std::unordered_map<std::string, uint64_t> metadata_;
    std::unordered_map<std::string, std::string> stringMetadata_;
    std::unordered_map<std::string, std::pair<const char*, std::shared_ptr<const void>>>
        structMetadata_;
    bool isCallable = false;
    /// Called just before an IR node is freed by BasicBlock::eraseIR, with (node, next, prev).
    /// Lets an owner holding raw node pointers (StinkyAsmModule's instruction-group endpoints)
    /// move them off the dying node instead of being left with a dangling pointer.
    std::function<void(IRBase*, IRBase*, IRBase*)> onEraseIR_;

   public:
    explicit Function(const std::string& name = "");

    Function(const Function&) = delete;
    Function& operator=(const Function&) = delete;

    ~Function();

    const std::string& getName() const {
        return name;
    }

    void setName(const std::string& name) {
        this->name = name;
    }

    bool getIsCallable() const {
        return isCallable;
    }

    void setIsCallable(bool isCallable) {
        this->isCallable = isCallable;
    }

    // BasicBlock management
    BasicBlock* createBasicBlock(const std::string& label = "") {
        BasicBlock* bb = new BasicBlock(label);
        basicBlocks.push_back(bb);
        return bb;
    }

    BasicBlock* createBasicBlockBefore(BasicBlock* before, const std::string& label = "") {
        BasicBlock* bb = new BasicBlock(label);
        basicBlocks.insert(BasicBlockList::iterator(before), bb);
        return bb;
    }

    BasicBlock* createBasicBlockAfter(BasicBlock* after, const std::string& label = "") {
        BasicBlock* bb = new BasicBlock(label);
        auto it = BasicBlockList::iterator(after);
        ++it;
        basicBlocks.insert(it, bb);
        return bb;
    }

    /// Detach every B -> succ edge from both sides.
    void removeSuccessorEdges(BasicBlock& B) {
        for (BasicBlock* succ : B.getSuccessors()) succ->removePredecessor(&B);
        B.getSuccessors().clear();
    }

    /// Detach every pred -> B edge from both sides.
    void removePredecessorEdges(BasicBlock& B) {
        for (BasicBlock* pred : B.getPredecessors()) pred->removeSuccessor(&B);
        B.getPredecessors().clear();
    }

    /// Clone IR and append to the given BasicBlock. Ownership is with the Function.
    /// Returns nullptr if the IR type does not support cloning.
    IRBase* cloneIR(IRBase* ir, BasicBlock& bb) {
        IRBase* c = ir->clone();
        if (c) bb.appendIR(c);
        return c;
    }

    /// Add CFG edge from \p from to \p to (updates both successor and predecessor).
    void addEdge(BasicBlock* from, BasicBlock* to) {
        from->addSuccessor(to);
        to->addPredecessor(from);
    }

    /// Remove BasicBlock from this function (block must be in this function). Does not delete the
    /// block.
    void removeBasicBlock(BasicBlock* bb) {
        basicBlocks.remove(bb);
    }

    /// Erase one BasicBlock at position (list traits delete the block). Caller must not use the
    /// iterator after erase.
    BasicBlockList::iterator eraseBasicBlock(BasicBlockList::iterator pos) {
        return basicBlocks.erase(pos);
    }

    /// Entry block is the first in the list (basicBlocks.front()).
    BasicBlock* getEntryBlock() {
        return basicBlocks.empty() ? nullptr : &basicBlocks.front();
    }
    const BasicBlock* getEntryBlock() const {
        return basicBlocks.empty() ? nullptr : &basicBlocks.front();
    }

    // GEMM tile configuration
    void setGemmTileConfig(const GemmTileConfig& config) {
        gemmConfig = config;
    }
    const GemmTileConfig& getGemmTileConfig() const {
        return gemmConfig;
    }

    // Function metadata
    void setMetaData(const std::string& key, uint64_t value) {
        metadata_[key] = value;
    }
    std::optional<uint64_t> getMetaData(const std::string& key) const {
        auto it = metadata_.find(key);
        if (it == metadata_.end()) return std::nullopt;
        return it->second;
    }
    bool hasMetaData(const std::string& key) const {
        return metadata_.find(key) != metadata_.end();
    }
    void setStringMetaData(const std::string& key, std::string value) {
        stringMetadata_[key] = std::move(value);
    }
    std::optional<std::string> getStringMetaData(const std::string& key) const {
        auto it = stringMetadata_.find(key);
        if (it == stringMetadata_.end()) return std::nullopt;
        return it->second;
    }
    void eraseStringMetaData(const std::string& key) {
        stringMetadata_.erase(key);
    }

    /// A stable identity per T, standing in for a type id: the build is -fno-rtti, so typeid is
    /// unavailable and the enclosing signature names T exactly.
    ///
    /// Compared by TEXT, never by address.  A function-local static has a different address in an
    /// executable than in libstinkytofu.so -- an executable does not export its dynamic symbols --
    /// so an address tag made every lookup across that boundary answer nullptr for metadata that
    /// was present.  The text is identical wherever the template is instantiated.
    template <class T>
    static const char* structTypeTag() {
#if defined(_MSC_VER)
        return __FUNCSIG__;
#else
        return __PRETTY_FUNCTION__;
#endif
    }

    static bool sameStructType(const char* a, const char* b) {
        return a == b || std::strcmp(a, b) == 0;
    }

    /// Structured metadata: a producer hands over the object it already built instead of a text
    /// encoding two hand-written parsers have to agree on.  Ownership is shared, the payload is
    /// opaque here, and the reader names the type it expects.  The stored type is remembered so
    /// reading one key as the wrong type answers nullptr instead of reinterpreting the bytes.
    template <class T>
    void setStructMetaData(const std::string& key, std::shared_ptr<const T> value) {
        structMetadata_[key] = {structTypeTag<T>(), std::move(value)};
    }
    template <class T>
    const T* getStructMetaData(const std::string& key) const {
        auto it = structMetadata_.find(key);
        if (it == structMetadata_.end() || !sameStructType(it->second.first, structTypeTag<T>()))
            return nullptr;
        return static_cast<const T*>(it->second.second.get());
    }

    /// Whether \p key carries structured metadata, without naming its type.  For a caller that
    /// only needs to know a contract was loaded and cannot see the payload's definition.
    bool hasStructMetaData(const std::string& key) const {
        return structMetadata_.find(key) != structMetadata_.end();
    }
    void eraseStructMetaData(const std::string& key) {
        structMetadata_.erase(key);
    }

    // Iteration over basic blocks
    auto begin() {
        return basicBlocks.begin();
    }
    auto end() {
        return basicBlocks.end();
    }
    auto begin() const {
        return basicBlocks.begin();
    }
    auto end() const {
        return basicBlocks.end();
    }

    bool empty() const {
        return basicBlocks.empty();
    }
    size_t size() const {
        return basicBlocks.size();
    }

    /// Delete all BasicBlocks and their IR (list traits delete each block and its IR).
    void clear();

    SSAArena& ssaArena();
    const SSAArena& ssaArena() const;

    /// True when any instruction or block in this function has attached SSA.
    bool hasAttachedSSA() const;

    /// Drop instruction/block SSA metadata and arena values. Physical operands
    /// are left unchanged.
    void clearAttachedSSA();

    void setEraseObserver(std::function<void(IRBase*, IRBase*, IRBase*)> observer) {
        onEraseIR_ = std::move(observer);
    }
    const std::function<void(IRBase*, IRBase*, IRBase*)>& eraseObserver() const {
        return onEraseIR_;
    }

    void dump(std::ostream& out) const;

    void dump() const;
};
}  // namespace stinkytofu
