// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Process-wide caches in a library that a host may unload and load again: a hipDNN plugin links jitkc's client
// statically, and hipDNN unloads it with its last handle under HIPDNN_PLUGIN_UNLOAD_EAGER.
//
// Immortal<T>: the object lives in the library's own static storage. It is built on first use and never
// destroyed, so a thread that still uses it while the process exits finds it intact whatever the static
// destruction order. Being static storage, it goes away with the library's image, not onto the heap.
//
// ReleaseAtUnload: empties such an object (frees everything it holds on the heap) when the library is unloaded or
// the process exits. A namespace-scope object, built when the library loads, so it runs after every
// function-local static built later. Its release takes the object's own lock; a use after it finds the object
// empty and works.
//
// Together: an unload/load cycle leaves nothing behind (tests/worker/test_unload.cpp).
#pragma once

#include <array>
#include <atomic>
#include <mutex>
#include <new>

namespace jitkc
{

template <class T>
class Immortal
{
public:
    constexpr Immortal() = default;
    Immortal(const Immortal&) = delete;
    Immortal& operator=(const Immortal&) = delete;

    T& get()
    {
        std::call_once(_once, [this] {
            _object.store(::new(static_cast<void*>(_storage.data())) T(),
                          std::memory_order_release);
        });
        return *_object.load(std::memory_order_acquire);
    }
    // The object, or null before its first use (a release need not build it).
    T* created() const
    {
        return _object.load(std::memory_order_acquire);
    }

private:
    alignas(T) std::array<unsigned char, sizeof(T)> _storage{};
    std::once_flag _once;
    std::atomic<T*> _object{nullptr};
};

class ReleaseAtUnload
{
public:
    explicit ReleaseAtUnload(void (*release)())
        : _release(release)
    {
    }
    ~ReleaseAtUnload()
    {
        _release();
    }
    ReleaseAtUnload(const ReleaseAtUnload&) = delete;
    ReleaseAtUnload& operator=(const ReleaseAtUnload&) = delete;

private:
    void (*_release)();
};

} // namespace jitkc
