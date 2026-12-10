/* **************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

#pragma once

#include "common_host_helpers.hpp"
#include "init_scalars.hpp"
#include "lib_host_helpers.hpp"
#include "rocsolver/rocsolver.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

ROCSOLVER_BEGIN_NAMESPACE

#define ROCSOLVER_MIN_CHUNK_SIZE 64

/*
   ROCSOLVER_WORKSPACE_HELPER provides a wrapper for workspace arrays, allowing workspace arrays to be passed
   between functions using a single object rather than individually, and improving device memory utilization.


   General workflow:
   [In _getMemorySize method] Call assign_sizes to inform the helper about the sizes of all workspace arrays
   (except the scalars array). If necessary, call add_scalars (to add the optional scalars array) and/or
   set_trsm_optim_mem. If the function will have nested functions, optionally call set_nested_capacity with the
   number of nested functions that require a workspace helper. Then call add_nested for each of these nested
   functions and populate the nested helper with workspace sizes.

   [In _impl method] Use get_total_size to get the total amount of device memory required by the function, and
   then allocate it (e.g. with rocblas_device_malloc). Call assign_buffer with a pointer to the allocated memory.
   This will partition  the device memory into individual workspace arrays and zero them out.

   [In _template method] Now, you can get pointers to the individual workspace arrays using the [] operator.
   The size of each array can be obtained with the get_size method. Pointers to the workspace helpers for each
   nested function can be obtained with the get_nested method.
*/
class rocsolver_workspace_helper
{
private:
    bool optim_mem; // tracks value of optim_mem for TRSM
    bool has_scalars_r,
        has_scalars_c; // indicates if real or complex scalars are required by this helper
    size_t num_excl; // the number of workspace arrays that are "exclusive" (not shared with nested functions)
    size_t size_excl,
        size_shared; // the total size of workspaces tracked by this helper (not counting nested helpers)
    std::unordered_map<std::string, size_t> indices; // maps workspace names to indices for pointers and sizes
    std::unordered_map<std::string, size_t> n_indices; // maps nested helper names to indices for nested
    std::vector<std::byte*> pointers; // stores the workspace array pointers
    std::vector<size_t> sizes; // stores the workspace array sizes
    std::vector<std::unique_ptr<rocsolver_workspace_helper>> nested; // stores the nested workspace helpers

    /* Populates the pointers array using the pointer to the array of real scalars (if applicable), the pointer
       to the array of complex scalars (if applicable), and by partitioning the remainder of the buffer pointed
       to by curr_ptr. */
    void assign_buffer(std::byte* scalars_r, std::byte* scalars_c, std::byte* curr_ptr)
    {
        pointers.clear();
        pointers.reserve(sizes.size() + has_scalars_r + has_scalars_c);

        if(has_scalars_r)
            pointers.push_back(scalars_r);
        if(has_scalars_c)
            pointers.push_back(scalars_c);

        std::byte* nested_ptr = curr_ptr;
        for(size_t i = 0; i < sizes.size(); i++)
        {
            pointers.push_back(sizes[i] ? curr_ptr : nullptr);
            curr_ptr += sizes[i];
            if(i < num_excl)
                nested_ptr = curr_ptr;
        }

        for(size_t i = 0; i < nested.size(); i++)
            nested[i]->assign_buffer(scalars_r, scalars_c, nested_ptr);
    }

    /* Returns the total amount of device memory required by the workspaces assigned to this helper and its
       nested helpers (excluding scalars). Also determines if scalars are requested by this helper or any of
       its nested helpers. */
    size_t get_internal_size(bool* has_nested_scalars_r, bool* has_nested_scalars_c)
    {
        if(this->has_scalars_r)
            *has_nested_scalars_r = 1;
        if(this->has_scalars_c)
            *has_nested_scalars_c = 1;

        size_t shared = this->size_shared;

        for(size_t i = 0; i < nested.size(); i++)
            shared = std::max(
                shared, nested[i]->get_internal_size(has_nested_scalars_r, has_nested_scalars_c));

        return this->size_excl + shared;
    }

public:
    /* Constructor */
    rocsolver_workspace_helper()
        : optim_mem(0)
        , has_scalars_r(0)
        , has_scalars_c(0)
        , num_excl(0)
        , size_excl(0)
        , size_shared(0)
        , pointers(0)
        , sizes(0)
        , nested(0)
    {
    }

    /* Disallow copying. */
    rocsolver_workspace_helper(const rocsolver_workspace_helper&) = delete;

    /* Disallow assigning. */
    rocsolver_workspace_helper& operator=(const rocsolver_workspace_helper&) = delete;

    /* Assigns the given workspace sizes to the workspace helper. Workspace sizes are passed in two separate lists:
       sizes_excl for workspaces that must not be overwritten by nested functions, and sizes_shared for workspaces that
       may be overwritten by nested functions. Also rounds the sizes up to the nearest ROCSOLVER_MIN_CHUNK_SIZE for better
       alignment. */
    void assign_sizes(std::initializer_list<size_t> sizes_excl,
                      std::initializer_list<size_t> sizes_shared = {})
    {
        this->num_excl = sizes_excl.size();
        this->size_excl = 0;
        this->size_shared = 0;

        this->indices.clear();

        this->pointers.clear();

        this->sizes.clear();
        this->sizes.reserve(sizes_excl.size() + sizes_shared.size());

        this->sizes.insert(this->sizes.end(), sizes_excl);
        this->sizes.insert(this->sizes.end(), sizes_shared);

        // round up sizes to nearest ROCSOLVER_MIN_CHUNK_SIZE
        for(size_t i = 0; i < sizes.size(); i++)
        {
            this->sizes[i]
                = ceildiv(this->sizes[i], ROCSOLVER_MIN_CHUNK_SIZE) * ROCSOLVER_MIN_CHUNK_SIZE;

            if(i < this->num_excl)
                this->size_excl += this->sizes[i];
            else
                this->size_shared += this->sizes[i];
        }
    }
    /* Assigns the given workspace sizes to the workspace helper with associated names. Workspace sizes are passed in
       two separate lists: sizes_excl for workspaces that must not be overwritten by nested functions, and sizes_shared
       for workspaces that may be overwritten by nested functions. Also rounds the sizes up to the nearest ROCSOLVER_MIN_CHUNK_SIZE
       for better alignment. */
    void assign_sizes(std::initializer_list<std::pair<std::string, size_t>> sizes_excl,
                      std::initializer_list<std::pair<std::string, size_t>> sizes_shared = {})
    {
        this->num_excl = sizes_excl.size();
        this->size_excl = 0;
        this->size_shared = 0;

        this->indices.clear();

        this->pointers.clear();

        this->sizes.clear();
        this->sizes.reserve(sizes_excl.size() + sizes_shared.size());

        // round up sizes to nearest ROCSOLVER_MIN_CHUNK_SIZE
        for(auto pair : sizes_excl)
        {
            this->indices[pair.first] = sizes.size();

            size_t size = pair.second;
            size = ceildiv(size, ROCSOLVER_MIN_CHUNK_SIZE) * ROCSOLVER_MIN_CHUNK_SIZE;
            this->sizes.push_back(size);

            this->size_excl += size;
        }

        for(auto pair : sizes_shared)
        {
            this->indices[pair.first] = sizes.size();

            size_t size = pair.second;
            size = ceildiv(size, ROCSOLVER_MIN_CHUNK_SIZE) * ROCSOLVER_MIN_CHUNK_SIZE;
            this->sizes.push_back(size);

            this->size_shared += size;
        }
    }
    /* Gets the size of the workspace array at position i, rounded up to a multiple of ROCSOLVER_MIN_CHUNK_SIZE. */
    size_t get_size(size_t i)
    {
        return sizes[i];
    }
    /* Gets the size of the named workspace array, rounded up to a multiple of ROCSOLVER_MIN_CHUNK_SIZE. */
    size_t get_size(const std::string& name)
    {
        auto it = indices.find(name);
        if(it == indices.end())
            throw fmt::format("Workspace size {} could not be found", name);
        else
            return sizes[it->second];
    }

    /* Sets the capacity of the internal vector that holds workspace helpers for nested functions. Optional,
       but should be called before add_nested. */
    void set_nested_capacity(size_t capacity)
    {
        nested.reserve(capacity);
    }
    /* Adds a nested workspace helper to manage workspaces for a nested function. May be called before or
       after assign_sizes. */
    rocsolver_workspace_helper* add_nested()
    {
        nested.push_back(std::make_unique<rocsolver_workspace_helper>());
        return nested.back().get();
    }
    /* Adds a nested workspace helper to manage workspaces for a nested function. May be called before or
       after assign_sizes. */
    rocsolver_workspace_helper* add_nested(const std::string& name)
    {
        this->n_indices[name] = nested.size();
        nested.push_back(std::make_unique<rocsolver_workspace_helper>());
        return nested.back().get();
    }
    /* Gets a pointer to the nested workspace helper at position i, which was created by the ith call to
       add_nested. */
    rocsolver_workspace_helper* get_nested(size_t i)
    {
        return nested[i].get();
    }
    /* Gets a pointer to the named nested workspace helper. */
    rocsolver_workspace_helper* get_nested(const std::string& name)
    {
        auto it = n_indices.find(name);
        if(it == n_indices.end())
            throw fmt::format("Nested helper {} could not be found", name);
        else
            return nested[it->second].get();
    }

    /* Assigns device memory to the workspace helper, to be partitioned into individual workspace arrays
       based on the assigned sizes. Only called after assign_sizes (and, if applicable, add_nested). */
    template <typename T>
    rocblas_status assign_buffer(rocblas_handle handle, void* buffer)
    {
        using S = decltype(std::real(T{}));

        hipStream_t stream;
        THROW_IF_ROCBLAS_ERROR(rocblas_get_stream(handle, &stream));

        bool has_nested_scalars_r = 0;
        bool has_nested_scalars_c = 0;
        size_t size_scalars_r = 0;
        size_t size_scalars_c = 0;
        size_t size_mem = get_internal_size(&has_nested_scalars_r, &has_nested_scalars_c);

        if(has_nested_scalars_r)
        {
            size_scalars_r = sizeof(S) * 3;
            size_scalars_r
                = ceildiv(size_scalars_r, ROCSOLVER_MIN_CHUNK_SIZE) * ROCSOLVER_MIN_CHUNK_SIZE;
        }
        if(has_nested_scalars_c)
        {
            size_scalars_c = sizeof(T) * 3;
            size_scalars_c
                = ceildiv(size_scalars_c, ROCSOLVER_MIN_CHUNK_SIZE) * ROCSOLVER_MIN_CHUNK_SIZE;
        }

        // zero the workspace
        THROW_IF_HIP_ERROR(
            hipMemsetAsync(buffer, 0, size_scalars_r + size_scalars_c + size_mem, stream));

        // assign pointers
        std::byte* scalars_r = (std::byte*)buffer;
        std::byte* scalars_c = scalars_r + size_scalars_r;
        std::byte* curr_ptr = scalars_c + size_scalars_c;
        assign_buffer(scalars_r, scalars_c, curr_ptr);

        // initialize scalars
        if(has_nested_scalars_r)
            ROCSOLVER_LAUNCH_KERNEL(iota_n<S>, dim3(1), dim3(IOTA_MAX_THDS), 0, stream,
                                    (S*)scalars_r, 3, -1);
        if(has_nested_scalars_c)
            ROCSOLVER_LAUNCH_KERNEL(iota_n<T>, dim3(1), dim3(IOTA_MAX_THDS), 0, stream,
                                    (T*)scalars_c, 3, -1);

        return rocblas_status_success;
    }
    /* Gets a pointer to the workspace array at position i, whose size is >= the assigned size at position i.
       Only called after assign_buffer. */
    template <typename T>
    T* at(size_t i)
    {
        return (T*)pointers[i + has_scalars_r + has_scalars_c];
    }
    /* Gets a pointer to the named workspace array. Only called after assign_buffer. */
    template <typename T>
    T* at(const std::string& name)
    {
        auto it = indices.find(name);
        if(it == indices.end())
            throw fmt::format("Workspace {} could not be found", name);
        else
            return (T*)pointers[it->second + has_scalars_r + has_scalars_c];
    }

    /* Sets a value indicating that the function requires the device-side scalar array. Only called before
       assign_buffer. */
    template <typename T>
    void add_scalars()
    {
        using S = decltype(std::real(T{}));

        if constexpr(!rocblas_is_complex<T>)
            this->has_scalars_r = 1;
        else
            this->has_scalars_c = 1;
    }
    /* Gets a pointer to the device-side scalar array. Only called after assign_buffer. */
    template <typename T>
    T* get_scalars()
    {
        using S = decltype(std::real(T{}));

        if constexpr(!rocblas_is_complex<T>)
        {
            if(has_scalars_r && pointers.size() > 0)
                return (T*)pointers[0];
            else
                return nullptr;
        }
        else
        {
            if(has_scalars_c && pointers.size() > has_scalars_r)
                return (T*)pointers[has_scalars_r];
            else
                return nullptr;
        }
    }

    /* Sets a value indicating if the optimal amount of memory for TRSM is available. May be called anytime. */
    void set_trsm_optim_mem(bool optim_mem)
    {
        this->optim_mem = optim_mem;
    }
    /* Gets a value indicating if the optimal amount of memory for TRSM is available. May be called anytime. */
    bool get_trsm_optim_mem()
    {
        return this->optim_mem;
    }

    /* Returns the total amount of device memory required by the workspaces assigned to this helper and its
       nested helpers. Only called after assign_sizes (and, if applicable, add_nested). */
    template <typename T>
    size_t get_total_size()
    {
        using S = decltype(std::real(T{}));

        bool has_scalars_r = 0;
        bool has_scalars_c = 0;
        size_t size_scalars_r = 0;
        size_t size_scalars_c = 0;
        size_t size_mem = get_internal_size(&has_scalars_r, &has_scalars_c);

        if(has_scalars_r)
        {
            size_scalars_r = sizeof(S) * 3;
            size_scalars_r
                = ceildiv(size_scalars_r, ROCSOLVER_MIN_CHUNK_SIZE) * ROCSOLVER_MIN_CHUNK_SIZE;
        }
        if(has_scalars_c)
        {
            size_scalars_c = sizeof(T) * 3;
            size_scalars_c
                = ceildiv(size_scalars_c, ROCSOLVER_MIN_CHUNK_SIZE) * ROCSOLVER_MIN_CHUNK_SIZE;
        }

        return size_scalars_r + size_scalars_c + size_mem;
    }

    void print_debug()
    {
        std::string s;

        s += fmt::format("Num Sizes: {}\n", sizes.size());
        for(size_t i = 0; i < sizes.size(); i++)
        {
            // find the array name
            std::string name;
            for(auto it : indices)
            {
                if(it.second == i)
                {
                    name = it.first;
                    break;
                }
            }

            if(name.length() > 0)
                s += fmt::format("  {} {}: {} bytes", i, name, sizes[i]);
            else
                s += fmt::format("  {}: {} bytes", i, sizes[i]);

            if(i < pointers.size())
                s += fmt::format(" ({})", (void*)pointers[i + has_scalars_r + has_scalars_c]);
            if(i >= num_excl)
                s += " shared";

            s += "\n";
        }

        if(nested.size() > 0)
        {
            bool unused = 0;

            s += fmt::format("Num Nested: {}\n", nested.size());
            for(size_t i = 0; i < nested.size(); i++)
            {
                // find the helper name
                std::string name;
                for(auto it : n_indices)
                {
                    if(it.second == i)
                    {
                        name = it.first;
                        break;
                    }
                }

                if(name.length() > 0)
                    s += fmt::format("  {} {}: {} bytes\n", i, name,
                                     nested[i]->get_internal_size(&unused, &unused));
                else
                    s += fmt::format("  {}: {} bytes\n", i,
                                     nested[i]->get_internal_size(&unused, &unused));
            }
        }

        s += fmt::format("Total Size (Self): {}\n", size_excl + size_shared);
        if(nested.size() > 0)
        {
            bool unused = 0;
            s += fmt::format("Total Size (Self+Nested): {}\n", get_internal_size(&unused, &unused));
        }
        if(has_scalars_r)
        {
            s += "Scalar array requested";
            if(pointers.size() > 0)
                s += fmt::format(" ({})", (void*)pointers[0]);
            s += "\n";
        }
        if(has_scalars_c)
        {
            s += "Complex scalar array requested";
            if(pointers.size() > has_scalars_r)
                s += fmt::format(" ({})", (void*)pointers[has_scalars_r]);
            s += "\n";
        }

        fmt::print(std::cerr, s);
    }
};

#undef ROCSOLVER_MIN_CHUNK_SIZE

ROCSOLVER_END_NAMESPACE
