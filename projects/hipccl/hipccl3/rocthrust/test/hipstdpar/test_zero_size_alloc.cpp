// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Regression test for zero-size allocations under --hipstdpar-interpose-alloc.
//
// __hipstdpar_aligned_alloc used to call hipMemAdvise(r, n, ...) unconditionally
// after a successful underlying allocation. hipMemAdvise rejects zero-length
// ranges regardless of pointer validity, so the wrapper discarded an already
// valid pointer and returned nullptr for any n == 0 request. That, in turn, made
// __hipstdpar_operator_new_aligned throw std::runtime_error for operator new(0),
// even though the standard requires zero-size allocation to succeed and return a
// valid, distinct, non-null pointer ([expr.new], [new.delete.single]).
//
// This test exercises operator new(0), new T[0], malloc(0), and calloc(0, 0):
// none of them may throw or abort, operator new/new[] must return a non-null
// pointer, and malloc/calloc must not report ENOMEM. operator new rounds a
// zero size up to one byte before allocating, so only malloc/calloc reach the
// zero-length path in __hipstdpar_aligned_alloc.

#include <cerrno>
#include <cstdlib>
#include <new>

// Startup warning about XNACK / GPU target / address sanitizer combinations
// that don't fit together; called at the top of main().
#include "../xnack_config_check.hpp"

namespace
{
// Publishing a pointer keeps the optimizer from eliding the allocation that
// produced it, which would remove the call before it can be interposed.
void* volatile published{};

template <class T>
T* publish(T* p)
{
  published = p;
  return p;
}
} // namespace

int main()
{
  rocthrust_test::warn_on_xnack_config_mismatch();

  try
  {
    // operator new(0) must succeed and return a valid, non-null pointer.
    void* p = publish(::operator new(0));
    if (!p)
    {
      return EXIT_FAILURE;
    }
    ::operator delete(p);

    // new T[0] must succeed and return a valid, non-null pointer.
    int* arr = publish(new int[0]);
    if (!arr)
    {
      return EXIT_FAILURE;
    }
    delete[] arr;

    // malloc(0)/calloc(0, 0) are legally allowed to return nullptr, but must
    // never crash or abort the process, nor fail with ENOMEM. errno is
    // accessed through a volatile because compilers may assume malloc/calloc
    // leave it unchanged, and they are only interposed after optimization.
    volatile int& error = errno;

    error   = 0;
    void* m = publish(std::malloc(0));
    if (!m && error == ENOMEM)
    {
      return EXIT_FAILURE;
    }
    std::free(m);

    error   = 0;
    void* c = publish(std::calloc(0, 0));
    if (!c && error == ENOMEM)
    {
      return EXIT_FAILURE;
    }
    std::free(c);
  }
  catch (...)
  {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
