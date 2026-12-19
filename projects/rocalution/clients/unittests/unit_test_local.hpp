/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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

// LocalMatrix and LocalVector from and to the host references, for the tests
// of the Local* objects and of the solvers on them

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "unit_test_common.hpp"

#include "base/host/host_io.hpp"
#include "base/local_matrix.hpp"
#include "base/local_vector.hpp"

namespace rocalution_unit
{
    // Built and converted to f on the host, then moved to b
    template <typename T>
    std::unique_ptr<rocalution::LocalMatrix<T>>
        make_local_matrix(Backend b, const Csr<T>& ref, Format f = {rocalution::CSR, 1})
    {
        auto A = std::make_unique<rocalution::LocalMatrix<T>>();
        A->AllocateCSR("A", ref.nnz(), ref.n, ref.m);
        A->CopyFromCSR(ref.row_offset.data(), ref.col.data(), ref.val.data());
        A->ConvertTo(f.id, f.blockdim);
        if(b == Backend::Accelerator)
        {
            A->MoveToAccelerator();
        }
        return A;
    }

    // RSIO and RecordHistory reopen files by name. Reserve a different name
    // even for concurrent runs of the same typed test.
    class ScopedTempFile
    {
    public:
        explicit ScopedTempFile(const std::string& extension)
            : path_(temp_file(extension + ".XXXXXX"))
        {
            const int fd = ::mkstemp(path_.data());
            if(fd == -1)
            {
                ADD_FAILURE() << "Could not reserve temporary file " << path_;
                path_.clear();
                return;
            }
            if(::close(fd) != 0)
            {
                ADD_FAILURE() << "Could not close temporary file " << path_;
                EXPECT_EQ(::unlink(path_.c_str()), 0);
                path_.clear();
            }
        }

        ~ScopedTempFile()
        {
            if(!path_.empty())
            {
                EXPECT_EQ(::unlink(path_.c_str()), 0);
            }
        }

        ScopedTempFile(const ScopedTempFile&)            = delete;
        ScopedTempFile& operator=(const ScopedTempFile&) = delete;

        const std::string& path() const
        {
            return path_;
        }

    private:
        std::string path_;
    };

    // CSR conversion would put the single entry at (0,0) in ELL. Read a
    // zero-width HYB file to exercise the COO-only path on either backend.
    template <typename T>
    std::unique_ptr<rocalution::LocalMatrix<T>> make_coo_only_hyb(Backend b, int n, T value)
    {
        const ScopedTempFile file("rsio");
        const int            index = 0;
        if(file.path().empty()
           || !rocalution::write_matrix_hyb_rocsparseio<T, int>(
               n, n, 1, &index, &index, &value, 0, nullptr, nullptr, file.path().c_str()))
        {
            return nullptr;
        }

        auto A = std::make_unique<rocalution::LocalMatrix<T>>();
        A->ReadFileRSIO(file.path());
        if(b == Backend::Accelerator)
        {
            A->MoveToAccelerator();
        }
        EXPECT_EQ(A->GetFormat(), rocalution::HYB);
        return A;
    }

    // Through a host array, as std::vector<bool> has no data()
    template <typename V>
    void fill_local_vector(rocalution::LocalVector<V>& v, const std::vector<V>& values)
    {
        std::unique_ptr<V[]> data(new V[values.size()]);
        std::copy(values.begin(), values.end(), data.get());

        v.Allocate("v", static_cast<int64_t>(values.size()));
        v.CopyFromHostData(data.get());
    }

    // Moved to b, then allocated and filled
    template <typename V>
    std::unique_ptr<rocalution::LocalVector<V>> make_local_vector(Backend               b,
                                                                  const std::vector<V>& values)
    {
        auto v = std::make_unique<rocalution::LocalVector<V>>();
        if(b == Backend::Accelerator)
        {
            v->MoveToAccelerator();
        }
        fill_local_vector(*v, values);
        return v;
    }

    // On the backend of like. V is T when values is a braced list.
    template <typename T, typename V = T>
    std::unique_ptr<rocalution::LocalVector<V>>
        make_local_vector(const rocalution::BaseRocalution<T>& like, const std::vector<V>& values)
    {
        auto v = std::make_unique<rocalution::LocalVector<V>>();
        v->CloneBackend(like);
        fill_local_vector(*v, values);
        return v;
    }

    template <typename V>
    std::vector<V> values_of(const rocalution::LocalVector<V>& v)
    {
        std::unique_ptr<V[]> data(new V[v.GetSize()]);
        v.CopyToHostData(data.get());
        return std::vector<V>(data.get(), data.get() + v.GetSize());
    }

    // A smoother or preconditioner configured to record the infinity norm may
    // skip the measurement altogether. Neither the getters nor the file should
    // then report a residual from this or a previous solve.
    template <typename Solver>
    void expect_no_measured_residual(Solver& solver)
    {
        EXPECT_EQ(solver.GetCurrentResidual(), 0);
        EXPECT_EQ(solver.GetAmaxResidualIndex(), -1);
        EXPECT_EQ(solver.GetSolverStatus(), 0);

        const ScopedTempFile file("txt");
        ASSERT_FALSE(file.path().empty());
        // An empty history must truncate the file, not just leave it untouched.
        std::ofstream previous(file.path());
        previous << "1\n";
        previous.close();
        ASSERT_TRUE(previous);
        testing::internal::CaptureStdout();
        solver.RecordHistory(file.path());
        testing::internal::GetCapturedStdout();
        std::ifstream in(file.path(), std::ios::ate);
        ASSERT_TRUE(in.is_open());
        EXPECT_EQ(in.tellg(), 0);
    }

    // Host copy in CSR, with the explicit zeros that the conversion keeps
    template <typename T>
    Csr<T> csr_of(const rocalution::LocalMatrix<T>& A)
    {
        rocalution::LocalMatrix<T> host;
        host.CloneFrom(A);
        host.MoveToHost();
        host.ConvertToCSR();

        Csr<T> C(static_cast<int>(host.GetM()), static_cast<int>(host.GetN()));
        C.row_offset.resize(C.n + 1);
        C.col.resize(host.GetNnz());
        C.val.resize(host.GetNnz());
        if(host.GetNnz() > 0)
        {
            host.CopyToCSR(C.row_offset.data(), C.col.data(), C.val.data());
        }
        else
        {
            std::fill(C.row_offset.begin(), C.row_offset.end(), 0);
        }
        return C;
    }

    // LocalMatrix and LocalVector keep the query of their backend protected
    template <typename Object>
    struct BackendProbe : Object
    {
        static bool on_accelerator(const Object& x)
        {
            return (x.*&BackendProbe::is_accel_)();
        }

        static bool on_host(const Object& x)
        {
            return (x.*&BackendProbe::is_host_)();
        }
    };

    template <typename Object>
    bool on_accelerator(const Object& x)
    {
        return BackendProbe<Object>::on_accelerator(x);
    }

    // "no backend" for an object that has lost both backend objects, for which
    // is_host_ and is_accel_ both hold
    template <typename Object>
    std::string backend_of(const Object& x)
    {
        const bool host  = BackendProbe<Object>::on_host(x);
        const bool accel = on_accelerator(x);
        return host && accel ? "no backend"
                             : backend_name(accel ? Backend::Accelerator : Backend::Host);
    }

    // An object that has lost both backend objects ends the program in its destructor, so
    // it is leaked instead
    template <typename Object>
    bool expect_location(std::unique_ptr<Object>& x, Backend b)
    {
        const std::string where = backend_of(*x);
        EXPECT_EQ(where, backend_name(b));
        if(where != backend_name(Backend::Host) && where != backend_name(Backend::Accelerator))
        {
            static_cast<void>(x.release());
        }
        return where == backend_name(b);
    }

    template <typename Object>
    void move_async(Object& x, Backend to)
    {
        if(to == Backend::Accelerator)
        {
            x.MoveToAcceleratorAsync();
        }
        else
        {
            x.MoveToHostAsync();
        }
    }

    // The backend objects (HostMatrixCSR, HIPAcceleratorVector, ...) constructed and not
    // yet destructed while the counter exists, read from the debug trace, which logs every
    // backend constructor and destructor with the object address. Tests also expect a
    // positive count, which drops to 0 if the trace changes.
    class BackendObjectCounter
    {
    public:
        BackendObjectCounter()
            : saved_(rocalution::_get_backend_descriptor()->log_file)
        {
            static_cast<std::ostream&>(log_).rdbuf(&buffer_);
            rocalution::_get_backend_descriptor()->log_file = &log_;
        }

        ~BackendObjectCounter()
        {
            rocalution::_get_backend_descriptor()->log_file = saved_;
        }

        BackendObjectCounter(const BackendObjectCounter&)            = delete;
        BackendObjectCounter& operator=(const BackendObjectCounter&) = delete;

        // The live objects whose class name starts with prefix
        int live(const std::string& prefix) const
        {
            const std::string address = "Obj addr: ";
            const std::string object  = "; fct: " + prefix;

            std::set<std::string> objects;
            std::istringstream    trace(buffer_.str());
            std::string           line;
            while(std::getline(trace, line))
            {
                const size_t a = line.find(address);
                const size_t f = line.find(object);
                if(a == std::string::npos || f == std::string::npos || f < a)
                {
                    continue;
                }
                const std::string obj = line.substr(a + address.size(), f - a - address.size());
                if(ends_with(line, ", constructor with local_backend"))
                {
                    objects.insert(obj);
                }
                else if(ends_with(line, ", destructor"))
                {
                    objects.erase(obj);
                }
            }
            return static_cast<int>(objects.size());
        }

    private:
        static bool ends_with(const std::string& s, const std::string& suffix)
        {
            return s.size() >= suffix.size()
                   && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        std::ofstream* saved_;
        std::stringbuf buffer_;
        std::ofstream  log_;
    };
}
