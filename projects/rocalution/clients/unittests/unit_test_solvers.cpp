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

// The solver classes on LocalMatrix and LocalVector: the Krylov solvers, FixedPoint,
// Chebyshev, the direct solvers and MixedPrecisionDC, with the stopping rules of
// IterationControl. The iterates after a fixed number of iterations are compared with
// their definitions, computed densely on small systems: the Galerkin and minimal
// residual conditions over the Krylov space, and the published recurrences for the
// methods without such a condition.

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "unit_test_common.hpp"
#include "unit_test_local.hpp"
#include "unit_test_reference.hpp"
#include "unit_test_types.hpp"

#include "base/local_matrix.hpp"
#include "base/local_stencil.hpp"
#include "base/local_vector.hpp"
#include "base/stencil_types.hpp"
#include "solvers/chebyshev.hpp"
#include "solvers/direct/inversion.hpp"
#include "solvers/direct/lu.hpp"
#include "solvers/direct/qr.hpp"
#include "solvers/iter_ctrl.hpp"
#include "solvers/krylov/bicgstab.hpp"
#include "solvers/krylov/bicgstabl.hpp"
#include "solvers/krylov/cg.hpp"
#include "solvers/krylov/cr.hpp"
#include "solvers/krylov/fcg.hpp"
#include "solvers/krylov/fgmres.hpp"
#include "solvers/krylov/gmres.hpp"
#include "solvers/krylov/idr.hpp"
#include "solvers/krylov/qmrcgstab.hpp"
#include "solvers/mixed_precision.hpp"
#include "solvers/preconditioners/preconditioner.hpp"
#include "solvers/solver.hpp"

using namespace rocalution_unit;
using rocalution::LocalMatrix;
using rocalution::LocalVector;

namespace
{
    template <typename T>
    using Matrix = LocalMatrix<T>;
    template <typename T>
    using Vector = LocalVector<T>;
    template <typename T>
    using Solver = rocalution::Solver<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using Iterative = rocalution::IterativeLinearSolver<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using Jacobi = rocalution::Jacobi<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using CG = rocalution::CG<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using CR = rocalution::CR<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using FCG = rocalution::FCG<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using GMRES = rocalution::GMRES<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using FGMRES = rocalution::FGMRES<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using BiCGStab = rocalution::BiCGStab<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using BiCGStabl = rocalution::BiCGStabl<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using IDR = rocalution::IDR<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using QMRCGStab = rocalution::QMRCGStab<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using FixedPoint = rocalution::FixedPoint<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using Chebyshev = rocalution::Chebyshev<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using LU = rocalution::LU<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using QR = rocalution::QR<Matrix<T>, Vector<T>, T>;
    template <typename T>
    using Inversion = rocalution::Inversion<Matrix<T>, Vector<T>, T>;

    // The ValueType of a solver class template <OperatorType, VectorType, ValueType>
    template <typename S>
    struct value_type_of;

    template <template <typename, typename, typename> class S, typename M, typename V, typename T>
    struct value_type_of<S<M, V, T>>
    {
        using type = T;
    };

    // Keeps a parameter out of template argument deduction, so that it takes literals,
    // nullptr, functions and lambdas
    template <typename T>
    struct nondeduced
    {
        using type = T;
    };

    template <typename T>
    using nondeduced_t = typename nondeduced<T>::type;

    template <typename T>
    using Vec = std::vector<T>;
    template <typename T>
    using Op = std::function<Vec<T>(const Vec<T>&)>;

    // Dense reference arithmetic in T. Matrices are row major n x n.

    template <typename T>
    T dot(const Vec<T>& a, const Vec<T>& b)
    {
        T s = 0;
        for(size_t i = 0; i < a.size(); ++i)
        {
            s += a[i] * b[i];
        }
        return s;
    }

    template <typename T>
    T norm(const Vec<T>& a)
    {
        return std::sqrt(dot(a, a));
    }

    // a + s b
    template <typename T>
    Vec<T> plus(const Vec<T>& a, nondeduced_t<T> s, const Vec<T>& b)
    {
        Vec<T> c = a;
        for(size_t i = 0; i < c.size(); ++i)
        {
            c[i] += s * b[i];
        }
        return c;
    }

    template <typename T>
    Vec<T> scaled(nondeduced_t<T> s, const Vec<T>& a)
    {
        return plus(Vec<T>(a.size(), 0), s, a);
    }

    template <typename T>
    Vec<T> multiply(const Vec<T>& A, const Vec<T>& x)
    {
        const size_t n = x.size();
        Vec<T>       y(n, 0);
        for(size_t i = 0; i < n; ++i)
        {
            for(size_t j = 0; j < n; ++j)
            {
                y[i] += A[i * n + j] * x[j];
            }
        }
        return y;
    }

    template <typename T>
    Vec<T> residual(const Vec<T>& A, const Vec<T>& b, const Vec<T>& x)
    {
        return plus(b, -1, multiply(A, x));
    }

    // Gaussian elimination with partial pivoting
    template <typename T>
    Vec<T> dense_solve(Vec<T> A, Vec<T> b)
    {
        const int n = static_cast<int>(b.size());
        for(int k = 0; k < n; ++k)
        {
            int p = k;
            for(int i = k + 1; i < n; ++i)
            {
                if(std::abs(A[i * n + k]) > std::abs(A[p * n + k]))
                {
                    p = i;
                }
            }
            for(int j = 0; j < n; ++j)
            {
                std::swap(A[k * n + j], A[p * n + j]);
            }
            std::swap(b[k], b[p]);

            for(int i = k + 1; i < n; ++i)
            {
                const T l = A[i * n + k] / A[k * n + k];
                for(int j = k; j < n; ++j)
                {
                    A[i * n + j] -= l * A[k * n + j];
                }
                b[i] -= l * b[k];
            }
        }

        Vec<T> x(n);
        for(int i = n - 1; i >= 0; --i)
        {
            T s = b[i];
            for(int j = i + 1; j < n; ++j)
            {
                s -= A[i * n + j] * x[j];
            }
            x[i] = s / A[i * n + i];
        }
        return x;
    }

    // Orthonormal basis of span{v, K v, ..., K^(k-1) v}
    template <typename T>
    std::vector<Vec<T>> krylov_basis(const nondeduced_t<Op<T>>& K, const Vec<T>& v, int k)
    {
        std::vector<Vec<T>> basis;
        Vec<T>              w = v;
        for(int j = 0; j < k; ++j)
        {
            if(j > 0)
            {
                w = K(basis.back());
            }
            for(int pass = 0; pass < 2; ++pass)
            {
                for(const Vec<T>& q : basis)
                {
                    w = plus(w, -dot(w, q), q);
                }
            }
            basis.push_back(scaled(1 / norm(w), w));
        }
        return basis;
    }

    // The y with minimal |B y - c|_2, for the columns B
    template <typename T>
    Vec<T> least_squares(std::vector<Vec<T>> B, const Vec<T>& c)
    {
        const int k = static_cast<int>(B.size());
        Vec<T>    R(k * k, 0);
        for(int j = 0; j < k; ++j)
        {
            for(int pass = 0; pass < 2; ++pass)
            {
                for(int i = 0; i < j; ++i)
                {
                    const T r = dot(B[i], B[j]);
                    R[i * k + j] += r;
                    B[j] = plus(B[j], -r, B[i]);
                }
            }
            R[j * k + j] = norm(B[j]);
            B[j]         = scaled(1 / R[j * k + j], B[j]);
        }

        Vec<T> y(k);
        for(int i = k - 1; i >= 0; --i)
        {
            T s = dot(B[i], c);
            for(int j = i + 1; j < k; ++j)
            {
                s -= R[i * k + j] * y[j];
            }
            y[i] = s / R[i * k + i];
        }
        return y;
    }

    template <typename T>
    Vec<T> combination(const Vec<T>& x0, const std::vector<Vec<T>>& V, const Vec<T>& y)
    {
        Vec<T> x = x0;
        for(size_t j = 0; j < V.size(); ++j)
        {
            x = plus(x, y[j], V[j]);
        }
        return x;
    }

    template <typename T>
    Vec<T> identity(const Vec<T>& v)
    {
        return v;
    }

    // M^-1 for the Jacobi preconditioner M = diag(A), or the identity
    template <typename T>
    Op<T> preconditioner(const Vec<T>& A, bool jacobi)
    {
        if(!jacobi)
        {
            return identity<T>;
        }
        return [A](const Vec<T>& r) {
            const size_t n = r.size();
            Vec<T>       z(n);
            for(size_t i = 0; i < n; ++i)
            {
                z[i] = r[i] / A[i * n + i];
            }
            return z;
        };
    }

    // M^-1/2 for the Jacobi preconditioner, or the identity
    template <typename T>
    Op<T> root_of_preconditioner(const Vec<T>& A, bool jacobi)
    {
        if(!jacobi)
        {
            return identity<T>;
        }
        return [A](const Vec<T>& r) {
            const size_t n = r.size();
            Vec<T>       z(n);
            for(size_t i = 0; i < n; ++i)
            {
                z[i] = r[i] / std::sqrt(A[i * n + i]);
            }
            return z;
        };
    }

    template <typename T>
    std::vector<Vec<T>>
        krylov_space(const Vec<T>& A, const Vec<T>& r0, int k, const nondeduced_t<Op<T>>& M)
    {
        return krylov_basis<T>([&](const Vec<T>& v) { return M(multiply(A, v)); }, M(r0), k);
    }

    // The k-th iterate whose error is A-orthogonal to the Krylov space of M^-1 A and
    // M^-1 r0, so that the A-norm of the error is minimal over x0 plus that space
    template <typename T>
    Vec<T> galerkin_iterate(
        const Vec<T>& A, const Vec<T>& b, const Vec<T>& x0, int k, const nondeduced_t<Op<T>>& M)
    {
        const Vec<T>              r0 = residual(A, b, x0);
        const std::vector<Vec<T>> V  = krylov_space(A, r0, k, M);

        Vec<T> G(k * k), g(k);
        for(int i = 0; i < k; ++i)
        {
            for(int j = 0; j < k; ++j)
            {
                G[i * k + j] = dot(V[i], multiply(A, V[j]));
            }
            g[i] = dot(V[i], r0);
        }
        return combination(x0, V, dense_solve(G, g));
    }

    // The k-th iterate with minimal |W (b - A x)|_2 over x0 plus the Krylov space of
    // M^-1 A and M^-1 r0
    template <typename T>
    Vec<T> min_residual_iterate(const Vec<T>&              A,
                                const Vec<T>&              b,
                                const Vec<T>&              x0,
                                int                        k,
                                const nondeduced_t<Op<T>>& M,
                                const nondeduced_t<Op<T>>& W)
    {
        const Vec<T>              r0 = residual(A, b, x0);
        const std::vector<Vec<T>> V  = krylov_space(A, r0, k, M);

        std::vector<Vec<T>> B;
        for(const Vec<T>& v : V)
        {
            B.push_back(W(multiply(A, v)));
        }
        return combination(x0, V, least_squares(B, W(r0)));
    }

    // The k-th FGMRES iterate with a preconditioner P that may change from step to step:
    // x0 + Z y with z_j = P(v_j) for the Arnoldi vectors v_j of A Z, and the y with
    // minimal |r0 - A Z y|_2
    template <typename T>
    Vec<T> flexible_iterate(
        const Vec<T>& A, const Vec<T>& b, const Vec<T>& x0, int k, const nondeduced_t<Op<T>>& P)
    {
        const Vec<T>        r0 = residual(A, b, x0);
        std::vector<Vec<T>> V  = {scaled(1 / norm(r0), r0)};
        std::vector<Vec<T>> Z, AZ;
        for(int j = 0; j < k; ++j)
        {
            Z.push_back(P(V.back()));
            AZ.push_back(multiply(A, Z.back()));
            Vec<T> w = AZ.back();
            for(int pass = 0; pass < 2; ++pass)
            {
                for(const Vec<T>& q : V)
                {
                    w = plus(w, -dot(w, q), q);
                }
            }
            V.push_back(scaled(1 / norm(w), w));
        }
        return combination(x0, Z, least_squares(AZ, r0));
    }

    // k iterations of a method that restarts every m iterations
    template <typename T>
    Vec<T> restarted(const nondeduced_t<std::function<Vec<T>(const Vec<T>&, int)>>& cycle,
                     Vec<T>                                                         x,
                     int                                                            k,
                     int                                                            m)
    {
        for(int done = 0; done < k; done += m)
        {
            x = cycle(x, std::min(m, k - done));
        }
        return x;
    }

    // Van der Vorst's BiCGStab, right preconditioned, with the shadow residual r0
    template <typename T>
    Vec<T> bicgstab_iterate(
        const Vec<T>& A, const Vec<T>& b, Vec<T> x, int k, const nondeduced_t<Op<T>>& M)
    {
        Vec<T>       r      = residual(A, b, x);
        const Vec<T> shadow = r;
        Vec<T>       p(b.size(), 0), v(b.size(), 0);
        T            rho_old = 1, alpha = 1, omega = 1;
        for(int i = 0; i < k; ++i)
        {
            const T rho        = dot(shadow, r);
            const T beta       = (rho / rho_old) * (alpha / omega);
            p                  = plus(r, beta, plus(p, -omega, v));
            const Vec<T> p_hat = M(p);
            v                  = multiply(A, p_hat);
            alpha              = rho / dot(shadow, v);
            const Vec<T> s     = plus(r, -alpha, v);
            const Vec<T> s_hat = M(s);
            const Vec<T> t     = multiply(A, s_hat);
            omega              = dot(t, s) / dot(t, t);
            x                  = plus(plus(x, alpha, p_hat), omega, s_hat);
            r                  = plus(s, -omega, t);
            rho_old            = rho;
        }
        return x;
    }

    // M^-1 A, column by column
    template <typename T>
    Vec<T> preconditioned_matrix(const Vec<T>& A, const nondeduced_t<Op<T>>& M)
    {
        const size_t n = static_cast<size_t>(std::lround(std::sqrt(static_cast<double>(A.size()))));
        Vec<T>       B(A.size());
        for(size_t j = 0; j < n; ++j)
        {
            Vec<T> column(n);
            for(size_t i = 0; i < n; ++i)
            {
                column[i] = A[i * n + j];
            }
            column = M(column);
            for(size_t i = 0; i < n; ++i)
            {
                B[i * n + j] = column[i];
            }
        }
        return B;
    }

    // QMRCGStab of Chan, Gallopoulos, Simoncini, Szeto and Tong (1994), right
    // preconditioned, with the shadow residual r0 and p = v = d = 0 at the start. With
    // end_with_half_step, the k-th iteration stops after its first quasi-minimization.
    template <typename T>
    Vec<T> qmrcgstab_iterate(const Vec<T>&              A,
                             const Vec<T>&              b,
                             Vec<T>                     x,
                             int                        k,
                             const nondeduced_t<Op<T>>& M,
                             bool                       end_with_half_step = false)
    {
        Vec<T>       r      = residual(A, b, x);
        const Vec<T> shadow = r;
        Vec<T>       p(b.size(), 0), v(b.size(), 0), d(b.size(), 0);
        T            rho_old = 1, alpha = 1, omega = 1;
        T            tau = norm(r), theta = 0, eta = 0;
        for(int i = 0; i < k; ++i)
        {
            const T rho        = dot(shadow, r);
            const T beta       = (rho / rho_old) * (alpha / omega);
            p                  = plus(r, beta, plus(p, -omega, v));
            const Vec<T> p_hat = M(p);
            v                  = multiply(A, p_hat);
            alpha              = rho / dot(shadow, v);
            const Vec<T> s     = plus(r, -alpha, v);

            const T      theta_half = norm(s) / tau;
            T            c          = 1 / std::sqrt(1 + theta_half * theta_half);
            const T      tau_half   = tau * theta_half * c;
            const T      eta_half   = c * c * alpha;
            const Vec<T> d_half     = plus(p_hat, theta * theta * eta / alpha, d);
            const Vec<T> x_half     = plus(x, eta_half, d_half);
            if(end_with_half_step && i + 1 == k)
            {
                return x_half;
            }

            const Vec<T> s_hat = M(s);
            const Vec<T> t     = multiply(A, s_hat);
            omega              = dot(s, t) / dot(t, t);
            r                  = plus(s, -omega, t);

            theta = norm(r) / tau_half;
            c     = 1 / std::sqrt(1 + theta * theta);
            tau   = tau_half * theta * c;
            eta   = c * c * omega;
            d     = plus(s_hat, theta_half * theta_half * eta_half / omega, d_half);
            x     = plus(x_half, eta, d);

            rho_old = rho;
        }
        return x;
    }

    // The Chebyshev iteration for the spectrum of M^-1 A in [lambda_min, lambda_max],
    // as in Saad, Iterative Methods for Sparse Linear Systems, Algorithm 12.1. The error
    // after k iterations is T_k((d - M^-1 A) / c) / T_k(d / c) times the initial error.
    template <typename T>
    Vec<T> chebyshev_iterate(const Vec<T>&              A,
                             const Vec<T>&              b,
                             Vec<T>                     x,
                             int                        k,
                             const nondeduced_t<Op<T>>& M,
                             nondeduced_t<T>            lambda_min,
                             nondeduced_t<T>            lambda_max)
    {
        const T theta = (lambda_max + lambda_min) / 2;
        const T delta = (lambda_max - lambda_min) / 2;
        const T sigma = theta / delta;
        T       rho   = 1 / sigma;
        Vec<T>  r     = residual(A, b, x);
        Vec<T>  d     = scaled(1 / theta, M(r));
        for(int i = 0; i < k; ++i)
        {
            x                = plus(x, 1, d);
            r                = plus(r, -1, multiply(A, d));
            const T rho_next = 1 / (2 * sigma - rho);
            d                = plus(scaled(rho_next * rho, d), 2 * rho_next / delta, M(r));
            rho              = rho_next;
        }
        return x;
    }

    // x_{j+1} = x_j + omega M^-1 (b - A x_j)
    template <typename T>
    Vec<T> richardson_iterate(const Vec<T>&              A,
                              const Vec<T>&              b,
                              Vec<T>                     x,
                              int                        k,
                              const nondeduced_t<Op<T>>& M,
                              nondeduced_t<T>            omega)
    {
        for(int i = 0; i < k; ++i)
        {
            x = plus(x, omega, M(residual(A, b, x)));
        }
        return x;
    }

    template <typename T>
    T norm_of_type(const Vec<T>& r, int type)
    {
        T s = 0;
        for(T e : r)
        {
            s = type == 1 ? s + std::abs(e) : type == 3 ? std::max(s, std::abs(e)) : s + e * e;
        }
        return type == 2 ? std::sqrt(s) : s;
    }

    // Test systems with small integer entries

    template <typename T>
    Csr<T> spd(int n)
    {
        return Tridiagonal<T>(n);
    }

    // A dominant diagonal 6 + i % 3, and an entry three columns right of the diagonal,
    // wrapped around, in the even rows
    template <typename T>
    Csr<T> nonsymmetric(int n)
    {
        Csr<T> A(n);
        for(int i = 0; i < n; ++i)
        {
            std::map<int, T> row;
            row[i] = static_cast<T>(6 + i % 3);
            if(i > 0)
            {
                row[i - 1] = -2;
            }
            if(i + 1 < n)
            {
                row[i + 1] = 1;
            }
            if(i % 2 == 0)
            {
                row[(i + 3) % n] += 1;
            }
            for(const auto& e : row)
            {
                A.add(e.first, e.second);
            }
            A.end_row();
        }
        return A;
    }

    // Krylov iterates do not change when M^-1 = c I, so the checks of preconditioned
    // iterates see Jacobi only on matrices whose diagonal is not constant
    template <typename T>
    bool varying_diagonal(const Vec<T>& A)
    {
        const size_t n = static_cast<size_t>(std::lround(std::sqrt(static_cast<double>(A.size()))));
        for(size_t i = 1; i < n; ++i)
        {
            if(A[i * n + i] != A[0])
            {
                return true;
            }
        }
        return false;
    }

    // I + P_1 + ... + P_(k-1) for n = 8 and k <= 4, with P_m(i, j) = 1 if i = j mod
    // 2^(3 - m). The P_m are the Kronecker products J x I x I, J x J x I and J x J x J
    // of the 2 x 2 matrix of ones J and the identity, which commute. So the matrix is
    // symmetric with the k distinct eigenvalues 2^m - 1, m = 1, ..., k, and its
    // diagonal is k.
    template <typename T>
    Vec<T> with_distinct_eigenvalues(int k)
    {
        const int n = 8;
        Vec<T>    C(n * n, 0);
        for(int i = 0; i < n; ++i)
        {
            for(int j = 0; j < n; ++j)
            {
                C[i * n + j] = i == j ? T(1) : T(0);
                for(int m = 1; m < k; ++m)
                {
                    if(i % (8 >> m) == j % (8 >> m))
                    {
                        C[i * n + j] += 1;
                    }
                }
            }
        }
        return C;
    }

    template <typename T>
    Csr<T> diagonal(const Vec<T>& d)
    {
        Csr<T> A(static_cast<int>(d.size()));
        for(size_t i = 0; i < d.size(); ++i)
        {
            A.add(static_cast<int>(i), d[i]);
            A.end_row();
        }
        return A;
    }

    // Q diag(eigenvalues) Q^T with the reflection Q = I - 2/n e e^T, exact for n = 8
    template <typename T>
    Csr<T> symmetric_with_eigenvalues(const Vec<T>& eigenvalues)
    {
        const int n = static_cast<int>(eigenvalues.size());
        Vec<T>    Q(n * n), A(n * n, 0);
        for(int i = 0; i < n; ++i)
        {
            for(int j = 0; j < n; ++j)
            {
                Q[i * n + j] = (i == j ? T(1) : T(0)) - T(2) / n;
            }
        }
        for(int i = 0; i < n; ++i)
        {
            for(int j = 0; j < n; ++j)
            {
                for(int l = 0; l < n; ++l)
                {
                    A[i * n + j] += Q[i * n + l] * eigenvalues[l] * Q[j * n + l];
                }
            }
        }
        return from_dense(n, n, A);
    }

    // S diag(eigenvalues) S^-1 with S = L U for unit lower and upper bidiagonal L and U
    // of ones, an integer matrix
    template <typename T>
    Vec<T> eigenvector_basis(int n, bool inverse)
    {
        Vec<T> L(n * n, 0), U(n * n, 0);
        for(int i = 0; i < n; ++i)
        {
            for(int j = 0; j < n; ++j)
            {
                if(inverse)
                {
                    L[i * n + j] = i >= j ? ((i - j) % 2 == 0 ? T(1) : T(-1)) : T(0);
                    U[i * n + j] = j >= i ? ((j - i) % 2 == 0 ? T(1) : T(-1)) : T(0);
                }
                else
                {
                    L[i * n + j] = i == j || i == j + 1 ? T(1) : T(0);
                    U[i * n + j] = i == j || j == i + 1 ? T(1) : T(0);
                }
            }
        }
        return inverse ? dense_product(U, L, n, n, n) : dense_product(L, U, n, n, n);
    }

    template <typename T>
    Csr<T> nonsymmetric_with_eigenvalues(const Vec<T>& eigenvalues)
    {
        const int n = static_cast<int>(eigenvalues.size());
        Vec<T>    S = eigenvector_basis<T>(n, false);
        for(int i = 0; i < n; ++i)
        {
            for(int j = 0; j < n; ++j)
            {
                S[i * n + j] *= eigenvalues[j];
            }
        }
        return from_dense(n, n, dense_product(S, eigenvector_basis<T>(n, true), n, n, n));
    }

    // Has a component in every eigenvector of nonsymmetric_with_eigenvalues
    template <typename T>
    Vec<T> generic_rhs(int n)
    {
        return multiply(eigenvector_basis<T>(n, false), Vec<T>(n, 1));
    }

    template <typename T>
    Vec<T> start(int n)
    {
        Vec<T> x(n);
        for(int i = 0; i < n; ++i)
        {
            x[i] = static_cast<T>(i % 3 - 1);
        }
        return x;
    }

    // LocalMatrix and LocalVector

    // The solvers by name, with the settings that need the operator

    template <typename T>
    struct Method
    {
        std::string                                    name;
        std::function<std::unique_ptr<Iterative<T>>()> make;
        std::function<void(Iterative<T>&)>             prepare;
        bool                                           needs_preconditioner = false;
    };

    template <typename S, typename T = typename value_type_of<S>::type>
    Method<T> method(const std::string& name)
    {
        return {name, [] { return std::unique_ptr<Iterative<T>>(new S); }, nullptr};
    }

    template <typename S, typename T = typename value_type_of<S>::type>
    Method<T> with_basis(const std::string& name, int basis)
    {
        return {name + "(" + std::to_string(basis) + ")",
                [basis] {
                    auto s = std::make_unique<S>();
                    s->SetBasisSize(basis);
                    return std::unique_ptr<Iterative<T>>(std::move(s));
                },
                nullptr};
    }

    template <typename T>
    Method<T> bicgstabl(int l)
    {
        return {"BiCGStab(" + std::to_string(l) + ")",
                [l] {
                    auto s = std::make_unique<BiCGStabl<T>>();
                    s->SetOrder(l);
                    return std::unique_ptr<Iterative<T>>(std::move(s));
                },
                nullptr};
    }

    template <typename T>
    Method<T> idr(int s)
    {
        return {"IDR(" + std::to_string(s) + ")",
                [] { return std::unique_ptr<Iterative<T>>(new IDR<T>); },
                [s](Iterative<T>& solver) {
                    auto& idr = dynamic_cast<IDR<T>&>(solver);
                    idr.SetShadowSpace(s);
                    idr.SetRandomSeed(12345ULL);
                }};
    }

    template <typename T>
    Method<T> fixed_point()
    {
        Method<T> m            = method<FixedPoint<T>>("FixedPoint");
        m.needs_preconditioner = true;
        return m;
    }

    template <typename T>
    std::vector<Method<T>> spd_methods()
    {
        return {method<CG<T>>("CG"), method<CR<T>>("CR"), method<FCG<T>>("FCG")};
    }

    template <typename T>
    std::vector<Method<T>> general_methods()
    {
        return {with_basis<GMRES<T>>("GMRES", 30),
                with_basis<GMRES<T>>("GMRES", 3),
                with_basis<FGMRES<T>>("FGMRES", 30),
                with_basis<FGMRES<T>>("FGMRES", 3),
                method<BiCGStab<T>>("BiCGStab"),
                bicgstabl<T>(1),
                bicgstabl<T>(2),
                bicgstabl<T>(4),
                idr<T>(1),
                idr<T>(2),
                idr<T>(4),
                method<QMRCGStab<T>>("QMRCGStab"),
                fixed_point<T>()};
    }

    // Gershgorin bounds that hold for spd(n) and for D^-1 spd(n), which lie in [1, n + 3]
    // and [1/3, 5/3]
    template <typename T>
    Method<T> chebyshev(int n)
    {
        return {"Chebyshev",
                [n] {
                    auto s = std::make_unique<Chebyshev<T>>();
                    s->Set(1.0 / 3.0, n + 3.0);
                    return std::unique_ptr<Iterative<T>>(std::move(s));
                },
                nullptr};
    }

    template <typename T>
    struct Problem
    {
        Method<T> method;
        Csr<T>    A;
    };

    // Every method with a system it converges on
    template <typename T>
    std::vector<Problem<T>> problems(int n)
    {
        std::vector<Problem<T>> p;
        for(const Method<T>& m : spd_methods<T>())
        {
            p.push_back({m, spd<T>(n)});
        }
        p.push_back({chebyshev<T>(n), spd<T>(n)});
        for(const Method<T>& m : general_methods<T>())
        {
            p.push_back({m, nonsymmetric<T>(n)});
        }
        for(const Problem<T>& q : p)
        {
            EXPECT_TRUE(varying_diagonal(dense(q.A))) << q.method.name;
        }
        return p;
    }

    template <typename T>
    bool is_bicgstabl(const Method<T>& m)
    {
        return m.name.rfind("BiCGStab(", 0) == 0;
    }

    template <typename T>
    void set_up(Iterative<T>&            solver,
                const Method<T>&         m,
                const Matrix<T>&         A,
                nondeduced_t<Solver<T>>* precond)
    {
        solver.Verbose(0);
        solver.SetOperator(A);
        if(m.prepare)
        {
            m.prepare(solver);
        }
        if(precond != nullptr)
        {
            solver.SetPreconditioner(*precond);
        }
        solver.Build();
    }

    template <typename T>
    struct Outcome
    {
        Vec<T> x;
        int    iterations;
        int    status;
        double residual;
    };

    template <typename T>
    Outcome<T> solve(Iterative<T>& solver, const Matrix<T>& A, const Vec<T>& b, const Vec<T>& x0)
    {
        auto rhs = make_local_vector(A, b);
        auto x   = make_local_vector(A, x0);
        solver.Solve(*rhs, x.get());
        return {values_of(*x),
                solver.GetIterationCount(),
                solver.GetSolverStatus(),
                solver.GetCurrentResidual()};
    }

    template <typename T>
    std::string trace(const Method<T>& m, bool precond, const std::string& detail = "")
    {
        return m.name + (precond ? " with Jacobi" : "") + (detail.empty() ? "" : ", " + detail);
    }

    // A case whose known bug ends the process runs in a death test subprocess, so that
    // with ROCALUTION_UNIT_TEST_RUN_KNOWN_BUGS=1 it fails instead of ending the tests.
    // check returns whether the result is right; a failed EXPECT or a skip inside check
    // fails the case as well.
    void expect_completes(const std::function<bool()>& check)
    {
        EXPECT_EXIT(
            {
                std::signal(SIGABRT, exit_on_abort);
                const bool right = check();
                std::exit(!right || testing::Test::HasFailure() ? 2
                          : testing::Test::IsSkipped()          ? 3
                                                                : 0);
            },
            testing::ExitedWithCode(0),
            "");
    }

    // Runs f with the messages that the library prints regardless of the solver verbosity
    // dropped. Captures of stdout cannot nest, and a failure inside f would not be shown.
    struct QuietStdout
    {
        QuietStdout()
        {
            testing::internal::CaptureStdout();
        }
        ~QuietStdout()
        {
            testing::internal::GetCapturedStdout();
        }
    };

    template <typename F>
    auto quietly(F&& f) -> decltype(f())
    {
        const QuietStdout quiet;
        return f();
    }

    std::vector<double> read_residuals(const ScopedTempFile& file)
    {
        std::ifstream in(file.path());
        EXPECT_TRUE(in.is_open());
        std::vector<double> history;
        double              sample;
        while(in >> sample)
        {
            history.push_back(sample);
        }
        return history;
    }

    template <typename T>
    std::vector<double> recorded_residuals(const Iterative<T>& solver)
    {
        const ScopedTempFile file("txt");
        if(file.path().empty())
        {
            return {};
        }
        quietly([&] { solver.RecordHistory(file.path()); });
        return read_residuals(file);
    }

    template <typename T>
    bool near(const Vec<T>& a, const Vec<T>& ref, double tol)
    {
        for(size_t i = 0; i < a.size(); ++i)
        {
            if(!is_near(a[i], ref[i], tol))
            {
                return false;
            }
        }
        return a.size() == ref.size();
    }

    // The relative tolerance of a solve that runs to convergence: float can't reach the
    // tolerances below 1e-5 of double
    template <typename T>
    double solver_tol(double for_double)
    {
        return std::is_same_v<T, float> ? std::max(for_double, 1e-5) : for_double;
    }

    // The accuracy of the solution of a solve of A x = b from x0 that stops once the
    // residual in the norm p is rel times the initial one. As |r|_inf <= |r|_p,
    // |x - x*|_inf <= |A^-1|_inf |r|_inf <= |A^-1|_inf rel |r0|_p. GMRES and BiCGStab(l)
    // are left preconditioned and measure M^-1 r instead, which multiplies the bound by
    // the condition max |a_ii| / min |a_ii| of the Jacobi M; the bound takes that factor
    // for every method with Jacobi. The methods that update the residual instead of
    // recomputing it drift from b - A x by rounding, allowed for as 100 roundings of
    // |A|_inf |x*|_inf + |b|_inf.
    template <typename T>
    double solution_tol(const Vec<T>& A,
                        const Vec<T>& b,
                        const Vec<T>& x0,
                        double        rel,
                        int           norm_type = 2,
                        bool          jacobi    = false)
    {
        const size_t        n = b.size();
        const Vec<T>        x = dense_solve(A, b);
        std::vector<double> inverse_row_sums(n, 0.0);
        for(size_t j = 0; j < n; ++j)
        {
            Vec<T> e(n, 0);
            e[j]                = 1;
            const Vec<T> column = dense_solve(A, e);
            for(size_t i = 0; i < n; ++i)
            {
                inverse_row_sums[i] += std::abs(static_cast<double>(column[i]));
            }
        }
        double a_norm = 0, d_min = std::numeric_limits<double>::infinity(), d_max = 0;
        for(size_t i = 0; i < n; ++i)
        {
            double row_sum = 0;
            for(size_t j = 0; j < n; ++j)
            {
                row_sum += std::abs(static_cast<double>(A[i * n + j]));
            }
            a_norm = std::max(a_norm, row_sum);
            d_min  = std::min(d_min, std::abs(static_cast<double>(A[i * n + i])));
            d_max  = std::max(d_max, std::abs(static_cast<double>(A[i * n + i])));
        }
        const double inverse_norm
            = *std::max_element(inverse_row_sums.begin(), inverse_row_sums.end());
        const double kappa = jacobi ? d_max / d_min : 1.0;
        const double r0    = norm_of_type(residual(A, b, x0), norm_type);
        const double rounding
            = 100.0 * std::numeric_limits<T>::epsilon()
              * (a_norm * norm_of_type(x, 3) + static_cast<double>(norm_of_type(b, 3)));
        return inverse_norm * (kappa * rel * r0 + rounding);
    }

    template <typename T>
    struct CountingMatrix : Matrix<T>
    {
        mutable int applications = 0;
        void        Apply(const Vector<T>& in, Vector<T>* out) const override
        {
            ++applications;
            Matrix<T>::Apply(in, out);
        }
    };

    template <typename P>
    class solvers : public TypedBackendTest<P>
    {
    protected:
        using T = typename P::value_type;

        static Backend backend()
        {
            return P::backend;
        }

        std::unique_ptr<Matrix<T>> make(const Csr<T>& ref) const
        {
            return make_local_matrix(P::backend, ref);
        }
    };
}

TYPED_TEST_SUITE(solvers, WithBackends<RealTypes>, TypedName);

TYPED_TEST(solvers, cg_and_fcg_iterates_minimise_the_energy_norm_of_the_error_over_the_krylov_space)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x0  = start<T>(8);
    auto         A   = this->make(ref);

    for(const Method<T>& m : {method<CG<T>>("CG"), method<FCG<T>>("FCG")})
    {
        for(bool precond : {false, true})
        {
            for(int k = 1; k <= 4; ++k)
            {
                SCOPED_TRACE(trace(m, precond, std::to_string(k) + " iterations"));
                Jacobi<T> jacobi;
                auto      solver = m.make();
                solver->Init(0.0, 0.0, 1e8, k);
                set_up(*solver, m, *A, precond ? &jacobi : nullptr);

                const Outcome<T> out = solve(*solver, *A, b, x0);
                expect_near(out.x,
                            galerkin_iterate(D, b, x0, k, preconditioner(D, precond)),
                            loose_tol<T>(1e-10));
                EXPECT_EQ(out.iterations, k);
                EXPECT_EQ(out.status, 4);
            }
        }
    }
}

// Preconditioned CR minimises the M^-1 norm of the residual
TYPED_TEST(solvers, cr_iterates_minimise_the_residual_over_the_krylov_space)
{
    using T             = typename TypeParam::value_type;
    const Csr<T>    ref = spd<T>(8);
    const Vec<T>    D   = dense(ref);
    const Vec<T>    b   = rhs<T>(8);
    const Vec<T>    x0  = start<T>(8);
    auto            A   = this->make(ref);
    const Method<T> m   = method<CR<T>>("CR");

    for(bool precond : {false, true})
    {
        for(int k = 1; k <= 4; ++k)
        {
            SCOPED_TRACE(trace(m, precond, std::to_string(k) + " iterations"));
            Jacobi<T> jacobi;
            auto      solver = m.make();
            solver->Init(0.0, 0.0, 1e8, k);
            set_up(*solver, m, *A, precond ? &jacobi : nullptr);

            const Outcome<T> out = solve(*solver, *A, b, x0);
            expect_near(
                out.x,
                min_residual_iterate(
                    D, b, x0, k, preconditioner(D, precond), root_of_preconditioner(D, precond)),
                loose_tol<T>(1e-10));
            EXPECT_EQ(out.iterations, k);
            EXPECT_EQ(out.status, 4);
        }
    }
}

// GMRES is left and FGMRES right preconditioned. With a fixed preconditioner both search
// the same space, but GMRES minimises the preconditioned residual.
TYPED_TEST(solvers, gmres_and_fgmres_iterates_minimise_the_residual_over_the_krylov_space)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x0  = start<T>(8);
    auto         A   = this->make(ref);
    ASSERT_TRUE(varying_diagonal(D));

    for(int basis : {30, 2})
    {
        for(const Method<T>& m :
            {with_basis<GMRES<T>>("GMRES", basis), with_basis<FGMRES<T>>("FGMRES", basis)})
        {
            const bool flexible = m.name[0] == 'F';
            for(bool precond : {false, true})
            {
                for(int k = 1; k <= 5; ++k)
                {
                    SCOPED_TRACE(trace(m, precond, std::to_string(k) + " iterations"));
                    Jacobi<T> jacobi;
                    auto      solver = m.make();
                    solver->Init(0.0, 0.0, 1e8, k);
                    set_up(*solver, m, *A, precond ? &jacobi : nullptr);

                    const Op<T> M     = preconditioner(D, precond);
                    const Op<T> W     = flexible ? Op<T>(identity<T>) : M;
                    auto        cycle = [&](const Vec<T>& x, int steps) {
                        return min_residual_iterate(D, b, x, steps, M, W);
                    };
                    const Outcome<T> out = solve(*solver, *A, b, x0);
                    expect_near(out.x, restarted<T>(cycle, x0, k, basis), loose_tol<T>(1e-10));
                    EXPECT_EQ(out.iterations, k);
                    EXPECT_EQ(out.status, 4);
                }
            }
        }
    }
}

// c I + S for the cyclic shift S e_j = e_(j+1 mod n). With c = 0 and b = e_0 the residual
// is orthogonal to A times the Krylov space until it is the whole space, so the iterates
// stay zero until iteration n. With c = 1/2 the subdiagonal of the Hessenberg matrix
// dominates its diagonal.
TYPED_TEST(solvers, gmres_and_fgmres_iterates_on_a_shifted_cyclic_permutation)
{
    using T     = typename TypeParam::value_type;
    const int n = 6;
    Vec<T>    b(n, 0);
    b[0] = 1;

    for(double c : {0.0, 0.5})
    {
        Csr<T> ref(n);
        for(int i = 0; i < n; ++i)
        {
            std::map<int, T> row;
            row[(i + n - 1) % n] = 1;
            if(c != 0.0)
            {
                row[i] = static_cast<T>(c);
            }
            for(const auto& e : row)
            {
                ref.add(e.first, e.second);
            }
            ref.end_row();
        }
        const Vec<T> D = dense(ref);
        auto         A = this->make(ref);

        for(const Method<T>& m :
            {with_basis<GMRES<T>>("GMRES", 30), with_basis<FGMRES<T>>("FGMRES", 30)})
        {
            for(int k = 1; k <= n; ++k)
            {
                SCOPED_TRACE(
                    trace(m,
                          false,
                          "c = " + std::to_string(c) + ", " + std::to_string(k) + " iterations"));
                auto solver = m.make();
                solver->Init(0.0, 0.0, 1e8, k);
                set_up(*solver, m, *A, nullptr);

                const Outcome<T> out = solve(*solver, *A, b, Vec<T>(n, 0));
                const Vec<T>     expected
                    = min_residual_iterate(D, b, Vec<T>(n, 0), k, identity<T>, identity<T>);
                expect_near(out.x, expected, tol<T>());
                if(c == 0.0)
                {
                    expect_near(
                        expected, k < n ? Vec<T>(n, 0) : dense_solve(D, b), scaled_tol<T>(1e-14));
                }
                EXPECT_EQ(out.iterations, k);
            }
        }
    }
}

// BiCGStab(1) is BiCGStab, with one BiCGStab iteration per cycle. BiCGStab is right
// and BiCGStab(l) left preconditioned, so BiCGStab(1) with Jacobi M is BiCGStab on
// M^-1 A x = M^-1 b.
TYPED_TEST(solvers, bicgstab_iterates_follow_the_bicgstab_recurrence)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x0  = start<T>(8);
    auto         A   = this->make(ref);
    ASSERT_TRUE(varying_diagonal(D));

    for(const Method<T>& m : {method<BiCGStab<T>>("BiCGStab"), bicgstabl<T>(1)})
    {
        for(bool precond : {false, true})
        {
            const Op<T> M    = preconditioner(D, precond);
            const bool  left = precond && is_bicgstabl(m);
            for(int k = 1; k <= 4; ++k)
            {
                SCOPED_TRACE(trace(m, precond, std::to_string(k) + " iterations"));
                Jacobi<T> jacobi;
                auto      solver = m.make();
                solver->Init(0.0, 0.0, 1e8, k);
                set_up(*solver, m, *A, precond ? &jacobi : nullptr);

                const Outcome<T> out = solve(*solver, *A, b, x0);
                expect_near(
                    out.x,
                    left ? bicgstab_iterate(preconditioned_matrix(D, M), M(b), x0, k, identity<T>)
                         : bicgstab_iterate(D, b, x0, k, M),
                    loose_tol<T>(1e-10));
                EXPECT_EQ(out.iterations, k);
                EXPECT_EQ(out.status, 4);
            }
        }
    }
}

TYPED_TEST(solvers, qmrcgstab_iterates_follow_the_qmrcgstab_recurrence)
{
    using T             = typename TypeParam::value_type;
    const Csr<T>    ref = nonsymmetric<T>(8);
    const Vec<T>    D   = dense(ref);
    const Vec<T>    b   = rhs<T>(8);
    const Vec<T>    x0  = start<T>(8);
    auto            A   = this->make(ref);
    const Method<T> m   = method<QMRCGStab<T>>("QMRCGStab");
    ASSERT_TRUE(varying_diagonal(D));

    std::vector<int> iterations;
    for(bool precond : {false, true})
    {
        for(int k = 1; k <= 4; ++k)
        {
            SCOPED_TRACE(trace(m, precond, std::to_string(k) + " iterations"));
            Jacobi<T> jacobi;
            auto      solver = m.make();
            solver->Init(0.0, 0.0, 1e8, k);
            set_up(*solver, m, *A, precond ? &jacobi : nullptr);

            const Outcome<T> out = solve(*solver, *A, b, x0);
            expect_near(out.x,
                        qmrcgstab_iterate(D, b, x0, k, preconditioner(D, precond)),
                        loose_tol<T>(1e-10));
            EXPECT_EQ(out.status, 4);
            iterations.push_back(out.iterations);
        }
    }

    EXPECT_EQ(iterations, std::vector<int>({1, 2, 3, 4, 1, 2, 3, 4}));
}

TYPED_TEST(solvers, qmrcgstab_starts_every_solve_afresh)
{
    using T             = typename TypeParam::value_type;
    const Csr<T>    ref = nonsymmetric<T>(8);
    const Vec<T>    D   = dense(ref);
    const Vec<T>    b   = rhs<T>(8);
    const Vec<T>    x0  = start<T>(8);
    auto            A   = this->make(ref);
    const Method<T> m   = method<QMRCGStab<T>>("QMRCGStab");

    auto solver = m.make();
    solver->Init(0.0, 0.0, 1e8, 3);
    set_up(*solver, m, *A, nullptr);

    // The bug moves the iterates by up to 1.3e-5, below scaled_tol<float>(1e-10), and
    // float rounds these 3 iterations by less than 1e-6
    const double tolerance = std::is_same_v<T, float> ? 1e-6 : 1e-10;
    const Vec<T> expected  = qmrcgstab_iterate(D, b, x0, 3, identity<T>);
    expect_near(solve(*solver, *A, b, x0).x, expected, tolerance);
    expect_near(solve(*solver, *A, b, x0).x, expected, tolerance);
}

// Exact convergence in the first half step makes the denominators of the second half
// step zero
TYPED_TEST(solvers, qmrcgstab_solves_a_system_that_its_first_half_step_solves)
{
    using T               = typename TypeParam::value_type;
    const Csr<T>      ref = diagonal(Vec<T>(8, 2));
    const Vec<T>      b   = rhs<T>(8);
    CountingMatrix<T> A;
    A.CloneFrom(*this->make(ref));
    const Method<T> m = method<QMRCGStab<T>>("QMRCGStab");

    auto solver = m.make();
    solver->Init(0.0, 1e-10, 1e8, 10);
    set_up(*solver, m, A, nullptr);
    A.applications       = 0;
    const Outcome<T> out = quietly([&] { return solve(*solver, A, b, Vec<T>(8, 0)); });
    expect_near(out.x, scaled(0.5, b), scaled_tol<T>(1e-14));
    EXPECT_EQ(out.iterations, 1);
    EXPECT_EQ(out.status, 1);
    EXPECT_EQ(out.residual, 0);
    EXPECT_EQ(A.applications, 3); // Initial Ax, Ap and final Ax; no A times the zero residual.
}

// The orthogonal and bidiagonal similarity transformations keep the matrices exact
TYPED_TEST(solvers, krylov_methods_converge_in_as_many_iterations_as_there_are_distinct_eigenvalues)
{
    using T                           = typename TypeParam::value_type;
    const std::vector<Vec<T>> spectra = {{2, 2, 2, 2, 2, 2, 2, 2},
                                         {1, 1, 1, 1, 3, 3, 3, 3},
                                         {1, 1, 2, 2, 2, 4, 4, 4},
                                         {1, 2, 3, 5, 1, 2, 3, 5}};

    for(bool symmetric : {true, false})
    {
        const std::vector<Method<T>> methods
            = symmetric ? spd_methods<T>()
                        : std::vector<Method<T>>{with_basis<GMRES<T>>("GMRES", 30),
                                                 with_basis<FGMRES<T>>("FGMRES", 30),
                                                 method<BiCGStab<T>>("BiCGStab")};
        for(const Method<T>& m : methods)
        {
            for(size_t k = 1; k <= spectra.size(); ++k)
            {
                SCOPED_TRACE(trace(m, false, std::to_string(k) + " distinct eigenvalues"));
                const Csr<T> ref = symmetric ? symmetric_with_eigenvalues(spectra[k - 1])
                                             : nonsymmetric_with_eigenvalues(spectra[k - 1]);
                const Vec<T> b   = symmetric ? rhs<T>(8) : generic_rhs<T>(8);
                auto         A   = this->make(ref);

                auto solver = m.make();
                solver->Init(0.0, solver_tol<T>(1e-10), 1e8, 50);
                set_up(*solver, m, *A, nullptr);

                // BiCGStab reports the breakdown of 2 I in its first half step
                const Outcome<T> out = quietly([&] { return solve(*solver, *A, b, Vec<T>(8, 0)); });
                EXPECT_EQ(out.iterations, static_cast<int>(k));
                EXPECT_TRUE(out.status == 1 || out.status == 2) << "status " << out.status;
                expect_near(out.x,
                            dense_solve(dense(ref), b),
                            solution_tol(dense(ref), b, Vec<T>(8, 0), solver_tol<T>(1e-10)));
            }
        }
    }
}

// On an operator with k distinct eigenvalues, BiCGStab(l) with l >= k and IDR(s) with
// s >= k solve within their first cycle, and with l < k or s < k they do not. The
// BiCG part of BiCGStab(l) is BiCG, which ends after k steps. The first cycle of IDR(s)
// makes the residual in r0 + A M^-1 K_j(A M^-1, r0) orthogonal to j shadow vectors,
// which at j = k leaves only r = 0. BiCGStab(l) counts completed cycles, so a solution
// in its BiCG part takes 0 iterations; IDR counts its first cycle. With Jacobi the
// operator D C has the diagonal k D, so that M^-1 D C = C / k (BiCGStab(l) is left
// preconditioned) and D C M^-1 = D (C / k) D^-1 (IDR is right preconditioned).
TYPED_TEST(solvers,
           bicgstabl_and_idr_solve_in_their_first_cycle_when_their_order_covers_the_spectrum)
{
    using T     = typename TypeParam::value_type;
    const int n = 8;
    // b and D^-1 b have a component in every eigenspace of C, and D C has 8 distinct
    // eigenvalues
    Vec<T> b(n);
    for(int i = 0; i < n; ++i)
    {
        b[i] = static_cast<T>((i + 1) * (i + 1));
    }

    for(int k = 1; k <= 4; ++k)
    {
        for(bool precond : {false, true})
        {
            Vec<T> D = with_distinct_eigenvalues<T>(k);
            if(precond)
            {
                for(int i = 0; i < n; ++i)
                {
                    for(int j = 0; j < n; ++j)
                    {
                        D[i * n + j] *= static_cast<T>(i + 1);
                    }
                }
                ASSERT_TRUE(varying_diagonal(D));
            }
            auto A = this->make(from_dense(n, n, D));

            for(int order : {1, 2, 4})
            {
                for(const auto& [m, first_cycle] :
                    {std::make_pair(bicgstabl<T>(order), 0), std::make_pair(idr<T>(order), 1)})
                {
                    SCOPED_TRACE(trace(m, precond, std::to_string(k) + " distinct eigenvalues"));
                    Jacobi<T> jacobi;
                    auto      solver = m.make();
                    solver->Init(0.0, solver_tol<T>(1e-10), 1e8, 100);
                    set_up(*solver, m, *A, precond ? &jacobi : nullptr);

                    const Outcome<T> out = solve(*solver, *A, b, Vec<T>(n, 0));
                    EXPECT_TRUE(out.status == 1 || out.status == 2) << "status " << out.status;
                    expect_near(out.x,
                                dense_solve(D, b),
                                solution_tol(D, b, Vec<T>(n, 0), solver_tol<T>(1e-10), 2, precond));
                    if(order >= k)
                    {
                        EXPECT_EQ(out.iterations, first_cycle);
                    }
                    else
                    {
                        EXPECT_GT(out.iterations, first_cycle);
                    }
                }
            }
        }
    }
}

// The preconditioned system is the identity, so the first half step solves it exactly
TYPED_TEST(solvers, bicgstab_solves_a_system_that_its_preconditioned_first_half_step_solves)
{
    using T             = typename TypeParam::value_type;
    const Vec<T>    d   = {2, 4, 8, 16, 2, 4, 8, 16};
    const Csr<T>    ref = diagonal(d);
    const Vec<T>    b   = rhs<T>(8);
    auto            A   = this->make(ref);
    const Method<T> m   = method<BiCGStab<T>>("BiCGStab");

    Vec<T> solution(8);
    for(int i = 0; i < 8; ++i)
    {
        solution[i] = b[i] / d[i];
    }

    {
        SCOPED_TRACE("without preconditioner, on 2 I");
        auto I2     = this->make(diagonal(Vec<T>(8, 2)));
        auto solver = m.make();
        solver->Init(0.0, 1e-10, 1e8, 10);
        set_up(*solver, m, *I2, nullptr);
        testing::internal::CaptureStdout();
        const Outcome<T> out = solve(*solver, *I2, b, Vec<T>(8, 0));
        EXPECT_NE(testing::internal::GetCapturedStdout().find("only in p-direction"),
                  std::string::npos);
        EXPECT_EQ(out.iterations, 1);
        expect_near(out.x, scaled(0.5, b), scaled_tol<T>(1e-14));
    }

    Jacobi<T> jacobi;
    auto      solver = m.make();
    solver->Init(0.0, 1e-10, 1e8, 10);
    set_up(*solver, m, *A, &jacobi);
    testing::internal::CaptureStdout();
    const Outcome<T> out = solve(*solver, *A, b, Vec<T>(8, 0));
    EXPECT_NE(testing::internal::GetCapturedStdout().find("only in p-direction"),
              std::string::npos);
    EXPECT_EQ(out.iterations, 1);
    expect_near(out.x, solution, scaled_tol<T>(1e-14));
}

namespace
{
    template <typename T>
    Outcome<T> converge(Backend backend, const Problem<T>& p, bool precond, int norm_type, int n)
    {
        auto      A = make_local_matrix(backend, p.A);
        Jacobi<T> jacobi;
        auto      solver = p.method.make();
        solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
        solver->SetResidualNorm(norm_type);
        set_up(*solver, p.method, *A, precond ? &jacobi : nullptr);
        return solve(*solver, *A, rhs<T>(n), start<T>(n));
    }

    template <typename T>
    double converged_tol(const Problem<T>& p, bool precond, int norm_type, int n)
    {
        return solution_tol(
            dense(p.A), rhs<T>(n), start<T>(n), solver_tol<T>(1e-12), norm_type, precond);
    }
}

TYPED_TEST(solvers, every_solver_reaches_the_solution_with_each_residual_norm)
{
    using T     = typename TypeParam::value_type;
    const int n = 16;

    for(const Problem<T>& p : problems<T>(n))
    {
        const Vec<T> x       = dense_solve(dense(p.A), rhs<T>(n));
        const bool   l2_only = p.method.name.find("GMRES") != std::string::npos;
        for(bool precond : {false, true})
        {
            if(p.method.needs_preconditioner && !precond)
            {
                continue;
            }
            for(int norm_type : {1, 2, 3})
            {
                if(l2_only && norm_type != 2)
                {
                    continue;
                }
                SCOPED_TRACE(trace(p.method, precond, "norm " + std::to_string(norm_type)));
                const Outcome<T> out = converge(this->backend(), p, precond, norm_type, n);
                EXPECT_TRUE(out.status == 1 || out.status == 2) << "status " << out.status;
                expect_near(out.x, x, converged_tol(p, precond, norm_type, n));
            }
        }
    }
}

namespace
{
    // The GMRES residuals decrease strictly, so that a tolerance between two of them
    // stops at a known iteration
    template <typename T>
    struct GmresSequence
    {
        Vec<T>              D;
        Vec<T>              b;
        std::vector<Vec<T>> x;
        Vec<T>              res;
    };

    template <typename T>
    GmresSequence<T> gmres_sequence(const Csr<T>& ref, int k)
    {
        GmresSequence<T> s{dense(ref), rhs<T>(ref.n), {}, {}};
        for(int j = 0; j <= k; ++j)
        {
            s.x.push_back(j == 0 ? Vec<T>(ref.n, 0)
                                 : min_residual_iterate(
                                       s.D, s.b, Vec<T>(ref.n, 0), j, identity<T>, identity<T>));
            s.res.push_back(norm(residual(s.D, s.b, s.x.back())));
        }
        return s;
    }
}

TYPED_TEST(solvers, each_tolerance_stops_at_the_first_iteration_that_meets_it)
{
    using T                    = typename TypeParam::value_type;
    const Csr<T>           ref = nonsymmetric<T>(8);
    const GmresSequence<T> s   = gmres_sequence(ref, 5);
    for(int j = 1; j <= 5; ++j)
    {
        ASSERT_LT(s.res[j], 0.9 * s.res[j - 1]);
    }
    auto            A = this->make(ref);
    const Method<T> m = with_basis<GMRES<T>>("GMRES", 30);

    struct Rule
    {
        std::string name;
        double      abs, rel;
        int         max_iter, status;
        std::string report;
    };
    const double between = std::sqrt(s.res[2] * s.res[3]);
    for(const Rule& rule : {Rule{"absolute", between, 0.0, 100, 1, "ABSOLUTE criteria"},
                            Rule{"relative", 0.0, between / s.res[0], 100, 2, "RELATIVE criteria"},
                            Rule{"maximum iterations", 0.0, 0.0, 3, 4, "MAX ITER criteria"}})
    {
        SCOPED_TRACE(rule.name);
        auto solver = m.make();
        solver->InitTol(rule.abs, rule.rel, 1e8);
        solver->InitMaxIter(rule.max_iter);
        set_up(*solver, m, *A, nullptr);
        solver->Verbose(1);

        testing::internal::CaptureStdout();
        const Outcome<T> out = solve(*solver, *A, s.b, Vec<T>(8, 0));
        EXPECT_NE(testing::internal::GetCapturedStdout().find(rule.report), std::string::npos);
        EXPECT_EQ(out.iterations, 3);
        EXPECT_EQ(out.status, rule.status);
        EXPECT_NEAR(out.residual, s.res[3], loose_tol<T>(1e-10) * s.res[3]);
        expect_near(out.x, s.x[3], loose_tol<T>(1e-10));
    }
}

TYPED_TEST(solvers, divergence_tolerance_stops_a_diverging_iteration)
{
    using T            = typename TypeParam::value_type;
    const Csr<T> ref   = spd<T>(8);
    const Vec<T> D     = dense(ref);
    const Vec<T> b     = rhs<T>(8);
    const double omega = 3.0;
    const Op<T>  M     = preconditioner(D, true);
    const T      r0    = norm(b);

    int    first = -1;
    double below = 0.0;
    for(int j = 1; j < 100 && first < 0; ++j)
    {
        const double ratio
            = norm(residual(D, b, richardson_iterate(D, b, Vec<T>(8, 0), j, M, omega))) / r0;
        if(ratio >= 100.0)
        {
            first = j;
        }
        else
        {
            below = std::max(below, ratio);
        }
    }
    ASSERT_GT(first, 0);
    const double ratio_first
        = norm(residual(D, b, richardson_iterate(D, b, Vec<T>(8, 0), first, M, omega))) / r0;

    auto          A = this->make(ref);
    Jacobi<T>     jacobi;
    FixedPoint<T> solver;
    solver.SetRelaxation(omega);
    solver.Init(0.0, 0.0, std::sqrt(below * ratio_first), 1000);
    set_up(solver, fixed_point<T>(), *A, &jacobi);
    solver.Verbose(1);

    testing::internal::CaptureStdout();
    const Outcome<T> out = solve(solver, *A, b, Vec<T>(8, 0));
    EXPECT_NE(testing::internal::GetCapturedStdout().find("DIVERGENCE criteria"),
              std::string::npos);
    EXPECT_EQ(out.iterations, first);
    EXPECT_EQ(out.status, 3);
    expect_near(
        out.x, richardson_iterate(D, b, Vec<T>(8, 0), first, M, omega), loose_tol<T>(1e-10));
}

// The relative tolerance is met after the first iteration
TYPED_TEST(solvers, minimum_iteration_count_delays_convergence)
{
    using T                    = typename TypeParam::value_type;
    const Csr<T>           ref = nonsymmetric<T>(8);
    const GmresSequence<T> s   = gmres_sequence(ref, 4);
    const double           rel = 0.99 * s.res[1] / s.res[0];
    auto                   A   = this->make(ref);

    struct Case
    {
        Method<T> method;
        Vec<T>    x;
    };
    auto restarted_gmres = [&](int basis) {
        return restarted<T>(
            [&](const Vec<T>& x, int steps) {
                return min_residual_iterate(s.D, s.b, x, steps, identity<T>, identity<T>);
            },
            Vec<T>(8, 0),
            4,
            basis);
    };

    {
        const Method<T> m = with_basis<GMRES<T>>("GMRES", 30);
        SCOPED_TRACE(m.name);
        auto solver = m.make();
        solver->Init(0.0, rel, 1e8, 4, 100);
        set_up(*solver, m, *A, nullptr);
        const Outcome<T> out = solve(*solver, *A, s.b, Vec<T>(8, 0));
        EXPECT_EQ(out.iterations, 4);
        EXPECT_EQ(out.status, 2);
        expect_near(out.x, s.x[4], loose_tol<T>(1e-10));
    }
    {
        const Method<T> m = method<CG<T>>("CG");
        SCOPED_TRACE("CG");
        const Csr<T> sym    = spd<T>(8);
        auto         S      = this->make(sym);
        auto         solver = m.make();
        solver->Init(0.0, 0.999, 1e8, 100);
        solver->InitMinIter(4);
        set_up(*solver, m, *S, nullptr);
        const Outcome<T> out = solve(*solver, *S, s.b, Vec<T>(8, 0));
        EXPECT_EQ(out.iterations, 4);
        expect_near(out.x,
                    galerkin_iterate(dense(sym), s.b, Vec<T>(8, 0), 4, identity<T>),
                    loose_tol<T>(1e-10));
    }

    for(const Case& c : {Case{with_basis<GMRES<T>>("GMRES", 2), restarted_gmres(2)},
                         Case{with_basis<FGMRES<T>>("FGMRES", 2), restarted_gmres(2)},
                         Case{bicgstabl<T>(2), Vec<T>()}})
    {
        SCOPED_TRACE(c.method.name);
        auto solver = c.method.make();
        solver->Init(0.0, rel, 1e8, 4, 100);
        set_up(*solver, c.method, *A, nullptr);
        const Outcome<T> out = solve(*solver, *A, s.b, Vec<T>(8, 0));
        EXPECT_EQ(out.iterations, 4);
        if(!c.x.empty())
        {
            expect_near(out.x, c.x, loose_tol<T>(1e-10));
        }
    }
}

// The first step solves 2 I x = (1, 1, 1, 1) exactly, so below the minimum iteration
// count the next step would divide by zero: GMRES and FGMRES in normalizing the next
// Arnoldi vector or the restart residual, BiCGStab(1) in its Gram-Schmidt step,
// BiCGStab(2) in a rho == 0 breakdown of its next BiCG step, IDR(1) in an omega == NaN
// breakdown of its dimension reduction and IDR(2) in an M(k,k) == 0 breakdown of its
// next inner step
TYPED_TEST(solvers, an_exact_step_below_the_minimum_iteration_count_stops_the_solve)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>(4, 2)));

    for(const Method<T>& m : {method<CG<T>>("CG"),
                              method<FCG<T>>("FCG"),
                              with_basis<GMRES<T>>("GMRES", 1),
                              with_basis<GMRES<T>>("GMRES", 2),
                              with_basis<FGMRES<T>>("FGMRES", 1),
                              with_basis<FGMRES<T>>("FGMRES", 2),
                              bicgstabl<T>(1),
                              bicgstabl<T>(2),
                              idr<T>(1),
                              idr<T>(2)})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(trace(m, precond));
            Jacobi<T> jacobi;
            auto      solver = m.make();
            solver->Init(0.0, 0.0, 1e8, 3, 10);
            set_up(*solver, m, *A, precond ? &jacobi : nullptr);

            Outcome<T>        out;
            const std::string log
                = logged([&] { out = solve(*solver, *A, Vec<T>(4, 1), Vec<T>(4, 0)); });
            EXPECT_EQ(log.find("rho == 0"), std::string::npos) << log;
            EXPECT_EQ(log.find("break down"), std::string::npos) << log;
            EXPECT_EQ(out.x, Vec<T>(4, 0.5));
            // BiCGStab(l) counts completed cycles
            EXPECT_EQ(out.iterations, is_bicgstabl(m) ? 0 : 1);
            // Below the minimum iteration count the residual checks reach no tolerance,
            // so the exact solution stops with status 0
            EXPECT_EQ(out.status, 0);
            EXPECT_EQ(out.residual, 0);
        }
    }
}

// Far past convergence, below the minimum iteration count or with zero tolerances, the
// residuals shrink until sigma_j = (r_j+1, r_j+1) in the Gram-Schmidt step underflows, or
// until (r_0, r_l) does, so that omega = 0 breaks the next cycle down. Which one a case
// reaches depends on rounding. The residual is measured in the 1-norm: the squares in the
// euclidean norm of r_0 underflow as early and stop such small solves as an exact step.
TYPED_TEST(solvers, bicgstabl_stops_when_its_residuals_underflow_far_past_convergence)
{
    using T = typename TypeParam::value_type;
    struct System
    {
        std::string name;
        Csr<T>      A;
    };
    struct Stop
    {
        std::string name;
        double      rel;
        int         min_iter;
    };
    for(const System& s : {System{"nonsymmetric 8", nonsymmetric<T>(8)},
                           System{"nonsymmetric 16", nonsymmetric<T>(16)},
                           System{"spd 16", spd<T>(16)}})
    {
        const Vec<T> b  = rhs<T>(s.A.n);
        const Vec<T> x0 = start<T>(s.A.n);
        auto         A  = this->make(s.A);
        for(const Stop& stop : {Stop{"minimum iteration count", solver_tol<T>(1e-12), 1000},
                                Stop{"zero tolerances", 0.0, 0}})
        {
            for(int l : {1, 2, 4})
            {
                const Method<T> m = bicgstabl<T>(l);
                for(bool precond : {false, true})
                {
                    SCOPED_TRACE(trace(m, precond, s.name + ", " + stop.name));
                    Jacobi<T> jacobi;
                    auto      solver = m.make();
                    solver->Init(0.0, stop.rel, 1e8, stop.min_iter, 1000);
                    solver->SetResidualNorm(1);
                    set_up(*solver, m, *A, precond ? &jacobi : nullptr);

                    const Outcome<T> out = quietly([&] { return solve(*solver, *A, b, x0); });
                    // Neither the minimum iteration count nor zero tolerances let the
                    // residual checks reach a tolerance
                    EXPECT_EQ(out.status, 0);
                    EXPECT_LT(out.iterations, 1000);
                    EXPECT_TRUE(std::isfinite(out.residual)) << out.residual;
                    expect_near(out.x,
                                dense_solve(dense(s.A), b),
                                solution_tol(dense(s.A), b, x0, solver_tol<T>(1e-12), 1, precond));
                }
            }
        }
    }
}

TYPED_TEST(solvers, current_residual_is_measured_in_the_chosen_norm)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x0  = start<T>(8);
    const Vec<T> r   = residual(D, b, galerkin_iterate(D, b, x0, 3, identity<T>));
    auto         A   = this->make(ref);

    const auto largest
        = std::max_element(r.begin(), r.end(), [](T a, T c) { return std::abs(a) < std::abs(c); });
    const int64_t index = largest - r.begin();
    for(size_t i = 0; i < r.size(); ++i)
    {
        ASSERT_TRUE(static_cast<int64_t>(i) == index || std::abs(r[i]) < 0.99 * std::abs(*largest));
    }

    for(int type : {1, 2})
    {
        SCOPED_TRACE("norm " + std::to_string(type));
        CG<T> solver;
        solver.Init(0.0, 0.0, 1e8, 3);
        solver.SetResidualNorm(type);
        set_up(solver, method<CG<T>>("CG"), *A, nullptr);

        const Outcome<T> out = solve(solver, *A, b, x0);
        EXPECT_NEAR(
            out.residual, norm_of_type(r, type), loose_tol<T>(1e-10) * norm_of_type(r, type));
        testing::internal::CaptureStdout();
        EXPECT_EQ(solver.GetAmaxResidualIndex(), -1);
        EXPECT_NE(testing::internal::GetCapturedStdout().find("only available when using Linf"),
                  std::string::npos);
    }

    SCOPED_TRACE("norm 3");
    CG<T> solver;
    solver.Init(0.0, 0.0, 1e8, 3);
    solver.SetResidualNorm(3);
    set_up(solver, method<CG<T>>("CG"), *A, nullptr);
    const Outcome<T> out = solve(solver, *A, b, x0);
    EXPECT_NEAR(out.residual, norm_of_type(r, 3), loose_tol<T>(1e-10) * norm_of_type(r, 3));
    EXPECT_EQ(solver.GetAmaxResidualIndex(), index);

    // Reuse the solver with a different maximum and stop before the first step.
    const int64_t next = (index + 1) % 8;
    Vec<T>        small(8, 0);
    small[next] = -0.25;
    solver.InitTol(0.5, 0.0, 1e8);
    const Outcome<T> initial = solve(solver, *A, small, Vec<T>(8, 0));
    EXPECT_EQ(initial.iterations, 0);
    EXPECT_EQ(initial.status, 1);
    EXPECT_EQ(initial.residual, 0.25);
    EXPECT_EQ(solver.GetAmaxResidualIndex(), next);

    solver.SetResidualNorm(2);
    EXPECT_EQ(quietly([&] { return solver.GetAmaxResidualIndex(); }), -1);
}

TYPED_TEST(solvers, gmres_and_fgmres_switch_to_the_euclidean_norm)
{
    using T                    = typename TypeParam::value_type;
    const Csr<T>           ref = nonsymmetric<T>(8);
    const GmresSequence<T> s   = gmres_sequence(ref, 3);
    auto                   A   = this->make(ref);

    for(const Method<T>& m :
        {with_basis<GMRES<T>>("GMRES", 30), with_basis<FGMRES<T>>("FGMRES", 30)})
    {
        SCOPED_TRACE(m.name);
        auto solver = m.make();
        solver->Init(0.0, 0.0, 1e8, 3);
        solver->SetResidualNorm(3);
        testing::internal::CaptureStdout();
        set_up(*solver, m, *A, nullptr);
        EXPECT_NE(testing::internal::GetCapturedStdout().find("supports only L2 residual norm"),
                  std::string::npos);

        const Outcome<T> out = solve(*solver, *A, s.b, Vec<T>(8, 0));
        EXPECT_NEAR(out.residual, s.res[3], loose_tol<T>(1e-10) * s.res[3]);
    }
}

#ifdef SUPPORT_COMPLEX
namespace
{
    // nonsymmetric with an imaginary part on every entry, so that the residuals are complex
    template <typename T>
    Csr<T> complex_nonsymmetric(int n)
    {
        using R              = real_t<T>;
        const Csr<double> re = nonsymmetric<double>(n);
        Csr<T>            A(n);
        for(int i = 0; i < n; ++i)
        {
            for(auto k = re.row_offset[i]; k < re.row_offset[i + 1]; ++k)
            {
                const int j = re.col[k];
                A.add(j,
                      T(static_cast<R>(re.val[k]), static_cast<R>(0.5 * ((i + 2 * j) % 4) - 0.75)));
            }
            A.end_row();
        }
        return A;
    }

    template <typename T>
    Vec<T> complex_rhs(int n)
    {
        Vec<T> b(n);
        for(int i = 0; i < n; ++i)
        {
            b[i] = from_int<T>(i % 7 - 3);
        }
        return b;
    }

    // The solvers on complex systems. The real-only references above, such as dot and
    // norm_of_type, are not used: the checks compute the residual b - A x directly.
    template <typename P>
    class complex_solvers : public solvers<P>
    {
    };
}

TYPED_TEST_SUITE(complex_solvers, WithBackends<ComplexTypes>, TypedName);

// The L1 and Linf residual norms of a complex solve are the sum and the largest of the moduli
// |r_i|, which the solvers compute with Asum and Amax
TYPED_TEST(complex_solvers, current_residual_is_measured_in_the_chosen_norm)
{
    using T          = typename TypeParam::value_type;
    const int    n   = 12;
    const Csr<T> ref = complex_nonsymmetric<T>(n);
    const Vec<T> b   = complex_rhs<T>(n);
    auto         A   = this->make(ref);

    for(int type : {1, 3})
    {
        SCOPED_TRACE("norm " + std::to_string(type));
        BiCGStab<T> solver;
        solver.Init(0.0, 0.0, 1e8, 2);
        solver.SetResidualNorm(type);
        set_up(solver, method<BiCGStab<T>>("BiCGStab"), *A, nullptr);

        const Outcome<T> out = solve(solver, *A, b, Vec<T>(n, 0));
        EXPECT_EQ(out.iterations, 2);
        EXPECT_EQ(out.status, 4);

        std::vector<double> moduli(n);
        for(int i = 0; i < n; ++i)
        {
            std::complex<double> r(b[i]);
            for(auto k = ref.row_offset[i]; k < ref.row_offset[i + 1]; ++k)
            {
                r -= std::complex<double>(ref.val[k]) * std::complex<double>(out.x[ref.col[k]]);
            }
            moduli[i] = std::abs(r);
        }
        const auto    largest = std::max_element(moduli.begin(), moduli.end());
        const int64_t index   = largest - moduli.begin();
        const double  expected
            = type == 1 ? std::accumulate(moduli.begin(), moduli.end(), 0.0) : *largest;
        // The solver updates its residual by a recurrence, which drifts from b - A x by a few
        // roundings in T of |A| |x|: about 1e-15 of the residual in double, 4e-6 in float
        EXPECT_NEAR(out.residual, expected, scaled_tol<T>(1e-12) * expected);

        if(type == 3)
        {
            // The largest modulus is unique, so that rounding does not move its index
            ASSERT_IN_LOOP(std::count_if(moduli.begin(),
                                         moduli.end(),
                                         [&](double m) { return m >= 0.99 * *largest; })
                           == 1);
            EXPECT_EQ(solver.GetAmaxResidualIndex(), index);
        }
    }
}

// QMRCGStab also uses the norm in its iteration, not only in the stopping test
TYPED_TEST(complex_solvers, converge_with_the_l1_and_linf_residual_norms)
{
    using T          = typename TypeParam::value_type;
    const int    n   = 12;
    const Csr<T> ref = complex_nonsymmetric<T>(n);
    const Vec<T> b   = complex_rhs<T>(n);
    const double rel = loose_tol<T>(1e-10);
    auto         A   = this->make(ref);

    for(const Method<T>& m : {method<BiCGStab<T>>("BiCGStab"), method<QMRCGStab<T>>("QMRCGStab")})
    {
        for(int type : {1, 3})
        {
            SCOPED_TRACE(m.name + ", norm " + std::to_string(type));
            auto solver = m.make();
            solver->Init(0.0, rel, 1e8, 100);
            solver->SetResidualNorm(type);
            set_up(*solver, m, *A, nullptr);

            const Outcome<T> out = solve(*solver, *A, b, Vec<T>(n, 0));
            EXPECT_EQ(out.status, 2);
            // In both norms |b - A x|_i <= rel |b|_1 = 28.5 rel, up to the drift of the
            // updated residual
            expect_all_near(ref.apply(out.x), b, 100 * rel);
        }
    }
}
#endif

TYPED_TEST(solvers, residual_history_file_holds_the_residuals_of_the_last_solve)
{
    using T                    = typename TypeParam::value_type;
    const Csr<T>           ref = nonsymmetric<T>(8);
    const GmresSequence<T> s   = gmres_sequence(ref, 3);
    auto                   A   = this->make(ref);
    const Method<T>        m   = with_basis<GMRES<T>>("GMRES", 30);
    const ScopedTempFile   file("txt");
    ASSERT_FALSE(file.path().empty());
    // The file holds 7 significant digits, and in float the residuals their rounding
    const double tolerance = std::max(1e-6, loose_tol<T>(1e-10));

    auto solver = m.make();
    solver->Init(0.0, 0.0, 1e8, 3);
    solver->RecordResidualHistory();
    set_up(*solver, m, *A, nullptr);
    solve(*solver, *A, s.b, Vec<T>(8, 0));
    testing::internal::CaptureStdout();
    solver->RecordHistory(file.path());
    EXPECT_NE(testing::internal::GetCapturedStdout().find("Writing residual history"),
              std::string::npos);

    const std::vector<double> written = read_residuals(file);
    ASSERT_GE(written.size(), 3u);
    for(size_t j = 0; j < 3; ++j)
    {
        EXPECT_NEAR(written[j], s.res[j], tolerance * s.res[j]) << "residual " << j;
    }

    solver->InitMaxIter(1);
    const Outcome<T> out = solve(*solver, *A, s.b, s.x[2]);
    EXPECT_EQ(out.iterations, 1);
    expect_near(out.x,
                min_residual_iterate(s.D, s.b, s.x[2], 1, identity<T>, identity<T>),
                loose_tol<T>(1e-10));
    quietly([&] { solver->RecordHistory(file.path()); });
    const std::vector<double> second = read_residuals(file);
    ASSERT_GE(second.size(), 1u);

    EXPECT_EQ(written.size(), 4u);
    EXPECT_NEAR(second[0], s.res[2], tolerance * s.res[2]);
    EXPECT_EQ(second.size(), 2u);

    // A solve with no iterations still records its initial residual.
    solver->InitMaxIter(0);
    const Outcome<T> initial = solve(*solver, *A, s.b, s.x[0]);
    EXPECT_EQ(initial.iterations, 0);
    quietly([&] { solver->RecordHistory(file.path()); });
    const std::vector<double> third = read_residuals(file);
    ASSERT_EQ(third.size(), 1u);
    EXPECT_NEAR(third[0], s.res[0], tolerance * s.res[0]);
}

TYPED_TEST(solvers, zero_iteration_limit_preserves_the_initial_guess)
{
    using T        = typename TypeParam::value_type;
    const int    n = 8;
    const Vec<T> x0(n, 1);

    for(const Problem<T>& p : problems<T>(n))
    {
        const Method<T>& m  = p.method;
        auto             A  = this->make(p.A);
        const Vec<T>     D  = dense(p.A);
        const Vec<T>     Ax = multiply(D, x0);
        // GMRES and BiCGStab(l) measure the left-preconditioned residual.
        const bool left = m.name.rfind("GMRES(", 0) == 0 || is_bicgstabl(m);
        for(bool precond : {false, true})
        {
            if(m.needs_preconditioner && !precond)
            {
                continue;
            }
            SCOPED_TRACE(trace(m, precond));
            Jacobi<T> jacobi;
            auto      solver = m.make();
            solver->Init(0.0, 1e-6, 1e8, 0);
            set_up(*solver, m, *A, precond ? &jacobi : nullptr);

            const Outcome<T> out      = solve(*solver, *A, Vec<T>(n, 0), x0);
            const double     expected = norm(preconditioner(D, precond && left)(Ax));
            EXPECT_EQ(out.x, x0);
            EXPECT_EQ(out.iterations, 0);
            EXPECT_EQ(out.status, 4);
            EXPECT_NEAR(out.residual, expected, scaled_tol<T>(1e-14) * expected);

            // Convergence at the initial guess takes precedence over the iteration limit.
            const Outcome<T> exact = solve(*solver, *A, Ax, x0);
            EXPECT_EQ(exact.status, 1);
            EXPECT_EQ(exact.residual, 0);
        }
    }
}

TYPED_TEST(solvers, cr_early_exit_does_not_advance_the_variable_preconditioner)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>(4, 1)));
    auto b  = make_local_vector(*A, Vec<T>(4, 1));

    for(bool exact : {false, true})
    {
        SCOPED_TRACE(exact ? "exact initial guess" : "zero iteration limit");
        Jacobi<T> jacobi;
        CG<T>     inner;
        inner.Verbose(0);
        inner.InitMaxIter(0);
        rocalution::VariablePreconditioner<Matrix<T>, Vector<T>, T> variable;
        Solver<T>*                                                  sequence[] = {&jacobi, &inner};
        variable.SetPreconditioner(2, sequence);

        CR<T> solver;
        solver.InitMaxIter(exact ? 5 : 0);
        set_up(solver, method<CR<T>>("CR"), *A, &variable);
        auto x = make_local_vector(*A, Vec<T>(4, exact ? 1 : 0));
        solver.Solve(*b, x.get());
        EXPECT_EQ(solver.GetIterationCount(), 0);
        EXPECT_EQ(solver.GetSolverStatus(), exact ? 1 : 4);

        // Jacobi must still be next. A zero-step CG would return zeros instead.
        variable.SolveZeroSol(*b, x.get());
        EXPECT_EQ(values_of(*x), Vec<T>(4, 1));
    }
}

TYPED_TEST(solvers, solvers_return_at_once_when_the_initial_guess_solves_the_system)
{
    using T     = typename TypeParam::value_type;
    const int n = 8;
    Vec<T>    exact(n);
    for(int i = 0; i < n; ++i)
    {
        exact[i] = static_cast<T>(i % 5 - 2);
    }

    for(const Problem<T>& p : problems<T>(n))
    {
        auto         A = this->make(p.A);
        const Vec<T> b = multiply(dense(p.A), exact);
        for(bool precond : {false, true})
        {
            if(p.method.needs_preconditioner && !precond)
            {
                continue;
            }
            for(bool zero : {true, false})
            {
                SCOPED_TRACE(trace(
                    p.method, precond, zero ? "zero right-hand side" : "exact initial guess"));
                Jacobi<T> jacobi;
                auto      solver = p.method.make();
                solver->Init(0.0, 1e-10, 1e8, 100);
                set_up(*solver, p.method, *A, precond ? &jacobi : nullptr);

                const Vec<T>     x0 = zero ? Vec<T>(n, 0) : exact;
                const Outcome<T> out
                    = quietly([&] { return solve(*solver, *A, zero ? Vec<T>(n, 0) : b, x0); });
                EXPECT_EQ(out.x, x0);
                EXPECT_EQ(out.iterations, 0);
                EXPECT_EQ(out.status, 1);
            }
        }
    }
}

TYPED_TEST(solvers, solvers_return_at_once_when_the_initial_residual_is_nan_or_within_the_tolerance)
{
    using T     = typename TypeParam::value_type;
    const int n = 8;
    Vec<T>    exact(n);
    for(int i = 0; i < n; ++i)
    {
        exact[i] = static_cast<T>(i % 5 - 2);
    }
    Vec<T> close = exact;
    close[3] += 1e-3;
    Vec<T> nan = exact;
    nan[3]     = std::numeric_limits<T>::quiet_NaN();

    for(const Problem<T>& p : problems<T>(n))
    {
        auto         A = this->make(p.A);
        const Vec<T> b = multiply(dense(p.A), exact);
        {
            SCOPED_TRACE(
                trace(p.method, p.method.needs_preconditioner, "NaN in the initial guess"));
            Jacobi<T> jacobi;
            auto      solver = p.method.make();
            solver->Init(0.0, 1e-10, 1e8, 100);
            set_up(*solver, p.method, *A, p.method.needs_preconditioner ? &jacobi : nullptr);

            testing::internal::CaptureStdout();
            const Outcome<T> out = solve(*solver, *A, b, nan);
            EXPECT_NE(testing::internal::GetCapturedStdout().find("Residual = nan"),
                      std::string::npos);
            EXPECT_EQ(out.iterations, 0);
            EXPECT_EQ(out.status, 0);
        }
        for(bool precond : {false, true})
        {
            if(p.method.needs_preconditioner && !precond)
            {
                continue;
            }
            SCOPED_TRACE(trace(p.method, precond, "within the tolerance"));
            Jacobi<T> jacobi;
            auto      solver = p.method.make();
            solver->Init(1.0, 1e-10, 1e8, 100);
            set_up(*solver, p.method, *A, precond ? &jacobi : nullptr);

            const Outcome<T> out = solve(*solver, *A, b, close);
            EXPECT_EQ(out.x, close);
            EXPECT_EQ(out.iterations, 0);
            EXPECT_EQ(out.status, 1);
        }
    }
}

TYPED_TEST(solvers, cg_stops_before_updating_the_solution_with_a_zero_denominator)
{
    using T = typename TypeParam::value_type;
    // Indefinite: (p, A p) = 0 in the first iteration
    const Csr<T> ref = diagonal<T>({1.0, -1.0});
    auto         A   = this->make(ref);
    CG<T>        solver;
    solver.Init(0.0, 1e-10, 1e8, 10);
    set_up(solver, method<CG<T>>("CG"), *A, nullptr);
    solver.Verbose(1);

    testing::internal::CaptureStdout();
    const Outcome<T>  out    = solve(solver, *A, {1.0, 1.0}, {0.0, 0.0});
    const std::string output = testing::internal::GetCapturedStdout();
    EXPECT_NE(output.find("CG breakdown"), std::string::npos);
    EXPECT_NE(output.find("NO criteria"), std::string::npos);
    EXPECT_EQ(out.x, Vec<T>(2, 0));
    EXPECT_EQ(out.iterations, 0);
    EXPECT_EQ(out.status, 0);
    EXPECT_NEAR(out.residual, std::sqrt(2.0), tol<T>());
}

// (A r, r) = 0 for a skew-symmetric A, exactly for integer vectors
TYPED_TEST(solvers, bicgstabl_stops_without_an_update_when_its_first_step_breaks_down)
{
    using T = typename TypeParam::value_type;
    Csr<T>    ref(4);
    const int col[]   = {1, 0, 3, 2};
    const T   value[] = {1.0, -1.0, 2.0, -2.0};
    for(int i = 0; i < 4; ++i)
    {
        ref.add(col[i], value[i]);
        ref.end_row();
    }
    auto A = this->make(ref);

    for(int l : {1, 2})
    {
        SCOPED_TRACE("l = " + std::to_string(l));
        const Method<T> m      = bicgstabl<T>(l);
        auto            solver = m.make();
        solver->Init(0.0, 1e-10, 1e8, 100);
        set_up(*solver, m, *A, nullptr);

        testing::internal::CaptureStdout();
        const Outcome<T> out = solve(*solver, *A, {1.0, 2.0, 3.0, 4.0}, Vec<T>(4, 0));
        EXPECT_NE(testing::internal::GetCapturedStdout().find("sigma == 0"), std::string::npos);
        EXPECT_EQ(out.x, Vec<T>(4, 0));
        EXPECT_EQ(out.iterations, 0);
        EXPECT_EQ(out.status, 0);
    }
}

namespace
{
    // A skew-symmetric matrix with stored zero diagonal entries, so that Jacobi inverts
    // them to one and is the identity
    template <typename T>
    Csr<T> skew_with_zero_diagonal()
    {
        Csr<T>    ref(4);
        const int col[]   = {1, 0, 3, 2};
        const T   value[] = {1.0, -1.0, 2.0, -2.0};
        for(int i = 0; i < 4; ++i)
        {
            ref.add(std::min(i, col[i]), i < col[i] ? T(0) : value[i]);
            ref.add(std::max(i, col[i]), i < col[i] ? value[i] : T(0));
            ref.end_row();
        }
        return ref;
    }

    template <typename T>
    Outcome<T> solve_reporting(Iterative<T>&      solver,
                               const Matrix<T>&   A,
                               const Vec<T>&      b,
                               const std::string& message)
    {
        testing::internal::CaptureStdout();
        const Outcome<T> out = solve(solver, A, b, Vec<T>(b.size(), 0));
        EXPECT_NE(testing::internal::GetCapturedStdout().find(message), std::string::npos)
            << "no \"" << message << "\"";
        return out;
    }
}

TYPED_TEST(solvers, a_search_direction_in_the_null_space_does_not_update_the_solution)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(from_dense(2, 2, Vec<T>{0, 1, 0, 1}));
    for(const Method<T>& m : {method<CR<T>>("CR"),
                              method<FCG<T>>("FCG"),
                              method<BiCGStab<T>>("BiCGStab"),
                              with_basis<GMRES<T>>("GMRES", 2),
                              with_basis<FGMRES<T>>("FGMRES", 2)})
    {
        SCOPED_TRACE(m.name);
        auto solver = m.make();
        solver->Init(0, 1e-6, 1e8, 5);
        set_up(*solver, m, *A, nullptr);

        const Outcome<T> out = solve_reporting(*solver, *A, {1, 0}, "breakdown");
        EXPECT_EQ(out.x, Vec<T>(2, 0));
        EXPECT_EQ(out.iterations, 0);
        EXPECT_EQ(out.status, 0);
        EXPECT_EQ(out.residual, 1);
    }
}

TYPED_TEST(solvers, a_zero_step_inner_cg_is_not_a_solution_or_a_search_direction)
{
    using T        = typename TypeParam::value_type;
    auto         A = this->make(diagonal(Vec<T>(2, 1)));
    const Vec<T> b = {1, 0};

    for(const Method<T>& m : {method<CG<T>>("CG"),
                              method<CR<T>>("CR"),
                              method<FCG<T>>("FCG"),
                              method<BiCGStab<T>>("BiCGStab"),
                              with_basis<GMRES<T>>("GMRES", 2),
                              with_basis<FGMRES<T>>("FGMRES", 2),
                              bicgstabl<T>(2)})
    {
        SCOPED_TRACE(m.name);
        CG<T> inner;
        inner.Verbose(0);
        inner.InitMaxIter(0);
        auto solver = m.make();
        solver->Init(0, 1e-6, 1e8, 5);
        set_up(*solver, m, *A, &inner);

        const Outcome<T> out = solve_reporting(*solver, *A, b, "breakdown");
        EXPECT_EQ(out.x, Vec<T>(2, 0));
        EXPECT_EQ(out.iterations, 0);
        EXPECT_EQ(out.status, 0);
        EXPECT_EQ(out.residual, 1);

        const Outcome<T> exact = solve(*solver, *A, b, b);
        EXPECT_EQ(exact.x, b);
        EXPECT_EQ(exact.status, 1);
        EXPECT_EQ(exact.residual, 0);
    }
}

TYPED_TEST(solvers, an_exact_cg_step_does_not_consume_the_next_preconditioner)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>(2, 1)));
    for(const Method<T>& m : {method<CG<T>>("CG"), method<FCG<T>>("FCG")})
    {
        SCOPED_TRACE(m.name);
        Jacobi<T> jacobi;
        CG<T>     inner;
        inner.Verbose(0);
        inner.InitMaxIter(0);
        rocalution::VariablePreconditioner<Matrix<T>, Vector<T>, T> variable;
        Solver<T>*                                                  sequence[] = {&jacobi, &inner};
        variable.SetPreconditioner(2, sequence);
        auto solver = m.make();
        solver->Init(0.5, 0, 1e8, 2, 5);
        set_up(*solver, m, *A, &variable);

        const Vec<T>     b   = {T(0.25), 0};
        const Outcome<T> out = solve(*solver, *A, b, Vec<T>(2, 0));
        EXPECT_EQ(out.x, b);
        EXPECT_EQ(out.iterations, 1);
        EXPECT_EQ(out.status, 0);

        // The second solve must start with the zero-step CG, not Jacobi again.
        const Outcome<T> next = solve_reporting(*solver, *A, b, "breakdown");
        EXPECT_EQ(next.x, Vec<T>(2, 0));
        EXPECT_EQ(next.iterations, 0);
    }
}

TYPED_TEST(solvers, a_variable_preconditioner_can_vanish_after_the_initial_residual)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>(2, 1)));
    for(const Method<T>& m : {method<CR<T>>("CR"), with_basis<GMRES<T>>("GMRES", 2)})
    {
        SCOPED_TRACE(m.name);
        Jacobi<T> jacobi;
        CG<T>     inner;
        inner.Verbose(0);
        inner.InitMaxIter(0);
        rocalution::VariablePreconditioner<Matrix<T>, Vector<T>, T> variable;
        Solver<T>*                                                  sequence[] = {&jacobi, &inner};
        variable.SetPreconditioner(2, sequence);
        auto solver = m.make();
        solver->Init(0, 1e-6, 1e8, 5);
        set_up(*solver, m, *A, &variable);

        const Outcome<T> out = solve_reporting(*solver, *A, {1, 0}, "breakdown");
        EXPECT_EQ(out.x, Vec<T>(2, 0));
        EXPECT_EQ(out.iterations, 0);
        EXPECT_EQ(out.status, 0);
        EXPECT_EQ(out.residual, 1);
    }
}

TYPED_TEST(solvers, gmres_keeps_the_last_valid_step_when_a_later_correction_vanishes)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(from_dense(2, 2, Vec<T>{1, 0, 1, 1}));
    // The third application vanishes at restart for GMRES(1) and in the second
    // Arnoldi column for GMRES(2). FGMRES skips the initial application.
    struct Case
    {
        Method<T> method;
        int       applications;
        double    abs_tol;
        int       max_iter;
        int       status;
    };
    const Case cases[] = {{with_basis<GMRES<T>>("GMRES", 1), 3, 0, 5, 0},
                          {with_basis<GMRES<T>>("GMRES", 1), 3, 0, 1, 4},
                          {with_basis<GMRES<T>>("GMRES", 1), 3, 0.8, 5, 1},
                          {with_basis<GMRES<T>>("GMRES", 2), 3, 0, 5, 0},
                          {with_basis<FGMRES<T>>("FGMRES", 2), 2, 0, 5, 0}};
    for(const Case& c : cases)
    {
        SCOPED_TRACE(c.method.name + ", status " + std::to_string(c.status));
        Jacobi<T> first, second;
        CG<T>     inner;
        inner.Verbose(0);
        inner.InitMaxIter(0);
        rocalution::VariablePreconditioner<Matrix<T>, Vector<T>, T> variable;

        Solver<T>* sequence[] = {&first, &second, &inner};
        variable.SetPreconditioner(c.applications, sequence + (3 - c.applications));
        auto solver = c.method.make();
        solver->Init(c.abs_tol, 1e-6, 1e8, c.max_iter);
        set_up(*solver, c.method, *A, &variable);
        solver->Verbose(1);

        Outcome<T>        out;
        const std::string log = logged([&] { out = solve(*solver, *A, {1, 0}, {0, 0}); });
        if(c.status == 0)
        {
            EXPECT_NE(log.find("breakdown"), std::string::npos);
        }
        if(c.method.name == "GMRES(1)")
        {
            EXPECT_EQ(log.find("rel val="), std::string::npos);
        }
        expect_near(out.x, Vec<T>{T(0.5), 0}, tol<T>());
        EXPECT_EQ(out.iterations, 1);
        EXPECT_EQ(out.status, c.status);
        EXPECT_NEAR(out.residual, std::sqrt(0.5), tol<T>());
    }
}

TYPED_TEST(solvers,
           preconditioned_bicgstabl_stops_without_an_update_when_its_first_step_breaks_down)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(skew_with_zero_diagonal<T>());

    for(int l : {1, 2})
    {
        SCOPED_TRACE("l = " + std::to_string(l));
        const Method<T> m = bicgstabl<T>(l);
        Jacobi<T>       jacobi;
        auto            solver = m.make();
        solver->Init(0.0, 1e-10, 1e8, 100);
        quietly([&] { set_up(*solver, m, *A, &jacobi); });

        const Outcome<T> out = solve_reporting(*solver, *A, {1.0, 2.0, 3.0, 4.0}, "sigma == 0");
        EXPECT_EQ(out.x, Vec<T>(4, 0));
        EXPECT_EQ(out.iterations, 0);
        EXPECT_EQ(out.status, 0);
    }
}

// (r0, r1) = 0 after an exact first iteration: alpha = 1, omega = -1/4 without and
// 1/2 with Jacobi, and r1 = (1, 0, -1)
TYPED_TEST(solvers, bicgstab_stops_when_the_residual_is_orthogonal_to_the_shadow_residual)
{
    using T          = typename TypeParam::value_type;
    const Vec<T> D   = {-2, 1, 0, 0, 1, 0, -2, 0, -2};
    const Csr<T> ref = from_dense(3, 3, D);
    const Vec<T> b   = {0, -2, 0};
    auto         A   = this->make(ref);

    for(bool precond : {false, true})
    {
        const Method<T> m = method<BiCGStab<T>>("BiCGStab");
        SCOPED_TRACE(trace(m, precond));
        Jacobi<T> jacobi;
        auto      solver = m.make();
        solver->Init(0.0, 0.0, 1e8, 10);
        set_up(*solver, m, *A, precond ? &jacobi : nullptr);

        const Outcome<T> out = solve_reporting(*solver, *A, b, "rho == 0");
        EXPECT_EQ(out.x, bicgstab_iterate(D, b, Vec<T>(3, 0), 1, preconditioner(D, precond)));
        EXPECT_EQ(out.iterations, 1);
        EXPECT_EQ(out.status, 0);
    }
}

TYPED_TEST(solvers, qmrcgstab_reports_the_index_of_the_recomputed_residual)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(from_dense(2, 2, Vec<T>{0, 2, 0, 1}));

    QMRCGStab<T> solver;
    solver.SetResidualNorm(3);
    solver.Init(0.0, 0.0, 1e8, 10);
    set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, nullptr);

    // The half-step residual (-2, 0) is in the null space of A. After updating x,
    // the true residual (-0.4, 0.8) attains its maximum at the other index.
    const Outcome<T> out = solve_reporting(solver, *A, {0, 1}, "omega == 0");
    EXPECT_EQ(out.iterations, 1);
    EXPECT_EQ(out.status, 0);
    expect_near(out.x, Vec<T>{0, T(0.2)}, tol<T>());
    EXPECT_NEAR(out.residual, 0.8, tol<T>());
    EXPECT_EQ(solver.GetAmaxResidualIndex(), 1);
}

// Jacobi is the identity on these unit diagonals
TYPED_TEST(solvers, qmrcgstab_keeps_the_last_valid_step_at_breakdown)
{
    using T = typename TypeParam::value_type;
    // (r0, A p) = 0 at the start of the second iteration
    const Vec<T> shadow_breakdown = {1, 0, 0, 0, 1, -2, 0, -1, 1};
    // r = (0,-1/2,1/2): (r0,r) = 0 but (r0,A p) = 1/2, so alpha = 0.
    const Vec<T> zero_alpha = {1, 0, 1, 1, 1, 0, 0, 1, 1};
    // Singular: A s = 0 for the second half step residual s
    const Vec<T> step_breakdown = {1, 1, -1, 1, 1, -1, -1, 0, 1};
    // s = (0,-1,-1) is orthogonal to A s = (-2,0,0), so omega is zero.
    const Vec<T> orthogonal = {1, 1, 1, 1, 1, -1, 1, -1, 1};

    struct Case
    {
        std::string name;
        Vec<T>      D;
        Vec<T>      b;
        Vec<T>      x;
        int         iterations;
    };
    // At omega == 0 the first half step has moved x and counts as an iteration
    const Case cases[]
        = {{"rho_old == 0",
            shadow_breakdown,
            {-1, 0, -1},
            qmrcgstab_iterate(shadow_breakdown, {-1, 0, -1}, Vec<T>(3, 0), 1, identity<T>),
            1},
           {"rho == 0",
            zero_alpha,
            {1, 0, 0},
            qmrcgstab_iterate(zero_alpha, {1, 0, 0}, Vec<T>(3, 0), 1, identity<T>),
            1},
           {"omega == 0",
            step_breakdown,
            {2, 0, -2},
            qmrcgstab_iterate(step_breakdown, {2, 0, -2}, Vec<T>(3, 0), 2, identity<T>, true),
            2},
           {"omega == 0", orthogonal, {1, 0, 0}, {T(1) / 3, 0, 0}, 1}};

    for(const Case& c : cases)
    {
        auto A = this->make(from_dense(3, 3, c.D));
        for(bool precond : {false, true})
        {
            const Method<T> m = method<QMRCGStab<T>>("QMRCGStab");
            SCOPED_TRACE(trace(m, precond, c.name));
            Jacobi<T> jacobi;
            auto      solver = m.make();
            solver->Init(0.0, 0.0, 1e8, 10);
            set_up(*solver, m, *A, precond ? &jacobi : nullptr);

            const Outcome<T> out = solve_reporting(*solver, *A, c.b, c.name);
            expect_near(out.x, c.x, loose_tol<T>(1e-12));
            EXPECT_EQ(out.iterations, c.iterations);
            EXPECT_EQ(out.status, 0);
        }
    }
}

// A divergence tolerance below one stops at the first residual above that fraction of the
// initial residual, also at the checks of the BiCG part of BiCGStab(l)
TYPED_TEST(solvers, divergence_tolerance_below_one_stops_at_the_first_check)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    auto         A   = this->make(ref);

    for(const Method<T>& m : {with_basis<GMRES<T>>("GMRES", 30), bicgstabl<T>(2)})
    {
        SCOPED_TRACE(m.name);
        auto solver = m.make();
        solver->Init(0.0, 0.0, 1e-3, 100);
        set_up(*solver, m, *A, nullptr);

        const Outcome<T> out = solve(*solver, *A, rhs<T>(8), Vec<T>(8, 0));
        EXPECT_EQ(out.status, 3);
        // BiCGStab(l) counts completed cycles
        EXPECT_EQ(out.iterations, is_bicgstabl(m) ? 0 : 1);
    }
}

// A breakdown stops IDR and is reported, as a breakdown stops BiCGStab(l)
TYPED_TEST(solvers, idr_stops_when_the_shadow_space_breaks_down)
{
    using T = typename TypeParam::value_type;
    // A P^T A U block of zero
    const Csr<T> ref = diagonal(Vec<T>(4, 0));
    auto         A   = this->make(ref);
    IDR<T>       solver;
    solver.Init(0.0, 1e-10, 1e8, 10);
    set_up(solver, idr<T>(2), *A, nullptr);
    const Outcome<T> out = solve_reporting(solver, *A, rhs<T>(4), "M(k,k) == 0");
    EXPECT_EQ(out.x, Vec<T>(4, 0));
    EXPECT_EQ(out.iterations, 0);
    EXPECT_EQ(out.status, 0);
    // The breakdown comes before the first residual check and still reports the residual
    EXPECT_NEAR(out.residual, norm(rhs<T>(4)), loose_tol<T>(1e-12) * norm(rhs<T>(4)));
}

// The first step of IDR(1) takes U = r = b and M = (P, A b). On the zero matrix M is
// zero. On the matrix with off-diagonal entries max / 2, the signs of b against those
// of P make M = |P_0| inf, -|P_0| inf or |P_0| inf - |P_1| inf. On the rotation, b = (1, 0)
// gives M = -P_1, x = (beta, 0) and r = (1, beta) with beta = -P_0 / P_1, so that
// (A r, r) = beta - beta = 0 exactly makes omega = 0 * (kappa / 0) in the dimension
// reduction step.
TYPED_TEST(solvers, idr_reports_the_breakdown_and_stops)
{
    using T = typename TypeParam::value_type;
    Csr<T>  zero(2), huge(2), rotation(2);
    const T h = std::numeric_limits<T>::max() / 2;
    for(int i = 0; i < 2; ++i)
    {
        zero.add(i, 0.0);
        zero.end_row();
        huge.add(0, i == 0 ? T(1) : h);
        huge.add(1, i == 0 ? h : T(1));
        huge.end_row();
        rotation.add(0, i == 0 ? T(0) : T(-1));
        rotation.add(1, i == 0 ? T(1) : T(0));
        rotation.end_row();
    }

    // The shadow vector of IDR(1) before its normalization
    auto P = make_local_vector(this->backend(), Vec<T>(2, 0));
    P->SetRandomNormal(12345ULL, 0.0, 1.0);
    const Vec<T> p     = values_of(*P);
    const T      sign0 = p[0] < 0 ? -1 : 1;
    const T      sign1 = p[1] < 0 ? -1 : 1;

    // The breakdowns of M stop before the first update, the one of omega after the
    // first iteration
    const T beta = -p[0] / p[1];
    struct Case
    {
        const Csr<T>* A;
        Vec<T>        b;
        const char*   message;
        Vec<T>        x;
        int           iterations;
        Vec<T>        r;
    };
    const Case cases[]
        = {{&zero, {1, 2}, "M(k,k) == 0", Vec<T>(2, 0), 0, {1, 2}},
           {&huge, {0, 10 * sign0}, "M(k,k) == inf", Vec<T>(2, 0), 0, {0, 10 * sign0}},
           {&huge, {0, -10 * sign0}, "M(k,k) == inf", Vec<T>(2, 0), 0, {0, -10 * sign0}},
           {&huge,
            {-10 * sign1, 10 * sign0},
            "M(k,k) == NaN",
            Vec<T>(2, 0),
            0,
            {-10 * sign1, 10 * sign0}},
           {&rotation, {1, 0}, "w == NaN", {beta, 0}, 1, {1, beta}}};

    for(const Case& c : cases)
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(std::string(c.message) + " for b = (" + std::to_string(c.b[0]) + ", "
                         + std::to_string(c.b[1]) + ")" + (precond ? " with Jacobi" : ""));
            auto      A = this->make(*c.A);
            Jacobi<T> jacobi;
            IDR<T>    solver;
            solver.Init(0.0, 0.0, 1e8, 10);
            quietly([&] { set_up(solver, idr<T>(1), *A, precond ? &jacobi : nullptr); });
            const Outcome<T> out = solve_reporting(solver, *A, c.b, c.message);
            expect_near(out.x, c.x, loose_tol<T>(1e-12));
            EXPECT_EQ(out.iterations, c.iterations);
            EXPECT_EQ(out.status, 0);
            EXPECT_NEAR(out.residual, norm(c.r), loose_tol<T>(1e-12) * norm(c.r));
        }
    }
}

TYPED_TEST(solvers, non_finite_tolerances_are_reported)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    auto         A   = this->make(ref);
    CG<T>        solver;

    testing::internal::CaptureStdout();
    solver.Init(
        std::numeric_limits<double>::quiet_NaN(), 0.0, std::numeric_limits<double>::quiet_NaN(), 3);
    solver.InitTol(0.0, std::numeric_limits<double>::infinity(), 1e8);
    const std::string out = testing::internal::GetCapturedStdout();
    EXPECT_NE(out.find("Abs tol = nan"), std::string::npos);
    EXPECT_NE(out.find("Rel tol = inf"), std::string::npos);
    EXPECT_NE(out.find("Div tol = nan"), std::string::npos);

    // NaN tolerances are never met
    testing::internal::CaptureStdout();
    solver.InitTol(
        std::numeric_limits<double>::quiet_NaN(), 0.0, std::numeric_limits<double>::quiet_NaN());
    set_up(solver, method<CG<T>>("CG"), *A, nullptr);
    const Outcome<T> result = solve(solver, *A, rhs<T>(8), Vec<T>(8, 0));
    testing::internal::GetCapturedStdout();
    EXPECT_EQ(result.iterations, 3);
    EXPECT_EQ(result.status, 4);
}

TYPED_TEST(solvers, verbose_solvers_report_the_stopping_criterion)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    const Vec<T> b   = rhs<T>(8);
    auto         A   = this->make(ref);

    struct Case
    {
        std::string              name;
        int                      verbosity;
        std::vector<std::string> expected;
    };
    for(const Case& c : {Case{"verbose 1", 1, {"CG", "initial residual", "RELATIVE criteria"}},
                         Case{"verbose 2", 2, {"IterationControl iter=1; residual="}}})
    {
        SCOPED_TRACE(c.name);
        CG<T> solver;
        solver.Init(0.0, 1e-6, 1e8, 100);
        set_up(solver, method<CG<T>>("CG"), *A, nullptr);
        solver.Verbose(c.verbosity);
        testing::internal::CaptureStdout();
        solve(solver, *A, b, Vec<T>(8, 0));
        const std::string out = testing::internal::GetCapturedStdout();
        for(const std::string& e : c.expected)
        {
            EXPECT_NE(out.find(e), std::string::npos) << e;
        }
    }

    {
        SCOPED_TRACE("FixedPoint");
        Jacobi<T>     jacobi;
        FixedPoint<T> solver;
        solver.Init(0.0, 1e-6, 1e8, 100);
        set_up(solver, fixed_point<T>(), *A, &jacobi);
        solver.Verbose(1);
        auto rhs_vector = make_local_vector(*A, b);
        auto x          = make_local_vector(*A, Vec<T>(8, 0));
        testing::internal::CaptureStdout();
        solver.Solve(*rhs_vector, x.get());
        solver.SolveZeroSol(*rhs_vector, x.get());
        const std::string out = testing::internal::GetCapturedStdout();
        EXPECT_NE(out.find("Fixed Point Iteration solver starts"), std::string::npos);
        EXPECT_NE(out.find("RELATIVE criteria"), std::string::npos);
    }

    {
        SCOPED_TRACE("LU");
        LU<T> solver;
        solver.SetOperator(*A);
        quietly([&] { solver.Build(); });
        solver.Verbose(1);
        auto rhs_vector = make_local_vector(*A, b);
        auto x          = make_local_vector(*A, Vec<T>(8, 0));
        testing::internal::CaptureStdout();
        solver.Solve(*rhs_vector, x.get());
        const std::string out = testing::internal::GetCapturedStdout();
        EXPECT_NE(out.find("LU direct solver starts"), std::string::npos);
        EXPECT_NE(out.find("LU ends"), std::string::npos);
    }
}

TYPED_TEST(solvers, solve_zero_sol_starts_from_zero)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    auto         A   = this->make(ref);

    Jacobi<T> jacobi;
    CG<T>     solver;
    solver.Init(0.0, 0.0, 1e8, 3);
    set_up(solver, method<CG<T>>("CG"), *A, &jacobi);

    auto rhs_vector = make_local_vector(*A, b);
    auto x          = make_local_vector(*A, Vec<T>(8, 1000));
    solver.SolveZeroSol(*rhs_vector, x.get());
    expect_near(values_of(*x),
                galerkin_iterate(D, b, Vec<T>(8, 0), 3, preconditioner(D, true)),
                loose_tol<T>(1e-10));
}

TYPED_TEST(solvers, a_krylov_solver_serves_as_variable_preconditioner_of_fgmres)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(16);
    const Vec<T> b   = rhs<T>(16);
    auto         A   = this->make(ref);

    GMRES<T> inner;
    inner.Verbose(0);
    inner.Init(0.0, 0.0, 1e8, 2);
    FGMRES<T> solver;
    solver.Init(0.0, solver_tol<T>(1e-12), 1e8, 100);
    set_up(solver, method<FGMRES<T>>("FGMRES"), *A, &inner);

    const Outcome<T> out = solve(solver, *A, b, Vec<T>(16, 0));
    EXPECT_EQ(out.status, 2);
    expect_near(out.x,
                dense_solve(dense(ref), b),
                solution_tol(dense(ref), b, Vec<T>(16, 0), solver_tol<T>(1e-12)));

    // The inner solver starts from zero, so it is the GMRES(2) iterate
    const Vec<T> D           = dense(ref);
    const Op<T>  inner_gmres = [&](const Vec<T>& v) {
        return min_residual_iterate(D, v, Vec<T>(16, 0), 2, identity<T>, identity<T>);
    };
    for(int k = 1; k <= 4; ++k)
    {
        SCOPED_TRACE(std::to_string(k) + " iterations");
        GMRES<T> fixed_inner;
        fixed_inner.Verbose(0);
        fixed_inner.Init(0.0, 0.0, 1e8, 2);
        FGMRES<T> fixed;
        fixed.Init(0.0, 0.0, 1e8, k);
        set_up(fixed, method<FGMRES<T>>("FGMRES"), *A, &fixed_inner);
        expect_near(solve(fixed, *A, b, start<T>(16)).x,
                    flexible_iterate(D, b, start<T>(16), k, inner_gmres),
                    loose_tol<T>(1e-10));
    }
}

// A stale preconditioner still converges to the solution of the new values, so the
// iterates after a fixed number of iterations are compared with those of a solver built
// on the new values. Adding 1 + i % 4 to the diagonal changes the Jacobi diagonal by a
// factor that varies from row to row, which the iterates see.
TYPED_TEST(solvers, rebuild_numeric_takes_new_matrix_values)
{
    using T     = typename TypeParam::value_type;
    const int n = 16;
    for(const Problem<T>& p : problems<T>(n))
    {
        const Csr<T> changed = transformed(
            p.A, [](int i, int j, T v) { return i == j ? v + static_cast<T>(1 + i % 4) : v; });
        for(bool precond : {false, true})
        {
            if(p.method.needs_preconditioner && !precond)
            {
                continue;
            }
            SCOPED_TRACE(trace(p.method, precond));
            const Vec<T> b = rhs<T>(n);

            auto      fresh_A = this->make(changed);
            Jacobi<T> fresh_jacobi;
            auto      fresh = p.method.make();
            fresh->Init(0.0, 0.0, 1e8, 3);
            set_up(*fresh, p.method, *fresh_A, precond ? &fresh_jacobi : nullptr);
            const Vec<T> expected = solve(*fresh, *fresh_A, b, Vec<T>(n, 0)).x;

            auto      A = this->make(p.A);
            Jacobi<T> jacobi;
            auto      solver = p.method.make();
            solver->Init(0.0, 0.0, 1e8, 3);
            set_up(*solver, p.method, *A, precond ? &jacobi : nullptr);
            solve(*solver, *A, b, Vec<T>(n, 0));

            A->CopyFromCSR(changed.row_offset.data(), changed.col.data(), changed.val.data());
            solver->ReBuildNumeric();
            expect_near(solve(*solver, *A, b, Vec<T>(n, 0)).x, expected, tol<T>());
        }
    }

    // ReBuildNumeric of a solver that is not built builds it
    for(const Problem<T>& p : problems<T>(n))
    {
        for(bool precond : {false, true})
        {
            if(p.method.needs_preconditioner && !precond)
            {
                continue;
            }
            SCOPED_TRACE(trace(p.method, precond, "not built before"));
            auto      A = this->make(p.A);
            Jacobi<T> jacobi;
            auto      solver = p.method.make();
            solver->Verbose(0);
            solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
            solver->SetOperator(*A);
            if(p.method.prepare)
            {
                p.method.prepare(*solver);
            }
            if(precond)
            {
                solver->SetPreconditioner(jacobi);
            }
            solver->ReBuildNumeric();

            const Outcome<T> out = solve(*solver, *A, rhs<T>(n), Vec<T>(n, 0));
            EXPECT_TRUE(out.status == 1 || out.status == 2) << "status " << out.status;
            expect_near(out.x,
                        dense_solve(dense(p.A), rhs<T>(n)),
                        solution_tol(
                            dense(p.A), rhs<T>(n), Vec<T>(n, 0), solver_tol<T>(1e-12), 2, precond));
        }
    }
}

TYPED_TEST(solvers, rebuild_numeric_keeps_idr_and_chebyshev_able_to_solve)
{
    using T          = typename TypeParam::value_type;
    const int    n   = 8;
    const Csr<T> ref = spd<T>(n);
    // Adding 1 to the diagonal keeps the spectra of A and D^-1 A in [2, n + 3] and
    // [1/2, 3/2], within the bounds of chebyshev(n)
    const Csr<T> shifted
        = transformed(ref, [](int i, int j, T v) { return i == j ? v + T(1) : v; });
    const Vec<T> b = rhs<T>(n);
    const Vec<T> x = dense_solve(dense(shifted), b);

    for(const Method<T>& m : {idr<T>(2), chebyshev<T>(n)})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(trace(m, precond));
            auto      A = this->make(ref);
            Jacobi<T> jacobi;
            auto      solver = m.make();
            solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
            set_up(*solver, m, *A, precond ? &jacobi : nullptr);
            expect_near(
                solve(*solver, *A, b, Vec<T>(n, 0)).x,
                dense_solve(dense(ref), b),
                solution_tol(dense(ref), b, Vec<T>(n, 0), solver_tol<T>(1e-12), 2, precond));

            A->AddScalarDiagonal(1.0);
            solver->ReBuildNumeric();
            expect_near(
                solve(*solver, *A, b, Vec<T>(n, 0)).x,
                x,
                solution_tol(dense(shifted), b, Vec<T>(n, 0), solver_tol<T>(1e-12), 2, precond));
        }
    }
}

TYPED_TEST(solvers, building_again_keeps_the_preconditioner)
{
    using T = typename TypeParam::value_type;
    for(const Problem<T>& p : problems<T>(16))
    {
        if(p.method.needs_preconditioner || p.method.name == "Chebyshev")
        {
            continue;
        }
        SCOPED_TRACE(trace(p.method, false, "without preconditioner"));
        auto A      = this->make(p.A);
        auto solver = p.method.make();
        solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
        set_up(*solver, p.method, *A, nullptr);
        solver->Build();
        const Outcome<T> out = solve(*solver, *A, rhs<T>(16), Vec<T>(16, 0));
        EXPECT_TRUE(out.status == 1 || out.status == 2) << "status " << out.status;
        expect_near(out.x,
                    dense_solve(dense(p.A), rhs<T>(16)),
                    solution_tol(dense(p.A), rhs<T>(16), Vec<T>(16, 0), solver_tol<T>(1e-12)));
    }

    const Csr<T> ref      = spd<T>(8);
    const Vec<T> D        = dense(ref);
    const Vec<T> b        = rhs<T>(8);
    const Vec<T> expected = galerkin_iterate(D, b, Vec<T>(8, 0), 3, preconditioner(D, true));
    auto         A        = this->make(ref);

    Jacobi<T> jacobi;
    CG<T>     solver;
    solver.Init(0.0, 0.0, 1e8, 3);
    set_up(solver, method<CG<T>>("CG"), *A, &jacobi);
    expect_near(solve(solver, *A, b, Vec<T>(8, 0)).x, expected, loose_tol<T>(1e-10));

    // The second Build of Chebyshev completes, only its next solve fails; the one of
    // FixedPoint fails an assert itself
    const Method<T> cheb = chebyshev<T>(8);
    Jacobi<T>       cheb_jacobi;
    auto            cheb_solver = cheb.make();
    cheb_solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
    set_up(*cheb_solver, cheb, *A, &cheb_jacobi);
    cheb_solver->Build();

    solver.Build();
    const Outcome<T> rebuilt = solve(solver, *A, b, Vec<T>(8, 0));
    EXPECT_EQ(rebuilt.iterations, 3);
    EXPECT_EQ(rebuilt.status, 4);

    const double tolerance = solution_tol(D, b, Vec<T>(8, 0), solver_tol<T>(1e-12), 2, true);
    KNOWN_BUG("Build of a built solver calls Clear, which drops the preconditioner and the "
              "Chebyshev bounds; FixedPoint and Chebyshev then fail an assert");
    expect_near(rebuilt.x, expected, loose_tol<T>(1e-10));

    {
        SCOPED_TRACE(cheb.name);
        expect_completes([&] {
            return near(solve(*cheb_solver, *A, b, Vec<T>(8, 0)).x, dense_solve(D, b), tolerance);
        });
    }

    {
        SCOPED_TRACE("FixedPoint");
        expect_completes([&] {
            const Method<T> m = fixed_point<T>();
            Jacobi<T>       p;
            auto            s = m.make();
            s->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
            set_up(*s, m, *A, &p);
            s->Build();
            return near(solve(*s, *A, b, Vec<T>(8, 0)).x, dense_solve(D, b), tolerance);
        });
    }
}

TYPED_TEST(solvers, a_cleared_solver_can_be_set_up_for_another_system)
{
    using T            = typename TypeParam::value_type;
    const Csr<T> first = spd<T>(8);
    const Csr<T> second
        = transformed(spd<T>(8), [](int i, int j, T v) { return i == j ? v + 3 : v; });
    const Vec<T> D = dense(second);
    const Vec<T> b = rhs<T>(8);
    auto         A = this->make(first);
    auto         B = this->make(second);

    Jacobi<T> jacobi;
    CG<T>     solver;
    solver.Init(0.0, 0.0, 1e8, 3);
    set_up(solver, method<CG<T>>("CG"), *A, &jacobi);
    solve(solver, *A, b, Vec<T>(8, 0));

    solver.Clear();
    solver.Clear();
    set_up(solver, method<CG<T>>("CG"), *B, &jacobi);
    expect_near(solve(solver, *B, b, Vec<T>(8, 0)).x,
                galerkin_iterate(D, b, Vec<T>(8, 0), 3, preconditioner(D, true)),
                loose_tol<T>(1e-10));
}

TYPED_TEST(solvers, clear_and_moves_before_the_build_leave_a_solver_to_set_up)
{
    using T     = typename TypeParam::value_type;
    const int n = 16;

    for(const Problem<T>& p : problems<T>(n))
    {
        SCOPED_TRACE(p.method.name);
        auto         A = this->make(p.A);
        const Vec<T> b = rhs<T>(n);

        Jacobi<T> jacobi;
        auto      solver = p.method.make();
        solver->Clear();
        solver->MoveToAccelerator();
        solver->MoveToHost();
        solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
        set_up(*solver, p.method, *A, p.method.needs_preconditioner ? &jacobi : nullptr);

        const Outcome<T> out = solve(*solver, *A, b, Vec<T>(n, 0));
        EXPECT_TRUE(out.status == 1 || out.status == 2) << "status " << out.status;
        expect_near(out.x,
                    dense_solve(dense(p.A), b),
                    solution_tol(dense(p.A),
                                 b,
                                 Vec<T>(n, 0),
                                 solver_tol<T>(1e-12),
                                 2,
                                 p.method.needs_preconditioner));
    }
}

namespace
{
    // The defaults of Solver for everything but Solve, which copies the right-hand side
    template <typename T, typename Operator = Matrix<T>>
    class CopySolver : public rocalution::Solver<Operator, Vector<T>, T>
    {
    public:
        int calls = 0;

        void Print(void) const override {}

        void Solve(const Vector<T>& rhs, Vector<T>* x) override
        {
            ++calls;
            x->CopyFrom(rhs);
        }

        // Solver::Clear deletes the preconditioner
        void Own(rocalution::Solver<Operator, Vector<T>, T>* precond)
        {
            this->precond_ = precond;
        }

        bool built() const
        {
            return this->build_;
        }

        bool has_preconditioner() const
        {
            return this->precond_ != nullptr;
        }

        bool has_operator() const
        {
            return this->op_ != nullptr;
        }

        int verbosity() const
        {
            return this->verb_;
        }

    protected:
        void PrintStart_(void) const override {}
        void PrintEnd_(void) const override {}
        void MoveToHostLocalData_(void) override {}
        void MoveToAcceleratorLocalData_(void) override {}
    };

    template <typename P>
    class solver_breakdown : public solvers<P>
    {
    };
}

TYPED_TEST_SUITE(solver_breakdown, WithBackends<FloatingTypes>, TypedName);

TYPED_TEST(solver_breakdown, gmres_and_fgmres_keep_only_the_nonsingular_columns)
{
    using T = typename TypeParam::value_type;
    for(const Method<T>& m : {with_basis<GMRES<T>>("GMRES", 3), with_basis<FGMRES<T>>("FGMRES", 3)})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(precond);
            // A e1 = 0: no usable column. For A e1 = (1,1) and A e2 = 0,
            // the first column gives x = e1/2 before the second one breaks down.
            for(bool first : {true, false})
            {
                SCOPED_TRACE(first);
                const Vec<T>  D = first ? Vec<T>{0, 1, 0, 0} : Vec<T>{1, 0, 1, 0};
                auto          A = this->make(from_dense(2, 2, D));
                CopySolver<T> identity;
                auto          solver = m.make();
                solver->Init(0, 1e-6, 1e8, 60);
                set_up(*solver, m, *A, precond ? &identity : nullptr);

                const Outcome<T> out = solve(*solver, *A, {1, 0}, {0, 0});
                EXPECT_EQ(out.status, 0);
                EXPECT_EQ(out.iterations, first ? 0 : 1);
                expect_near(out.x, Vec<T>{first ? T(0) : T(0.5), 0}, tol<T>());
                EXPECT_NEAR(out.residual, first ? 1.0 : std::sqrt(0.5), tol<T>());
            }
        }
    }
}

TYPED_TEST(solvers, gmres_and_fgmres_discard_a_column_with_a_nonfinite_pivot)
{
    using T = typename TypeParam::value_type;
    // The second rotated pivot has magnitude hypot(M/sqrt(2), M).
    // Dividing by infinity could give a finite zero in the backsolve.
    const T M = std::numeric_limits<T>::max();
    auto    A = this->make(from_dense(3, 3, Vec<T>{1, 0, 0, 1, M, 0, 0, M, 0}));
    for(const Method<T>& m : {with_basis<GMRES<T>>("GMRES", 2), with_basis<FGMRES<T>>("FGMRES", 2)})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            auto          solver = m.make();
            solver->Init(0, 1e-6, 1e8, 2);
            solver->RecordResidualHistory();
            set_up(*solver, m, *A, precond ? &identity : nullptr);

            const Outcome<T> out
                = solve_reporting(*solver, *A, {1, 0, 0}, "non-finite Hessenberg pivot");
            EXPECT_EQ(out.iterations, 1);
            EXPECT_EQ(out.status, 0);
            expect_near(out.x, Vec<T>{T(0.5), 0, 0}, tol<T>());
            EXPECT_NEAR(out.residual, std::sqrt(0.5), tol<T>());
            const auto history = recorded_residuals(*solver);
            ASSERT_EQ(history.size(), 2u);
            EXPECT_EQ(history.front(), 1);
            EXPECT_NEAR(history.back(), std::sqrt(0.5), 1e-6);
        }
    }
}

TYPED_TEST(solvers, gmres_and_fgmres_keep_a_finite_iterate_on_an_indefinite_diagonal)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>{1, -1}));
    for(const Method<T>& m : {method<GMRES<T>>("GMRES"), method<FGMRES<T>>("FGMRES")})
    {
        SCOPED_TRACE(m.name);
        auto solver = m.make();
        solver->Init(0, 1e-6, 1e8, 60);
        set_up(*solver, m, *A, nullptr);
        const Outcome<T> out = solve(*solver, *A, {1, 1}, {0, 0});
        EXPECT_TRUE(out.status == 1 || out.status == 2);
        expect_near(out.x, Vec<T>{1, -1}, 2e-6);
        EXPECT_NEAR(out.residual, std::hypot(1 - out.x[0], 1 + out.x[1]), tol<T>());
    }
}

TYPED_TEST(solver_breakdown, gmres_and_fgmres_reject_an_overflowing_back_substitution)
{
    using T = typename TypeParam::value_type;
    // Keep the rotated pivot normal. For complex types overflow the imaginary
    // part of the coefficient rather than repeating the real division.
    const auto tiny = 2 * std::numeric_limits<real_t<T>>::min();
    T          d    = tiny;
    if constexpr(is_complex_v<T>)
    {
        d = T(0, tiny);
    }
    for(const Method<T>& m : {with_basis<GMRES<T>>("GMRES", 2), with_basis<FGMRES<T>>("FGMRES", 2)})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(precond);
            // The first or second coefficient has magnitude 16 / |d|. In the
            // second case the one-column least-squares solution is still valid.
            for(bool first : {true, false})
            {
                SCOPED_TRACE(first);
                const Vec<T>  D = first ? Vec<T>{d, 0, 0, 1} : Vec<T>{1, 0, 1, d};
                auto          A = this->make(from_dense(2, 2, D));
                CopySolver<T> identity;
                auto          solver = m.make();
                solver->Init(0, 1e-6, 1e8, 2);
                solver->RecordResidualHistory();
                set_up(*solver, m, *A, precond ? &identity : nullptr);
                const Outcome<T> out
                    = solve_reporting(*solver, *A, {16, 0}, "non-finite solution coefficient");
                const double expected = first ? 16.0 : std::sqrt(128.0);
                expect_near(out.x, Vec<T>{first ? T(0) : T(8), 0}, tol<T>());
                EXPECT_EQ(out.iterations, first ? 0 : 1);
                EXPECT_EQ(out.status, 0);
                EXPECT_NEAR(out.residual, expected, tol<T>() * expected);

                const auto history = recorded_residuals(*solver);
                ASSERT_EQ(history.size(), first ? 1u : 2u);
                EXPECT_EQ(history.front(), 16);
                EXPECT_NEAR(history.back(), expected, 1e-6 * expected);
            }
        }
    }
}

TYPED_TEST(solvers, gmres_and_fgmres_retry_a_partial_backsolve_with_the_original_rhs)
{
    using T   = typename TypeParam::value_type;
    const T d = std::numeric_limits<T>::min();
    auto    A = this->make(from_dense(2, 2, Vec<T>{d, 0, 1, 8}));
    for(const Method<T>& m : {with_basis<GMRES<T>>("GMRES", 2), with_basis<FGMRES<T>>("FGMRES", 2)})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            auto          solver = m.make();
            solver->Init(0, 1e-6, 1e8, 2);
            solver->RecordResidualHistory();
            set_up(*solver, m, *A, precond ? &identity : nullptr);

            // y[1] = -2/d is finite, but subtracting 8*y[1] overflows the
            // first entry. Retrying one column must start from 16*d again.
            const Outcome<T> out
                = solve_reporting(*solver, *A, {16, 0}, "non-finite solution coefficient");
            EXPECT_EQ(out.x[0] / d, 16);
            EXPECT_EQ(out.x[1], 0);
            EXPECT_EQ(out.iterations, 1);
            EXPECT_EQ(out.status, 0);
            EXPECT_EQ(out.residual, 16);
            EXPECT_EQ(recorded_residuals(*solver), (std::vector<double>{16, 16}));
        }
    }
}

TYPED_TEST(solvers, bicgstab_and_qmrcgstab_stop_before_updating_on_overflowing_dot_products)
{
    using T    = typename TypeParam::value_type;
    auto check = [&](const Method<T>& m, T a, T b, const char* message, int calls) {
        auto A = this->make(diagonal(Vec<T>{a}));
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(message);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            auto          solver = m.make();
            solver->Init(0, 1e-6, 1e8, 10);
            solver->SetResidualNorm(1);
            set_up(*solver, m, *A, precond ? &identity : nullptr);
            const Outcome<T> out = solve_reporting(*solver, *A, {b}, message);
            EXPECT_EQ(out.x, Vec<T>{0});
            EXPECT_EQ(out.iterations, 0);
            EXPECT_EQ(out.status, 0);
            EXPECT_EQ(out.residual, b);
            EXPECT_EQ(identity.calls, precond ? calls : 0);
        }
    };

    // A b is finite, but (b, A b) overflows. QMRCGStab gets alpha = 4 / Inf.
    const T large = std::numeric_limits<T>::max() / 2;
    check(method<BiCGStab<T>>("BiCGStab"), large, 2, "(r0,q)", 1);
    check(method<QMRCGStab<T>>("QMRCGStab"), large, 2, "alpha == 0", 1);
    // The L1 norm stays finite when rho = (b,b) overflows before the first solve.
    check(method<QMRCGStab<T>>("QMRCGStab"), 1, large, "rho == 0 or non-finite", 0);
}

TYPED_TEST(solvers, bicgstab_and_qmrcgstab_reject_an_overflowing_alpha)
{
    using T = typename TypeParam::value_type;
    // Both dot products are normal even on backends that flush subnormals
    // to zero, but alpha = 64 / (16 * d) overflows.
    const T d = std::numeric_limits<T>::min();
    auto    A = this->make(from_dense(2, 2, Vec<T>{0, 1, 1, 0}));
    for(const Method<T>& m : {method<BiCGStab<T>>("BiCGStab"), method<QMRCGStab<T>>("QMRCGStab")})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            auto          solver = m.make();
            solver->Init(0, 1e-6, 1e8, 60);
            set_up(*solver, m, *A, precond ? &identity : nullptr);
            const Outcome<T> out = solve_reporting(*solver, *A, {8, d}, "alpha");
            EXPECT_EQ(out.x, Vec<T>(2, 0));
            EXPECT_EQ(out.iterations, 0);
            EXPECT_EQ(out.status, 0);
            EXPECT_EQ(out.residual, 8);
        }
    }
}

TYPED_TEST(solvers, bicgstab_and_qmrcgstab_keep_the_first_step_when_beta_overflows)
{
    using T = typename TypeParam::value_type;
    // After one step rho = 2, rho_old = 1, alpha = 1/(2d) and omega = 1/4.
    // Both ratios are finite, but their product 4/d overflows.
    const T      d = std::numeric_limits<T>::min();
    const Vec<T> D = {2 * d, 2, 8 * d, 2};
    const Vec<T> b = {1, 0};

    CountingMatrix<T> A;
    A.CloneFrom(*this->make(from_dense(2, 2, D)));

    auto check = [&](const Method<T>& m, const Vec<T>& expected, int applications) {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            auto          solver = m.make();
            solver->Init(0, 1e-6, 1e8, 10);
            set_up(*solver, m, A, precond ? &identity : nullptr);
            A.applications       = 0;
            const Outcome<T> out = solve(*solver, A, b, {0, 0});
            expect_near(out.x, expected, tol<T>());
            EXPECT_EQ(out.iterations, 1);
            EXPECT_EQ(out.status, 0);
            EXPECT_NEAR(out.residual, norm(residual(D, b, expected)), tol<T>());
            EXPECT_EQ(A.applications, applications);
            EXPECT_EQ(identity.calls, precond ? 2 : 0);
        }
    };

    // Initial Ax, Ap and Ar. Only QMRCGStab recomputes b - Ax at breakdown.
    check(method<BiCGStab<T>>("BiCGStab"), bicgstab_iterate(D, b, {0, 0}, 1, identity<T>), 3);
    check(method<QMRCGStab<T>>("QMRCGStab"), qmrcgstab_iterate(D, b, {0, 0}, 1, identity<T>), 4);
}

TYPED_TEST(solver_breakdown, bicgstab_keeps_the_initial_guess_when_the_alpha_denominator_is_zero)
{
    using T = typename TypeParam::value_type;
    for(T sign : {T(1), T(-1)})
    {
        auto A = this->make(from_dense(2, 2, Vec<T>{0, 1, sign, 0}));
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(sign);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            BiCGStab<T>   solver;
            solver.Init(0, 1e-10, 1e8, 100);
            set_up(solver, method<BiCGStab<T>>("BiCGStab"), *A, precond ? &identity : nullptr);

            // r0 = e1, so A p is orthogonal to r0 for either sign.
            const Vec<T>     x0  = {1, 2};
            const Outcome<T> out = solve(solver, *A, {3, sign}, x0);
            EXPECT_EQ(out.x, x0);
            EXPECT_EQ(out.iterations, 0);
            EXPECT_EQ(out.status, 0);
            EXPECT_EQ(out.residual, 1);
        }
    }
}

TYPED_TEST(solvers, bicgstab_can_complete_the_omega_step_after_rho_underflows)
{
    using T = typename TypeParam::value_type;
    // rho = b^2 underflows, but b * A b, omega and x = b / A are representable.
    const int   e = std::is_same_v<T, float> ? 40 : 300;
    auto        A = this->make(diagonal(Vec<T>{std::ldexp(T(1), e)}));
    BiCGStab<T> solver;
    solver.Init(0, 1e-6, 1e8, 10);
    solver.SetResidualNorm(1);
    set_up(solver, method<BiCGStab<T>>("BiCGStab"), *A, nullptr);
    const Outcome<T> out = solve(solver, *A, {std::ldexp(T(1), -2 * e)}, {0});
    EXPECT_EQ(out.status, 1);
    EXPECT_EQ(out.x, Vec<T>{std::ldexp(T(1), -3 * e)});
}

TYPED_TEST(solver_breakdown, qmrcgstab_keeps_the_first_half_step_when_omega_is_zero)
{
    using T = typename TypeParam::value_type;
    // s = (0,-1), A s = (-1,0): the numerator of omega vanishes, not its denominator.
    auto A = this->make(from_dense(2, 2, Vec<T>{1, 1, 1, 0}));
    for(bool precond : {false, true})
    {
        SCOPED_TRACE(precond);
        CopySolver<T> identity;
        QMRCGStab<T>  solver;
        solver.Init(0, 1e-6, 1e8, 60);
        set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, precond ? &identity : nullptr);
        const Outcome<T> out = solve(solver, *A, {1, 0}, {0, 0});
        EXPECT_EQ(out.iterations, 1);
        EXPECT_EQ(out.status, 0);
        expect_near(out.x, Vec<T>{T(0.5), 0}, tol<T>());
        EXPECT_NEAR(out.residual, std::sqrt(0.5), tol<T>());
    }
}

TYPED_TEST(solvers, qmrcgstab_rejects_a_nonfinite_first_half_step_before_counting_it)
{
    using T    = typename TypeParam::value_type;
    auto check = [&](const Csr<T>& ref, const Vec<T>& b, int norm) {
        auto A = this->make(ref);
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(norm);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            QMRCGStab<T>  solver;
            solver.Init(0, 0, 1e8, 1);
            solver.SetResidualNorm(norm);
            solver.RecordResidualHistory();
            set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, precond ? &identity : nullptr);
            const Outcome<T> out = solve(solver, *A, b, {0, 0});
            EXPECT_EQ(out.x, Vec<T>(2, 0));
            EXPECT_EQ(out.status, 0);
            EXPECT_EQ(out.iterations, 0);
            EXPECT_EQ(out.residual, 1);
            EXPECT_EQ(recorded_residuals(solver), std::vector<double>{1});
            EXPECT_EQ(identity.calls, precond ? 1 : 0);
        }
    };

    // alpha = 1/d is finite, but the second component of r is -8/d.
    // This gives tau1 = Inf * 0 even though eta1 is finite (zero).
    const T d = std::numeric_limits<T>::min();
    check(from_dense(2, 2, Vec<T>{d, 0, 8, 1}), {1, 0}, 2);

    // In Linf, theta1 = 1/(2*b[1]) is finite but its square overflows.
    // The resulting c, tau1 and eta1 are all zero, not an exact half-step.
    const T small = std::ldexp(T(1), -std::numeric_limits<T>::max_exponent / 2 - 2);
    check(from_dense(2, 2, Vec<T>{0, 1, 1, 0}), {1, small}, 3);
}

TYPED_TEST(solvers, qmrcgstab_checks_for_nan_on_every_infinity_norm_confirmation)
{
    using T    = typename TypeParam::value_type;
    auto check = [&](const Csr<T>& ref, const Vec<T>& b, double rel) {
        auto A = this->make(ref);
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(precond);
            SCOPED_TRACE(rel);
            CopySolver<T> identity;
            QMRCGStab<T>  solver;
            solver.Init(0, rel, 1e8, 10);
            solver.SetResidualNorm(3);
            set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, precond ? &identity : nullptr);
            const Outcome<T> out = solve(solver, *A, b, Vec<T>(b.size(), 0));
            EXPECT_EQ(out.iterations, 1);
            EXPECT_EQ(out.status, 0);
            EXPECT_TRUE(std::isnan(out.residual));
            EXPECT_EQ(solver.GetAmaxResidualIndex(), -1);
            // Forming v and t each requires one solve. Do not start another step.
            EXPECT_EQ(identity.calls, precond ? 2 : 0);
        }
    };

    // In both cases two entries of x overflow and A x contains Inf - Inf.
    // Amax can skip the NaNs and return a finite value above the tolerance.
    const T d = std::numeric_limits<T>::min();
    // t.t underflows to zero, forcing confirmation after the first half-step.
    check(from_dense(3, 3, Vec<T>{2 * d, 0, 0, 0, 2 * d, -d, 0, -d, 2 * d}), {1, 8, 8}, 0);
    // The full-step estimate is below 0.5, but a finite component exceeds 0.5.
    check(from_dense(4, 4, Vec<T>{2 * d, -d, 0, 0, 2 * d, -d, 0, 0, 0, 0, d, 1, 0, 0, d, 1}),
          {8, 8, 1, 0},
          1.0 / 16);
}

TYPED_TEST(solvers, qmrcgstab_keeps_the_half_step_when_the_direction_scale_overflows)
{
    using T   = typename TypeParam::value_type;
    const T a = std::ldexp(T(1), std::is_same_v<T, float> ? -100 : -800);
    auto    A = this->make(from_dense(2, 2, Vec<T>{a, 1, a, a}));
    for(bool precond : {false, true})
    {
        SCOPED_TRACE(precond);
        CopySolver<T> identity;
        QMRCGStab<T>  solver;
        solver.Init(0, 1e-6, 1e8, 10);
        set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, precond ? &identity : nullptr);
        // omega = a is nonzero but eta1 / omega = 1 / (2 a^2) overflows.
        const Outcome<T> out = solve(solver, *A, {1, 0}, {0, 0});
        EXPECT_EQ(out.status, 0);
        EXPECT_EQ(out.iterations, 1);
        EXPECT_NEAR(a * out.x[0], 0.5, tol<T>());
        EXPECT_EQ(out.x[1], 0);
        EXPECT_NEAR(out.residual, std::sqrt(0.5), tol<T>());
    }
}

TYPED_TEST(solvers, qmrcgstab_keeps_the_first_step_when_the_next_direction_scale_overflows)
{
    using T = typename TypeParam::value_type;
    // Step one gives omega = 32, r = (32d, -1/2, 1/2), theta2^2 = 1 and eta2 = 16.
    // On step two (r0, A p) = 32, so alpha = d is normal but scale1 = 16/d overflows.
    const T d = 2 * std::numeric_limits<T>::min();
    const T h = T(1) / 64;
    auto    A = this->make(from_dense(3, 3, Vec<T>{1, d, 64, 1, h, 0, 0, h, 0}));
    for(bool precond : {false, true})
    {
        SCOPED_TRACE(precond);
        CopySolver<T> identity;
        QMRCGStab<T>  solver;
        solver.Init(0, 1e-6, 1e8, 10);
        set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, precond ? &identity : nullptr);
        const Outcome<T> out = solve_reporting(solver, *A, {1, 0, 0}, "first direction update");
        expect_near(out.x, Vec<T>{T(0.75), -16, 0}, tol<T>());
        EXPECT_EQ(out.iterations, 1);
        EXPECT_EQ(out.status, 0);
        EXPECT_NEAR(out.residual, std::sqrt(3.0 / 8), tol<T>());
        EXPECT_EQ(identity.calls, precond ? 3 : 0);
    }
}

TYPED_TEST(solvers, qmrcgstab_continues_when_the_true_residual_rejects_the_estimate)
{
    using T = typename TypeParam::value_type;
    // Scaling A up and b down also makes rho_old * omega underflow on step two,
    // even though both factors and beta are representable.
    for(int e : {0, std::is_same_v<T, float> ? 40 : 300})
    {
        SCOPED_TRACE(e);
        const T a = std::ldexp(T(1), e);
        const T b = std::ldexp(T(1), -3 * e / 2);
        auto    A = this->make(from_dense(2, 2, Vec<T>{a, a, a, 2 * a}));
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            QMRCGStab<T>  solver;
            // After one step the relative estimate is 1/sqrt(7), but the true ratio is sqrt(13)/7.
            solver.Init(0, 0.4, 1e8, 10);
            set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, precond ? &identity : nullptr);
            const Outcome<T> out = solve(solver, *A, {b, 0}, {0, 0});
            EXPECT_TRUE(out.status == 1 || out.status == 2);
            EXPECT_EQ(out.iterations, 2);
            EXPECT_NEAR(out.x[0] * a / b, 2, tol<T>());
            EXPECT_NEAR(out.x[1] * a / b, -1, tol<T>());
            EXPECT_LE(out.residual / b, tol<T>());
        }
    }
}

TYPED_TEST(solvers, qmrcgstab_counts_rejected_convergence_checks_until_the_iteration_limit)
{
    using T = typename TypeParam::value_type;
    // A x0 = e5. Four distinct diagonal entries in the residual subspace
    // keep all three steps clear of exact breakdown.
    Csr<T> ref(5);
    for(int i = 0; i < 4; ++i)
    {
        ref.add(i, i + 1);
        ref.add(4, -(i + 1));
        ref.end_row();
    }
    ref.add(4, 1);
    ref.end_row();
    CountingMatrix<T> A;
    A.CloneFrom(*this->make(ref));

    // Each estimate is below tolerance, but the updates round away at x = 1.
    const T      d = std::numeric_limits<T>::epsilon() / 32;
    const Vec<T> b = {d, d, d, d, 1};
    const Vec<T> x0(5, 1);
    for(bool precond : {false, true})
    {
        SCOPED_TRACE(precond);
        CopySolver<T> identity;
        QMRCGStab<T>  solver;
        solver.Init(0, 0.25, 1e8, 3);
        solver.RecordResidualHistory();
        set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), A, precond ? &identity : nullptr);
        A.applications       = 0;
        const Outcome<T> out = solve(solver, A, b, x0);
        EXPECT_EQ(out.x, x0);
        EXPECT_EQ(out.status, 4);
        EXPECT_EQ(out.iterations, 3);
        EXPECT_EQ(out.residual, 2 * d);
        EXPECT_EQ(A.applications, 10); // Initial Ax, then Ap, Ar and confirming Ax per step.
        const auto history = recorded_residuals(solver);
        ASSERT_EQ(history.size(), 4u);
        for(double residual : history)
        {
            EXPECT_NEAR(residual / (2 * d), 1, 1e-6);
        }
    }
}

TYPED_TEST(solvers, qmrcgstab_confirms_estimated_divergence_before_stopping)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(from_dense(2, 2, Vec<T>{1, 1, 1, -2}));
    for(bool precond : {false, true})
    {
        SCOPED_TRACE(precond);
        CopySolver<T> identity;
        QMRCGStab<T>  solver;
        // The first estimate is 1/sqrt(7), but the true norm is sqrt(5)/7.
        solver.Init(0, 1e-6, 0.35, 10);
        solver.RecordResidualHistory();
        set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, precond ? &identity : nullptr);
        const Outcome<T> out = solve(solver, *A, {1, 0}, {0, 0});
        EXPECT_TRUE(out.status == 1 || out.status == 2);
        EXPECT_EQ(out.iterations, 2);
        expect_near(out.x, Vec<T>{T(2) / 3, T(1) / 3}, tol<T>());
        EXPECT_LE(out.residual, 1e-6);

        const auto history = recorded_residuals(solver);
        ASSERT_EQ(history.size(), 3u);
        EXPECT_EQ(history[0], 1);
        EXPECT_NEAR(history[1], std::sqrt(5.0) / 7, 1e-6);
        EXPECT_NEAR(history[2], out.residual, 1e-6 * out.residual);

        // A tighter divergence tolerance is exceeded by both norms.
        solver.InitTol(0, 1e-6, 0.30);
        const Outcome<T> stopped = solve(solver, *A, {1, 0}, {0, 0});
        EXPECT_EQ(stopped.status, 3);
        EXPECT_EQ(stopped.iterations, 1);
        EXPECT_NEAR(stopped.residual, std::sqrt(5.0) / 7, tol<T>());
    }
}

TYPED_TEST(solvers, qmrcgstab_zero_rho_does_not_advance_the_variable_preconditioner)
{
    using T     = typename TypeParam::value_type;
    auto      A = this->make(from_dense(3, 3, Vec<T>{1, 0, 1, 1, 1, 0, 0, 1, 1}));
    Jacobi<T> first, second, third;
    CG<T>     inner;
    inner.Verbose(0);
    inner.InitMaxIter(0);
    rocalution::VariablePreconditioner<Matrix<T>, Vector<T>, T> variable;
    Solver<T>* sequence[] = {&first, &second, &third, &inner};
    variable.SetPreconditioner(4, sequence);

    QMRCGStab<T> solver;
    solver.Init(0, 0.55, 1e8, 10);
    set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, &variable);
    const Outcome<T> out = solve(solver, *A, {1, 0, 0}, {0, 0, 0});
    EXPECT_EQ(out.iterations, 1);
    EXPECT_EQ(out.status, 0);
    EXPECT_NEAR(out.residual, std::sqrt(3.0 / 8), tol<T>());

    // Step one used two Jacobi applications. Step two has rho = 0, so the
    // next application must still be Jacobi, not the zero-step CG.
    auto b = make_local_vector(*A, Vec<T>(3, 1));
    auto x = make_local_vector(*A, Vec<T>(3, 0));
    variable.SolveZeroSol(*b, x.get());
    EXPECT_EQ(values_of(*x), Vec<T>(3, 1));
}

TYPED_TEST(solvers, qmrcgstab_exact_half_step_does_not_advance_the_variable_preconditioner)
{
    using T     = typename TypeParam::value_type;
    auto      A = this->make(from_dense(2, 2, Vec<T>{1, 1, T(0.5), 1}));
    Jacobi<T> first, second, third;
    CG<T>     inner;
    inner.Verbose(0);
    inner.InitMaxIter(0);
    rocalution::VariablePreconditioner<Matrix<T>, Vector<T>, T> variable;
    Solver<T>* sequence[] = {&first, &second, &third, &inner};
    variable.SetPreconditioner(4, sequence);

    // The true norm 5/13 rejects the first estimate 1/sqrt(13). The next
    // alpha update solves the system and needs only the third Jacobi.
    QMRCGStab<T> solver;
    solver.Init(0, 0.3, 1e8, 10);
    set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, &variable);
    const Outcome<T> out = solve(solver, *A, {1, 0}, {0, 0});
    EXPECT_EQ(out.iterations, 2);
    EXPECT_TRUE(out.status == 1 || out.status == 2);
    expect_near(out.x, Vec<T>{2, -1}, tol<T>());
    EXPECT_LE(out.residual, tol<T>());

    // The zero-step CG must still be next, not the first Jacobi again.
    auto b = make_local_vector(*A, Vec<T>(2, 1));
    auto x = make_local_vector(*A, Vec<T>(2, 0));
    variable.SolveZeroSol(*b, x.get());
    EXPECT_EQ(values_of(*x), Vec<T>(2, 0));
}

TYPED_TEST(solvers, qmrcgstab_measures_the_final_residual_once_at_breakdown)
{
    using T = typename TypeParam::value_type;
    CountingMatrix<T> A;
    A.CloneFrom(*this->make(from_dense(3, 3, Vec<T>{1, 0, 1, 1, 1, 0, 0, 1, 1})));
    for(bool precond : {false, true})
    {
        SCOPED_TRACE(precond);
        // With rel=0.55 the first estimate (0.5) triggers a recheck.
        // Otherwise only the zero-rho breakdown reveals the true residual,
        // which can exceed the divergence threshold even if the estimate did not.
        for(const auto& [rel, div] :
            {std::pair{0.55, 1e8}, std::pair{0.0, 1e8}, std::pair{0.0, 0.55}})
        {
            SCOPED_TRACE(rel);
            SCOPED_TRACE(div);
            CopySolver<T> identity;
            QMRCGStab<T>  solver;
            solver.Init(0, rel, div, 10);
            solver.RecordResidualHistory();
            set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), A, precond ? &identity : nullptr);
            A.applications       = 0;
            const Outcome<T> out = solve(solver, A, {1, 0, 0}, {0, 0, 0});
            EXPECT_EQ(out.iterations, 1);
            EXPECT_EQ(out.status, std::sqrt(3.0 / 8) >= div ? 3 : 0);
            EXPECT_NEAR(out.residual, std::sqrt(3.0 / 8), tol<T>());
            EXPECT_EQ(A.applications, 4); // Initial Ax, Ap, Ar and final Ax.

            const auto history = recorded_residuals(solver);
            ASSERT_EQ(history.size(), 2u);
            EXPECT_EQ(history.front(), 1);
            EXPECT_NEAR(history.back(), out.residual, 1e-6);
        }
    }
}

TYPED_TEST(solvers, qmrcgstab_reports_convergence_only_for_a_small_true_residual)
{
    using T        = typename TypeParam::value_type;
    const Vec<T> D = {-1, -1, -1, 2, 0, 0, 1, 0, -1};
    const Vec<T> b = {0, 2, -1};
    auto         A = this->make(from_dense(3, 3, D));
    QMRCGStab<T> solver;
    solver.Init(0, 1e-6, 1e8, 60);
    set_up(solver, method<QMRCGStab<T>>("QMRCGStab"), *A, nullptr);

    // Rounding can make omega zero in the third iteration, or the solve can finish.
    const Outcome<T> out = solve(solver, *A, b, Vec<T>(3, 0));
    const T          res = norm(residual(D, b, out.x));
    ASSERT_TRUE(std::isfinite(res));
    EXPECT_NEAR(out.residual, res, tol<T>());
    if(out.status == 1 || out.status == 2)
    {
        EXPECT_LE(out.residual, 1e-6 * norm(b));
    }
}

TYPED_TEST(solvers, the_defaults_of_solver_build_rebuild_and_clear_its_state)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(4);
    const Vec<T> b   = rhs<T>(4);
    auto         A   = this->make(ref);

    CopySolver<T> solver;
    solver.Verbose(2);
    EXPECT_EQ(solver.verbosity(), 2);
    solver.SetOperator(*A);
    solver.Own(new Jacobi<T>);
    solver.Build();
    EXPECT_TRUE(solver.built());
    EXPECT_TRUE(solver.has_preconditioner());

    solver.MoveToHost();
    solver.MoveToAccelerator();
    solver.Sync();
    auto rhs_vector = make_local_vector(*A, b);
    auto x          = make_local_vector(*A, Vec<T>(4, 1));
    solver.SolveZeroSol(*rhs_vector, x.get());
    EXPECT_EQ(values_of(*x), b);

    solver.Build();
    EXPECT_TRUE(solver.built());
    solver.ReBuildNumeric();
    EXPECT_TRUE(solver.built());
    const bool kept = solver.has_preconditioner() && solver.has_operator();

    solver.Clear();
    EXPECT_FALSE(solver.built());
    EXPECT_FALSE(solver.has_preconditioner());

    KNOWN_BUG("Build and ReBuildNumeric of a built solver call Clear, which deletes the "
              "preconditioner and drops the operator");
    EXPECT_TRUE(kept);
}

TYPED_TEST(solvers, reset_operator_solves_with_the_new_operator)
{
    using T            = typename TypeParam::value_type;
    const Csr<T> first = spd<T>(8);
    const Csr<T> second
        = transformed(spd<T>(8), [](int i, int j, T v) { return i == j ? v + 3 : v; });
    const Vec<T> b = rhs<T>(8);
    auto         A = this->make(first);
    auto         B = this->make(second);

    CG<T> solver;
    solver.Init(0.0, solver_tol<T>(1e-12), 1e8, 100);
    set_up(solver, method<CG<T>>("CG"), *A, nullptr);
    solver.ResetOperator(*B);
    expect_near(solve(solver, *B, b, Vec<T>(8, 0)).x,
                dense_solve(dense(second), b),
                solution_tol(dense(second), b, Vec<T>(8, 0), solver_tol<T>(1e-12)));
}

TYPED_TEST(solvers, a_solver_built_on_one_backend_solves_after_moving_to_the_other)
{
    using T = typename TypeParam::value_type;
    if(!available(Backend::Accelerator))
    {
        GTEST_SKIP() << "no accelerator available";
    }
    const Backend other = this->backend() == Backend::Host ? Backend::Accelerator : Backend::Host;
    const int     n     = 16;

    for(const Problem<T>& p : problems<T>(n))
    {
        for(bool precond : {false, true})
        {
            if(p.method.needs_preconditioner && !precond)
            {
                continue;
            }
            SCOPED_TRACE(trace(p.method, precond));
            auto         A = make_local_matrix(other, p.A);
            const Vec<T> b = rhs<T>(n);

            Jacobi<T> jacobi;
            auto      solver = p.method.make();
            solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
            if(this->backend() == Backend::Host)
            {
                solver->MoveToHost();
            }
            else
            {
                solver->MoveToAccelerator();
            }
            set_up(*solver, p.method, *A, precond ? &jacobi : nullptr);

            if(this->backend() == Backend::Host)
            {
                A->MoveToHost();
                solver->MoveToHost();
            }
            else
            {
                A->MoveToAccelerator();
                solver->MoveToAccelerator();
            }

            const Outcome<T> out = solve(*solver, *A, b, Vec<T>(n, 0));
            EXPECT_TRUE(out.status == 1 || out.status == 2) << "status " << out.status;
            expect_near(
                out.x,
                dense_solve(dense(p.A), b),
                solution_tol(dense(p.A), b, Vec<T>(n, 0), solver_tol<T>(1e-12), 2, precond));
        }
    }
}

TYPED_TEST(solvers, asynchronous_build_solves_on_the_accelerator_after_sync)
{
    using T = typename TypeParam::value_type;
    if(this->backend() != Backend::Accelerator)
    {
        GTEST_SKIP() << "the asynchronous build moves to the accelerator";
    }
    const Csr<T> ref = spd<T>(8);
    const Vec<T> b   = rhs<T>(8);

    for(const Method<T>& m : {method<CG<T>>("CG"), with_basis<GMRES<T>>("GMRES", 30)})
    {
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(trace(m, precond));
            auto      A = make_local_matrix(Backend::Host, ref);
            Jacobi<T> jacobi;
            auto      solver = m.make();
            solver->Verbose(0);
            solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 100);
            solver->SetOperator(*A);
            if(precond)
            {
                solver->SetPreconditioner(jacobi);
            }
            solver->BuildMoveToAcceleratorAsync();
            A->MoveToAccelerator();
            solver->Sync();
            if(!precond)
            {
                solver->BuildMoveToAcceleratorAsync();
                solver->Sync();
            }

            const Outcome<T> out = solve(*solver, *A, b, Vec<T>(8, 0));
            EXPECT_EQ(out.status, 2);
            expect_near(
                out.x,
                dense_solve(dense(ref), b),
                solution_tol(dense(ref), b, Vec<T>(8, 0), solver_tol<T>(1e-12), 2, precond));
        }
    }
}

TYPED_TEST(solvers, fixed_point_iterates_follow_the_relaxed_richardson_recurrence)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x0  = start<T>(8);
    const Op<T>  M   = preconditioner(D, true);
    auto         A   = this->make(ref);

    for(double omega : {1.0, 0.5})
    {
        for(bool smoother : {false, true})
        {
            for(int k = 0; k <= 3; ++k)
            {
                SCOPED_TRACE(std::string(smoother ? "smoother" : "solver") + ", omega "
                             + std::to_string(omega) + ", " + std::to_string(k) + " iterations");
                Jacobi<T>     jacobi;
                FixedPoint<T> solver;
                if(smoother)
                {
                    solver.FlagSmoother();
                }
                if(omega != 1.0)
                {
                    solver.SetRelaxation(omega);
                }
                solver.Init(0.0, 0.0, 1e8, k);
                set_up(solver, fixed_point<T>(), *A, &jacobi);

                const Outcome<T> out = solve(solver, *A, b, x0);
                expect_near(out.x, richardson_iterate(D, b, x0, k, M, omega), tol<T>());
                if(k > 0)
                {
                    // A smoother computes no residuals
                    EXPECT_EQ(out.status, smoother ? 0 : 4);
                    auto rhs_vector = make_local_vector(*A, b);
                    auto x          = make_local_vector(*A, Vec<T>(8, 1000));
                    solver.SolveZeroSol(*rhs_vector, x.get());
                    expect_near(values_of(*x),
                                richardson_iterate(D, b, Vec<T>(8, 0), k, M, omega),
                                tol<T>());
                }
            }
        }
    }
}

TYPED_TEST(solvers, fixed_point_recomputes_the_residual_for_a_coo_only_hyb_matrix)
{
    using T = typename TypeParam::value_type;
    auto A  = make_coo_only_hyb(this->backend(), 1, T(1));
    ASSERT_NE(A, nullptr);

    // Adding Ax to the previous residual would give |1 - (1 + 0.25)|
    // and falsely satisfy the relative tolerance.
    CopySolver<T> identity;
    FixedPoint<T> solver;
    solver.SetRelaxation(0.25);
    solver.Init(0, 0.5, 1e8, 1);
    set_up(solver, fixed_point<T>(), *A, &identity);
    const Outcome<T> out = solve(solver, *A, {1}, {0});
    EXPECT_EQ(out.x[0], 0.25);
    EXPECT_EQ(out.iterations, 1);
    EXPECT_EQ(out.residual, 0.75);
    EXPECT_EQ(out.status, 4);
}

TYPED_TEST(solvers, fixed_point_reports_the_last_update_at_the_iteration_limit)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(from_dense(2, 2, Vec<T>{2, 1, 1, 2}));
    auto b  = make_local_vector(*A, Vec<T>{1, 0});
    for(int k : {1, 2, 5})
    {
        SCOPED_TRACE(k);
        Jacobi<T>     jacobi;
        FixedPoint<T> solver;
        solver.Init(0, 0, 1e8, k);
        solver.SetResidualNorm(3);
        set_up(solver, fixed_point<T>(), *A, &jacobi);

        // Each Jacobi update swaps the residual components and halves their magnitude.
        auto x = make_local_vector(*A, Vec<T>{2, -1});
        solver.Solve(*b, x.get());
        EXPECT_EQ(solver.GetSolverStatus(), 4);
        EXPECT_EQ(solver.GetIterationCount(), k);
        EXPECT_EQ(solver.GetCurrentResidual(), std::ldexp(2.0, -k));
        EXPECT_EQ(solver.GetAmaxResidualIndex(), k % 2);

        solver.SolveZeroSol(*b, x.get());
        EXPECT_EQ(solver.GetSolverStatus(), 4);
        EXPECT_EQ(solver.GetIterationCount(), k);
        EXPECT_EQ(solver.GetCurrentResidual(), std::ldexp(1.0, -k));
        EXPECT_EQ(solver.GetAmaxResidualIndex(), k % 2);

        // Convergence on the final update takes precedence over the iteration limit.
        solver.InitTol(std::ldexp(1.0, -k), 0, 1e8);
        solver.SolveZeroSol(*b, x.get());
        EXPECT_EQ(solver.GetIterationCount(), k);
        EXPECT_EQ(solver.GetSolverStatus(), 1);
    }
}

TYPED_TEST(solver_breakdown, linf_skips_extra_reductions_for_nonzero_norms_before_the_minimum)
{
    using T = typename TypeParam::value_type;
    struct CountingVector : Vector<T>
    {
        mutable int sums = 0;
        T           Asum() const override
        {
            ++sums;
            return Vector<T>::Asum();
        }
    };
    struct Probe : FixedPoint<T>
    {
        using Iterative<T>::CheckOnStop;
        using Iterative<T>::ComputeResidual_;
        using Iterative<T>::iter_ctrl_;
    };

    auto           A = this->make(diagonal(Vec<T>{1}));
    auto           b = make_local_vector(*A, Vec<T>{1});
    auto           x = make_local_vector(*A, Vec<T>{0});
    CountingVector residual;
    residual.CloneFrom(*b);
    Probe solver;
    solver.SetOperator(*A);
    solver.Verbose(0);
    solver.SetResidualNorm(3);
    solver.Init(0, 0.75, 1e8, 4, 5);
    ASSERT_TRUE(solver.iter_ctrl_.InitResidual(1));

    // The relative tolerance is met on every update, but only step four
    // may converge and needs the extra Asum to detect NaNs missed by Amax.
    for(int step = 1; step <= 4; ++step)
    {
        SCOPED_TRACE(step);
        const double expected = std::ldexp(1.0, -step);
        x->SetValues(T(1 - expected));
        residual.sums     = 0;
        const double norm = solver.ComputeResidual_(*b, *x, &residual, Probe::CheckOnStop);
        EXPECT_EQ(norm, expected);
        EXPECT_EQ(residual.sums, step == 4 ? 1 : 0);
        EXPECT_EQ(solver.iter_ctrl_.CheckResidual(norm), step == 4);

        // A confirmation must check for NaNs even before the minimum.
        EXPECT_EQ(solver.ComputeResidual_(*b, *x, &residual), expected);
        EXPECT_EQ(residual.sums, step == 4 ? 2 : 1);
    }
    EXPECT_EQ(solver.GetSolverStatus(), 2);
}

TYPED_TEST(solvers, fixed_point_and_qmrcgstab_reject_nan_in_the_initial_infinity_norm)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>{1, 1}));
    auto b  = make_local_vector(*A, Vec<T>{std::numeric_limits<T>::quiet_NaN(), 0});
    for(const Method<T>& m : {fixed_point<T>(), method<QMRCGStab<T>>("QMRCGStab")})
    {
        for(bool precond : {false, true})
        {
            if(m.needs_preconditioner && !precond)
            {
                continue;
            }
            SCOPED_TRACE(m.name);
            SCOPED_TRACE(precond);
            CopySolver<T> identity;
            auto          solver = m.make();
            solver->Init(0, 0, 1e8, 2, 4);
            solver->SetResidualNorm(3);
            set_up(*solver, m, *A, precond ? &identity : nullptr);
            auto x = make_local_vector(*A, Vec<T>{1, 2});
            solver->SolveZeroSol(*b, x.get());
            EXPECT_EQ(values_of(*x), Vec<T>(2, 0));
            EXPECT_EQ(solver->GetIterationCount(), 0);
            EXPECT_EQ(solver->GetSolverStatus(), 0);
            EXPECT_TRUE(std::isnan(solver->GetCurrentResidual()));
            EXPECT_EQ(solver->GetAmaxResidualIndex(), -1);
            EXPECT_EQ(identity.calls, 0);
        }
    }
}

TYPED_TEST(solvers, fixed_point_does_not_accept_a_nan_residual_in_the_infinity_norm)
{
    using T = typename TypeParam::value_type;
    struct CountingJacobi : Jacobi<T>
    {
        int  calls = 0;
        void Solve(const Vector<T>& rhs, Vector<T>* x) override
        {
            ++calls;
            Jacobi<T>::Solve(rhs, x);
        }
    };

    auto check = [&](const Csr<T>& ref, const Vec<T>& rhs, int minimum, double rel) {
        SCOPED_TRACE(minimum);
        SCOPED_TRACE(rel);
        auto           A = this->make(ref);
        auto           b = make_local_vector(*A, rhs);
        auto           x = make_local_vector(*A, Vec<T>(rhs.size(), 0));
        CountingJacobi jacobi;
        FixedPoint<T>  solver;
        solver.Init(0, rel, 1e8, minimum, std::max(1, minimum));
        solver.SetRelaxation(0.5);
        solver.SetResidualNorm(3);
        set_up(solver, fixed_point<T>(), *A, &jacobi);

        solver.Solve(*b, x.get());
        EXPECT_EQ(solver.GetSolverStatus(), 0);
        EXPECT_EQ(solver.GetIterationCount(), 1);
        EXPECT_TRUE(std::isnan(solver.GetCurrentResidual()));
        EXPECT_EQ(solver.GetAmaxResidualIndex(), -1);
        EXPECT_EQ(jacobi.calls, 1);

        // The same residual is now the initial residual, even for a mixed
        // vector whose finite component exceeds the absolute tolerance.
        solver.Solve(*b, x.get());
        EXPECT_EQ(solver.GetSolverStatus(), 0);
        EXPECT_EQ(solver.GetIterationCount(), 0);
        EXPECT_TRUE(std::isnan(solver.GetCurrentResidual()));
        EXPECT_EQ(solver.GetAmaxResidualIndex(), -1);
        EXPECT_EQ(jacobi.calls, 1);

        jacobi.calls = 0;
        solver.SolveZeroSol(*b, x.get());
        EXPECT_EQ(solver.GetSolverStatus(), 0);
        EXPECT_EQ(solver.GetIterationCount(), 1);
        EXPECT_TRUE(std::isnan(solver.GetCurrentResidual()));
        EXPECT_EQ(solver.GetAmaxResidualIndex(), -1);
        EXPECT_EQ(jacobi.calls, 1);
    };

    // Jacobi overflows both entries, so A x contains Inf - Inf. Amax can
    // report zero, but even below the minimum we must not take another step.
    const T d = std::numeric_limits<T>::min();
    for(int minimum : {0, 1, 2})
    {
        check(from_dense(2, 2, Vec<T>{d, -1, -1, d}), {8, 8}, minimum, 0.25);
    }

    // Put the finite component first so Amax can return 1 on either backend.
    // At the iteration limit 1/8 meets only the looser tolerance.
    for(double rel : {0.25, 0.1})
    {
        check(from_dense(3, 3, Vec<T>{1, 0, 0, 0, d, -1, 0, -1, d}), {2, 8, 8}, 1, rel);
    }
}

TYPED_TEST(solvers, fixed_point_solve_zero_sol_returns_zero_when_it_does_not_iterate)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    auto         A   = this->make(ref);

    struct Case
    {
        std::string name;
        bool        smoother;
        int         max_iter;
        Vec<T>      b;
    };
    for(const Case& c : {Case{"zero right-hand side", false, 10, Vec<T>(8, 0)},
                         Case{"no iterations", false, 0, rhs<T>(8)},
                         Case{"smoother without sweeps", true, 0, rhs<T>(8)}})
    {
        SCOPED_TRACE(c.name);
        Jacobi<T>     jacobi;
        FixedPoint<T> solver;
        if(c.smoother)
        {
            solver.FlagSmoother();
        }
        solver.Init(0.0, 0.0, 1e8, c.max_iter);
        set_up(solver, fixed_point<T>(), *A, &jacobi);

        auto rhs_vector = make_local_vector(*A, c.b);
        auto x          = make_local_vector(*A, Vec<T>(8, 1000));
        solver.SolveZeroSol(*rhs_vector, x.get());
        EXPECT_EQ(values_of(*x), Vec<T>(8, 0));
        if(!c.smoother)
        {
            EXPECT_EQ(solver.GetSolverStatus(), c.max_iter == 0 ? 4 : 1);
            EXPECT_NEAR(solver.GetCurrentResidual(), norm(c.b), scaled_tol<T>(1e-14) * norm(c.b));
        }
    }
}

TYPED_TEST(solvers, fixed_point_solve_zero_sol_starts_the_inner_solver_from_zero)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>(4, 1)));
    auto b  = make_local_vector(*A, Vec<T>(4, 1));

    for(bool smoother : {false, true})
    {
        SCOPED_TRACE(smoother ? "smoother" : "solver");
        // With no iterations CG returns its initial guess unchanged.
        CG<T> inner;
        inner.Verbose(0);
        inner.Init(0.0, 1e-6, 1e8, 0);
        FixedPoint<T> outer;
        if(smoother)
        {
            outer.FlagSmoother();
        }
        outer.Init(0.0, 1e-6, 1e8, 1);
        set_up(outer, fixed_point<T>(), *A, &inner);

        auto x = make_local_vector(*A, Vec<T>(4, 1000));
        outer.SolveZeroSol(*b, x.get());
        EXPECT_EQ(values_of(*x), Vec<T>(4, 0));
        EXPECT_EQ(inner.GetIterationCount(), 0);
        EXPECT_EQ(inner.GetCurrentResidual(), 2);
    }
}

TYPED_TEST(solvers, variable_preconditioner_forwards_zero_start_and_advances_once)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(diagonal(Vec<T>(4, 1)));
    auto b  = make_local_vector(*A, Vec<T>(4, 1));

    for(bool smoother : {false, true})
    {
        SCOPED_TRACE(smoother ? "smoother" : "solver");
        CG<T>     inner;
        Jacobi<T> jacobi;
        inner.Verbose(0);
        inner.Init(0.0, 1e-6, 1e8, 0);
        rocalution::VariablePreconditioner<Matrix<T>, Vector<T>, T> variable;
        Solver<T>*                                                  sequence[] = {&inner, &jacobi};
        variable.SetPreconditioner(2, sequence);

        FixedPoint<T> outer;
        if(smoother)
        {
            outer.FlagSmoother();
        }
        outer.Init(0.0, 1e-6, 1e8, 1);
        set_up(outer, fixed_point<T>(), *A, &variable);

        // CG takes no steps, so its initial guess is observable in the output.
        auto x = make_local_vector(*A, Vec<T>(4, 1000));
        outer.SolveZeroSol(*b, x.get());
        EXPECT_EQ(values_of(*x), Vec<T>(4, 0));

        // Solve shares the same sequence: Jacobi, then CG with a nonzero start.
        variable.Solve(*b, x.get());
        EXPECT_EQ(values_of(*x), Vec<T>(4, 1));
        x->SetValues(1000);
        variable.Solve(*b, x.get());
        EXPECT_EQ(values_of(*x), Vec<T>(4, 1000));
    }
}

TYPED_TEST(solvers, fixed_point_smoothing_records_no_residuals)
{
    using T = typename TypeParam::value_type;
    auto A  = this->make(spd<T>(4));
    auto b  = make_local_vector(*A, rhs<T>(4));
    auto x  = make_local_vector(*A, Vec<T>(4, 0));

    Jacobi<T>     jacobi;
    FixedPoint<T> solver;
    solver.Init(0.0, 1e-6, 1e8, 0);
    solver.SetResidualNorm(3);
    solver.RecordResidualHistory();
    set_up(solver, fixed_point<T>(), *A, &jacobi);

    // A previous solve has recorded a real residual, even with zero iterations.
    solver.Solve(*b, x.get());
    EXPECT_GT(solver.GetCurrentResidual(), 0);
    EXPECT_GE(solver.GetAmaxResidualIndex(), 0);

    solver.FlagSmoother();
    for(int steps : {0, 1})
    {
        solver.InitMaxIter(steps);
        solver.Solve(*b, x.get());
        expect_no_measured_residual(solver);
        solver.SolveZeroSol(*b, x.get());
        expect_no_measured_residual(solver);
    }
}

TYPED_TEST(solvers, fixed_point_needs_a_preconditioner)
{
    using T         = typename TypeParam::value_type;
    auto          A = this->make(spd<T>(4));
    FixedPoint<T> solver;
    solver.SetOperator(*A);
    EXPECT_ASSERT_DEATH(solver.Build(), "precond_ != NULL");
}

TYPED_TEST(solvers, chebyshev_converges_with_bounds_of_the_spectrum)
{
    using T        = typename TypeParam::value_type;
    const Vec<T> b = rhs<T>(8);

    // Gershgorin bounds of A and of D^-1 A, for A scaled by s. The iteration does not
    // depend on the scale of the operator.
    for(double s : {1e-2, 1.0, 1e2})
    {
        const Csr<T> ref = transformed(spd<T>(8), [s](int, int, T v) { return T(s) * v; });
        auto         A   = this->make(ref);
        for(bool precond : {false, true})
        {
            SCOPED_TRACE(std::string(precond ? "with Jacobi" : "without preconditioner")
                         + ", scale " + std::to_string(s));
            Jacobi<T>    jacobi;
            Chebyshev<T> solver;
            solver.Set(precond ? 1.0 / 3.0 : s, precond ? 5.0 / 3.0 : 10.0 * s);
            solver.Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
            set_up(solver, method<Chebyshev<T>>("Chebyshev"), *A, precond ? &jacobi : nullptr);

            const Outcome<T> out = solve(solver, *A, b, Vec<T>(8, 0));
            EXPECT_EQ(out.status, 2);
            expect_near(
                out.x,
                dense_solve(dense(ref), b),
                solution_tol(dense(ref), b, Vec<T>(8, 0), solver_tol<T>(1e-12), 2, precond));
        }
    }
}

TYPED_TEST(solvers, chebyshev_replaces_a_lower_bound_that_is_not_positive)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x0  = start<T>(8);
    auto         A   = this->make(ref);

    // Also with the bounds swapped
    for(const auto& [lambda_min, lambda_max] : {std::make_pair(0.0, 10.0),
                                                std::make_pair(-1.0, 10.0),
                                                std::make_pair(10.0, 0.0),
                                                std::make_pair(10.0, -1.0)})
    {
        SCOPED_TRACE("Set(" + std::to_string(lambda_min) + ", " + std::to_string(lambda_max) + ")");
        Chebyshev<T> solver;
        solver.Set(lambda_min, lambda_max);
        solver.Init(0.0, 0.0, 1e8, 4);
        set_up(solver, method<Chebyshev<T>>("Chebyshev"), *A, nullptr);

        const Outcome<T> out = solve(solver, *A, b, x0);
        EXPECT_EQ(out.iterations, 4);
        expect_near(out.x,
                    chebyshev_iterate(D, b, x0, 4, identity<T>, 10.0 / 30.0, 10.0),
                    loose_tol<T>(1e-10));
    }

    // The bounds of LocalMatrix::Gershgorin() for a negative definite matrix
    const Csr<T> neg = transformed(ref, [](int, int, T v) { return -v; });
    auto         N   = this->make(neg);
    for(const auto& [lambda_min, lambda_max] :
        {std::make_pair(-10.0, 0.0), std::make_pair(0.0, -10.0)})
    {
        SCOPED_TRACE("Set(" + std::to_string(lambda_min) + ", " + std::to_string(lambda_max) + ")");
        Chebyshev<T> solver;
        solver.Set(lambda_min, lambda_max);
        solver.Init(0.0, 0.0, 1e8, 4);
        set_up(solver, method<Chebyshev<T>>("Chebyshev"), *N, nullptr);

        const Outcome<T> out = solve(solver, *N, b, x0);
        EXPECT_EQ(out.iterations, 4);
        expect_near(out.x,
                    chebyshev_iterate(dense(neg), b, x0, 4, identity<T>, -10.0, -10.0 / 30.0),
                    loose_tol<T>(1e-10));
    }
}

TYPED_TEST(solvers, chebyshev_rejects_bounds_that_are_not_finite_or_whose_segment_contains_0)
{
    using T          = typename TypeParam::value_type;
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // (0, 0) are the bounds of LocalMatrix::Gershgorin() for a matrix of zeros
    for(const auto& [lambda_min, lambda_max] : {std::make_pair(0.0, 0.0),
                                                std::make_pair(nan, 10.0),
                                                std::make_pair(1.0, nan),
                                                std::make_pair(1.0, inf),
                                                std::make_pair(-inf, inf)})
    {
        SCOPED_TRACE("Set(" + std::to_string(lambda_min) + ", " + std::to_string(lambda_max) + ")");
        Chebyshev<T> solver;
        EXPECT_FATAL_ERROR(solver.Set(lambda_min, lambda_max), "chebyshev\\.cpp");
    }
}

TYPED_TEST(solvers, chebyshev_iterates_follow_the_chebyshev_recurrence)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = spd<T>(8);
    const Vec<T> D   = dense(ref);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x0  = start<T>(8);
    auto         A   = this->make(ref);

    struct Case
    {
        std::string name;
        Vec<T>      x;
        Vec<T>      expected;
    };
    std::vector<Case> cases;
    for(bool precond : {false, true})
    {
        const double lambda_min = precond ? 1.0 / 3.0 : 1.0;
        const double lambda_max = precond ? 5.0 / 3.0 : 10.0;
        for(int k = 1; k <= 4; ++k)
        {
            const std::string name
                = std::string(precond ? "with Jacobi, " : "") + std::to_string(k) + " iterations";
            SCOPED_TRACE(name);
            Jacobi<T>    jacobi;
            Chebyshev<T> solver;
            solver.Set(lambda_min, lambda_max);
            solver.Init(0.0, 0.0, 1e8, k);
            set_up(solver, method<Chebyshev<T>>("Chebyshev"), *A, precond ? &jacobi : nullptr);

            const Outcome<T> out = solve(solver, *A, b, x0);
            EXPECT_EQ(out.iterations, k);
            EXPECT_EQ(out.status, 4);
            cases.push_back({name,
                             out.x,
                             chebyshev_iterate(
                                 D, b, x0, k, preconditioner(D, precond), lambda_min, lambda_max)});
        }
    }

    for(const Case& c : cases)
    {
        SCOPED_TRACE(c.name);
        expect_near(c.x, c.expected, loose_tol<T>(1e-10));
    }
}

namespace
{
    template <typename T>
    using Direct = rocalution::DirectLinearSolver<Matrix<T>, Vector<T>, T>;

    template <typename T>
    struct DirectCase
    {
        std::string                                 name;
        std::function<std::unique_ptr<Direct<T>>()> make;
        unsigned int                                format;
    };

    template <typename S, typename T = typename value_type_of<S>::type>
    DirectCase<T> direct(const std::string& name, unsigned int format)
    {
        return {name + " " + rocalution::_matrix_format_names[format],
                [] { return std::make_unique<S>(); },
                format};
    }

    template <typename T>
    Vec<T> direct_solve(Direct<T>& solver, const Matrix<T>& A, const Vec<T>& b)
    {
        auto rhs_vector = make_local_vector(A, b);
        auto x          = make_local_vector(A, Vec<T>(b.size(), 0));
        quietly([&] { solver.Solve(*rhs_vector, x.get()); });
        return values_of(*x);
    }
}

TYPED_TEST(solvers, direct_solvers_solve_exactly)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x   = dense_solve(dense(ref), b);

    for(const DirectCase<T>& c : {direct<LU<T>>("LU", rocalution::CSR),
                                  direct<LU<T>>("LU", rocalution::DENSE),
                                  direct<QR<T>>("QR", rocalution::CSR),
                                  direct<QR<T>>("QR", rocalution::DENSE),
                                  direct<Inversion<T>>("Inversion", rocalution::CSR),
                                  direct<Inversion<T>>("Inversion", rocalution::DENSE)})
    {
        SCOPED_TRACE(c.name);
        auto A      = make_local_matrix(this->backend(), ref, Format{c.format, 1});
        auto solver = c.make();
        solver->Verbose(0);
        solver->SetOperator(*A);
        quietly([&] { solver->Build(); });
        expect_near(direct_solve(*solver, *A, b), x, tol<T>());
    }
}

TYPED_TEST(solvers, lu_solves_with_the_iterative_triangular_solves)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> b   = rhs<T>(8);
    auto         A   = this->make(ref);

    for(bool use_tolerance : {false, true})
    {
        SCOPED_TRACE(use_tolerance ? "with tolerance" : "without tolerance");
        rocalution::SolverDescr descr;
        descr.SetTriSolverAlg(rocalution::TriSolverAlg_Iterative);
        descr.SetIterativeSolverMaxIteration(30);
        descr.SetIterativeSolverTolerance(solver_tol<T>(1e-15));
        if(use_tolerance)
        {
            descr.EnableIterativeSolverTolerance();
        }
        else
        {
            descr.DisableIterativeSolverTolerance();
        }

        LU<T> solver;
        solver.Verbose(0);
        solver.SetSolverDescriptor(descr);
        solver.SetOperator(*A);
        quietly([&] { solver.Build(); });
        expect_near(direct_solve(solver, *A, b), dense_solve(dense(ref), b), tol<T>());
    }
}

TYPED_TEST(solvers, direct_solvers_refactorize_and_move_between_backends)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> b   = rhs<T>(8);
    const Csr<T> scaled_ref
        = transformed(ref, [](int i, int j, T v) { return i == j ? 2 * v : v; });

    for(const DirectCase<T>& c : {direct<LU<T>>("LU", rocalution::CSR),
                                  direct<QR<T>>("QR", rocalution::CSR),
                                  direct<Inversion<T>>("Inversion", rocalution::CSR)})
    {
        SCOPED_TRACE(c.name);
        auto A      = this->make(ref);
        auto solver = c.make();
        solver->Verbose(0);
        solver->SetOperator(*A);
        quietly([&] { solver->Build(); });

        A->ScaleDiagonal(2.0);
        quietly([&] { solver->ReBuildNumeric(); });
        expect_near(direct_solve(*solver, *A, b), dense_solve(dense(scaled_ref), b), tol<T>());
        quietly([&] { solver->Build(); });
        expect_near(direct_solve(*solver, *A, b), dense_solve(dense(scaled_ref), b), tol<T>());

        if(available(Backend::Accelerator))
        {
            const Backend other
                = this->backend() == Backend::Host ? Backend::Accelerator : Backend::Host;
            for(Backend to : {other, this->backend()})
            {
                SCOPED_TRACE("moved to the " + backend_name(to));
                if(to == Backend::Host)
                {
                    A->MoveToHost();
                    quietly([&] { solver->MoveToHost(); });
                }
                else
                {
                    A->MoveToAccelerator();
                    quietly([&] { solver->MoveToAccelerator(); });
                }
                expect_near(
                    direct_solve(*solver, *A, b), dense_solve(dense(scaled_ref), b), tol<T>());
            }
        }
    }
}

TYPED_TEST(solvers, lu_moved_to_the_backend_it_is_on_still_solves)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> b   = rhs<T>(8);
    const Vec<T> x   = dense_solve(dense(ref), b);

    for(bool iterative : {false, true})
    {
        SCOPED_TRACE(iterative ? "iterative triangular solves" : "default triangular solves");
        auto  A = this->make(ref);
        LU<T> solver;
        solver.Verbose(0);
        if(iterative)
        {
            rocalution::SolverDescr descr;
            descr.SetTriSolverAlg(rocalution::TriSolverAlg_Iterative);
            descr.SetIterativeSolverMaxIteration(30);
            descr.DisableIterativeSolverTolerance();
            solver.SetSolverDescriptor(descr);
        }
        solver.SetOperator(*A);
        solver.Build();
        if(this->backend() == Backend::Host)
        {
            solver.MoveToHost();
        }
        else
        {
            solver.MoveToAccelerator();
        }
        expect_near(direct_solve(solver, *A, b), x, tol<T>());
    }
}

TYPED_TEST(solvers, direct_solvers_cleared_and_moved_before_the_build_solve_exactly)
{
    using T          = typename TypeParam::value_type;
    const Csr<T> ref = nonsymmetric<T>(8);
    const Vec<T> b   = rhs<T>(8);

    for(const DirectCase<T>& c : {direct<LU<T>>("LU", rocalution::CSR),
                                  direct<QR<T>>("QR", rocalution::CSR),
                                  direct<Inversion<T>>("Inversion", rocalution::CSR)})
    {
        SCOPED_TRACE(c.name);
        auto A      = this->make(ref);
        auto solver = c.make();
        solver->Verbose(0);
        solver->Clear();
        solver->MoveToAccelerator();
        solver->MoveToHost();
        solver->SetOperator(*A);
        quietly([&] { solver->Build(); });
        expect_near(direct_solve(*solver, *A, b), dense_solve(dense(ref), b), tol<T>());
    }
}

// MixedPrecisionDC keeps the operator and the vectors of the outer solver on the host and
// always moves the inner solver to the accelerator when there is one, so it has no
// backend parameter
namespace
{
    using MixedPrecision = rocalution::MixedPrecisionDC<Matrix<double>,
                                                        Vector<double>,
                                                        double,
                                                        LocalMatrix<float>,
                                                        LocalVector<float>,
                                                        float>;

    // MixedPrecisionDC reports its steps regardless of its verbosity
    Outcome<double> quiet_solve(Iterative<double>&    solver,
                                const Matrix<double>& A,
                                const Vec<double>&    b,
                                const Vec<double>&    x0)
    {
        return quietly([&] { return solve(solver, A, b, x0); });
    }
}

TEST(solvers_mixed_precision, defect_correction_reaches_double_accuracy_with_a_float_solver)
{
    const Csr<double> ref = nonsymmetric<double>(16);
    const Vec<double> b   = rhs(16);
    auto              A   = make_local_matrix(Backend::Host, ref);

    rocalution::Jacobi<LocalMatrix<float>, LocalVector<float>, float> jacobi;
    rocalution::GMRES<LocalMatrix<float>, LocalVector<float>, float>  inner;
    inner.Verbose(0);
    inner.Init(0.0, 1e-4, 1e8, 100);
    inner.SetPreconditioner(jacobi);

    MixedPrecision solver;
    solver.Verbose(0);
    solver.Init(0.0, 1e-13, 1e8, 20);
    solver.SetOperator(*A);
    solver.Set(inner);
    quietly([&] { solver.ReBuildNumeric(); });

    const Outcome<double> out = quiet_solve(solver, *A, b, Vec<double>(16, 0.0));
    EXPECT_EQ(out.status, 2);
    expect_near(out.x, dense_solve(dense(ref), b), 1e-11);

    // The moves do nothing: the inner solver stays on the accelerator
    quietly([&] {
        solver.MoveToAccelerator();
        solver.MoveToHost();
    });
    quietly([&] { solver.ReBuildNumeric(); });
    expect_near(
        quiet_solve(solver, *A, b, Vec<double>(16, 0.0)).x, dense_solve(dense(ref), b), 1e-11);

    const Outcome<double> zero
        = quiet_solve(solver, *A, Vec<double>(16, 0.0), Vec<double>(16, 0.0));
    EXPECT_EQ(zero.x, Vec<double>(16, 0.0));
    EXPECT_EQ(zero.iterations, 0);
    EXPECT_EQ(zero.status, 1);
}

TEST(solvers_mixed_precision, build_of_a_built_solver_builds_it_again)
{
    const Csr<double> ref = nonsymmetric<double>(16);
    const Vec<double> b   = rhs(16);

    KNOWN_BUG("Build of a built MixedPrecisionDC clears its inner solver, then asserts it");

    expect_in_child([&] {
        auto A = make_local_matrix(Backend::Host, ref);

        rocalution::LU<LocalMatrix<float>, LocalVector<float>, float> inner;
        inner.Verbose(0);

        MixedPrecision solver;
        solver.Verbose(0);
        solver.Init(0.0, 1e-13, 1e8, 20);
        solver.SetOperator(*A);
        solver.Set(inner);
        quietly([&] { solver.Build(); });
        quietly([&] { solver.Build(); });

        const Outcome<double> out = quiet_solve(solver, *A, b, Vec<double>(16, 0.0));
        EXPECT_EQ(out.status, 2);
        expect_near(out.x, dense_solve(dense(ref), b), 1e-11);
    });
}

TEST(solvers_mixed_precision, rebuild_numeric_takes_new_matrix_values)
{
    const Csr<double> ref = nonsymmetric<double>(16);
    const Vec<double> b   = rhs(16);
    auto              A   = make_local_matrix(Backend::Host, ref);

    rocalution::LU<LocalMatrix<float>, LocalVector<float>, float> inner;
    inner.Verbose(0);

    MixedPrecision solver;
    solver.Verbose(0);
    solver.Init(0.0, 1e-13, 1e8, 20);
    solver.SetOperator(*A);
    solver.Set(inner);
    quietly([&] { solver.Build(); });
    quiet_solve(solver, *A, b, Vec<double>(16, 0.0));

    A->ScaleDiagonal(2.0);
    quietly([&] { solver.ReBuildNumeric(); });
    const Outcome<double> out = quiet_solve(solver, *A, b, Vec<double>(16, 0.0));
    EXPECT_EQ(out.status, 2);
    expect_near(out.x,
                dense_solve(dense(transformed(
                                ref, [](int i, int j, double v) { return i == j ? 2.0 * v : v; })),
                            b),
                1e-11);
}

TEST(solvers_mixed_precision, rebuild_numeric_takes_the_values_of_a_reset_operator)
{
    const Csr<double> ref = nonsymmetric<double>(16);
    const Csr<double> changed
        = transformed(ref, [](int i, int j, double v) { return i == j ? 2.0 * v : v; });
    const Vec<double> b = rhs(16);
    auto              A = make_local_matrix(Backend::Host, ref);
    auto              B = make_local_matrix(Backend::Host, changed);

    rocalution::LU<LocalMatrix<float>, LocalVector<float>, float> inner;
    inner.Verbose(0);

    MixedPrecision solver;
    solver.Verbose(0);
    solver.Init(0.0, 1e-13, 1e8, 20);
    solver.SetOperator(*A);
    solver.Set(inner);
    quietly([&] { solver.Build(); });

    solver.ResetOperator(*B);
    quietly([&] { solver.ReBuildNumeric(); });
    const Outcome<double> out = quiet_solve(solver, *B, b, Vec<double>(16, 0.0));
    EXPECT_EQ(out.status, 2);
    expect_near(out.x, dense_solve(dense(changed), b), 1e-11);
}

// The low precision matrix keeps its structure, so ReBuildNumeric() takes only the
// values of an operator of the same sizes and sparsity pattern
TEST(solvers_mixed_precision_DeathTest,
     rebuild_numeric_of_an_operator_with_another_number_of_entries_ends_the_program)
{
    auto A = make_local_matrix(Backend::Host, nonsymmetric<double>(16));
    auto B = make_local_matrix(Backend::Host, diagonal(Vec<double>(16, 1.0)));

    rocalution::LU<LocalMatrix<float>, LocalVector<float>, float> inner;
    inner.Verbose(0);

    MixedPrecision solver;
    solver.Verbose(0);
    solver.SetOperator(*A);
    solver.Set(inner);
    quietly([&] { solver.Build(); });

    solver.ResetOperator(*B);
    EXPECT_ASSERT_DEATH(solver.ReBuildNumeric(), "GetLocalNnz");
}

// The identity and the reversal have the same row offsets but other columns
TEST(solvers_mixed_precision_DeathTest,
     rebuild_numeric_of_an_operator_with_another_pattern_ends_the_program)
{
    Csr<double> reversal(16);
    for(int i = 0; i < 16; ++i)
    {
        reversal.add(15 - i, 1.0);
        reversal.end_row();
    }

    auto A = make_local_matrix(Backend::Host, diagonal(Vec<double>(16, 1.0)));
    auto B = make_local_matrix(Backend::Host, reversal);

    rocalution::LU<LocalMatrix<float>, LocalVector<float>, float> inner;
    inner.Verbose(0);

    MixedPrecision solver;
    solver.Verbose(0);
    solver.SetOperator(*A);
    solver.Set(inner);
    quietly([&] { solver.Build(); });

    solver.ResetOperator(*B);
    EXPECT_ASSERT_DEATH(solver.ReBuildNumeric(), "col_l");
}

TEST(solvers_mixed_precision, one_iteration_is_one_defect_correction)
{
    const Csr<double> ref = nonsymmetric<double>(16);
    const Vec<double> b   = rhs(16);
    const Vec<double> x   = dense_solve(dense(ref), b);
    auto              A   = make_local_matrix(Backend::Host, ref);

    rocalution::LU<LocalMatrix<float>, LocalVector<float>, float> inner;
    inner.Verbose(0);

    MixedPrecision solver;
    solver.Verbose(1);
    solver.Init(0.0, 0.0, 1e8, 1);
    solver.SetOperator(*A);
    solver.Set(inner);
    quietly([&] { solver.Build(); });

    testing::internal::CaptureStdout();
    const Outcome<double> out    = solve(solver, *A, b, Vec<double>(16, 0.0));
    const std::string     output = testing::internal::GetCapturedStdout();
    EXPECT_NE(output.find("MixedPrecisionDC [64bit-32bit] solver starts"), std::string::npos);
    EXPECT_NE(output.find("LU solver"), std::string::npos);
    EXPECT_EQ(out.status, 4);
    EXPECT_EQ(out.iterations, 1);
    expect_near(out.x, x, 1e-5);

    solver.InitMaxIter(0);
    const Vec<double> x0      = start<double>(16);
    const auto        initial = quietly([&] { return solve(solver, *A, b, x0); });
    EXPECT_EQ(initial.x, x0);
    EXPECT_EQ(initial.iterations, 0);
    EXPECT_EQ(initial.status, 4);
}

TEST(solvers_mixed_precision, clear_and_moves_before_the_build_keep_the_inner_solver)
{
    const Csr<double> ref = nonsymmetric<double>(16);
    const Vec<double> b   = rhs(16);
    auto              A   = make_local_matrix(Backend::Host, ref);

    rocalution::LU<LocalMatrix<float>, LocalVector<float>, float> inner;
    inner.Verbose(0);

    MixedPrecision solver;
    solver.Verbose(0);
    solver.Init(0.0, 1e-13, 1e8, 20);
    solver.SetOperator(*A);
    solver.Set(inner);
    solver.Clear();
    solver.MoveToAccelerator();
    solver.MoveToHost();
    quietly([&] { solver.Build(); });

    const Outcome<double> out = quiet_solve(solver, *A, b, Vec<double>(16, 0.0));
    EXPECT_EQ(out.status, 2);
    expect_near(out.x, dense_solve(dense(ref), b), 1e-11);
}

TEST(solver_descriptor, copies_and_assignments_take_every_setting)
{
    rocalution::SolverDescr descr;
    descr.SetTriSolverAlg(rocalution::TriSolverAlg_Iterative);
    descr.SetIterativeSolverMaxIteration(7);
    descr.SetIterativeSolverTolerance(1e-3);
    descr.EnableIterativeSolverTolerance();

    const rocalution::SolverDescr copy(descr);
    rocalution::SolverDescr       assigned;
    assigned                              = descr;
    const rocalution::SolverDescr& itself = assigned;
    assigned                              = itself;

    for(const rocalution::SolverDescr* d : {&copy, &itself})
    {
        EXPECT_EQ(d->GetTriSolverAlg(), rocalution::TriSolverAlg_Iterative);
        EXPECT_EQ(d->GetIterativeSolverMaxIteration(), 7);
        EXPECT_EQ(d->GetIterativeSolverTolerance(), 1e-3);
        EXPECT_TRUE(d->GetIterativeSolverUseTolerance());
    }
}

TEST(iteration_control, early_exit_reports_the_new_initial_residual)
{
    rocalution::IterationControl control;
    control.Verbose(0);
    control.Init(0.5, 0, 1e8, 10);
    ASSERT_TRUE(control.InitResidual(4, 1));
    EXPECT_EQ(control.GetAmaxResidualIndex(), 1);
    ASSERT_FALSE(control.CheckResidualNoCount(3, 2));
    EXPECT_EQ(control.GetAmaxResidualIndex(), 2);
    EXPECT_EQ(control.GetIterationCount(), 0);
    ASSERT_FALSE(control.CheckResidual(2, 3));

    EXPECT_FALSE(control.InitResidual(0.25));
    EXPECT_EQ(control.GetCurrentResidual(), 0.25);
    EXPECT_EQ(control.GetAmaxResidualIndex(), -1);
    EXPECT_EQ(control.GetIterationCount(), 0);
    EXPECT_EQ(control.GetSolverStatus(), 1);
}

TEST(iteration_control, init_replaces_both_iteration_limits_together)
{
    rocalution::IterationControl control;
    control.Init(0, 1e-6, 1e8, 2, 5);
    control.Init(0, 1e-6, 1e8, 10, 100);
    EXPECT_EQ(control.GetMinimumIterations(), 10);
    EXPECT_EQ(control.GetMaximumIterations(), 100);

    control.Init(0, 1e-6, 1e8, 0, 5);
    EXPECT_EQ(control.GetMinimumIterations(), 0);
    EXPECT_EQ(control.GetMaximumIterations(), 5);
    EXPECT_ASSERT_DEATH(control.Init(0, 1e-6, 1e8, -1, 5), "min >= 0");
    EXPECT_ASSERT_DEATH(control.Init(0, 1e-6, 1e8, 3, 2), "min <= max");
}

TEST(iteration_control, a_new_minimum_defers_absolute_convergence_for_nonzero_residuals)
{
    rocalution::IterationControl control;
    control.Verbose(0);
    control.Init(0.5, 0, 1e8, 0, 1);
    control.Init(0.5, 0, 1e8, 2, 5);
    ASSERT_TRUE(control.InitResidual(0.25));
    EXPECT_FALSE(control.CheckResidual(0.125));
    EXPECT_EQ(control.GetSolverStatus(), 0);
    EXPECT_TRUE(control.CheckResidual(0.0625));
    EXPECT_EQ(control.GetIterationCount(), 2);
    EXPECT_EQ(control.GetSolverStatus(), 1);

    EXPECT_FALSE(control.InitResidual(0));
    EXPECT_EQ(control.GetIterationCount(), 0);
    EXPECT_EQ(control.GetSolverStatus(), 1);
}

TEST(iteration_control, unindexed_residual_checks_clear_the_previous_index)
{
    rocalution::IterationControl control;
    control.Verbose(0);
    ASSERT_TRUE(control.InitResidual(4, 1));
    EXPECT_FALSE(control.CheckResidualNoCount(3));
    EXPECT_EQ(control.GetAmaxResidualIndex(), -1);
    EXPECT_EQ(control.GetIterationCount(), 0);
    EXPECT_FALSE(control.CheckResidual(2, 3));
    EXPECT_EQ(control.GetAmaxResidualIndex(), 3);
    EXPECT_FALSE(control.CheckResidual(1));
    EXPECT_EQ(control.GetAmaxResidualIndex(), -1);
    EXPECT_EQ(control.GetIterationCount(), 2);
}

TEST(iteration_control, status_omits_the_relative_value_for_an_exact_initial_guess)
{
    rocalution::IterationControl control;
    control.Verbose(0);
    control.Init(0, 0, 1e8, 0);
    ASSERT_FALSE(control.InitResidual(0));
    const std::string exact = logged([&] { control.PrintStatus(); });
    EXPECT_NE(exact.find("ABSOLUTE criteria"), std::string::npos);
    EXPECT_EQ(exact.find("rel val="), std::string::npos);

    ASSERT_FALSE(control.InitResidual(1));
    const std::string limited = logged([&] { control.PrintStatus(); });
    EXPECT_NE(limited.find("MAX ITER criteria"), std::string::npos);
    EXPECT_NE(limited.find("rel val=1"), std::string::npos);
}

TEST(iteration_control, a_recomputed_residual_supersedes_estimated_convergence)
{
    rocalution::IterationControl control;
    control.Verbose(0);
    ASSERT_TRUE(control.InitResidual(1));
    EXPECT_TRUE(control.CheckResidual(0));
    EXPECT_EQ(control.GetSolverStatus(), 1);
    EXPECT_FALSE(control.CheckResidualNoCount(0.125));
    EXPECT_EQ(control.GetSolverStatus(), 0);
    EXPECT_EQ(control.GetIterationCount(), 1);
    EXPECT_EQ(control.GetCurrentResidual(), 0.125);

    for(double res :
        {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        ASSERT_TRUE(control.InitResidual(1));
        ASSERT_TRUE(control.CheckResidual(1e-8));
        ASSERT_EQ(control.GetSolverStatus(), 2);
        EXPECT_TRUE(control.CheckResidualNoCount(res));
        EXPECT_EQ(control.GetSolverStatus(), 0);
        EXPECT_EQ(control.GetIterationCount(), 1);
    }
}

TEST(iteration_control, non_finite_values_are_reported_and_stop_the_iteration)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    rocalution::IterationControl control;
    control.Verbose(0);
    testing::internal::CaptureStdout();
    control.Init(inf, nan, inf, 2, 5);
    std::string out = testing::internal::GetCapturedStdout();
    EXPECT_NE(out.find("Abs tol = inf"), std::string::npos);
    EXPECT_NE(out.find("Rel tol = nan"), std::string::npos);
    EXPECT_NE(out.find("Div tol = inf"), std::string::npos);
    EXPECT_EQ(control.GetMinimumIterations(), 2);
    EXPECT_EQ(control.GetMaximumIterations(), 5);

    for(double res : {inf, nan})
    {
        SCOPED_TRACE("residual " + std::to_string(res));
        testing::internal::CaptureStdout();
        EXPECT_FALSE(control.InitResidual(res));
        EXPECT_TRUE(control.CheckResidualNoCount(res));
        EXPECT_EQ(control.GetIterationCount(), 0);
        EXPECT_TRUE(control.CheckResidual(res));
        out = testing::internal::GetCapturedStdout();
        EXPECT_NE(out.find("Residual = "), std::string::npos);
        EXPECT_EQ(control.GetIterationCount(), 1);
        EXPECT_EQ(control.GetSolverStatus(), 0);
    }
}

// LocalStencil exists on the host only
namespace
{
    template <typename P>
    class solvers_stencil : public TypedBackendTest<P>
    {
    };
}

TYPED_TEST_SUITE(solvers_stencil, HostOnly<RealTypes>, TypedName);

TYPED_TEST(solvers_stencil, fixed_point_solves_the_one_point_laplace_stencil_in_one_step)
{
    using T       = typename TypeParam::value_type;
    using Stencil = rocalution::LocalStencil<T>;
    Stencil L(rocalution::Laplace2D);
    L.SetGrid(1);
    auto b = make_local_vector(L, Vec<T>{1});
    auto x = make_local_vector(L, Vec<T>{3});
    L.ApplyAdd(*b, T(2), x.get());
    EXPECT_EQ(values_of(*x), Vec<T>{11});
    L.Apply(*b, x.get());
    EXPECT_EQ(values_of(*x), Vec<T>{4});

    CopySolver<T, Stencil>                        identity;
    rocalution::FixedPoint<Stencil, Vector<T>, T> solver;
    solver.Verbose(0);
    solver.Init(0, 0, 1e8, 1);
    solver.SetRelaxation(T(0.25));
    solver.SetOperator(L);
    solver.SetPreconditioner(identity);
    solver.Build();
    solver.SolveZeroSol(*b, x.get());
    EXPECT_EQ(values_of(*x), Vec<T>{T(0.25)});
    EXPECT_EQ(solver.GetIterationCount(), 1);
    EXPECT_EQ(solver.GetSolverStatus(), 1);
    EXPECT_EQ(solver.GetCurrentResidual(), 0);
}

TYPED_TEST(solvers_stencil, krylov_solvers_and_chebyshev_solve_the_laplace_stencil)
{
    using T             = typename TypeParam::value_type;
    using Stencil       = rocalution::LocalStencil<T>;
    using StencilSolver = rocalution::IterativeLinearSolver<Stencil, Vector<T>, T>;

    const int s = 3;
    const int n = s * s;
    Vec<T>    D(n * n, 0);
    for(int i = 0; i < s; ++i)
    {
        for(int j = 0; j < s; ++j)
        {
            const int row    = i * s + j;
            D[row * n + row] = 4;
            if(i > 0)
            {
                D[row * n + row - s] = -1;
            }
            if(i + 1 < s)
            {
                D[row * n + row + s] = -1;
            }
            if(j > 0)
            {
                D[row * n + row - 1] = -1;
            }
            if(j + 1 < s)
            {
                D[row * n + row + 1] = -1;
            }
        }
    }
    const Vec<T> b = {1, 3, -2, 5, 0, -1, 4, 2, -3};
    const Vec<T> x = dense_solve(D, b);

    Stencil L(rocalution::Laplace2D);
    L.SetGrid(s);

    // The eigenvalues 4 - 2 cos(i pi / 4) - 2 cos(j pi / 4) take 5 distinct values
    const double c = std::cos(M_PI / (s + 1));
    struct Case
    {
        std::string                                     name;
        std::function<std::unique_ptr<StencilSolver>()> make;
        int                                             iterations;
    };
    const std::vector<Case> cases = {
        {"CG", [] { return std::make_unique<rocalution::CG<Stencil, Vector<T>, T>>(); }, 5},
        {"CR", [] { return std::make_unique<rocalution::CR<Stencil, Vector<T>, T>>(); }, 5},
        {"GMRES", [] { return std::make_unique<rocalution::GMRES<Stencil, Vector<T>, T>>(); }, 5},
        {"FGMRES", [] { return std::make_unique<rocalution::FGMRES<Stencil, Vector<T>, T>>(); }, 5},
        {"BiCGStab",
         [] { return std::make_unique<rocalution::BiCGStab<Stencil, Vector<T>, T>>(); },
         -1},
        {"IDR(2)", [] { return std::make_unique<rocalution::IDR<Stencil, Vector<T>, T>>(); }, -1},
        {"Chebyshev",
         [c] {
             auto solver = std::make_unique<rocalution::Chebyshev<Stencil, Vector<T>, T>>();
             solver->Set(4.0 - 4.0 * c, 4.0 + 4.0 * c);
             return solver;
         },
         -1}};

    for(const Case& k : cases)
    {
        SCOPED_TRACE(k.name);
        auto solver = k.make();
        solver->Verbose(0);
        solver->Init(0.0, solver_tol<T>(1e-12), 1e8, 1000);
        solver->SetOperator(L);
        if(auto idr_solver = dynamic_cast<rocalution::IDR<Stencil, Vector<T>, T>*>(solver.get()))
        {
            idr_solver->SetShadowSpace(2);
            idr_solver->SetRandomSeed(12345ULL);
        }
        solver->Build();

        auto rhs_vector = make_local_vector(L, b);
        auto result     = make_local_vector(L, Vec<T>(n, 0));
        solver->Solve(*rhs_vector, result.get());
        expect_near(values_of(*result), x, solution_tol(D, b, Vec<T>(n, 0), solver_tol<T>(1e-12)));
        if(k.iterations > 0)
        {
            EXPECT_EQ(solver->GetIterationCount(), k.iterations);
        }
    }
}

TYPED_TEST(solvers_stencil, clear_and_set_grid_resize_the_laplace_stencil)
{
    using T = typename TypeParam::value_type;
    rocalution::LocalStencil<T> L(rocalution::Laplace2D);
    L.SetGrid(3);
    EXPECT_EQ(L.GetNDim(), 2);
    EXPECT_EQ(L.GetM(), 9);
    EXPECT_EQ(L.GetN(), 9);
    EXPECT_NE(logged([&] { L.Info(); }).find("size=3"), std::string::npos);

    L.Clear();
    EXPECT_EQ(L.GetM(), 0);
    EXPECT_EQ(L.GetN(), 0);
    EXPECT_NE(logged([&] { L.Info(); }).find("size=0"), std::string::npos);

    // 4 x_ij minus the neighbours on the 2 x 2 grid, each node has two
    L.SetGrid(2);
    EXPECT_EQ(L.GetM(), 4);
    auto x = make_local_vector(L, Vec<T>{1, 2, 3, 4});
    auto y = make_local_vector(L, Vec<T>(4, 0));
    L.Apply(*x, y.get());
    EXPECT_EQ(values_of(*y), (Vec<T>{4 - 2 - 3, 8 - 1 - 4, 12 - 1 - 4, 16 - 2 - 3}));
}

// The library instantiates the complex solvers only with SUPPORT_COMPLEX
#ifdef SUPPORT_COMPLEX
namespace
{
    template <typename P>
    class solvers_complex : public TypedBackendTest<P>
    {
    };

    using ComplexTypes = testing::Types<cfloat, cdouble>;

    // Chebyshev with the bounds lambda_min and lambda_max reaches a relative residual of
    // 1e-5 on the diagonal system with the eigenvalues lambda. The error is then at most
    // 1e-5 |b| / min |lambda|, below 1e-4 for the systems of the tests.
    template <typename T>
    void expect_chebyshev_solves_diagonal(Backend       backend,
                                          const Vec<T>& lambda,
                                          T             lambda_min,
                                          T             lambda_max)
    {
        using R     = real_t<T>;
        const int n = static_cast<int>(lambda.size());
        Csr<T>    ref(n);
        Vec<T>    b(n), x(n);
        for(int i = 0; i < n; ++i)
        {
            ref.add(i, lambda[i]);
            ref.end_row();
            b[i] = T(1, static_cast<R>(i % 3));
            x[i] = b[i] / lambda[i];
        }
        auto A = make_local_matrix(backend, ref);

        Chebyshev<T> solver;
        solver.Set(lambda_min, lambda_max);
        solver.Init(0.0, 1e-5, 1e8, 100);
        set_up(solver, method<Chebyshev<T>>("Chebyshev"), *A, nullptr);

        const Outcome<T> out = solve(solver, *A, b, Vec<T>(n, 0));
        EXPECT_EQ(out.status, 2);
        for(int i = 0; i < n; ++i)
        {
            EXPECT_LT(std::abs(out.x[i] - x[i]), 1e-4) << "i = " << i;
        }
    }
}

TYPED_TEST_SUITE(solvers_complex, HostOnly<ComplexTypes>, TypedName);

TYPED_TEST(solvers_complex, chebyshev_replaces_real_bounds_of_complex_type)
{
    using T = typename TypeParam::value_type;
    using R = real_t<T>;

    // Bounds such as those of LocalMatrix::Gershgorin() for a Hermitian matrix, also
    // swapped. Without the replacement, the iteration does not converge.
    Vec<T> lambda;
    for(int i = 1; i <= 10; ++i)
    {
        lambda.push_back(static_cast<R>(i));
    }
    for(const auto& [lambda_min, lambda_max] :
        {std::make_pair(0.0, 10.0), std::make_pair(10.0, -1.0)})
    {
        SCOPED_TRACE("Set(" + std::to_string(lambda_min) + ", " + std::to_string(lambda_max) + ")");
        expect_chebyshev_solves_diagonal(TypeParam::backend,
                                         lambda,
                                         T(static_cast<R>(lambda_min)),
                                         T(static_cast<R>(lambda_max)));
    }
}

TYPED_TEST(solvers_complex, chebyshev_keeps_complex_bounds_whose_segment_does_not_contain_0)
{
    using T = typename TypeParam::value_type;
    using R = real_t<T>;

    // Eigenvalues on the segment from -0.1+2i to 4+2i, whose real parts have both signs.
    // With lambda_min replaced by lambda_max / 30, the iteration diverges.
    const T   lambda_min(static_cast<R>(-0.1), static_cast<R>(2));
    const T   lambda_max(static_cast<R>(4), static_cast<R>(2));
    const int n = 16;
    Vec<T>    lambda;
    for(int i = 0; i < n; ++i)
    {
        lambda.push_back(lambda_min
                         + (lambda_max - lambda_min) * static_cast<R>(i) / static_cast<R>(n - 1));
    }
    expect_chebyshev_solves_diagonal(TypeParam::backend, lambda, lambda_min, lambda_max);
}

TYPED_TEST(solvers_complex, chebyshev_rejects_complex_bounds_whose_segment_contains_0)
{
    using T = typename TypeParam::value_type;
    using R = real_t<T>;

    // The segment from -1+i to 2-2i passes through 0, the one from 0 to 1+i ends there
    const T      a(static_cast<R>(-1), static_cast<R>(1));
    const T      b(static_cast<R>(2), static_cast<R>(-2));
    const T      c(static_cast<R>(1), static_cast<R>(1));
    Chebyshev<T> solver;
    EXPECT_FATAL_ERROR(solver.Set(a, b), "chebyshev\\.cpp");
    EXPECT_FATAL_ERROR(solver.Set(T(0), c), "chebyshev\\.cpp");
}
#endif
