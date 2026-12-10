/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <Tensile/Tensile.hpp>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/ExactLogicLibrary.hpp>
#include <Tensile/SolutionLibrary.hpp>

namespace TensileLite
{

    TENSILELITEHOST_EXPORT Problem::~Problem()                 = default;
    TENSILELITEHOST_EXPORT Hardware::Hardware()                = default;
    TENSILELITEHOST_EXPORT Hardware::~Hardware()               = default;
    TENSILELITEHOST_EXPORT Solution::~Solution()               = default;
    TENSILELITEHOST_EXPORT SolutionAdapter::~SolutionAdapter() = default;

    SelectedSolutionsScope const*& SelectedSolutionsScope::innermost()
    {
        thread_local SelectedSolutionsScope const* scope = nullptr;
        return scope;
    }

    MatchedPredicateScope const*& MatchedPredicateScope::innermost()
    {
        thread_local MatchedPredicateScope const* scope = nullptr;
        return scope;
    }

    TilewrightRowOrder*& TilewrightRowOrder::slot()
    {
        thread_local TilewrightRowOrder* order = nullptr;
        return order;
    }

    template <typename MyProblem, typename MySolution>
    std::shared_ptr<SolutionLibrary<MyProblem, MySolution>>
        LoadLibraryFile(std::string const& filename)
    {
        return LoadLibraryFilePreload<MyProblem, MySolution>(filename, {});
    }

    template TENSILELITEHOST_EXPORT
        std::shared_ptr<SolutionLibrary<ContractionProblemGemm, ContractionSolution>>
        LoadLibraryFile<ContractionProblemGemm, ContractionSolution>(std::string const& filename);
} // namespace TensileLite
