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

// Linked into every gtest-based rocThrust test (see add_rocthrust_test in
// CMakeLists.txt). Registers a global test environment so the XNACK / GPU
// target / address sanitizer configuration check runs once, after GoogleTest
// has parsed its arguments and before the first test.

#include "xnack_config_check.hpp"

#include <gtest/gtest.h>

namespace
{
class XnackConfigCheckEnvironment : public ::testing::Environment
{
public:
  void SetUp() override
  {
    rocthrust_test::warn_on_xnack_config_mismatch();
  }
};

::testing::Environment* const xnack_config_check_environment =
  ::testing::AddGlobalTestEnvironment(new XnackConfigCheckEnvironment);
} // namespace
