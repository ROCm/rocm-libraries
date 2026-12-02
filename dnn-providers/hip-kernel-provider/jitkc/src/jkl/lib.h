// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl library functions shared between library files.
#pragma once

#include "jkl/lua_api.h"

namespace jitkc::jkl
{

int tableSort(lua_State* l); // table.sort (sort_lua_derived.cpp)

} // namespace jitkc::jkl
