// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl parser: source text -> resolved syntax tree (ast.h).
#pragma once

#include "jkl/ast.h"
#include "jkl/lex.h"

#include <string>
#include <string_view>

namespace jitkc::jkl
{

// Parses `src` into `chunk` (an empty chunk owned by the caller). The main function is a vararg function with one
// upvalue, _ENV. Throws SyntaxError; a nesting deeper than the state's call limit raises "C stack overflow" as a
// runtime error of the state (as for any other call depth).
void parseChunk(State* st, Chunk* chunk, std::string_view src, const std::string& chunkName);

} // namespace jitkc::jkl
