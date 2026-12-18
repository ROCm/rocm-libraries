// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Portions derived from Lua 5.4.7 (https://www.lua.org), ltablib.c: functions sort, auxsort, partition and
// sort_comp, adapted to jkl's embedding API. table.sort is not stable, and a kernel's output depends on the
// order it leaves elements that compare equal (the comparator says neither a < b nor b < a), so jkl sorts with
// the same algorithm and the same sequence of comparisons and swaps to give byte-identical results. Difference:
// Lua randomizes the pivot of a large partition that turned out unbalanced (clock() and time()); jkl keeps the
// middle element, so its sort is deterministic (identical to Lua's whenever Lua does not randomize).
// Listed in THIRD_PARTY_LICENSES.md.
//
// Copyright (C) 1994-2024 Lua.org, PUC-Rio.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
// to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions
// of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
// THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
// CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.
#include "jkl/api.h"
#include "jkl/lib.h"

#include <climits>

namespace jitkc::jkl
{

namespace
{

using IdxT = unsigned int;

// a < b, with the comparator (argument 2) or the < operator. a and b are stack indices (negative).
bool sortComp(jkl_State* l, int a, int b)
{
    jkl_step(l); // the < operator runs no kernel code, so charge each comparison to the budget
    if(jkl_isnil(l, 2))
    {
        return jkl_compare(l, a, b, JKL_OPLT) != 0;
    }
    jkl_pushvalue(l, 2);
    jkl_pushvalue(l, a - 1);
    jkl_pushvalue(l, b - 2);
    jkl_call(l, 2, 1);
    const bool res = jkl_toboolean(l, -1) != 0;
    jkl_pop(l, 1);
    return res;
}

// t[i] = value at the top; t[j] = value below it; pops both.
void set2(jkl_State* l, IdxT i, IdxT j)
{
    jkl_seti(l, 1, i);
    jkl_seti(l, 1, j);
}

// Partitions a[lo..up] around the pivot P at a[up - 1] (also on the stack top); returns P's final position.
IdxT partition(jkl_State* l, IdxT lo, IdxT up)
{
    IdxT i = lo;
    IdxT j = up - 1;
    for(;;)
    {
        // repeat ++i while a[i] < P
        while(jkl_geti(l, 1, ++i), sortComp(l, -1, -2))
        {
            if(i == up - 1)
            {
                jklL_error(l, "invalid order function for sorting");
            }
            jkl_pop(l, 1);
        }
        // repeat --j while P < a[j]
        while(jkl_geti(l, 1, --j), sortComp(l, -3, -1))
        {
            if(j < i)
            {
                jklL_error(l, "invalid order function for sorting");
            }
            jkl_pop(l, 1);
        }
        if(j < i)
        {
            jkl_pop(l, 1);
            set2(l, up - 1, i);
            return i;
        }
        set2(l, i, j);
    }
}

void auxSort(jkl_State* l, IdxT lo, IdxT up)
{
    while(lo < up)
    {
        // sort a[lo], a[(lo + up) / 2] and a[up]
        jkl_geti(l, 1, lo);
        jkl_geti(l, 1, up);
        if(sortComp(l, -1, -2))
        {
            set2(l, lo, up);
        }
        else
        {
            jkl_pop(l, 2);
        }
        if(up - lo == 1)
        {
            break;
        }
        IdxT p = (lo + up) / 2;
        jkl_geti(l, 1, p);
        jkl_geti(l, 1, lo);
        if(sortComp(l, -2, -1))
        {
            set2(l, p, lo);
        }
        else
        {
            jkl_pop(l, 1);
            jkl_geti(l, 1, up);
            if(sortComp(l, -1, -2))
            {
                set2(l, p, up);
            }
            else
            {
                jkl_pop(l, 2);
            }
        }
        if(up - lo == 2)
        {
            break;
        }
        jkl_geti(l, 1, p);
        jkl_pushvalue(l, -1);
        jkl_geti(l, 1, up - 1);
        set2(l, p, up - 1);
        p = partition(l, lo, up);
        // recurse into the smaller part, loop on the larger one
        if(p - lo < up - p)
        {
            auxSort(l, lo, p - 1);
            lo = p + 1;
        }
        else
        {
            auxSort(l, p + 1, up);
            up = p - 1;
        }
    }
}

} // namespace

int tableSort(jkl_State* l)
{
    if(jkl_type(l, 1) != JKL_TTABLE)
    {
        jklL_checktype(l, 1, JKL_TTABLE);
    }
    const jkl_Integer n = jklL_len(l, 1);
    if(n > 1)
    {
        if(!(n < INT_MAX))
        {
            jklL_argerror(l, 1, "array too big");
        }
        if(!jkl_isnoneornil(l, 2))
        {
            jklL_checktype(l, 2, JKL_TFUNCTION);
        }
        jkl_settop(l, 2);
        auxSort(l, 1, static_cast<IdxT>(n));
    }
    return 0;
}

} // namespace jitkc::jkl
