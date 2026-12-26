/* ************************************************************************
 * Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include <algorithm>
#include <climits>
#include <ctype.h>
#include <math.h>
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

int read_mtx_matrix(const char*          filename,
                    int&                 nrow,
                    int&                 ncol,
                    int&                 nnz,
                    std::vector<int>&    row,
                    std::vector<int>&    col,
                    std::vector<double>& val)
{
    FILE* f = fopen(filename, "r");
    if(!f)
    {
        return -1;
    }

    char line[1024];

    // Check for banner
    if(!fgets(line, 1024, f))
    {
        fclose(f);
        return -1;
    }

    char banner[16];
    char array[16];
    char coord[16];
    char data[16];
    char type[16];

    // Extract banner
    if(sscanf(line, "%15s %15s %15s %15s %15s", banner, array, coord, data, type) != 5)
    {
        fclose(f);
        return -1;
    }

    // Convert to lower case
    for(char* p = array; *p != '\0'; *p = tolower(*p), p++)
        ;
    for(char* p = coord; *p != '\0'; *p = tolower(*p), p++)
        ;
    for(char* p = data; *p != '\0'; *p = tolower(*p), p++)
        ;
    for(char* p = type; *p != '\0'; *p = tolower(*p), p++)
        ;

    // Check banner
    if(strncmp(line, "%%MatrixMarket", 14) != 0)
    {
        fclose(f);
        return -1;
    }

    // Check array type
    if(strcmp(array, "matrix") != 0)
    {
        fclose(f);
        return -1;
    }

    // Check coord
    if(strcmp(coord, "coordinate") != 0)
    {
        fclose(f);
        return -1;
    }

    // Check data
    if(strcmp(data, "real") != 0 && strcmp(data, "integer") != 0 && strcmp(data, "pattern") != 0
       && strcmp(data, "complex") != 0)
    {
        fclose(f);
        return -1;
    }

    // Check type
    if(strcmp(type, "general") != 0 && strcmp(type, "symmetric") != 0
       && strcmp(type, "skew-symmetric") != 0 && strcmp(type, "hermitian") != 0)
    {
        fclose(f);
        return -1;
    }

    // Non-general matrices only store one triangle, the other one is mirrored when reading
    const bool symm = strcmp(type, "general") != 0;

    // Skip comments
    while(fgets(line, 1024, f))
    {
        if(line[0] != '%')
        {
            break;
        }
    }

    // CSR allocation and output both use nrow + 1 signed row pointers.
    int snnz = 0;

    if(sscanf(line, "%d %d %d", &nrow, &ncol, &snnz) != 3 || nrow < 0 || nrow == INT_MAX || ncol < 0
       || snnz < 0 || (symm && nrow != ncol))
    {
        fclose(f);
        return -1;
    }

    // Count all declared entries up front, then add only off-diagonal mirrors.
    nnz = snnz;
    std::vector<int>    unsorted_row;
    std::vector<int>    unsorted_col;
    std::vector<double> unsorted_val;

    const size_t capacity
        = symm ? std::min(2 * static_cast<size_t>(snnz), static_cast<size_t>(INT_MAX)) : snnz;
    unsorted_row.reserve(capacity);
    unsorted_col.reserve(capacity);
    unsorted_val.reserve(capacity);

    // Read entries
    int nread = 0;
    while(fgets(line, 1024, f))
    {
        if(nread >= snnz)
        {
            // More entries than announced in the header
            fclose(f);
            return -1;
        }

        int    irow;
        int    icol;
        double ival;

        if(!strcmp(data, "pattern"))
        {
            if(sscanf(line, "%d %d", &irow, &icol) != 2)
            {
                fclose(f);
                return -1;
            }
            ival = 1.0;
        }
        else if(!strcmp(data, "complex"))
        {
            double re;
            double im;
            if(sscanf(line, "%d %d %lg %lg", &irow, &icol, &re, &im) != 4)
            {
                fclose(f);
                return -1;
            }
            // hipSPARSE .bin files are real, use the magnitude of complex values
            ival = hypot(re, im);
        }
        else
        {
            if(sscanf(line, "%d %d %lg", &irow, &icol, &ival) != 3)
            {
                fclose(f);
                return -1;
            }
        }

        --irow;
        --icol;

        if(irow < 0 || irow >= nrow || icol < 0 || icol >= ncol)
        {
            fclose(f);
            return -1;
        }

        const bool mirror = symm && irow != icol;
        if(mirror && nnz == INT_MAX)
        {
            // The .bin header and CSR row pointers use signed int counts.
            fclose(f);
            return -1;
        }

        // Take absolute matrix value to avoid rounding issues when testing
        ival = std::abs(ival);

        unsorted_row.push_back(irow);
        unsorted_col.push_back(icol);
        unsorted_val.push_back(ival);

        ++nread;

        if(mirror)
        {
            ++nnz;
            unsorted_row.push_back(icol);
            unsorted_col.push_back(irow);
            unsorted_val.push_back(ival);
        }
    }
    fclose(f);

    if(nread != snnz)
    {
        // Fewer entries than announced in the header
        return -1;
    }

    row.resize(nnz);
    col.resize(nnz);
    val.resize(nnz);

    // Sort by row and column index
    std::vector<int> perm(nnz);
    for(int i = 0; i < nnz; ++i)
    {
        perm[i] = i;
    }

    std::sort(perm.begin(), perm.end(), [&](const int& a, const int& b) {
        if(unsorted_row[a] < unsorted_row[b])
        {
            return true;
        }
        else if(unsorted_row[a] == unsorted_row[b])
        {
            return (unsorted_col[a] < unsorted_col[b]);
        }
        else
        {
            return false;
        }
    });

    for(int i = 0; i < nnz; ++i)
    {
        row[i] = unsorted_row[perm[i]];
        col[i] = unsorted_col[perm[i]];
        val[i] = unsorted_val[perm[i]];
    }

    return 0;
}

int write_bin_matrix(
    const char* filename, int m, int n, int nnz, const int* ptr, const int* col, const double* val)
{
    FILE* f = fopen(filename, "wb");
    if(!f)
    {
        return -1;
    }

    bool ok = fwrite(&m, sizeof(int), 1, f) == 1;
    ok      = ok && fwrite(&n, sizeof(int), 1, f) == 1;
    ok      = ok && fwrite(&nnz, sizeof(int), 1, f) == 1;
    ok      = ok && fwrite(ptr, sizeof(int), m + 1, f) == static_cast<size_t>(m + 1);
    ok      = ok && fwrite(col, sizeof(int), nnz, f) == static_cast<size_t>(nnz);
    ok      = ok && fwrite(val, sizeof(double), nnz, f) == static_cast<size_t>(nnz);

    // fclose flushes the buffered data, so its result is part of the write
    ok = (fclose(f) == 0) && ok;

    return ok ? 0 : -1;
}

int coo_to_csr(int m, int nnz, const int* src_row, std::vector<int>& dst_ptr)
{
    dst_ptr.resize(m + 1, 0);

    // Compute nnz entries per row
    for(int i = 0; i < nnz; ++i)
    {
        ++dst_ptr[src_row[i] + 1];
    }

    // Exclusive scan
    for(int i = 0; i < m; ++i)
    {
        dst_ptr[i + 1] += dst_ptr[i];
    }

    return 0;
}

int main(int argc, char* argv[])
{
    if(argc != 3)
    {
        fprintf(stderr, "Usage: %s <input.mtx> <output.bin>\n", argv[0]);
        return -1;
    }

    int m;
    int n;
    int nnz;

    std::vector<int>    ptr;
    std::vector<int>    row;
    std::vector<int>    col;
    std::vector<double> val;

    if(read_mtx_matrix(argv[1], m, n, nnz, row, col, val) != 0)
    {
        fprintf(stderr, "Cannot open [read] %s.\n", argv[1]);
        return -1;
    }

    if(coo_to_csr(m, nnz, row.data(), ptr) != 0)
    {
        fprintf(stderr, "Cannot convert %s from COO to CSR.\n", argv[1]);
        return -1;
    }

    if(write_bin_matrix(argv[2], m, n, nnz, ptr.data(), col.data(), val.data()) != 0)
    {
        fprintf(stderr, "Cannot write %s.\n", argv[2]);
        return -1;
    }

    return 0;
}
