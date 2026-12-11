/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef RPP_ORB_PATTERN_HPP
#define RPP_ORB_PATTERN_HPP

#include <cmath>

// ORB sampling pattern for 31x31 patch
// 256 test pairs: each row is {x1, y1, x2, y2} relative to patch center
// Pattern derived from ORB paper (Rublee et al., 2011)
static const int ORB_PATTERN_31[256][4] = {
    {8, -3, 9, 5},       {4, 2, 7, -12},      {-11, 9, -8, 2},     {7, -12, 12, -13},
    {2, -13, 2, 12},     {1, -7, 1, 6},       {-2, -10, -2, -4},   {-13, -13, -11, -8},
    {-13, -3, -12, -9},  {10, 4, 11, 9},      {-13, -8, -8, -9},   {-11, 7, -9, 12},
    {7, 7, 12, 6},       {-4, -5, -3, 0},     {-13, 2, -12, -3},   {-9, 0, -7, 5},
    {12, -6, 12, -1},    {-3, 6, -2, 12},     {-6, -13, -4, -8},   {11, -13, 12, -8},
    {4, 7, 5, 1},        {5, -3, 10, -3},     {3, -7, 6, 12},      {-8, -7, -6, -2},
    {-2, 11, -1, -10},   {-13, 12, -8, 10},   {-7, 3, -5, -3},     {-4, 2, -3, 7},
    {-10, -12, -6, 11},  {5, -12, 6, -7},     {5, -6, 7, -1},      {1, 0, 4, -5},
    {9, 11, 11, -13},    {4, 7, 4, 12},       {2, -1, 4, 4},       {-4, -12, -2, 7},
    {-8, -5, -7, -10},   {4, 11, 9, 12},      {0, -8, 1, -13},     {-13, -2, -8, 2},
    {-3, -2, -2, 3},     {-6, 9, -4, -9},     {8, 12, 10, 7},      {0, 9, 1, 3},
    {7, -5, 11, -10},    {-13, -6, -11, 0},   {10, 7, 12, 1},      {-6, -3, -6, 12},
    {10, -9, 12, -4},    {-13, 8, -8, -12},   {-13, 0, -8, -4},    {3, 3, 7, 8},
    {5, 7, 10, -7},      {-1, 7, 1, -12},     {3, -10, 5, 6},      {2, -4, 3, -10},
    {-13, 0, -13, 5},    {-13, -7, -12, 12},  {-13, 3, -11, 8},    {-7, 12, -4, 7},
    {6, -10, 12, 8},     {-9, -1, -7, -6},    {-2, -5, 0, 12},     {-12, 5, -7, 5},
    {3, -10, 8, -13},    {-7, -7, -4, 5},     {-3, -2, -1, -7},    {2, 9, 5, -11},
    {-11, -13, -5, -13}, {-1, 6, 0, -1},      {5, -3, 5, 2},       {-4, -13, -4, 12},
    {-9, -6, -9, 6},     {-12, -10, -8, -4},  {10, 2, 12, -3},     {7, 12, 12, 12},
    {-7, -13, -6, 5},    {-4, 9, -3, 4},      {7, -1, 12, 2},      {-7, 6, -5, 1},
    {-13, 11, -12, 5},   {-3, 7, -2, -6},     {7, -8, 12, -7},     {-13, -7, -11, -12},
    {1, -3, 12, 12},     {2, -6, 3, 0},       {-4, 3, -2, -13},    {-1, -13, 1, 9},
    {7, 1, 8, -6},       {1, -1, 3, 12},      {9, 1, 12, 6},       {-1, -9, -1, 3},
    {-13, -13, -10, 5},  {7, 7, 10, 12},      {12, -5, 12, 9},     {6, 3, 7, 11},
    {5, -13, 6, 10},     {2, -12, 2, 3},      {3, 8, 4, -6},       {2, 6, 12, -13},
    {9, -12, 10, 3},     {-8, 4, -7, 9},      {-11, 12, -4, -6},   {1, 8, 6, -2},
    {6, -9, 10, -4},     {-1, -2, 1, 4},      {-5, -13, -4, 5},    {-11, 0, -10, 5},
    {-5, -13, -4, 7},    {-12, 12, -11, -13}, {-1, -8, 0, 9},      {0, -5, 3, -8},
    {-3, 7, -1, -4},     {-7, -6, -4, -5},    {-13, 11, -10, 5},   {5, -13, 7, -12},
    {-13, 4, -8, 5},     {-9, 1, -6, -3},     {5, 10, 7, -7},      {1, 1, 6, -13},
    {11, 6, 12, 11},     {-9, 3, -6, 11},     {3, -1, 8, 10},      {5, 11, 6, 6},
    {7, -11, 12, -1},    {-13, 11, -12, 2},   {4, -8, 8, -9},      {0, -1, 1, -4},
    {7, -13, 10, -1},    {4, 7, 8, -13},      {4, -6, 6, -13},     {-5, -1, -3, -13},
    {1, -1, 2, 12},      {-4, 0, -1, -10},    {4, -5, 6, -6},      {-13, 1, -10, -4},
    {-2, 1, 3, -6},      {1, -1, 2, -13},     {-4, -4, -2, 11},    {-13, -5, -11, -13},
    {-7, 2, -4, 5},      {-5, -8, -4, -7},    {-12, -13, -10, -7}, {4, -13, 10, 4},
    {-6, 1, -5, 10},     {-8, 7, -5, -13},    {-1, -13, 3, 4},     {4, -6, 5, -12},
    {-5, -13, -4, -6},   {-13, -4, -9, 7},    {-13, -8, -12, 5},   {-8, 5, -7, -13},
    {-7, -5, -4, 11},    {-5, 11, -3, 4},     {-11, -4, -9, 7},    {-7, 7, -5, 13},
    {-11, 3, -9, 10},    {-7, 7, -5, 2},      {-6, -11, -5, -5},   {-5, -13, -3, -1},
    {-13, 2, -12, 11},   {-11, -4, -9, 2},    {4, -6, 5, -13},     {-10, -8, -8, -13},
    {-11, -9, -9, -6},   {-13, 10, -8, 7},    {-3, 10, -2, 1},     {-12, -13, -9, 2},
    {-1, -6, 1, 6},      {5, 1, 7, -13},      {-5, 3, -1, 1},      {-13, 7, -10, 4},
    {-11, -13, -9, -1},  {7, -1, 9, -13},     {-7, -13, -6, 1},    {1, -13, 2, -7},
    {-3, -13, -2, -7},   {7, -4, 9, -12},     {-11, 7, -9, 10},    {-6, 3, -4, 8},
    {-4, 11, -3, 4},     {7, 11, 9, 4},       {-6, 1, -4, -3},     {-1, 7, 1, 2},
    {-11, 11, -10, 4},   {11, -6, 12, -11},   {-8, -13, -6, -7},   {-6, -3, -4, 8},
    {-5, 7, -3, 12},     {7, -13, 11, -6},    {5, -13, 6, -6},     {5, 2, 7, 9},
    {4, -8, 8, 4},       {11, 11, 12, 6},     {3, -4, 4, -12},     {-5, 6, -3, 11},
    {4, -4, 5, 11},      {-13, -1, -12, 4},   {6, -6, 11, 1},      {11, -13, 12, -4},
    {7, -8, 8, -3},      {-5, -13, -3, -6},   {-12, 0, -9, 5},     {-6, -4, -4, 1},
    {-7, 8, -5, 1},      {1, 11, 2, 6},       {4, 2, 5, 9},        {-2, 10, -1, 5},
    {5, -12, 6, -7},     {5, 0, 10, 5},       {3, 10, 7, 9},       {-1, 6, 0, 11},
    {-6, 10, -4, 3},     {10, 12, 12, 9},     {-8, 11, -6, 4},     {-13, 11, -11, 6},
    {-11, -1, -9, 4},    {-13, -2, -11, 3},   {-13, 1, -10, 6},    {-4, -13, -2, -8},
    {7, 8, 9, 3},        {-10, -13, -8, -8},  {-10, -1, -8, 6},    {7, 6, 9, 11},
    {5, -3, 6, 2},       {-13, -1, -12, 6},   {-3, -13, -1, -8},   {7, 11, 9, 8},
    {-13, 1, -11, 4},    {-6, -6, -4, -1},    {-5, -13, -3, -10},  {7, -13, 9, -10},
    {-11, 11, -8, 2},    {5, 1, 10, 6},       {-6, -4, -4, 1},     {-13, 7, -11, 10},
    {-5, -8, -3, -1},    {3, 1, 6, -4},       {4, -13, 6, -8},     {-11, -6, -9, -1}};

// Number of rotation steps (12 degrees each = 30 patterns for full 360)
#define ORB_NUM_ROTATION_PATTERNS 30
#define ORB_PATTERN_SIZE 256
#define ORB_DESCRIPTOR_BYTES 32

// Pre-computed rotated patterns (generated at initialization)
// Each pattern is rotated by (index * 12) degrees
struct OrbRotatedPatterns {
    int patterns[ORB_NUM_ROTATION_PATTERNS][ORB_PATTERN_SIZE][4];
    bool initialized;

    OrbRotatedPatterns() : initialized(false) {}

    void initialize() {
        if (initialized) return;

        for (int angle = 0; angle < ORB_NUM_ROTATION_PATTERNS; angle++) {
            float angleRad = angle * 12.0f * 3.14159265358979323846f / 180.0f;
            float cosTheta = std::cos(angleRad);
            float sinTheta = std::sin(angleRad);

            for (int i = 0; i < ORB_PATTERN_SIZE; i++) {
                float x1 = ORB_PATTERN_31[i][0] * cosTheta - ORB_PATTERN_31[i][1] * sinTheta;
                float y1 = ORB_PATTERN_31[i][0] * sinTheta + ORB_PATTERN_31[i][1] * cosTheta;
                float x2 = ORB_PATTERN_31[i][2] * cosTheta - ORB_PATTERN_31[i][3] * sinTheta;
                float y2 = ORB_PATTERN_31[i][2] * sinTheta + ORB_PATTERN_31[i][3] * cosTheta;

                patterns[angle][i][0] = static_cast<int>(std::round(x1));
                patterns[angle][i][1] = static_cast<int>(std::round(y1));
                patterns[angle][i][2] = static_cast<int>(std::round(x2));
                patterns[angle][i][3] = static_cast<int>(std::round(y2));
            }
        }

        initialized = true;
    }

    const int (*getPattern(float angleDeg))[4] {
        if (!initialized) initialize();

        int patternIdx = static_cast<int>(angleDeg / 12.0f) % ORB_NUM_ROTATION_PATTERNS;
        if (patternIdx < 0) patternIdx += ORB_NUM_ROTATION_PATTERNS;

        return patterns[patternIdx];
    }
};

// Global instance for lazy initialization
inline OrbRotatedPatterns& getOrbPatterns() {
    static OrbRotatedPatterns instance;
    return instance;
}

#endif  // RPP_ORB_PATTERN_HPP
