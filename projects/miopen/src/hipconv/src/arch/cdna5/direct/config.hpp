#pragma once

#include "hipconv/conv_params.hpp"
#include <limits>

namespace hipconv::cdna5::direct
{

// Kernel configuration parameters.
struct Config
{
    // Assign default values to avoid -Wmissing-designated-field-initializers warnings.
    hipconv::Direction direction = hipconv::Direction::Fprop;
    int kh                       = 0;
    int kw                       = 0;
    // A strided config (strided != 0, kh = kw = 0) serves any filter and stride above 1 in h or w:
    // the filter and the stride are kernel arguments. Fprop runs as tap classes, dgrad as the
    // subgrids of dx of the tap classes, each in boxes of at most box_taps consecutive taps per
    // axis (see direct-stride.md). strided = 2 is a dgrad config for the layers whose tap classes
    // are all one box and none empty, of stride at most 3, which runs without the loops over boxes;
    // strided = 1 serves the others.
    int strided                = 0;
    int box_taps               = 3;
    int tile_size_h            = 16;
    int tile_size_n            = 1;
    int tile_size_w            = 16;
    int tile_size_k            = 256;
    int tile_size_c            = 128;
    int wmma_size_j            = 16;
    int wmma_size_k            = 16;
    int wmma_size_c            = 32;
    int reg_tiles_c            = 2; // Must ensure tile_size_c % (wmma_size_c * reg_tiles_c) == 0
    int tile_size_c_pad_amount = 4; // In dwords
    int tile_size_k_pad_amount = 4; // In dwords; is added tiles_k times, so 8 dwords in total
    int tile_size_k_pad_out    = 4; // In dwords; used for staging output through LDS
    int tiles_j                = 4;
    int tiles_k                = 2;
    int max_px = std::numeric_limits<int>::max(); // Maximum allowed padding in x direction; INT_MAX
                                                  // means unlimited
    // Element width the LDS layout is sized for: 2 for fp16/bf16, 4 for tf32 or fp32. The tile
    // sizes are picked per width (tf32 halves tile_size_c and tile_size_k), so a config serves one
    // width. At 4 bytes, wmma_size_c selects the type: 32 for tf32, 8 for fp32.
    int elem_bytes = 2;
    constexpr auto tiles() const { return tiles_j * tiles_k; }
    constexpr auto supports_dtype(hipconv::DataType dt) const
    {
        if(elem_bytes == 2)
        {
            return elem_bytes == static_cast<int>(sizeof_data_type(dt));
        }
        else if(elem_bytes == 4)
        {
            return (wmma_size_c == 32 && dt == hipconv::DataType::tf32) ||
                   (wmma_size_c == 8 && dt == hipconv::DataType::fp32);
        }
        return false;
    }
};

} // namespace hipconv::cdna5::direct
