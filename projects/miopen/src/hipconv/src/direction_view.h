#pragma once

#include "hipconv/conv_params.hpp"

namespace hipconv
{

// The fprop-shaped problem a fprop or dgrad kernel runs, as SizeView<D> maps it, for a direction
// known only at run time. Channels are per group; wgrad takes the fprop view.
struct DirectionView
{
    int in_channels;
    int out_channels;
    int h, w, p, q;
    int pad_h, pad_w;
};

template <Direction D>
DirectionView direction_view(const ConvParams& par)
{
    const SizeView<D> v(par);
    const bool dgrad = D == Direction::Dgrad;
    return {dgrad ? par.filters_per_group() : par.channels_per_group(),
            dgrad ? par.channels_per_group() : par.filters_per_group(),
            v.h(),
            v.w(),
            v.p(),
            v.q(),
            v.pad_h(),
            v.pad_w()};
}

inline DirectionView direction_view(const ConvParams& par)
{
    return par.direction == Direction::Dgrad ? direction_view<Direction::Dgrad>(par)
                                             : direction_view<Direction::Fprop>(par);
}

} // namespace hipconv
