#pragma once

namespace hipconv::stem
{

// Visits the descriptor fields of a stem config, CDNA 4's or CDNA 5's; see config_fields.h.
template <class Config, class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("stride", cfg.stride);
    f.int_field("kt", cfg.kt);
    f.int_field("th", cfg.th);
    f.int_field("c", cfg.c, /*default=*/3);
    f.int_field("tw", cfg.tw, /*default=*/64);
    f.int_field("cs", cfg.cs, /*default=*/0);
    f.bool_field("split_edges", cfg.split_edges, /*default=*/false);
    f.int_field("ws", cfg.ws, /*default=*/1);
}

} // namespace hipconv::stem
