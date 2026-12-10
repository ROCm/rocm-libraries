// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Build-time check of the Origami Learned Correction (OLC) models against the kernel library
// just built: origami-olc-library-check <library arch directory> <arch> [--strict].
//
// For every model (*.orr) colocated in the directory it reads the library's PredictionMatching
// rows of the model's dtype class and takes origami::nn::olc::check_library's verdict: the
// manifest diff hipBLASLt runs at load, and how much of what the model would be given, on the
// rows origami_nn_index maps to it, it was trained on. A model that must be retrained for this
// library, or cannot be checked, is a warning (exit 0): OLC is off unless HIPBLASLT_ORIGAMI_OLC=1,
// and hipBLASLt keeps Origami's order for a model it refuses. With --strict it is an error
// (exit 1). Needs no device.

#include <Tensile/OrigamiOLC.hpp>

#include <origami/nn/nn.hpp>
#include <origami/nn/olc/library_stamp.hpp>
#include <origami/nn/olc/loaded_model.hpp>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

int main(int argc, char** argv)
{
    namespace fs  = std::filesystem;
    namespace nn  = origami::nn;
    namespace olc = origami::nn::olc;
    const bool strict = argc == 4 && std::string(argv[3]) == "--strict";
    if(argc != 3 && !strict)
    {
        std::cerr
            << "usage: origami-olc-library-check <library arch directory> <arch> [--strict]\n";
        return 2;
    }
    const fs::path    dir   = argv[1];
    const std::string arch  = argv[2];
    const char* const level = strict ? "error: " : "warning: ";

    std::vector<fs::path> models;
    std::error_code       ec;
    for(fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
        if(it->path().extension() == ".orr")
            models.push_back(it->path());
    std::sort(models.begin(), models.end());

    int failed = 0;
    for(auto const& path : models)
    {
        const std::string name = path.filename().string();
        try
        {
            olc::status_t status;
            std::string   detail;
            const auto    model = olc::ensemble_t::load_file(path.string(), status, detail);
            if(!model)
            {
                std::cerr << "[origami olc] " << level << name << ": cannot be read ("
                          << olc::to_string(status) << "): " << detail << "\n";
                ++failed;
                continue;
            }
            std::vector<olc::library_row_t> rows;
            std::string                     error;
            if(!TensileLite::OrigamiOLC::libraryRows(
                   dir.string(), arch, model->head_string("dtype"), rows, error))
            {
                std::cerr << "[origami olc] " << level << name << ": " << error << "\n";
                ++failed;
                continue;
            }
            // The model ranks the rows origami_nn_index maps to it.
            for(auto& row : rows)
            {
                // The logic stem, as the deserializer takes it: the name up to the first '.'.
                const std::string stem = row.name.substr(0, row.name.find('.'));
                const fs::path    mapped
                    = nn::index_weights_path(stem, nn::backend_id_t::olc_v1, dir.string());
                row.ranked = mapped.filename() == path.filename();
            }
            const auto check = olc::check_library(*model, olc::nominal_hardware(arch), rows);
            (check.retrain ? std::cerr : std::cout)
                << "[origami olc] " << (check.retrain ? level : "") << name << " on the " << arch
                << " library: " << check.summary() << "\n";
            failed += check.retrain;
        }
        catch(std::exception const& e)
        {
            std::cerr << "[origami olc] " << level << name << ": " << e.what() << "\n";
            ++failed;
        }
    }
    if(failed > 0)
    {
        std::cerr << "[origami olc] " << level << failed << " OLC model(s) do not fit the " << arch
                  << " kernel library this build made: with HIPBLASLT_ORIGAMI_OLC=1 hipBLASLt "
                     "would refuse them, or re-rank kernels they were not trained on. Retrain "
                     "them on this library (OrigamiML, outside this repository; "
                     "shared/origami/README.md, \"Shipped OLC models\"), or drop the new "
                     "kernels from the PredictionMatching rows.\n";
        return strict ? 1 : 0;
    }
    return 0;
}
