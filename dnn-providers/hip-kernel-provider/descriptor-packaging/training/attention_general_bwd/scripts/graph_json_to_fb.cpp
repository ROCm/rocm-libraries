// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Converts hipDNN SDK-dialect graph JSON files (the AICK-3060 replay corpus "graph" form) to
// flatbuffer Graph binaries, through the same hipdnn_flatbuffers_sdk::json::to the replay test
// uses. Usage: graph_json_to_fb <out dir> <in.json>...
#include <filesystem>
#include <fstream>
#include <iostream>

#include <nlohmann/json.hpp>

#include <hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp>

int main(int argc, char** argv)
{
    if(argc < 3)
    {
        std::cerr << "usage: graph_json_to_fb <out dir> <in.json>...\n";
        return 2;
    }
    const std::filesystem::path out = argv[1];
    std::filesystem::create_directories(out);
    for(int i = 2; i < argc; ++i)
    {
        const std::filesystem::path in = argv[i];
        std::ifstream file(in);
        const auto graph = nlohmann::json::parse(file);
        flatbuffers::FlatBufferBuilder builder;
        auto root = hipdnn_flatbuffers_sdk::json::to<hipdnn_flatbuffers_sdk::data_objects::Graph>(
            builder, graph);
        builder.Finish(root);
        std::ofstream dst(out / in.filename().replace_extension(".fb"), std::ios::binary);
        dst.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                  static_cast<std::streamsize>(builder.GetSize()));
    }
    return 0;
}
