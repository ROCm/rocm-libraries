#include "libautoshard.hpp"
#include "hash.hpp"
#include <iostream>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

int make_autoshard(std::string const& target_dir,
                   char const* arch_name,
                   char const* kernel_namespace,
                   char const* kernel_class,
                   char const* config_table_header,
                   char const* kernel_header,
                   int num_configs,
                   int num_shards,
                   char const* model,
                   std::function<std::string(int)> config_number_to_description)
{
    if(!std::filesystem::is_directory(target_dir))
        return 2;

    const auto hash = [](const std::string& desc) {
        return hipconv::murmur3_32(desc, hipconv::DESCRIPTOR_HASH_SEED);
    };
    // get_kernel_by_config's case labels must be distinct.
    std::map<std::uint32_t, std::string> hashed;
    for(int cfg = 0; cfg < num_configs; ++cfg)
    {
        const std::string desc    = config_number_to_description(cfg);
        const auto [it, inserted] = hashed.emplace(hash(desc), desc);
        if(!inserted)
        {
            std::cerr << kernel_namespace << ": configs " << it->second << " and " << desc
                      << " share a descriptor hash; change DESCRIPTOR_HASH_SEED in "
                         "hipconv/src/hash.hpp\n";
            return 5;
        }
    }

    const std::string the_namespace =
        (std::ostringstream{} << "hipconv::" << arch_name << "::" << kernel_namespace).str();
    const std::string the_symbol =
        (std::ostringstream{} << kernel_namespace << "_" << arch_name << "_kernels").str();
    const std::string prefix =
        (std::ostringstream{} << target_dir << "/" << kernel_namespace << "_").str();

    // Calls kernel_namespace::kernel_handles<cfg> if kernel_header declares it for this cfg, else
    // reports no handles. A family opts into reporting occupancy solely by defining
    // kernel_handles<cfg> next to launch_impl<cfg>. See docs/kernel-resources.md.
    //
    // Written once per generated file, right after its "namespace <the_namespace>{" reopens the
    // family's own namespace, so the unqualified `kernel_handles<cfg>` below resolves through
    // ordinary lookup to kernel_header's declaration when there is one.
    const std::string kernel_handles_wrapper =
        "template <auto cfg> hipconv::KernelHandles hipconv_autoshard_kernel_handles("
        "const hipconv::Device& dev, const hipconv::ConvParams& par) {"
        "if constexpr(requires { kernel_handles<cfg>(dev, par); }) "
        "return kernel_handles<cfg>(dev, par); else return hipconv::KernelHandles{}; }";

    for(int shard = 0; shard < num_shards; ++shard)
    {
        const auto file_name = (std::ostringstream{} << prefix << "shard" << shard << ".cpp").str();
        auto file            = std::ofstream(file_name);
        if(!file.good())
            return 3;
        // A shard with no configs stays empty; its includes alone cost ~1.5 s of compile.
        if(shard >= num_configs)
            continue;
        file << "#include \"" << config_table_header << "\"\n";
        file << "#include \"" << kernel_header << "\"\n";
        file << "#include <hip/hip_runtime.h>\n";
        file << "#include <string_view>\n";
        file << "namespace " << the_namespace << "{" << kernel_handles_wrapper;
        for(int cfg = shard; cfg < num_configs; cfg += num_shards)
        {
            file << "template void " << the_namespace << "::launch_impl<configs[" << cfg
                 << "]>(const LaunchParams&, const Device&, const ConvParams&, const void*, const "
                    "void*, void*, "
                    "void*, hipStream_t);";
            file << "template hipconv::KernelHandles " << the_namespace
                 << "::hipconv_autoshard_kernel_handles<configs[" << cfg
                 << "]>(const hipconv::Device&, const hipconv::ConvParams&);";
        }
        file << "}\n";
    }

    {
        const auto file_name = (std::ostringstream{} << prefix << "kernel_table.cpp").str();
        auto file            = std::ofstream(file_name);
        if(!file.good())
            return 3;
        file << "#include \"" << config_table_header << "\"\n";
        file << "#include \"" << kernel_header << "\"\n";
        file << "#include \"conv_kernel.h\"\n";
        const bool model_inputs = *model != '\0';
        if(model_inputs)
            file << "#ifndef __HIP_DEVICE_COMPILE__\n"
                 << "#include \"perf_model/" << model << "_inputs.h\"\n"
                 << "#endif\n";
        file << "#include <hip/hip_runtime.h>\n";
        file << "#include <string_view>\n";
        file << "namespace " << the_namespace << "{" << kernel_handles_wrapper;
        for(int cfg = 0; cfg < num_configs; ++cfg)
        {
            file << "extern template void " << the_namespace << "::launch_impl<configs[" << cfg
                 << "]>(const LaunchParams&, const Device&, const ConvParams&, const void*, const "
                    "void*, void*, "
                    "void*, hipStream_t);";
            file << "extern template hipconv::KernelHandles " << the_namespace
                 << "::hipconv_autoshard_kernel_handles<configs[" << cfg
                 << "]>(const hipconv::Device&, const hipconv::ConvParams&);";
        }
        file << "inline auto kernels=std::array<" << kernel_class << "," << num_configs << ">{";
        for(int cfg = 0; cfg < num_configs; ++cfg)
        {
            file << "[]{auto k=" << kernel_class << "{configs[" << cfg << "],&launch_impl<configs["
                 << cfg << "]>};k.set_kernel_handles(&hipconv_autoshard_kernel_handles<configs["
                 << cfg << "]>);";
            // Only the host pass evaluates CONFIG_INPUTS; device code does not read them.
            if(model_inputs)
                file << "\n#ifndef __HIP_DEVICE_COMPILE__\n"
                     << "k.set_model_inputs(&hipconv::perf_model::" << model << "::CONFIG_INPUTS<"
                     << kernel_class << ",configs[" << cfg << "]>);\n#endif\n";
            file << "return k;}(),";
        }
        file << "};inline auto kernel_ptrs=std::array<hipconv::ConvKernel*," << num_configs << ">{";
        for(int cfg = 0; cfg < num_configs; ++cfg)
        {
            file << "&kernels[" << cfg << "],";
        }
        file << "};\n";

        file << "auto get_kernel_by_config(RepresentationHashPair const& cfg) -> "
                "hipconv::ConvKernel* {"
                "hipconv::ConvKernel* kernel=nullptr;"
                "switch(cfg.hash()){\n";
        for(int cfg = 0; cfg < num_configs; ++cfg)
        {
            const auto repr = config_number_to_description(cfg);
            file << "case " << hash(repr) << ": kernel = cfg.repr() == \"" << repr << "\"?&kernels["
                 << cfg << "]:nullptr;break;\n";
        }
        file << "default:break;} return kernel; }\n";
        // The key table, built at compile time from the family's key_of, or from the default in
        // dispatch_key.h.
        file << "#ifndef __HIP_DEVICE_COMPILE__\n"
                "static_assert(std::is_same_v<std::remove_cvref_t<decltype(key_of(configs[0]))>,"
                "std::remove_cvref_t<decltype(key_for(std::declval<const "
                "hipconv::ConvParams&>()))>>,"
                "\"key_of and key_for must return the same key type\");\n"
                "constexpr const auto& autoshard_key_table=hipconv::config_key_table<configs>;\n"
                "constexpr auto autoshard_kernels_by_key=[]{std::array<hipconv::ConvKernel*,"
             << num_configs
             << "> p{};for(std::size_t "
                "i=0;i<p.size();++i)p[i]=&kernels[autoshard_key_table.order[i]];"
                "return p;}();\n"
                "std::uint32_t autoshard_key_for(const hipconv::ConvParams& par){"
                "return hipconv::key_hash(key_for(par));}\n"
                "#endif\n"
                "}\n"
                "#ifndef __HIP_DEVICE_COMPILE__\n"
                "extern const auto "
             << the_symbol << "=hipconv::ConvKernelGroup{" << the_namespace << "::kernel_ptrs,"
             << the_namespace << "::get_kernel_by_config," << the_namespace
             << "::autoshard_kernels_by_key," << the_namespace << "::autoshard_key_table.slots,"
             << the_namespace
             << "::autoshard_key_for};\n"
                "#endif\n";
    }

    return 0;
}
