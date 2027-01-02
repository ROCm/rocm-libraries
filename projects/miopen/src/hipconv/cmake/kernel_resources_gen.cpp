// kernel_resources_gen: reads the resources the compiler gave each GPU kernel of a set of
// compiled HIP objects and writes a translation unit that maps each kernel's host handle to them.
//
// Usage: kernel_resources_gen <gpu> <output.cpp> <objects...>
//        kernel_resources_gen --dump <gpu> <objects...>
//
// An argument starting with '@' names a file with one object path per line, for a command line
// too long to pass directly. <gpu> is the offload target id, such as gfx950.
//
// For each object the tool reads
//   - the device code object of <gpu> from the object's .hip_fatbin section, an uncompressed
//     clang offload bundle, and its AMDGPU metadata note (MessagePack), whose amdhsa.kernels
//     list gives every kernel's register and LDS use;
//   - the object's own symbol table, whose weak data symbols are the kernel handles that
//     `<<<>>>` and hipLaunchKernel take. A handle carries its kernel's mangled name.
// A kernel enters the table only if the object also defines its handle, so that every symbol the
// generated file names links.
//
// The tool has no dependencies beyond the standard library, so that it builds wherever
// hipconv's CMake does, including MIOpen's build, which runs this file's CMake.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

static_assert(std::endian::native == std::endian::little, "ELF is read in host byte order");

namespace
{

[[noreturn]] void fail(const std::string& what)
{
    throw std::runtime_error(what);
}

// A read-only window of bytes whose accesses are bounds-checked.
class Bytes
{
public:
    Bytes() = default;
    Bytes(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    std::size_t size() const { return size_; }

    template <class T>
    T get(std::uint64_t offset) const
    {
        check(offset, sizeof(T));
        T v;
        std::memcpy(&v, data_ + offset, sizeof(T));
        return v;
    }

    std::string_view text(std::uint64_t offset, std::uint64_t length) const
    {
        check(offset, length);
        return {reinterpret_cast<const char*>(data_) + offset, static_cast<std::size_t>(length)};
    }

    // The NUL-terminated string at `offset`.
    std::string_view cstr(std::uint64_t offset) const
    {
        check(offset, 0);
        const char* s = reinterpret_cast<const char*>(data_) + offset;
        return {s, strnlen(s, size_ - offset)};
    }

    Bytes slice(std::uint64_t offset, std::uint64_t length) const
    {
        check(offset, length);
        return {data_ + offset, static_cast<std::size_t>(length)};
    }

private:
    void check(std::uint64_t offset, std::uint64_t length) const
    {
        if(offset > size_ || length > size_ - offset)
            fail("read of " + std::to_string(length) + " bytes at " + std::to_string(offset) +
                 " is past the end of the " + std::to_string(size_) + "-byte image");
    }

    const std::uint8_t* data_ = nullptr;
    std::size_t size_         = 0;
};

// --- ELF64, little endian ------------------------------------------------------------------

constexpr std::uint32_t SHT_SYMTAB = 2;
constexpr std::uint32_t SHT_NOTE   = 7;
constexpr std::uint8_t STT_OBJECT  = 1;

struct Section
{
    std::string name;
    std::uint32_t type;
    std::uint64_t offset;
    std::uint64_t size;
    std::uint32_t link;
};

std::vector<Section> read_sections(const Bytes& elf)
{
    if(elf.text(0, 4) != std::string_view("\x7f"
                                          "ELF",
                                          4))
        fail("not an ELF file");
    if(elf.get<std::uint8_t>(4) != 2 || elf.get<std::uint8_t>(5) != 1)
        fail("not a 64-bit little-endian ELF file");
    const auto shoff     = elf.get<std::uint64_t>(0x28);
    const auto shentsize = elf.get<std::uint16_t>(0x3a);
    const auto shnum     = elf.get<std::uint16_t>(0x3c);
    const auto shstrndx  = elf.get<std::uint16_t>(0x3e);
    if(shnum == 0 || shentsize < 64)
        fail("ELF file without sections");

    struct Raw
    {
        std::uint32_t name;
        std::uint32_t type;
        std::uint64_t offset;
        std::uint64_t size;
        std::uint32_t link;
    };
    std::vector<Raw> raw;
    for(unsigned i = 0; i < shnum; ++i)
    {
        const std::uint64_t at = shoff + std::uint64_t{i} * shentsize;
        raw.push_back({elf.get<std::uint32_t>(at),
                       elf.get<std::uint32_t>(at + 4),
                       elf.get<std::uint64_t>(at + 24),
                       elf.get<std::uint64_t>(at + 32),
                       elf.get<std::uint32_t>(at + 40)});
    }
    if(shstrndx >= raw.size())
        fail("ELF section name table is missing");
    std::vector<Section> sections;
    for(const Raw& r : raw)
        sections.push_back({std::string(elf.cstr(raw[shstrndx].offset + r.name)),
                            r.type,
                            r.offset,
                            r.size,
                            r.link});
    return sections;
}

// The names of the data symbols the object defines.
std::set<std::string> defined_data_symbols(const Bytes& elf, const std::vector<Section>& sections)
{
    std::set<std::string> names;
    for(const Section& s : sections)
    {
        if(s.type != SHT_SYMTAB)
            continue;
        if(s.link >= sections.size())
            fail("symbol table without a string table");
        const std::uint64_t strings = sections[s.link].offset;
        for(std::uint64_t at = s.offset; at + 24 <= s.offset + s.size; at += 24)
        {
            const auto info  = elf.get<std::uint8_t>(at + 4);
            const auto shndx = elf.get<std::uint16_t>(at + 6);
            if((info & 0xf) == STT_OBJECT && shndx != 0)
                names.insert(std::string(elf.cstr(strings + elf.get<std::uint32_t>(at))));
        }
    }
    return names;
}

// --- Clang offload bundle -------------------------------------------------------------------

// `gpu`, with its target features (after the first ':') sorted alphabetically by name: clang's
// TargetID.cpp orders a bundle entry's id this way (a std::map<StringRef, bool> keyed by feature
// name) regardless of the order CMAKE_HIP_ARCHITECTURES gives them in, so gfx950:xnack-:sramecc+
// and gfx950:sramecc+:xnack- name the same target but only the latter matches a bundle entry.
std::string canonical_gpu_id(const std::string& gpu)
{
    const auto base_end = gpu.find(':');
    if(base_end == std::string::npos)
        return gpu;
    std::map<std::string, char> features; // feature name -> '+' or '-'
    std::string::size_type at = base_end + 1;
    while(at <= gpu.size())
    {
        const auto next = gpu.find(':', at);
        const auto feature =
            gpu.substr(at, next == std::string::npos ? std::string::npos : next - at);
        if(feature.empty() || (feature.back() != '+' && feature.back() != '-'))
            fail("GPU target feature without a +/- sign: " + gpu);
        features[feature.substr(0, feature.size() - 1)] = feature.back();
        if(next == std::string::npos)
            break;
        at = next + 1;
    }
    std::string canonical = gpu.substr(0, base_end);
    for(const auto& [name, sign] : features)
        canonical += ':' + name + sign;
    return canonical;
}

// The bundle entry of the device code for `gpu`, or nothing where the bundle has none.
std::optional<Bytes> find_device_image(const Bytes& bundle, const std::string& gpu)
{
    constexpr std::string_view magic = "__CLANG_OFFLOAD_BUNDLE__";
    if(bundle.size() >= 4 && bundle.text(0, 4) == "CCOB")
        fail("the device code is compressed (-offload-compress); build without it, or extend "
             "kernel_resources_gen to decompress");
    if(bundle.size() < magic.size() || bundle.text(0, magic.size()) != magic)
        fail("the .hip_fatbin section is not a clang offload bundle");

    const std::string suffix = "--" + canonical_gpu_id(gpu);
    const auto count         = bundle.get<std::uint64_t>(magic.size());
    std::uint64_t at         = magic.size() + 8;
    for(std::uint64_t i = 0; i < count; ++i)
    {
        const auto offset = bundle.get<std::uint64_t>(at);
        const auto size   = bundle.get<std::uint64_t>(at + 8);
        const auto idsize = bundle.get<std::uint64_t>(at + 16);
        const auto id     = bundle.text(at + 24, idsize);
        at += 24 + idsize;
        if(id.starts_with("hip") && id.ends_with(suffix))
            return bundle.slice(offset, size);
    }
    return std::nullopt;
}

// --- MessagePack ----------------------------------------------------------------------------

struct Value
{
    enum class Kind
    {
        Nil,
        Bool,
        Int,
        Str,
        Array,
        Map
    };
    Kind kind      = Kind::Nil;
    std::int64_t i = 0;
    std::string s;
    std::vector<Value> array;
    // A map's entries, in order. Parallel vectors, because a pair of a Value would need Value to be
    // complete here.
    std::vector<std::string> keys;
    std::vector<Value> values;

    const Value* find(std::string_view key) const
    {
        for(std::size_t at = 0; at < keys.size(); ++at)
            if(keys[at] == key)
                return &values[at];
        return nullptr;
    }

    std::uint64_t number(std::string_view key) const
    {
        const Value* v = find(key);
        return v && v->kind == Kind::Int ? static_cast<std::uint64_t>(v->i) : 0;
    }
};

class MsgPack
{
public:
    explicit MsgPack(Bytes in) : in_(in) {}

    Value parse(int depth = 0)
    {
        if(depth > 32)
            fail("MessagePack nesting too deep");
        const auto tag = take<std::uint8_t>();
        if(tag <= 0x7f)
            return integer(tag);
        if(tag >= 0xe0)
            return integer(static_cast<std::int8_t>(tag));
        if(tag >= 0xa0 && tag <= 0xbf)
            return str(tag & 0x1f);
        if(tag >= 0x90 && tag <= 0x9f)
            return array(tag & 0x0f, depth);
        if(tag >= 0x80 && tag <= 0x8f)
            return map(tag & 0x0f, depth);
        switch(tag)
        {
        case 0xc0:
            return {};
        case 0xc2:
            return boolean(false);
        case 0xc3:
            return boolean(true);
        case 0xc4:
            skip(take<std::uint8_t>());
            return {};
        case 0xc5:
            skip(be<std::uint16_t>());
            return {};
        case 0xc6:
            skip(be<std::uint32_t>());
            return {};
        case 0xca:
            skip(4);
            return {};
        case 0xcb:
            skip(8);
            return {};
        case 0xcc:
            return integer(take<std::uint8_t>());
        case 0xcd:
            return integer(be<std::uint16_t>());
        case 0xce:
            return integer(be<std::uint32_t>());
        case 0xcf:
            return integer(static_cast<std::int64_t>(be<std::uint64_t>()));
        case 0xd0:
            return integer(take<std::int8_t>());
        case 0xd1:
            return integer(static_cast<std::int16_t>(be<std::uint16_t>()));
        case 0xd2:
            return integer(static_cast<std::int32_t>(be<std::uint32_t>()));
        case 0xd3:
            return integer(static_cast<std::int64_t>(be<std::uint64_t>()));
        case 0xd9:
            return str(take<std::uint8_t>());
        case 0xda:
            return str(be<std::uint16_t>());
        case 0xdb:
            return str(be<std::uint32_t>());
        case 0xdc:
            return array(be<std::uint16_t>(), depth);
        case 0xdd:
            return array(be<std::uint32_t>(), depth);
        case 0xde:
            return map(be<std::uint16_t>(), depth);
        case 0xdf:
            return map(be<std::uint32_t>(), depth);
        default:
            fail("unsupported MessagePack tag " + std::to_string(tag));
        }
    }

private:
    template <class T>
    T take()
    {
        const T v = in_.get<T>(pos_);
        pos_ += sizeof(T);
        return v;
    }

    template <class T>
    T be()
    {
        T v = take<T>();
        if constexpr(sizeof(T) > 1)
        {
            std::uint8_t raw[sizeof(T)];
            std::memcpy(raw, &v, sizeof(T));
            std::reverse(raw, raw + sizeof(T));
            std::memcpy(&v, raw, sizeof(T));
        }
        return v;
    }

    void skip(std::uint64_t n)
    {
        in_.text(pos_, n);
        pos_ += n;
    }

    static Value boolean(bool b)
    {
        Value v;
        v.kind = Value::Kind::Bool;
        v.i    = b ? 1 : 0;
        return v;
    }

    static Value integer(std::int64_t i)
    {
        Value v;
        v.kind = Value::Kind::Int;
        v.i    = i;
        return v;
    }

    Value str(std::uint64_t n)
    {
        Value v;
        v.kind = Value::Kind::Str;
        v.s    = std::string(in_.text(pos_, n));
        pos_ += n;
        return v;
    }

    Value array(std::uint64_t n, int depth)
    {
        Value v;
        v.kind = Value::Kind::Array;
        for(std::uint64_t i = 0; i < n; ++i)
            v.array.push_back(parse(depth + 1));
        return v;
    }

    Value map(std::uint64_t n, int depth)
    {
        Value v;
        v.kind = Value::Kind::Map;
        for(std::uint64_t i = 0; i < n; ++i)
        {
            Value key = parse(depth + 1);
            if(key.kind != Value::Kind::Str)
                fail("MessagePack map with a key that is not a string");
            v.keys.push_back(std::move(key.s));
            v.values.push_back(parse(depth + 1));
        }
        return v;
    }

    Bytes in_;
    std::uint64_t pos_ = 0;
};

// --- Kernel resources -----------------------------------------------------------------------

struct Resources
{
    std::uint64_t vgprs;
    std::uint64_t sgprs;
    std::uint64_t lds_bytes;
    std::uint64_t scratch_bytes;
    std::uint64_t max_flat_workgroup_size;

    bool operator==(const Resources&) const = default;
};

using Kernels = std::map<std::string, Resources>;

// The kernels of the code object `code`, by mangled name.
Kernels read_kernels(const Bytes& code)
{
    constexpr std::uint32_t NT_AMDGPU_METADATA = 32;
    for(const Section& s : read_sections(code))
    {
        if(s.type != SHT_NOTE)
            continue;
        std::uint64_t at = s.offset;
        while(at + 12 <= s.offset + s.size)
        {
            const auto namesz = code.get<std::uint32_t>(at);
            const auto descsz = code.get<std::uint32_t>(at + 4);
            const auto type   = code.get<std::uint32_t>(at + 8);
            const auto name   = code.text(at + 12, namesz);
            const auto desc   = at + 12 + ((namesz + 3) & ~3u);
            at                = desc + ((descsz + 3) & ~3u);
            if(type != NT_AMDGPU_METADATA || !name.starts_with("AMDGPU"))
                continue;
            const Value metadata = MsgPack(code.slice(desc, descsz)).parse();
            const Value* list    = metadata.find("amdhsa.kernels");
            if(!list || list->kind != Value::Kind::Array)
                fail("AMDGPU metadata without amdhsa.kernels");
            Kernels kernels;
            for(const Value& k : list->array)
            {
                const Value* kernel_name = k.find(".name");
                if(!kernel_name || kernel_name->kind != Value::Kind::Str || !k.find(".vgpr_count"))
                    fail("kernel metadata without .name and .vgpr_count");
                // gfx90a and later count the accumulation registers in .vgpr_count.
                kernels[kernel_name->s] = {k.number(".vgpr_count"),
                                           k.number(".sgpr_count"),
                                           k.number(".group_segment_fixed_size"),
                                           k.number(".private_segment_fixed_size"),
                                           k.number(".max_flat_workgroup_size")};
            }
            return kernels;
        }
    }
    fail("code object without AMDGPU metadata");
}

std::vector<std::uint8_t> read_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if(!in)
        fail("cannot read " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Whether `add_object` found kernels of the target GPU in an object, and if not, why: an object
// the device compiler never touched (no .hip_fatbin at all, such as a shard with no configs, see
// libautoshard.cpp) is unremarkable, but one that has device code and still names no image of
// `gpu` means the object was not compiled for the GPU this table is for, which is always a build
// misconfiguration for the per-GPU library kernel_resources_gen is run on.
enum class Contribution
{
    Added,
    NoFatbin,
    NoDeviceImage
};

// Add the kernels of `path` that have a handle to `table`. A kernel already in `table` with other
// resources takes the worse of the two, the one with the least occupancy, and is noted in
// `conflicts`: the most vgprs, sgprs, LDS and scratch, since any of them can only lower the
// compiler's reported occupancy. max_flat_workgroup_size instead takes the most permissive (the
// largest), since compiled_waves_per_simd() uses it as a validity gate, not an occupancy input:
// the smaller of two conflicting values would wrongly report "unknown" (0) for a workgroup size
// the kernel actually linked in supports, rather than a conservative but real occupancy number.
Contribution add_object(const std::string& path,
                        const std::string& gpu,
                        Kernels& table,
                        std::set<std::string>& conflicts)
{
    const std::vector<std::uint8_t> file = read_file(path);
    const Bytes elf(file.data(), file.size());
    const std::vector<Section> sections = read_sections(elf);

    const Section* fatbin = nullptr;
    for(const Section& s : sections)
        if(s.name == ".hip_fatbin")
            fatbin = &s;
    if(!fatbin)
        return Contribution::NoFatbin;
    const std::optional<Bytes> device =
        find_device_image(elf.slice(fatbin->offset, fatbin->size), gpu);
    if(!device)
        return Contribution::NoDeviceImage;

    const std::set<std::string> handles = defined_data_symbols(elf, sections);
    for(const auto& [name, r] : read_kernels(*device))
    {
        if(!handles.contains(name))
            continue;
        const auto [it, inserted] = table.emplace(name, r);
        if(inserted || it->second == r)
            continue;
        conflicts.insert(name);
        Resources& t = it->second;
        t            = {std::max(t.vgprs, r.vgprs),
                        std::max(t.sgprs, r.sgprs),
                        std::max(t.lds_bytes, r.lds_bytes),
                        std::max(t.scratch_bytes, r.scratch_bytes),
                        std::max(t.max_flat_workgroup_size, r.max_flat_workgroup_size)};
    }
    return Contribution::Added;
}

void write_table(const std::string& path, const std::string& gpu, const Kernels& kernels)
{
    std::ofstream out(path);
    if(!out)
        fail("cannot write " + path);
    out << "// Generated by hipconv/cmake/kernel_resources_gen.cpp for " << gpu
        << ". Do not edit.\n"
           "#include \"kernel_resources.h\"\n"
           "#include <algorithm>\n"
           "#include <functional>\n"
           "#include <iterator>\n"
           "#include <vector>\n\n";
    std::size_t n = 0;
    for(const auto& [name, r] : kernels)
    {
        if(name.find_first_not_of(
               "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_$.") !=
           std::string::npos)
            fail("kernel name with an unexpected character: " + name);
        out << "extern const char h" << n++ << " __asm__(\"" << name
            << "\") __attribute__((visibility(\"hidden\")));\n";
    }
    out << "\nnamespace\n{\nstruct Entry\n{\n    const void* handle;\n    "
           "hipconv::KernelResources resources;\n};\n\nconst Entry entries[] = {\n";
    n = 0;
    for(const auto& [name, r] : kernels)
        out << "    {&h" << n++ << ", {" << r.vgprs << ", " << r.sgprs << ", " << r.lds_bytes
            << ", " << r.scratch_bytes << ", " << r.max_flat_workgroup_size << "}},\n";
    out << "};\n} // namespace\n\n"
           "namespace hipconv\n{\n\n"
           "const KernelResources* find_kernel_resources(const void* handle)\n{\n"
           "    static const std::vector<Entry> sorted = [] {\n"
           "        std::vector<Entry> v(std::begin(entries), std::end(entries));\n"
           "        std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) {\n"
           "            return std::less<const void*>{}(a.handle, b.handle);\n"
           "        });\n"
           "        return v;\n"
           "    }();\n"
           "    const auto it = std::lower_bound(\n"
           "        sorted.begin(), sorted.end(), handle, [](const Entry& e, const void* h) {\n"
           "            return std::less<const void*>{}(e.handle, h);\n"
           "        });\n"
           "    return it != sorted.end() && it->handle == handle ? &it->resources : nullptr;\n"
           "}\n\n} // namespace hipconv\n";
    out.flush();
    if(!out)
        fail("cannot write " + path);
}

void expand(std::vector<std::string>& objects, const std::string& arg)
{
    if(arg.empty() || arg[0] != '@')
    {
        objects.push_back(arg);
        return;
    }
    std::ifstream list(arg.substr(1));
    if(!list)
        fail("cannot read " + arg.substr(1));
    for(std::string line; std::getline(list, line);)
        if(!line.empty())
            objects.push_back(line);
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        const bool dump = argc > 1 && std::string_view(argv[1]) == "--dump";
        // Both forms are <mode> <gpu> <output or --dump's gpu> ... with the objects from argv[3].
        constexpr int first = 3;
        if(argc <= first)
        {
            std::cerr << "usage: " << argv[0] << " <gpu> <output.cpp> <objects...>\n       "
                      << argv[0] << " --dump <gpu> <objects...>\n";
            return 2;
        }
        const std::string gpu = argv[dump ? 2 : 1];
        std::vector<std::string> objects;
        for(int i = first; i < argc; ++i)
            expand(objects, argv[i]);

        Kernels table;
        std::set<std::string> conflicts;
        std::size_t no_device_image = 0;
        std::string first_no_device_image;
        for(const std::string& object : objects)
        {
            try
            {
                if(add_object(object, gpu, table, conflicts) == Contribution::NoDeviceImage)
                {
                    if(no_device_image++ == 0)
                        first_no_device_image = object;
                }
            }
            catch(const std::exception& e)
            {
                fail(object + ": " + e.what());
            }
        }
        if(table.empty())
            fail("no kernel of " + gpu + " has a handle in " + std::to_string(objects.size()) +
                 " objects");
        if(!conflicts.empty())
        {
            std::cerr << "kernel_resources_gen: " << conflicts.size()
                      << " kernels compiled to different resources in different objects; "
                         "the table keeps the worst of each, e.g. "
                      << *conflicts.begin() << '\n';
        }
        if(no_device_image != 0)
        {
            // Every object here was built for the same per-GPU library, so one with device code
            // but none of it for `gpu` means that object was not compiled for this GPU: every
            // kernel the linker takes from it will report unknown occupancy. Unlike a missing
            // .hip_fatbin section (an object with no device code at all, such as an empty
            // autoshard shard), this is always worth a human's attention.
            std::cerr << "kernel_resources_gen: " << no_device_image << " of " << objects.size()
                      << " objects have device code but none of it for " << gpu << ", e.g. "
                      << first_no_device_image
                      << "; every kernel they define will report unknown occupancy\n";
        }
        if(dump)
        {
            for(const auto& [name, r] : table)
                std::cout << name << '\t' << r.vgprs << '\t' << r.sgprs << '\t' << r.lds_bytes
                          << '\t' << r.scratch_bytes << '\t' << r.max_flat_workgroup_size << '\n';
            return 0;
        }
        write_table(argv[2], gpu, table);
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << "kernel_resources_gen: " << e.what() << '\n';
        return 1;
    }
}
