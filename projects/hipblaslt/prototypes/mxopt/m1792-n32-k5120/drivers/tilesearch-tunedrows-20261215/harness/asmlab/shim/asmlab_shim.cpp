// asmlab capture shim (LD_PRELOAD). Intercepts HIP module loading and kernel launches,
// logs every module launch/memset, and for launches whose kernel name matches ASMLAB_RE dumps:
// code object, kernarg bytes, geometry, and the contents (before and after the launch)
// of every device allocation referenced by an 8-byte-aligned kernarg word.
//
// Env: ASMLAB_DIR (output dir), ASMLAB_RE (ECMAScript regex, default ".*"),
//      ASMLAB_MAX (captures per kernel name, default 1), ASMLAB_SKIP (matching launches per
//      name to skip before capturing, default 0), ASMLAB_MAXBUF (max bytes dumped per
//      allocation, default 1 GiB).
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <regex>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {
std::recursive_mutex mu;
struct Mod { std::vector<char> bytes; std::string path; };
std::map<hipModule_t, Mod> mods;
std::map<hipFunction_t, std::pair<hipModule_t, std::string>> funcs;
std::map<std::string, int> ncap, nseen;
std::map<hipModule_t, std::string> dumped;
long seq = 0;
FILE* g_log = nullptr;
std::string outdir;
std::regex* re = nullptr;
int maxcap = 1, skip = 0;
int armed = -1;  // -1: always armed (no asmlab_arm call yet)
size_t maxbuf = size_t(1) << 30;

template <class F> F real(const char* n) {
  void* p = dlvsym(RTLD_NEXT, n, "hip_4.2");
  if (!p) p = dlsym(RTLD_NEXT, n);
  if (!p) { fprintf(stderr, "asmlab: missing %s\n", n); abort(); }
  return reinterpret_cast<F>(p);
}

void init() {
  if (g_log) return;
  const char* d = getenv("ASMLAB_DIR");
  outdir = d ? d : "/tmp/asmlab";
  mkdir(outdir.c_str(), 0755);
  g_log = fopen((outdir + "/launches.log").c_str(), "a");
  re = new std::regex(getenv("ASMLAB_RE") ? getenv("ASMLAB_RE") : ".*");
  if (getenv("ASMLAB_MAX")) maxcap = atoi(getenv("ASMLAB_MAX"));
  if (getenv("ASMLAB_SKIP")) skip = atoi(getenv("ASMLAB_SKIP"));
  if (getenv("ASMLAB_MAXBUF")) maxbuf = strtoull(getenv("ASMLAB_MAXBUF"), nullptr, 0);
}

uint64_t rd(const char* p, int n) { uint64_t v = 0; memcpy(&v, p, n); return v; }

// Size of an in-memory image: ELF, clang offload bundle, or compressed bundle (v2/v3).
size_t image_size(const void* img) {
  const char* p = static_cast<const char*>(img);
  if (!memcmp(p, "\x7f" "ELF", 4)) {
    size_t shoff = rd(p + 0x28, 8), phoff = rd(p + 0x20, 8);
    size_t shentsize = rd(p + 0x3a, 2), shnum = rd(p + 0x3c, 2);
    size_t phentsize = rd(p + 0x36, 2), phnum = rd(p + 0x38, 2);
    size_t end = shoff + shentsize * shnum;
    for (size_t i = 0; i < shnum; i++) {
      const char* s = p + shoff + i * shentsize;
      if (rd(s + 4, 4) != 8) end = std::max<size_t>(end, rd(s + 0x18, 8) + rd(s + 0x20, 8));
    }
    for (size_t i = 0; i < phnum; i++) {
      const char* s = p + phoff + i * phentsize;
      end = std::max<size_t>(end, rd(s + 8, 8) + rd(s + 0x20, 8));
    }
    return end;
  }
  if (!memcmp(p, "__CLANG_OFFLOAD_BUNDLE__", 24)) {
    uint64_t n = rd(p + 24, 8);
    const char* q = p + 32;
    size_t end = 0;
    for (uint64_t i = 0; i < n; i++) {
      uint64_t off = rd(q, 8), sz = rd(q + 8, 8), idl = rd(q + 16, 8);
      end = std::max<size_t>(end, off + sz);
      q += 24 + idl;
    }
    return end;
  }
  if (!memcmp(p, "CCOB", 4)) {
    uint16_t ver = rd(p + 4, 2);
    if (ver == 2) return rd(p + 8, 4);
    if (ver >= 3) return rd(p + 8, 8);
  }
  fprintf(stderr, "asmlab: unknown image format, dumping 0 bytes\n");
  return 0;
}

// Minimal msgpack reader for NT_AMDGPU_METADATA (kernel arg offsets/sizes).
struct MP {
  const unsigned char* p;
  uint64_t be(int n) { uint64_t v = 0; for (int i = 0; i < n; i++) v = v << 8 | *p++; return v; }
  // type: 0 nil/bool, 1 int, 2 str, 3 array, 4 map, 5 other
  int next(uint64_t& iv, std::string& sv, uint64_t& len) {
    unsigned c = *p++;
    if (c <= 0x7f) { iv = c; return 1; }
    if (c >= 0xe0) { iv = (uint64_t)(int8_t)c; return 1; }
    if ((c & 0xf0) == 0x80) { len = c & 0xf; return 4; }
    if ((c & 0xf0) == 0x90) { len = c & 0xf; return 3; }
    if ((c & 0xe0) == 0xa0) { len = c & 0x1f; sv.assign((const char*)p, len); p += len; return 2; }
    switch (c) {
      case 0xc0: case 0xc2: case 0xc3: return 0;
      case 0xcc: iv = be(1); return 1; case 0xcd: iv = be(2); return 1;
      case 0xce: iv = be(4); return 1; case 0xcf: iv = be(8); return 1;
      case 0xd0: iv = (int8_t)be(1); return 1; case 0xd1: iv = (int16_t)be(2); return 1;
      case 0xd2: iv = (int32_t)be(4); return 1; case 0xd3: iv = be(8); return 1;
      case 0xd9: len = be(1); sv.assign((const char*)p, len); p += len; return 2;
      case 0xda: len = be(2); sv.assign((const char*)p, len); p += len; return 2;
      case 0xdb: len = be(4); sv.assign((const char*)p, len); p += len; return 2;
      case 0xc4: len = be(1); p += len; return 5; case 0xc5: len = be(2); p += len; return 5;
      case 0xc6: len = be(4); p += len; return 5;
      case 0xca: p += 4; return 5; case 0xcb: p += 8; return 5;
      case 0xd4: p += 2; return 5; case 0xd5: p += 3; return 5; case 0xd6: p += 5; return 5;
      case 0xd7: p += 9; return 5; case 0xd8: p += 17; return 5;
      case 0xc7: len = be(1); p += 1 + len; return 5; case 0xc8: len = be(2); p += 1 + len; return 5;
      case 0xc9: len = be(4); p += 1 + len; return 5;
      case 0xdc: len = be(2); return 3; case 0xdd: len = be(4); return 3;
      case 0xde: len = be(2); return 4; case 0xdf: len = be(4); return 4;
    }
    return 5;
  }
  void skipv() {
    uint64_t iv, len = 0; std::string sv; int t = next(iv, sv, len);
    if (t == 3) for (uint64_t i = 0; i < len; i++) skipv();
    if (t == 4) for (uint64_t i = 0; i < 2 * len; i++) skipv();
  }
};

bool kernel_args(const std::vector<char>& elf, const std::string& name,
                 std::vector<std::pair<uint64_t, uint64_t>>& args) {
  const char* p = elf.data();
  if (elf.size() < 64 || memcmp(p, "\x7f" "ELF", 4)) return false;
  size_t shoff = rd(p + 0x28, 8), shentsize = rd(p + 0x3a, 2), shnum = rd(p + 0x3c, 2);
  for (size_t i = 0; i < shnum; i++) {
    const char* s = p + shoff + i * shentsize;
    if (rd(s + 4, 4) != 7) continue;  // SHT_NOTE
    const char* n = p + rd(s + 0x18, 8);
    const char* ne = n + rd(s + 0x20, 8);
    while (n < ne) {
      uint32_t namesz = rd(n, 4), descsz = rd(n + 4, 4), type = rd(n + 8, 4);
      const char* desc = n + 12 + ((namesz + 3) & ~3u);
      if (type == 32) {
        MP m{(const unsigned char*)desc};
        uint64_t iv, len = 0; std::string sv;
        if (m.next(iv, sv, len) != 4) return false;
        uint64_t top = len;
        for (uint64_t t = 0; t < top; t++) {
          m.next(iv, sv, len);
          if (sv != "amdhsa.kernels") { m.skipv(); continue; }
          uint64_t nk = 0; m.next(iv, sv, nk);
          for (uint64_t k = 0; k < nk; k++) {
            uint64_t nf = 0; m.next(iv, sv, nf);
            std::string kname; std::vector<std::pair<uint64_t, uint64_t>> a;
            for (uint64_t f = 0; f < nf; f++) {
              std::string key; m.next(iv, key, len);
              if (key == ".name") { m.next(iv, kname, len); }
              else if (key == ".args") {
                uint64_t na = 0; m.next(iv, sv, na);
                for (uint64_t j = 0; j < na; j++) {
                  uint64_t nm = 0; m.next(iv, sv, nm); uint64_t off = 0, sz = 0;
                  std::string kind;
                  for (uint64_t q = 0; q < nm; q++) {
                    std::string k2; m.next(iv, k2, len);
                    if (k2 == ".offset") m.next(off, sv, len);
                    else if (k2 == ".size") m.next(sz, sv, len);
                    else if (k2 == ".value_kind") m.next(iv, kind, len);
                    else m.skipv();
                  }
                  // hidden (implicit) args are filled by the runtime, not passed in params
                  if (kind.rfind("hidden_", 0) != 0) a.push_back({off, sz});
                }
              } else m.skipv();
            }
            if (kname == name) { args = a; return true; }
          }
        }
      }
      n = desc + ((descsz + 3) & ~3u);
    }
  }
  return false;
}

std::vector<char> elf_of(const std::vector<char>& b) {
  if (b.size() >= 4 && !memcmp(b.data(), "\x7f" "ELF", 4)) return b;
  if (b.size() >= 32 && !memcmp(b.data(), "__CLANG_OFFLOAD_BUNDLE__", 24)) {
    const char* p = b.data();
    uint64_t n = rd(p + 24, 8);
    const char* q = p + 32;
    for (uint64_t i = 0; i < n; i++) {
      uint64_t off = rd(q, 8), sz = rd(q + 8, 8), idl = rd(q + 16, 8);
      std::string id(q + 24, idl);
      if (id.find("gfx950") != std::string::npos) return std::vector<char>(p + off, p + off + sz);
      q += 24 + idl;
    }
  }
  return {};
}

std::vector<char> mod_bytes(hipModule_t m) {
  auto& md = mods[m];
  if (!md.bytes.empty() || md.path.empty()) return md.bytes;
  std::vector<char> v;
  FILE* f = fopen(md.path.c_str(), "rb");
  if (!f) return v;
  fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET);
  if (fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
  fclose(f);
  return v;
}

void wfile(const std::string& path, const void* p, size_t n) {
  FILE* f = fopen(path.c_str(), "wb"); fwrite(p, 1, n, f); fclose(f);
}

struct Buf { uintptr_t base; size_t size; };

std::vector<Buf> find_bufs(const std::vector<char>& ka) {
  std::vector<Buf> bufs;
  for (size_t o = 0; o + 8 <= ka.size(); o += 8) {
    uintptr_t v = rd(ka.data() + o, 8);
    if (v < 0x100000) continue;
    bool known = false;
    for (auto& b : bufs) if (v >= b.base && v < b.base + b.size) known = true;
    if (known) continue;
    hipDeviceptr_t base = nullptr; size_t size = 0;
    if (hipMemGetAddressRange(&base, &size, (hipDeviceptr_t)v) == hipSuccess && base && size)
      bufs.push_back({(uintptr_t)base, size});
    (void)hipGetLastError();
  }
  return bufs;
}

void dump_bufs(const std::string& dir, const std::vector<Buf>& bufs, const char* tag) {
  hipDeviceSynchronize();
  for (size_t i = 0; i < bufs.size(); i++) {
    size_t n = std::min(bufs[i].size, maxbuf);
    std::vector<char> h(n);
    hipMemcpy(h.data(), (void*)bufs[i].base, n, hipMemcpyDeviceToHost);
    wfile(dir + "/buf" + std::to_string(i) + "." + tag + ".bin", h.data(), n);
  }
}

using LaunchFn = hipError_t (*)(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned,
                                unsigned, unsigned, hipStream_t, void**, void**);
using ExtFn = hipError_t (*)(hipFunction_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, size_t, hipStream_t, void**, void**, hipEvent_t, hipEvent_t,
                             uint32_t);

// Logs the launch; if it is to be captured, dumps everything but the post-launch buffers and
// returns the capture directory.
std::string pre_launch(const char* api, hipFunction_t f, const unsigned grid[3],
                       const unsigned block[3], size_t shmem, hipStream_t stream, void** params,
                       void** extra, uint32_t flags, std::vector<Buf>& bufs) {
  std::lock_guard<std::recursive_mutex> g(mu);
  init();
  auto it = funcs.find(f);
  std::string name = it == funcs.end() ? "?" : it->second.second;
  hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
  hipStreamIsCapturing(stream, &cs);
  (void)hipGetLastError();
  long id = seq++;
  fprintf(g_log, "%ld %s %s grid=%u,%u,%u block=%u,%u,%u shmem=%zu flags=%u stream=%p capturing=%d\n",
          id, api, name.c_str(), grid[0], grid[1], grid[2], block[0], block[1], block[2], shmem,
          flags, (void*)stream, (int)cs);
  fflush(g_log);
  if (it == funcs.end() || !std::regex_search(name, *re)) return "";
  if (getenv("ASMLAB_LOGARGS")) {  // kernarg words of every matching launch (also in graphs)
    std::vector<char> k;
    if (extra) {
      void* bp = nullptr; size_t* sz = nullptr;
      for (int i = 0; extra[i] != HIP_LAUNCH_PARAM_END; i += 2) {
        if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER) bp = extra[i + 1];
        if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) sz = (size_t*)extra[i + 1];
      }
      if (bp && sz) k.assign((char*)bp, (char*)bp + *sz);
    } else if (params) {
      std::vector<std::pair<uint64_t, uint64_t>> a;
      if (kernel_args(elf_of(mod_bytes(it->second.first)), name, a)) {
        uint64_t end = 0;
        for (auto& x : a) end = std::max(end, x.first + x.second);
        k.assign((end + 7) & ~7ull, 0);
        for (size_t i = 0; i < a.size(); i++) memcpy(k.data() + a[i].first, params[i], a[i].second);
      }
    }
    fprintf(g_log, "%ld kernarg", id);
    for (size_t o = 0; o + 8 <= k.size(); o += 8) fprintf(g_log, " %llx", (unsigned long long)rd(k.data() + o, 8));
    fprintf(g_log, "\n"); fflush(g_log);
  }
  if (cs != hipStreamCaptureStatusNone || armed == 0) return "";
  if (nseen[name]++ < skip || ncap[name] >= maxcap) return "";
  int ci = ncap[name]++;
  hipModule_t m = it->second.first;
  std::vector<char> raw = mod_bytes(m);
  std::vector<char> elf = elf_of(raw);
  std::vector<char> ka;
  std::vector<std::pair<uint64_t, uint64_t>> args;
  if (extra) {
    void* bp = nullptr; size_t* sz = nullptr;
    for (int i = 0; extra[i] != HIP_LAUNCH_PARAM_END; i += 2) {
      if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER) bp = extra[i + 1];
      if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) sz = (size_t*)extra[i + 1];
    }
    if (bp && sz) ka.assign((char*)bp, (char*)bp + *sz);
  } else if (params) {
    if (!kernel_args(elf, name, args)) {
      fprintf(stderr, "asmlab: no metadata for %s (params launch); not captured\n", name.c_str());
      return "";
    }
    uint64_t end = 0;
    for (auto& a : args) end = std::max(end, a.first + a.second);
    ka.assign(end, 0);
    for (size_t i = 0; i < args.size(); i++) memcpy(ka.data() + args[i].first, params[i], args[i].second);
  }
  std::string dir = outdir + "/caps"; mkdir(dir.c_str(), 0755);
  dir += "/" + std::to_string(id); mkdir(dir.c_str(), 0755);
  std::string co = dumped[m];
  if (co.empty()) {
    char hn[64]; uint64_t h = 1469598103934665603ULL;
    for (char c : raw) h = (h ^ (unsigned char)c) * 1099511628211ULL;
    snprintf(hn, sizeof hn, "%016llx", (unsigned long long)h);
    std::string cdir = outdir + "/co"; mkdir(cdir.c_str(), 0755);
    co = cdir + "/" + hn + ".co";
    wfile(co, raw.data(), raw.size());
    dumped[m] = co;
  }
  wfile(dir + "/kernarg.bin", ka.data(), ka.size());
  bufs = find_bufs(ka);
  FILE* j = fopen((dir + "/meta.json").c_str(), "w");
  fprintf(j, "{\"name\": \"%s\", \"api\": \"%s\", \"capture_index\": %d, \"code_object\": \"%s\",\n",
          name.c_str(), api, ci, co.c_str());
  fprintf(j, " \"module_path\": \"%s\", \"grid\": [%u, %u, %u], \"block\": [%u, %u, %u],\n",
          mods[m].path.c_str(), grid[0], grid[1], grid[2], block[0], block[1], block[2]);
  fprintf(j, " \"shmem\": %zu, \"flags\": %u, \"kernarg_size\": %zu, \"params_launch\": %s,\n",
          shmem, flags, ka.size(), params && !extra ? "true" : "false");
  fprintf(j, " \"args\": [");
  for (size_t i = 0; i < args.size(); i++)
    fprintf(j, "%s[%llu, %llu]", i ? ", " : "", (unsigned long long)args[i].first, (unsigned long long)args[i].second);
  fprintf(j, "],\n");
  fprintf(j, " \"buffers\": [");
  for (size_t i = 0; i < bufs.size(); i++)
    fprintf(j, "%s{\"base\": %llu, \"size\": %zu}", i ? ", " : "", (unsigned long long)bufs[i].base,
            bufs[i].size);
  fprintf(j, "]}\n");
  fclose(j);
  dump_bufs(dir, bufs, "pre");
  return dir;
}
}  // namespace

extern "C" {
// Python: ctypes.CDLL(None).asmlab_arm(1) before the call to capture, (0) after.
void asmlab_arm(int on) { std::lock_guard<std::recursive_mutex> g(mu); init(); armed = on;
  fprintf(g_log, "# armed=%d\n", on); fflush(g_log); }
hipError_t hipModuleLoad(hipModule_t* m, const char* fname) {
  static auto r = real<hipError_t (*)(hipModule_t*, const char*)>("hipModuleLoad");
  hipError_t e = r(m, fname);
  if (e == hipSuccess) { std::lock_guard<std::recursive_mutex> g(mu); mods[*m].path = fname; }
  return e;
}
hipError_t hipModuleLoadData(hipModule_t* m, const void* img) {
  static auto r = real<hipError_t (*)(hipModule_t*, const void*)>("hipModuleLoadData");
  hipError_t e = r(m, img);
  if (e == hipSuccess) {
    std::lock_guard<std::recursive_mutex> g(mu);
    size_t n = image_size(img);
    mods[*m].bytes.assign((const char*)img, (const char*)img + n);
  }
  return e;
}
hipError_t hipModuleLoadDataEx(hipModule_t* m, const void* img, unsigned int n,
                               hipJitOption* o, void** v) {
  static auto r = real<hipError_t (*)(hipModule_t*, const void*, unsigned, hipJitOption*, void**)>(
      "hipModuleLoadDataEx");
  hipError_t e = r(m, img, n, o, v);
  if (e == hipSuccess) {
    std::lock_guard<std::recursive_mutex> g(mu);
    size_t s = image_size(img);
    mods[*m].bytes.assign((const char*)img, (const char*)img + s);
  }
  return e;
}
hipError_t hipModuleGetFunction(hipFunction_t* f, hipModule_t m, const char* name) {
  static auto r = real<hipError_t (*)(hipFunction_t*, hipModule_t, const char*)>("hipModuleGetFunction");
  hipError_t e = r(f, m, name);
  if (e == hipSuccess) { std::lock_guard<std::recursive_mutex> g(mu); funcs[*f] = {m, name}; }
  return e;
}
hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shmem,
                                 hipStream_t s, void** params, void** extra) {
  static auto r = real<LaunchFn>("hipModuleLaunchKernel");
  unsigned grid[3] = {gx, gy, gz}, block[3] = {bx, by, bz};
  std::vector<Buf> bufs;
  std::string dir = pre_launch("module", f, grid, block, shmem, s, params, extra, 0, bufs);
  hipError_t e = r(f, gx, gy, gz, bx, by, bz, shmem, s, params, extra);
  if (!dir.empty()) { std::lock_guard<std::recursive_mutex> g(mu); dump_bufs(dir, bufs, "post"); }
  return e;
}
hipError_t hipExtModuleLaunchKernel(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz,
                                    uint32_t lx, uint32_t ly, uint32_t lz, size_t shmem,
                                    hipStream_t s, void** params, void** extra, hipEvent_t e0,
                                    hipEvent_t e1, uint32_t flags) {
  static auto r = real<ExtFn>("hipExtModuleLaunchKernel");
  unsigned grid[3] = {gx / lx, gy / ly, gz / lz}, block[3] = {lx, ly, lz};
  std::vector<Buf> bufs;
  std::string dir = pre_launch("ext", f, grid, block, shmem, s, params, extra, flags, bufs);
  hipError_t e = r(f, gx, gy, gz, lx, ly, lz, shmem, s, params, extra, e0, e1, flags);
  if (!dir.empty()) { std::lock_guard<std::recursive_mutex> g(mu); dump_bufs(dir, bufs, "post"); }
  return e;
}
hipError_t hipLaunchKernel(const void* fn, dim3 g, dim3 b, void** args, size_t shmem, hipStream_t s) {
  static auto r = real<hipError_t (*)(const void*, dim3, dim3, void**, size_t, hipStream_t)>("hipLaunchKernel");
  { std::lock_guard<std::recursive_mutex> g_(mu); init();
    const char* n = hipKernelNameRefByPtr(fn, s);
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    hipStreamIsCapturing(s, &cs); (void)hipGetLastError();
    fprintf(g_log, "%ld launchKernel %s grid=%u,%u,%u block=%u,%u,%u stream=%p capturing=%d\n", seq++,
            n ? n : "?", g.x, g.y, g.z, b.x, b.y, b.z, (void*)s, (int)cs);
    fflush(g_log); }
  return r(fn, g, b, args, shmem, s);
}
hipError_t hipMemcpyAsync(void* d, const void* src, size_t n, hipMemcpyKind k, hipStream_t s) {
  static auto r = real<hipError_t (*)(void*, const void*, size_t, hipMemcpyKind, hipStream_t)>("hipMemcpyAsync");
  { std::lock_guard<std::recursive_mutex> g(mu); init();
    fprintf(g_log, "%ld memcpyAsync dst=%p src=%p bytes=%zu kind=%d stream=%p\n", seq++, d, src, n, (int)k, (void*)s);
    fflush(g_log); }
  return r(d, src, n, k, s);
}
hipError_t hipMemcpyWithStream(void* d, const void* src, size_t n, hipMemcpyKind k, hipStream_t s) {
  static auto r = real<hipError_t (*)(void*, const void*, size_t, hipMemcpyKind, hipStream_t)>("hipMemcpyWithStream");
  { std::lock_guard<std::recursive_mutex> g(mu); init();
    fprintf(g_log, "%ld memcpyWithStream dst=%p src=%p bytes=%zu kind=%d stream=%p\n", seq++, d, src, n, (int)k, (void*)s);
    fflush(g_log); }
  return r(d, src, n, k, s);
}
hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t s) {
  static auto r = real<hipError_t (*)(void*, int, size_t, hipStream_t)>("hipMemsetAsync");
  { std::lock_guard<std::recursive_mutex> g(mu); init();
    fprintf(g_log, "%ld memsetAsync ptr=%p val=%d bytes=%zu stream=%p\n", seq++, p, v, n, (void*)s);
    fflush(g_log); }
  return r(p, v, n, s);
}
hipError_t hipMemsetD32Async(hipDeviceptr_t p, int v, size_t n, hipStream_t s) {
  static auto r = real<hipError_t (*)(hipDeviceptr_t, int, size_t, hipStream_t)>("hipMemsetD32Async");
  { std::lock_guard<std::recursive_mutex> g(mu); init();
    fprintf(g_log, "%ld memsetD32Async ptr=%p val=%d count=%zu stream=%p\n", seq++, p, v, n, (void*)s);
    fflush(g_log); }
  return r(p, v, n, s);
}
hipError_t hipMemset(void* p, int v, size_t n) {
  static auto r = real<hipError_t (*)(void*, int, size_t)>("hipMemset");
  { std::lock_guard<std::recursive_mutex> g(mu); init();
    fprintf(g_log, "%ld memset ptr=%p val=%d bytes=%zu\n", seq++, p, v, n); fflush(g_log); }
  return r(p, v, n);
}
}
