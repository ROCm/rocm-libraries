// Launch an instrumented GEMM kernel (see instrument.py) with a hardware
// cluster shape and print every wave's dumped SGPR record as CSV.
//
// usage: mcast_host <co> <kernel> <kernarg_bytes> <dump_offset> <threads> <wave>
//                   <mt0> <mt1> <cx> <cy> <M,N,K,GSU>...
//
// Each problem launches one grid of
//   gridX = roundUp(ceil(M/mt0), cx),  gridY = roundUp(ceil(N/mt1) * GSU, cy)
// workgroups with cluster (cx, cy, 1). The kernel arguments carry only what
// the kernel reads before the dump point: the 16-byte header (Gemm info,
// GSU, WGM, numWG), the sizes and the dump pointer. Exit status is non-zero
// when a launch fails or the record count is not gridX * gridY * waves.
//
// dump_offset 0 launches an uninstrumented kernel (for rocgdb): no dump
// pointer, no records. The kernel must then be stopped before it reads the
// A/B/C/D pointers, which are left null.
//
// RCD_AID=1 is for instrument_aid.py kernels: a problem may add a 5th field
// WGM (default 1), the record columns are named for that layout, and padded
// workgroups exit before the dump, so the expected count is
// ceil(M/mt0) * ceil(N/mt1) * GSU * waves. internalArgs1 then also carries the
// partition's AID and XCC counts (RCD_NUM_AID, RCD_NUM_XCC; default 2 and 8).
// RCD_AID_MASKS=1 (with RCD_AID=1) names the columns for instrument_aid.py --masks.
//
// RCD_BATCH=B (default 1) launches B batches: gridZ = B, SizesFree2 = B, and B times
// the records. Every row ends with a batch column.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x)                                                                         \
    do                                                                                   \
    {                                                                                    \
        hipError_t e_ = (x);                                                             \
        if(e_ != hipSuccess)                                                             \
        {                                                                                \
            fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            exit(2);                                                                     \
        }                                                                                \
    } while(0)

static uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static uint32_t roundUp(uint32_t a, uint32_t b) { return ceilDiv(a, b) * b; }

int main(int argc, char** argv)
{
    if(argc < 12)
    {
        fprintf(stderr, "usage: %s co kernel kernarg_bytes dump_offset threads wave mt0 mt1 cx cy M,N,K,GSU...\n", argv[0]);
        return 1;
    }
    const char* co      = argv[1];
    const char* kname   = argv[2];
    uint32_t kernargSz  = atoi(argv[3]);
    uint32_t dumpOff    = atoi(argv[4]);
    uint32_t threads    = atoi(argv[5]);
    uint32_t wave       = atoi(argv[6]);
    uint32_t mt0        = atoi(argv[7]);
    uint32_t mt1        = atoi(argv[8]);
    uint32_t cx         = atoi(argv[9]);
    uint32_t cy         = atoi(argv[10]);
    uint32_t waves      = threads / wave;

    hipModule_t   mod;
    hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, co));
    CHECK(hipModuleGetFunction(&fn, mod, kname));

    int  bad = 0;
    bool aid = getenv("RCD_AID") != nullptr;
    // As ContractionSolution passes them to cluster kernels: AIDs in [31:22], XCCs in [21:16]
    // (gfx1250 SPX: 8 XCCs on 2 AIDs).
    uint32_t partBits = 0;
    if(aid)
    {
        const char* x = getenv("RCD_NUM_XCC");
        const char* n = getenv("RCD_NUM_AID");
        partBits      = (uint32_t(n ? atoi(n) : 2) << 22) | (uint32_t(x ? atoi(x) : 8) << 16);
    }
    bool        aidMasks = aid && getenv("RCD_AID_MASKS") != nullptr;
    const char* b        = getenv("RCD_BATCH");
    uint32_t    batch    = b ? atoi(b) : 1;
    if(batch < 1)
    {
        fprintf(stderr, "bad RCD_BATCH '%s'\n", b);
        return 1;
    }
    if(aidMasks)
        printf("M,N,K,GSU,WGM,gridX,gridY,wg0,wg1,wg2,gsuIdx,wave,mask0,mask1,mask2,ttmp6,batch\n");
    else if(aid)
        printf("M,N,K,GSU,WGM,gridX,gridY,wg0,wg1,wg2,wave,aidmsg,ttmp7,ttmp9,ttmp6,batch\n");
    else
        printf("M,N,K,GSU,gridX,gridY,wg0,wg1,wg2,wave,mask0,mask1,mask2,ttmp6,batch\n");
    for(int a = 11; a < argc; ++a)
    {
        uint32_t M, N, K, gsu;
        int      wgm = 1;
        int      nf  = sscanf(argv[a], "%u,%u,%u,%u,%d", &M, &N, &K, &gsu, &wgm);
        if(nf < 4 || (nf == 5 && !aid))
        {
            fprintf(stderr, "bad problem '%s'\n", argv[a]);
            return 1;
        }
        uint32_t gridX    = roundUp(ceilDiv(M, mt0), cx);
        uint32_t gridY    = roundUp(ceilDiv(N, mt1) * gsu, cy);
        uint32_t expected = (aid ? ceilDiv(M, mt0) * ceilDiv(N, mt1) * gsu * waves : gridX * gridY * waves)
                            * batch;
        size_t   bufBytes = 64 + size_t(expected) * 32 * 2; // 2x room to catch extra records

        void* dbuf;
        CHECK(hipMalloc(&dbuf, bufBytes));
        CHECK(hipMemset(dbuf, 0, bufBytes));

        std::vector<uint8_t> args(kernargSz, 0);
        auto put32 = [&](uint32_t off, uint32_t v) { memcpy(args.data() + off, &v, 4); };
        put32(0, 1u);              // Gemm info: 1 gemm, ArgType 0
        put32(4, gsu);             // kernel info0: GSU (StaggerU 0)
        put32(8, (uint32_t(wgm) & 0xffffu) | partBits); // kernel info1: WGM in [15:0]
        put32(12, gridX * gridY);  // numWG
        put32(16, M);              // SizesFree0
        put32(20, N);              // SizesFree1
        put32(24, batch);          // SizesFree2 (batch)
        put32(28, K);              // SizesSum0
        uint64_t p = reinterpret_cast<uint64_t>(dbuf);
        if(getenv("RCD_VERBOSE"))
            fprintf(stderr, "dump buffer %p (%zu bytes), kernarg %u bytes\n", dbuf, bufBytes, kernargSz);
        if(dumpOff != 0)
            memcpy(args.data() + dumpOff, &p, 8);
        size_t argSize = args.size();
        void*  extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args.data(),
                          HIP_LAUNCH_PARAM_BUFFER_SIZE, &argSize, HIP_LAUNCH_PARAM_END};

        hipLaunchAttribute attr;
        memset(&attr, 0, sizeof(attr));
        attr.id                 = hipLaunchAttributeClusterDimension;
        attr.val.clusterDim.x   = cx;
        attr.val.clusterDim.y   = cy;
        attr.val.clusterDim.z   = 1;
        HIP_LAUNCH_CONFIG cfg   = {};
        cfg.gridDimX            = gridX;
        cfg.gridDimY            = gridY;
        cfg.gridDimZ            = batch;
        cfg.blockDimX           = threads;
        cfg.blockDimY           = 1;
        cfg.blockDimZ           = 1;
        cfg.attrs               = &attr;
        cfg.numAttrs            = 1;
        CHECK(hipDrvLaunchKernelEx(&cfg, fn, nullptr, extra));
        CHECK(hipDeviceSynchronize());

        std::vector<uint32_t> host(bufBytes / 4);
        CHECK(hipMemcpy(host.data(), dbuf, bufBytes, hipMemcpyDeviceToHost));
        CHECK(hipFree(dbuf));
        if(dumpOff == 0)
            continue;
        uint32_t count = host[0];
        if(count != expected)
        {
            fprintf(stderr, "M=%u N=%u GSU=%u cluster=%ux%u: %u records, expected %u\n",
                    M, N, gsu, cx, cy, count, expected);
            bad = 1;
        }
        uint32_t n = count < 2 * expected ? count : 2 * expected;
        for(uint32_t i = 0; i < n; ++i)
        {
            const uint32_t* r = &host[16 + i * 8];
            if(aidMasks) // dword 2 = (WorkGroup2 << 16) | GSUSumIdx
                printf("%u,%u,%u,%u,%d,%u,%u,%u,%u,%u,%u,%u,0x%x,0x%x,0x%x,0x%x,%u\n", M, N, K, gsu,
                       wgm, gridX, gridY, r[0], r[1], r[2] >> 16, r[2] & 0xffff, r[3], r[4], r[5],
                       r[6], r[7], batch);
            else if(aid)
                printf("%u,%u,%u,%u,%d,%u,%u,%u,%u,%u,%u,0x%x,0x%x,0x%x,0x%x,%u\n", M, N, K, gsu, wgm,
                       gridX, gridY, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], batch);
            else
                printf("%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,0x%x,0x%x,0x%x,0x%x,%u\n", M, N, K, gsu, gridX,
                       gridY, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], batch);
        }
    }
    CHECK(hipModuleUnload(mod));
    return bad;
}
