// The int8 network of perf_model/mlp.h.
//
// mlp.h includes this file in namespace portable (HIPCONV_PERF_MODEL_VNNI 0), code for any CPU,
// and in namespace vnni (1), AVX-512 VNNI code. detail::use_vnni() picks one at run time.

// No FMA contraction: each layer rounds as int8_predict in tools/perf_model/int8.py does.
//
// int8_predict rounds SCALE × acc to float32 before adding the bias. A fused multiply-add rounds
// once, which moves y by up to half an ulp of the product: enough to change y's uint8 when y lies
// at a rounding boundary, and the change propagates through the later layers. clang contracts
// across statements in HIP sources (-ffp-contract=fast-honor-pragmas).
//
// Each function that scales an accumulator opens with #pragma clang fp contract(off), which lasts
// to the end of its body.

// acc[t][o] += Σ_{i < 4 × groups} x[t][i] W[i][o] for the configs t < n; w is int8 in VNNI order,
// [group][output][4], and x[t] holds 4 × groups bytes.
inline void dot(const std::int8_t* w, const std::uint8_t* const* x, int groups, int n, Acc& acc)
{
    using weights::HIDDEN;
#if HIPCONV_PERF_MODEL_VNNI
    static_assert(HIDDEN == 64, "four zmm of int32 accumulators per config");
    __m512i a[BATCH][4];
    for(int t = 0; t < BATCH; ++t)
        for(int k = 0; k < 4; ++k)
            a[t][k] = _mm512_loadu_si512(acc[t].data() + 16 * k);
    for(int g = 0; g < groups; ++g)
    {
        const std::int8_t* wg = w + g * HIDDEN * 4;
        const __m512i w0      = _mm512_load_si512(wg);
        const __m512i w1      = _mm512_load_si512(wg + 64);
        const __m512i w2      = _mm512_load_si512(wg + 128);
        const __m512i w3      = _mm512_load_si512(wg + 192);
        for(int t = 0; t < n; ++t)
        {
            std::int32_t four;
            std::memcpy(&four, x[t] + 4 * g, 4);
            const __m512i xb = _mm512_set1_epi32(four);
            a[t][0]          = _mm512_dpbusd_epi32(a[t][0], xb, w0);
            a[t][1]          = _mm512_dpbusd_epi32(a[t][1], xb, w1);
            a[t][2]          = _mm512_dpbusd_epi32(a[t][2], xb, w2);
            a[t][3]          = _mm512_dpbusd_epi32(a[t][3], xb, w3);
        }
    }
    for(int t = 0; t < BATCH; ++t)
        for(int k = 0; k < 4; ++k)
            _mm512_storeu_si512(acc[t].data() + 16 * k, a[t][k]);
#else
    for(int g = 0; g < groups; ++g)
        for(int t = 0; t < n; ++t)
            for(int o = 0; o < HIDDEN; ++o)
                for(int j = 0; j < 4; ++j)
                    acc[t][o] += static_cast<std::int32_t>(x[t][4 * g + j]) *
                                 static_cast<std::int32_t>(w[(g * HIDDEN + o) * 4 + j]);
#endif
}

// The layer features' products with the first layer: the same for every config of a ranking.
inline std::array<std::int32_t, weights::HIDDEN>
layer_term(const std::array<std::uint8_t, weights::LAYER_GROUPS * 4>& xl)
{
    Acc acc{};
    const std::uint8_t* x[BATCH] = {xl.data()};
    dot(weights::PARAMS.W0_LAYER, x, weights::LAYER_GROUPS, 1, acc);
    return acc[0];
}

// The first layer's output for BATCH configs, quantized as layer 2's input. xc holds the quantized
// cost features; `layer` the layer_term.
inline void first_layer(const Bytes<weights::NUM_COST>& xc,
                        const ConfigInputs* const* in,
                        const std::array<std::int32_t, weights::HIDDEN>& layer,
                        Bytes<weights::HIDDEN>& out)
{
#pragma clang fp contract(off)
    using namespace weights;
    const Params& P = PARAMS;
    Acc acc;
    for(int t = 0; t < BATCH; ++t)
        acc[t] = layer;
    const std::uint8_t* x[BATCH];
    for(int t = 0; t < BATCH; ++t)
        x[t] = xc[t].data();
    dot(P.W0_COST, x, COST_GROUPS, BATCH, acc);
    // Each config's own family's fields, against that family's groups of weights.
    for(int t = 0; t < BATCH; ++t)
    {
        const int f      = in[t]->family;
        const int groups = FIELD_GROUP_BEGIN[f + 1] - FIELD_GROUP_BEGIN[f];
        if(groups == 0)
            continue;
        Acc one{};
        const std::uint8_t* xp[BATCH] = {in[t]->fields.data()};
        dot(P.W0_FIELDS + FIELD_GROUP_BEGIN[f] * HIDDEN * 4, xp, groups, 1, one);
        for(int o = 0; o < HIDDEN; ++o)
            acc[t][o] += one[0][o];
    }
    for(int t = 0; t < BATCH; ++t)
    {
        const float* bias = P.FAMILY_BIAS + in[t]->family * HIDDEN;
        for(int o = 0; o < HIDDEN; ++o)
        {
            const float p = P.SCALE0[o] * static_cast<float>(acc[t][o]);
            const float y = p + bias[o];
            out[t][o]     = quantize(activation(y), P.IN_SCALE1[o], P.IN_ZERO1[o]);
        }
    }
}

// Hidden layer l + 2 (l = 0, 1, 2): its output from the quantized input h, quantized in place as
// the next layer's input.
inline void hidden_layer(int l, Bytes<weights::HIDDEN>& h)
{
#pragma clang fp contract(off)
    using namespace weights;
    static_assert(DEPTH == 4, "the exported model has four hidden layers");
    const Params& P              = PARAMS;
    const std::int8_t* const W[] = {P.W1, P.W2, P.W3};
    const float* const S[]       = {P.SCALE1, P.SCALE2, P.SCALE3};
    const float* const B[]       = {P.BIAS1, P.BIAS2, P.BIAS3};
    const float* const NS[]      = {P.IN_SCALE2, P.IN_SCALE3, P.IN_SCALE4};
    const float* const NZ[]      = {P.IN_ZERO2, P.IN_ZERO3, P.IN_ZERO4};
    Acc acc{};
    const std::uint8_t* x[BATCH];
    for(int t = 0; t < BATCH; ++t)
        x[t] = h[t].data();
    dot(W[l], x, HIDDEN / 4, BATCH, acc);
    for(int t = 0; t < BATCH; ++t)
        for(int o = 0; o < HIDDEN; ++o)
        {
            const float p = S[l][o] * static_cast<float>(acc[t][o]);
            const float y = p + B[l][o];
            h[t][o]       = quantize(activation(y), NS[l][o], NZ[l][o]);
        }
}

// The output layer: log(time in µs) of each config.
inline void output_layer(const Bytes<weights::HIDDEN>& h, float* out)
{
#pragma clang fp contract(off)
    using namespace weights;
    const Params& P = PARAMS;
    for(int t = 0; t < BATCH; ++t)
    {
        std::int32_t acc = 0;
        for(int i = 0; i < HIDDEN; ++i)
            acc += static_cast<std::int32_t>(h[t][i]) * static_cast<std::int32_t>(P.W4[i]);
        const float p = P.SCALE4[0] * static_cast<float>(acc);
        out[t]        = p + P.BIAS4[0];
    }
}

// The network on BATCH configs.
inline void evaluate(const Bytes<weights::NUM_COST>& xc,
                     const ConfigInputs* const* in,
                     const std::array<std::int32_t, weights::HIDDEN>& layer,
                     float* out)
{
    Bytes<weights::HIDDEN> h;
    first_layer(xc, in, layer, h);
    for(int l = 0; l < weights::DEPTH - 1; ++l)
        hidden_layer(l, h);
    output_layer(h, out);
}
