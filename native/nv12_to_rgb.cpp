// NV12 -> packed RGB24, BT.601 limited range, nearest (replicated) chroma.
//
// Fixed point: 13-bit coefficients applied with a rounding high multiply
// ((a * b + 2^14) >> 15 on inputs pre-shifted by 2), identical in the scalar
// and AVX2 paths, so the two are bit-exact with each other.
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define CIL_X86 1
#endif

namespace cil {

namespace {
constexpr int16_t kY = 9539;    // 255/219             * 8192
constexpr int16_t kRV = 13075;  // 1.402 * 255/224     * 8192
constexpr int16_t kGU = 3209;   // 0.114*1.772/0.587 * 255/224 * 8192
constexpr int16_t kGV = 6660;   // 0.299*1.402/0.587 * 255/224 * 8192
constexpr int16_t kBU = 16525;  // 1.772 * 255/224     * 8192

inline int mulhrs(int a, int b) { return (a * b + (1 << 14)) >> 15; }
inline uint8_t clip(int v) { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

inline void pixel(int y, int u, int v, uint8_t* out) {
    const int c = mulhrs((y - 16) * 4, kY);
    const int d = (u - 128) * 4, e = (v - 128) * 4;
    out[0] = clip(c + mulhrs(e, kRV));
    out[1] = clip(c - mulhrs(d, kGU) - mulhrs(e, kGV));
    out[2] = clip(c + mulhrs(d, kBU));
}

inline void row_scalar(const uint8_t* y, const uint8_t* uv, uint8_t* rgb, size_t x0, size_t width) {
    for (size_t x = x0; x < width; ++x) {
        const size_t c = x & ~static_cast<size_t>(1);
        pixel(y[x], uv[c], uv[c + 1], rgb + 3 * x);
    }
}
}  // namespace

// Auto-vectorisation is off here so that "scalar" means one pixel at a time.
__attribute__((optimize("no-tree-vectorize")))
void nv12_to_rgb_scalar(const uint8_t* y, size_t y_stride, const uint8_t* uv, size_t uv_stride,
                        uint8_t* rgb, size_t rgb_stride, size_t width, size_t height) {
    for (size_t r = 0; r < height; ++r)
        row_scalar(y + r * y_stride, uv + (r / 2) * uv_stride, rgb + r * rgb_stride, 0, width);
}

bool has_avx2() {
#ifdef CIL_X86
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

#ifdef CIL_X86
namespace {
struct InterleaveMasks {
    alignas(16) int8_t m[3][3][16];  // [output block][channel][byte]
    constexpr InterleaveMasks() : m() {
        for (int k = 0; k < 3; ++k)
            for (int c = 0; c < 3; ++c)
                for (int i = 0; i < 16; ++i) {
                    const int j = 16 * k + i;
                    m[k][c][i] = (j % 3 == c) ? static_cast<int8_t>(j / 3) : static_cast<int8_t>(-128);
                }
    }
};
constexpr InterleaveMasks kMasks{};

__attribute__((target("avx2")))
inline __m128i pack16(__m256i v) {
    return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

__attribute__((target("avx2")))
void row_avx2(const uint8_t* y, const uint8_t* uv, uint8_t* rgb, size_t width) {
    const __m256i c16 = _mm256_set1_epi16(16), c128 = _mm256_set1_epi16(128);
    const __m256i ky = _mm256_set1_epi16(kY), krv = _mm256_set1_epi16(kRV);
    const __m256i kgu = _mm256_set1_epi16(kGU), kgv = _mm256_set1_epi16(kGV);
    const __m256i kbu = _mm256_set1_epi16(kBU);
    const __m128i lo8 = _mm_set1_epi16(0x00FF);
    size_t x = 0;
    for (; x + 16 <= width; x += 16) {
        const __m256i yy = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x)));
        const __m128i uvv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(uv + x));
        const __m128i u8 = _mm_and_si128(uvv, lo8), v8 = _mm_srli_epi16(uvv, 8);  // 8 x int16
        const __m256i uu = _mm256_set_m128i(_mm_unpackhi_epi16(u8, u8), _mm_unpacklo_epi16(u8, u8));
        const __m256i vv = _mm256_set_m128i(_mm_unpackhi_epi16(v8, v8), _mm_unpacklo_epi16(v8, v8));
        const __m256i c = _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_sub_epi16(yy, c16), 2), ky);
        const __m256i d = _mm256_slli_epi16(_mm256_sub_epi16(uu, c128), 2);
        const __m256i e = _mm256_slli_epi16(_mm256_sub_epi16(vv, c128), 2);
        const __m256i r = _mm256_add_epi16(c, _mm256_mulhrs_epi16(e, krv));
        const __m256i g = _mm256_sub_epi16(_mm256_sub_epi16(c, _mm256_mulhrs_epi16(d, kgu)),
                                           _mm256_mulhrs_epi16(e, kgv));
        const __m256i b = _mm256_add_epi16(c, _mm256_mulhrs_epi16(d, kbu));
        const __m128i r8 = pack16(r), g8 = pack16(g), b8 = pack16(b);
        for (int k = 0; k < 3; ++k) {
            const __m128i mr = _mm_load_si128(reinterpret_cast<const __m128i*>(kMasks.m[k][0]));
            const __m128i mg = _mm_load_si128(reinterpret_cast<const __m128i*>(kMasks.m[k][1]));
            const __m128i mb = _mm_load_si128(reinterpret_cast<const __m128i*>(kMasks.m[k][2]));
            const __m128i out = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, mr), _mm_shuffle_epi8(g8, mg)),
                                             _mm_shuffle_epi8(b8, mb));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(rgb + 3 * x + 16 * k), out);
        }
    }
    row_scalar(y, uv, rgb, x, width);
}
}  // namespace

__attribute__((target("avx2")))
void nv12_to_rgb_avx2(const uint8_t* y, size_t y_stride, const uint8_t* uv, size_t uv_stride,
                      uint8_t* rgb, size_t rgb_stride, size_t width, size_t height) {
    for (size_t r = 0; r < height; ++r)
        row_avx2(y + r * y_stride, uv + (r / 2) * uv_stride, rgb + r * rgb_stride, width);
}
#endif

}  // namespace cil
