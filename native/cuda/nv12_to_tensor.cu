// NV12 (decoded by NVDEC, in device memory) -> what a model consumes, in one pass.
//
// Same colour conversion as native/nv12_to_rgb.cpp: BT.601 limited range, nearest
// (replicated) chroma, 13-bit fixed point with a rounding high multiply, so the
// 8-bit output is bit-exact with the CPU scalar and AVX2 kernels.
//
// One thread converts one 2x2 block, which shares one U,V pair: it reads two
// Y pairs and one UV pair and writes four pixels.
//
//   nv12_to_rgb_u8      packed RGB, uint8, HWC (the CPU kernel's output, for testing)
//   nv12_to_chw_f32     planar RGB, float32, CHW, with x * scale[c] + offset[c]
//                       folded in (scale = 1 / (255 std), offset = -mean / std):
//                       the usual "to tensor and normalise" of a training loader
//   nv12_to_chw_f16     the same in half precision
//
// Compiled at run time with NVRTC (cil/cuda_kernels.py); no nvcc needed.
#include <cuda_fp16.h>

namespace {
__device__ __forceinline__ int mulhrs(int a, int b) { return (a * b + (1 << 14)) >> 15; }
__device__ __forceinline__ int clip255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

struct Chroma {
    int r, g, b;
};

__device__ __forceinline__ Chroma chroma(int u, int v) {
    const int d = (u - 128) * 4, e = (v - 128) * 4;
    return {mulhrs(e, 13075), -mulhrs(d, 3209) - mulhrs(e, 6660), mulhrs(d, 16525)};
}

__device__ __forceinline__ void rgb(int y, Chroma c, int out[3]) {
    const int l = mulhrs((y - 16) * 4, 9539);
    out[0] = clip255(l + c.r);
    out[1] = clip255(l + c.g);
    out[2] = clip255(l + c.b);
}

// Loads for block (bx, by): Y at rows 2by, 2by+1, columns 2bx, 2bx+1; UV at row by.
struct Block {
    int y[4];  // top-left, top-right, bottom-left, bottom-right
    Chroma c;
};

__device__ __forceinline__ Block load(const unsigned char* __restrict__ nv12, int width,
                                      int height, int pitch, int bx, int by) {
    const unsigned char* y0 = nv12 + (2 * by) * pitch + 2 * bx;
    const uchar2 top = *reinterpret_cast<const uchar2*>(y0);
    const uchar2 bot = *reinterpret_cast<const uchar2*>(y0 + pitch);
    const uchar2 uv = *reinterpret_cast<const uchar2*>(nv12 + (height + by) * pitch + 2 * bx);
    return {{top.x, top.y, bot.x, bot.y}, chroma(uv.x, uv.y)};
}
}  // namespace

extern "C" __global__ void nv12_to_rgb_u8(const unsigned char* __restrict__ nv12,
                                          unsigned char* __restrict__ out, int width,
                                          int height, int pitch) {
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= width / 2 || by >= height / 2) return;
    const Block b = load(nv12, width, height, pitch, bx, by);
    for (int k = 0; k < 4; ++k) {
        const int x = 2 * bx + (k & 1), y = 2 * by + (k >> 1);
        int p[3];
        rgb(b.y[k], b.c, p);
        unsigned char* o = out + (static_cast<size_t>(y) * width + x) * 3;
        o[0] = p[0];
        o[1] = p[1];
        o[2] = p[2];
    }
}

template <typename T>
__device__ __forceinline__ void store_chw(const unsigned char* __restrict__ nv12,
                                          T* __restrict__ out, int width, int height,
                                          int pitch, const float* __restrict__ scale,
                                          const float* __restrict__ offset) {
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= width / 2 || by >= height / 2) return;
    const Block b = load(nv12, width, height, pitch, bx, by);
    int p[4][3];
    for (int k = 0; k < 4; ++k) rgb(b.y[k], b.c, p[k]);
    const size_t plane = static_cast<size_t>(width) * height;
    for (int c = 0; c < 3; ++c) {
        const float s = scale[c], o = offset[c];
        for (int row = 0; row < 2; ++row) {
            const size_t at = c * plane + static_cast<size_t>(2 * by + row) * width + 2 * bx;
            const float a = p[2 * row][c] * s + o, z = p[2 * row + 1][c] * s + o;
            if constexpr (sizeof(T) == 4) {
                *reinterpret_cast<float2*>(out + at) = make_float2(a, z);
            } else {
                *reinterpret_cast<__half2*>(out + at) = __floats2half2_rn(a, z);
            }
        }
    }
}

extern "C" __global__ void nv12_to_chw_f32(const unsigned char* __restrict__ nv12,
                                           float* __restrict__ out, int width, int height,
                                           int pitch, const float* __restrict__ scale,
                                           const float* __restrict__ offset) {
    store_chw<float>(nv12, out, width, height, pitch, scale, offset);
}

extern "C" __global__ void nv12_to_chw_f16(const unsigned char* __restrict__ nv12,
                                           __half* __restrict__ out, int width, int height,
                                           int pitch, const float* __restrict__ scale,
                                           const float* __restrict__ offset) {
    store_chw<__half>(nv12, out, width, height, pitch, scale, offset);
}
