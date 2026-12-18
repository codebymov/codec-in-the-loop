// Colour conversion for a coding loop that stays on the GPU (R1).
//
// These reproduce cil.metrics.colour, the NumPy reference every experiment uses
// (BT.601 limited range in float32, box-averaged 4:2:0 chroma, bilinear chroma
// upsampling for centre-sited samples), operation by operation. Every product and
// sum is rounded with the _rn intrinsics so that the compiler cannot fuse them
// into FMAs, which NumPy does not do; the outputs are then bit-exact with the
// reference (tests/test_cuda_kernels.py).
//
//   rgb_to_nv12              packed RGB uint8 -> NV12 (Y plane, then interleaved UV)
//   nv12_to_rgb_bilinear     NV12 -> packed RGB uint8
//
// Compiled at run time with NVRTC (cil/cuda_kernels.py).

namespace {
constexpr float KR = 0.299f, KG = 0.587f, KB = 0.114f;
// NumPy multiplies a float32 array by a Python float as float32: the constants are
// computed in double and rounded once, as there.
__device__ __constant__ float kCb = static_cast<float>(2 * (1 - 0.114));
__device__ __constant__ float kCr = static_cast<float>(2 * (1 - 0.299));
__device__ __constant__ float kYs = static_cast<float>(219.0 / 255.0);
__device__ __constant__ float kCs = static_cast<float>(224.0 / 255.0);
__device__ __constant__ float kYi = static_cast<float>(255.0 / 219.0);
__device__ __constant__ float kCi = static_cast<float>(255.0 / 224.0);

__device__ __forceinline__ unsigned char to_u8(float v) {
    v = rintf(v);
    return static_cast<unsigned char>(v < 0.f ? 0.f : (v > 255.f ? 255.f : v));
}

// rgb_to_yuv444 of the reference, one pixel.
__device__ __forceinline__ void yuv(const unsigned char* p, int& y, int& u, int& v) {
    const float r = p[0], g = p[1], b = p[2];
    const float l = __fadd_rn(__fadd_rn(__fmul_rn(KR, r), __fmul_rn(KG, g)), __fmul_rn(KB, b));
    const float cb = __fdiv_rn(__fsub_rn(b, l), kCb);
    const float cr = __fdiv_rn(__fsub_rn(r, l), kCr);
    y = to_u8(__fadd_rn(16.f, __fmul_rn(l, kYs)));
    u = to_u8(__fadd_rn(128.f, __fmul_rn(cb, kCs)));
    v = to_u8(__fadd_rn(128.f, __fmul_rn(cr, kCs)));
}

// _upsample_axis(..., "bilinear") of the reference at output index i of an axis
// of n input samples: 0.75 * p[k] + 0.25 * p[k -+ 1], edges repeated.
__device__ __forceinline__ void taps(int i, int n, int& k, int& other) {
    k = i >> 1;
    other = (i & 1) ? min(k + 1, n - 1) : max(k - 1, 0);
}

__device__ __forceinline__ float mix(float a, float b) {
    return __fadd_rn(__fmul_rn(0.75f, a), __fmul_rn(0.25f, b));
}
}  // namespace

extern "C" __global__ void rgb_to_nv12(const unsigned char* __restrict__ rgb,
                                       unsigned char* __restrict__ nv12, int width, int height,
                                       int pitch) {
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= width / 2 || by >= height / 2) return;
    int us = 0, vs = 0;
    for (int k = 0; k < 4; ++k) {
        const int x = 2 * bx + (k & 1), yy = 2 * by + (k >> 1);
        int y, u, v;
        yuv(rgb + (static_cast<size_t>(yy) * width + x) * 3, y, u, v);
        nv12[static_cast<size_t>(yy) * pitch + x] = static_cast<unsigned char>(y);
        us += u;
        vs += v;
    }
    unsigned char* uv = nv12 + static_cast<size_t>(height + by) * pitch + 2 * bx;
    uv[0] = static_cast<unsigned char>((us + 2) / 4);
    uv[1] = static_cast<unsigned char>((vs + 2) / 4);
}

extern "C" __global__ void nv12_to_rgb_bilinear(const unsigned char* __restrict__ nv12,
                                                unsigned char* __restrict__ rgb, int width,
                                                int height, int pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int w2 = width / 2, h2 = height / 2;
    int kx, ox, ky, oy;
    taps(x, w2, kx, ox);
    taps(y, h2, ky, oy);
    const unsigned char* uv = nv12 + static_cast<size_t>(height) * pitch;
    float c[2];
    for (int ch = 0; ch < 2; ++ch) {
        // horizontal first, then vertical, as the reference
        const float a = mix(uv[ky * pitch + 2 * kx + ch], uv[ky * pitch + 2 * ox + ch]);
        const float b = mix(uv[oy * pitch + 2 * kx + ch], uv[oy * pitch + 2 * ox + ch]);
        c[ch] = mix(a, b);
    }
    const float l = __fmul_rn(__fsub_rn(nv12[static_cast<size_t>(y) * pitch + x], 16.f), kYi);
    const float cb = __fmul_rn(__fsub_rn(c[0], 128.f), kCi);
    const float cr = __fmul_rn(__fsub_rn(c[1], 128.f), kCi);
    const float r = __fadd_rn(l, __fmul_rn(kCr, cr));
    const float b = __fadd_rn(l, __fmul_rn(kCb, cb));
    const float g = __fdiv_rn(__fsub_rn(__fsub_rn(l, __fmul_rn(KR, r)), __fmul_rn(KB, b)), KG);
    unsigned char* o = rgb + (static_cast<size_t>(y) * width + x) * 3;
    o[0] = to_u8(r);
    o[1] = to_u8(g);
    o[2] = to_u8(b);
}
