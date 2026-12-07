#pragma once
#include <cstddef>
#include <cstdint>

namespace cil {

// y: height rows of width bytes. uv: ceil(height / 2) rows of interleaved U, V
// (width bytes for even width). rgb: height rows of 3 * width bytes.
void nv12_to_rgb_scalar(const uint8_t* y, size_t y_stride, const uint8_t* uv, size_t uv_stride,
                        uint8_t* rgb, size_t rgb_stride, size_t width, size_t height);
bool has_avx2();
#if defined(__x86_64__) || defined(_M_X64)
void nv12_to_rgb_avx2(const uint8_t* y, size_t y_stride, const uint8_t* uv, size_t uv_stride,
                      uint8_t* rgb, size_t rgb_stride, size_t width, size_t height);
#endif

}  // namespace cil
