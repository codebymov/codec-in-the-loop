#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

#include "nv12_to_rgb.h"

namespace py = pybind11;
using u8array = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

static py::array_t<uint8_t> convert(u8array y, u8array uv, const std::string& impl) {
    if (y.ndim() != 2 || uv.ndim() != 2) throw std::invalid_argument("y and uv must be 2-D");
    const size_t h = y.shape(0), w = y.shape(1);
    if (w % 2 || h % 2) throw std::invalid_argument("width and height must be even");
    if (static_cast<size_t>(uv.shape(0)) != h / 2 || static_cast<size_t>(uv.shape(1)) != w)
        throw std::invalid_argument("uv must have shape (height / 2, width), interleaved U, V");
    const bool avx2 = impl == "avx2";
    if (!avx2 && impl != "scalar") throw std::invalid_argument("impl must be 'scalar' or 'avx2'");
    if (avx2 && !cil::has_avx2()) throw std::runtime_error("AVX2 is not available on this CPU");
    py::array_t<uint8_t> rgb({h, w, static_cast<size_t>(3)});
    const uint8_t* yp = y.data();
    const uint8_t* uvp = uv.data();
    uint8_t* out = rgb.mutable_data();
    {
        py::gil_scoped_release release;
#if defined(__x86_64__) || defined(_M_X64)
        if (avx2) cil::nv12_to_rgb_avx2(yp, w, uvp, w, out, 3 * w, w, h);
        else
#endif
            cil::nv12_to_rgb_scalar(yp, w, uvp, w, out, 3 * w, w, h);
    }
    return rgb;
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "codec-in-the-loop native kernels";
    m.def("nv12_to_rgb", &convert, py::arg("y"), py::arg("uv"), py::arg("impl") = "scalar",
          "NV12 (BT.601 limited range) to RGB24 with replicated chroma.");
    m.def("has_avx2", &cil::has_avx2);
}
