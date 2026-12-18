"""The CUDA NV12 -> tensor kernel against the CPU kernel and a float reference."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

from cil import cuda_kernels, kernels  # noqa: E402


def _frame(h, w, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 256, (h, w), dtype=np.uint8)  # includes out-of-range values
    uv = rng.integers(0, 256, (h // 2, w), dtype=np.uint8)
    return y, uv


@pytest.mark.parametrize("size", [(16, 16), (64, 96), (270, 482), (1024, 1024)])
def test_u8_bit_exact_with_cpu(size):
    if not kernels.available():
        pytest.skip("native CPU kernel not built")
    y, uv = _frame(*size)
    gpu = cuda_kernels.nv12_to_tensor(cp.asarray(np.vstack([y, uv])), "hwc_u8").get()
    np.testing.assert_array_equal(gpu, kernels.nv12_to_rgb(y, uv, "scalar"))


def test_pitched_input():
    y, uv = _frame(64, 64, seed=1)
    padded = np.zeros((96, 128), np.uint8)
    padded[:, :64] = np.vstack([y, uv])
    view = cp.asarray(padded)[:, :64]
    a = cuda_kernels.nv12_to_tensor(view, "hwc_u8").get()
    b = cuda_kernels.nv12_to_tensor(cp.asarray(np.vstack([y, uv])), "hwc_u8").get()
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("layout,tol", [("chw_f32", 1e-6), ("chw_f16", 2e-3)])
def test_normalised_matches_reference(layout, tol):
    y, uv = _frame(128, 160, seed=2)
    nv12 = cp.asarray(np.vstack([y, uv]))
    rgb = cuda_kernels.nv12_to_tensor(nv12, "hwc_u8")
    ref = cuda_kernels.prep_reference(rgb.astype(cp.float64), dtype=cp.float64).get()
    got = cuda_kernels.nv12_to_tensor(nv12, layout).get().astype(np.float64)
    assert got.shape == (3, 128, 160)
    np.testing.assert_allclose(got, ref, atol=tol * np.abs(ref).max(), rtol=0)


def test_rejects_odd_size():
    with pytest.raises(ValueError):
        cuda_kernels.nv12_to_tensor(cp.zeros((15, 9), cp.uint8))


@pytest.mark.parametrize("size", [(16, 16), (96, 160), (360, 360), (1024, 1024)])
def test_rgb_to_nv12_bit_exact_with_reference(size):
    from cil.metrics import colour

    rgb = np.random.default_rng(3).integers(0, 256, (*size, 3), dtype=np.uint8)
    nv12 = cuda_kernels.rgb_to_nv12(cp.asarray(rgb)).get()
    y, u, v = colour.rgb_to_planes(rgb, "yuv420p")
    h = size[0]
    np.testing.assert_array_equal(nv12[:h], y)
    np.testing.assert_array_equal(nv12[h:, 0::2], u)
    np.testing.assert_array_equal(nv12[h:, 1::2], v)


@pytest.mark.parametrize("size", [(16, 16), (96, 160), (360, 360), (1024, 1024)])
def test_nv12_to_rgb_bilinear_bit_exact_with_reference(size):
    from cil.metrics import colour

    h, w = size
    rng = np.random.default_rng(4)
    y = rng.integers(0, 256, (h, w), dtype=np.uint8)
    u = rng.integers(0, 256, (h // 2, w // 2), dtype=np.uint8)
    v = rng.integers(0, 256, (h // 2, w // 2), dtype=np.uint8)
    uv = np.empty((h // 2, w), np.uint8)
    uv[:, 0::2], uv[:, 1::2] = u, v
    got = cuda_kernels.nv12_to_rgb_bilinear(cp.asarray(np.vstack([y, uv]))).get()
    np.testing.assert_array_equal(got, colour.planes_to_rgb(y, u, v, "yuv420p", "bilinear"))


def test_gpu_stream_is_deterministic_and_side_independent():
    """The same frames give the same bitstream whether they start on the host or the
    GPU, run after run (an unsynchronised encoder input once broke this)."""
    from cil.codec.spec import EncodeSpec
    from cil.policy.gpu_stream import GpuFrameStream

    rng = np.random.default_rng(5)
    base = rng.integers(0, 256, (160, 160, 3), dtype=np.uint8)
    clip = [np.roll(base, 3 * i, axis=1) for i in range(12)]
    spec = EncodeSpec(codec="hevc", width=160, height=160, fps=20, bpp=None,
                      rate_control="constqp", qp=34, gop_length=100_000)

    def sizes(device):
        s, out = GpuFrameStream(spec), []
        for f in clip:
            n = s.n_bytes
            s.push(cp.asarray(f) if device else f)
            out.append(s.n_bytes - n)
        s.close()
        return out

    first = sizes(False)
    assert first == sizes(True) == sizes(False)
