import numpy as np
import pytest

from cil import kernels
from cil.metrics import colour

pytestmark = pytest.mark.skipif(not kernels.available(), reason="native kernel not built")


def reference(y, uv):
    return colour.planes_to_rgb(y, uv[:, 0::2], uv[:, 1::2], "yuv420p", mode="nearest")


def random_nv12(h, w, seed, full_range=False):
    rng = np.random.default_rng(seed)
    lo, hi_y, hi_c = (0, 256, 256) if full_range else (16, 236, 241)
    y = rng.integers(lo, hi_y, (h, w), dtype=np.uint8)
    uv = rng.integers(lo, hi_c, (h // 2, w), dtype=np.uint8)
    return y, uv


@pytest.mark.parametrize("impl", kernels.available())
@pytest.mark.parametrize("shape", [(2, 2), (16, 16), (34, 50), (256, 256), (130, 1024)])
def test_matches_reference_within_two_levels(impl, shape):
    # Out-of-range codes included: clipping must agree with the reference too.
    for full_range in (False, True):
        y, uv = random_nv12(*shape, seed=1, full_range=full_range)
        out = kernels.nv12_to_rgb(y, uv, impl)
        diff = np.abs(out.astype(int) - reference(y, uv).astype(int))
        assert out.shape == shape + (3,)
        assert diff.max() <= 2 and diff.mean() < 0.5


@pytest.mark.parametrize("shape", [(2, 2), (34, 50), (64, 30), (256, 256), (130, 1024)])
def test_avx2_is_bit_exact_with_scalar(shape):
    if "avx2" not in kernels.available():
        pytest.skip("no AVX2")
    y, uv = random_nv12(*shape, seed=2, full_range=True)
    assert np.array_equal(kernels.nv12_to_rgb(y, uv, "avx2"), kernels.nv12_to_rgb(y, uv, "scalar"))


@pytest.mark.parametrize("impl", kernels.available())
def test_known_colours(impl):
    # White, black and the Kinetix role colours survive RGB -> NV12 -> RGB within 2 levels.
    for rgb in [(255, 255, 255), (0, 0, 0), (0, 204, 0), (0, 102, 204), (255, 102, 102)]:
        frame = np.empty((16, 16, 3), np.uint8)
        frame[:] = rgb
        y, uv = kernels.planes_to_nv12(*colour.rgb_to_planes(frame, "yuv420p"))
        out = kernels.nv12_to_rgb(y, uv, impl)
        assert np.abs(out.astype(int) - frame.astype(int)).max() <= 2


def test_rejects_bad_shapes():
    y, uv = random_nv12(16, 16, 0)
    with pytest.raises(ValueError):
        kernels.nv12_to_rgb(y[:15], uv)
    with pytest.raises(ValueError):
        kernels.nv12_to_rgb(y, uv[:, :8])
    with pytest.raises(ValueError):
        kernels.nv12_to_rgb(y, uv, "neon")
