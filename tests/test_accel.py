import numpy as np
import pytest

from cil.metrics import accel, colour, signal
from cil.metrics import physics as ph


def clip(seed=0, t=20, n=64):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (t, n // 8, n // 8, 3)).astype(np.uint8)
    return np.kron(base, np.ones((1, 8, 8, 1), np.uint8))


@pytest.mark.gpu
@pytest.mark.parametrize("chroma", ["yuv420p", "yuv444p"])
def test_gpu_path_equals_numpy_path(chroma):
    if accel._cupy() is None:
        pytest.skip("no CuPy / GPU")
    rgb = clip()
    cpu, gpu = colour.rgb_to_planes(rgb, chroma), accel.rgb_to_planes(rgb, chroma)
    assert all(np.array_equal(a, b) for a, b in zip(cpu, gpu, strict=True))
    noisy = [
        np.clip(p.astype(int) + np.random.default_rng(1).integers(-6, 7, p.shape), 0, 255).astype(
            np.uint8
        )
        for p in cpu
    ]
    back_cpu = colour.planes_to_rgb(*noisy, chroma)
    assert np.abs(back_cpu.astype(int) - accel.planes_to_rgb(*noisy, chroma).astype(int)).max() <= 1
    a = accel.signal_metrics(rgb, cpu[0], *noisy, chroma, use_gpu=True)
    b = accel.signal_metrics(rgb, cpu[0], *noisy, chroma, use_gpu=False)
    assert a["psnr_y"] == pytest.approx(b["psnr_y"], abs=1e-9)
    assert a["psnr_rgb"] == pytest.approx(b["psnr_rgb"], abs=0.02)
    assert a["ssim"] == pytest.approx(b["ssim"], abs=1e-6)


def test_chunked_metrics_equal_whole_clip_metrics():
    rgb = clip(t=40)  # more than one chunk
    y, u, v = colour.rgb_to_planes(rgb, "yuv420p")
    y2 = np.clip(y.astype(int) + 3, 0, 255).astype(np.uint8)
    m = accel.signal_metrics(rgb, y, y2, u, v, "yuv420p", use_gpu=False)
    assert m["psnr_y"] == pytest.approx(signal.psnr(y, y2), abs=1e-9)
    assert m["ssim"] == pytest.approx(signal.ssim_clip(y, y2), abs=1e-12)
    assert m["psnr_rgb"] == pytest.approx(
        signal.psnr(rgb, colour.planes_to_rgb(y2, u, v, "yuv420p")), abs=1e-9
    )


def test_cropped_components_match_scipy_on_the_full_frame():
    from scipy import ndimage

    rng = np.random.default_rng(3)
    labels = np.zeros((90, 120), np.uint8)
    labels[10:20, 30:45] = ph.TARGET
    labels[50:70, 80:83] = ph.TARGET
    labels[rng.integers(0, 90, 40), rng.integers(0, 120, 40)] = ph.TARGET  # specks
    cent, areas = ph.components(labels, ph.TARGET)
    comp, n = ndimage.label(labels == ph.TARGET, structure=np.ones((3, 3), bool))
    ref = np.asarray(ndimage.center_of_mass(np.ones_like(comp), comp, np.arange(1, n + 1)))
    assert len(areas) == n and areas.sum() == (labels == ph.TARGET).sum()
    assert np.allclose(cent, ref[:, ::-1])
    assert ph.components(labels, ph.GOAL)[0].shape == (0, 2)


@pytest.mark.gpu
@pytest.mark.parametrize("chroma", ["yuv420p", "yuv444p"])
def test_gpu_class_maps_equal_the_numpy_reference(chroma):
    from cil.metrics import palette
    from cil.metrics import physics as ph

    lut = palette.kinetix_lut()
    rng = np.random.default_rng(3)
    colours = np.array(palette.KINETIX.colours, np.uint8)
    rgb = colours[rng.integers(0, len(colours), (20, 64, 64))]
    rgb = np.clip(rgb.astype(np.int16) + rng.integers(-12, 13, rgb.shape), 0, 255).astype(np.uint8)
    assert np.array_equal(accel.classify(rgb, lut), ph.classify(rgb, lut))
    y, u, v = accel.rgb_to_planes(rgb, chroma, use_gpu=False)
    reference = ph.classify(accel.planes_to_rgb(y, u, v, chroma, use_gpu=False), lut)
    assert np.array_equal(accel.planes_to_labels(y, u, v, chroma, lut, use_gpu=False), reference)
    # The decoded RGB differs between NumPy and CuPy only by float rounding; test_accel
    # bounds that at one code value, so a few boundary pixels may change class.
    on_gpu = accel.planes_to_labels(y, u, v, chroma, lut)
    assert (on_gpu != reference).mean() < 1e-3
