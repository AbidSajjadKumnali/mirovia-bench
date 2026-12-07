import numpy as np
import pytest

from mirovia_bench import data as D
from mirovia_bench.metrics import all_metrics, nmse, psnr


def test_psnr_and_nmse_known_values():
    gt = np.ones((8, 8))
    pred = gt + 0.1
    assert psnr(gt, pred, maxval=1.0) == pytest.approx(20.0)
    assert nmse(gt, pred) == pytest.approx(0.01)
    assert psnr(gt, gt, 1.0) == float("inf")


def test_all_metrics_rejects_bad_input():
    gt = np.random.default_rng(0).random((32, 32))
    with pytest.raises(ValueError):
        all_metrics(gt, gt[:16], 1.0)
    bad = gt.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        all_metrics(gt, bad, 1.0)
    q = all_metrics(gt, gt, float(gt.max()))
    assert q["ssim"] == pytest.approx(1.0)


def test_fft_pair_is_orthonormal_and_inverse():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 40, 36)) + 1j * rng.standard_normal((3, 40, 36))
    k = D.fft2c(x)
    assert np.allclose(D.ifft2c(k), x)
    assert np.linalg.norm(k) == pytest.approx(np.linalg.norm(x))


def _fake_slice(track, coils=4):
    rng = np.random.default_rng(2)
    shape = (640, 368) if track == "singlecoil" else (coils, 640, 368)
    img = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    k = D.fft2c(img)
    crop = D.center_crop(img, 320, 320)
    target = np.abs(crop) if track == "singlecoil" else np.sqrt((np.abs(crop) ** 2).sum(0))
    ref = D.SliceRef(track, "x.h5", "file1000000.h5", 10)
    return D.SliceData(ref, k.astype(np.complex64), target.astype(np.float32), float(target.max()), {})


@pytest.mark.parametrize("track", ["singlecoil", "multicoil"])
def test_target_consistency_passes_for_correct_convention(track):
    assert D.check_target_consistency(_fake_slice(track)) < 1e-5


def test_target_consistency_catches_wrong_convention():
    sd = _fake_slice("singlecoil")
    sd.kspace = np.fft.fft2(sd.kspace)  # a different FFT convention must be caught
    with pytest.raises(ValueError):
        D.check_target_consistency(sd)


def test_slice_list_roundtrip(tmp_path):
    refs = [D.SliceRef("singlecoil", "/a/f1.h5", "f1.h5", 3), D.SliceRef("multicoil", "/b/f2.h5", "f2.h5", 7)]
    D.save_slice_list(refs, tmp_path / "s.json")
    assert D.load_slice_list(tmp_path / "s.json") == refs
