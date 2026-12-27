"""Testi za vajo Odstranjevanje šuma (generate_image, generate_noise, neural_network)."""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import generate_image as gi  # noqa: E402
import generate_noise as gn  # noqa: E402
import neural_network as nnm  # noqa: E402


# ----------------------------------------------------------------------------- generate_image
def test_image_shape_dtype_range():
    for _ in range(20):
        img = gi.generate_image()
        assert img.shape == (256, 256, 3)
        assert img.dtype == np.float32
        assert img.min() >= 0.0 and img.max() <= 1.0


def test_background_single_random_color():
    rng = np.random.default_rng(0)
    bgs = set()
    for _ in range(10):
        img = gi.generate_image(256, 256, 0, 0, 0, 0, rng=rng)
        flat = img.reshape(-1, 3)
        assert np.all(flat == flat[0]), "background not uniform"
        bgs.add(tuple(flat[0]))
    assert len(bgs) > 5, "background colour not random"


@pytest.mark.parametrize("name", ["triangle", "quadrilateral", "ellipse", "star"])
def test_each_shape_draws(name):
    rng = np.random.default_rng(1)
    drawn = 0
    for _ in range(20):
        img = np.full((256, 256, 3), 128, np.uint8)
        gi._DRAWERS[name](img, rng)
        if np.any(img != 128):
            drawn += 1
    # Shapes may fall partly off-canvas or match bg colour; require most draws visible.
    assert drawn >= 15, f"{name}: only {drawn}/20 draws changed pixels"


def test_all_four_types_in_generate_image(monkeypatch):
    calls = []
    for name, fn in list(gi._DRAWERS.items()):
        def wrap(img, rng=None, _n=name, _f=fn):
            calls.append(_n)
            _f(img, rng)
        monkeypatch.setitem(gi._DRAWERS, name, wrap)
    gi.generate_image(256, 256, 5, 5, 5, 5, rng=np.random.default_rng(0))
    for n in ["triangle", "quadrilateral", "ellipse", "star"]:
        assert calls.count(n) == 5
    assert calls != sorted(calls), "drawing order not shuffled"


def test_star_lines_from_centre(monkeypatch):
    rng = np.random.default_rng(3)
    counts = []
    for _ in range(200):
        lines = []
        real_line = gi.cv2.line

        def fake_line(img, p1, p2, color, thickness, lineType=None, shift=0):
            lines.append((p1, p2, color, lineType, shift))
            return real_line(img, p1, p2, color, thickness, lineType=lineType, shift=shift)

        monkeypatch.setattr(gi.cv2, "line", fake_line)
        img = np.zeros((256, 256, 3), np.uint8)
        gi.draw_star(img, rng)
        monkeypatch.undo()
        counts.append(len(lines))
        starts = {l[0] for l in lines}
        assert len(starts) == 1, "rays don't share one centre"
        assert len({l[2] for l in lines}) == 1, "star should be one colour"
        assert all(l[3] == gi.cv2.LINE_AA for l in lines)
    assert set(counts) == {4, 5}, f"ray counts seen: {set(counts)}"


def test_anti_aliasing_intermediate_values():
    # black background, white shapes -> AA edges produce grey values
    rng = np.random.default_rng(5)
    for name in ["triangle", "quadrilateral", "ellipse", "star"]:
        found = False
        for _ in range(10):
            img = np.zeros((256, 256, 3), np.uint8)
            # force white colour
            orig = gi.random_color
            gi.random_color = lambda rng=None: (255, 255, 255)
            try:
                gi._DRAWERS[name](img, rng)
            finally:
                gi.random_color = orig
            v = img[..., 0]
            if np.any((v > 0) & (v < 255)):
                found = True
                break
        assert found, f"no anti-aliased edge values for {name}"


def test_randomness_and_seed():
    a, b = gi.generate_image(), gi.generate_image()
    assert not np.array_equal(a, b)
    c = gi.generate_image(rng=np.random.default_rng(42))
    d = gi.generate_image(rng=np.random.default_rng(42))
    assert np.array_equal(c, d)


def test_non_square_size():
    img = gi.generate_image(101, 77)
    assert img.shape == (101, 77, 3)


# ----------------------------------------------------------------------------- generate_noise
def test_random_sigma_range():
    rng = np.random.default_rng(0)
    s = np.array([gn.random_sigma(rng) for _ in range(10000)])
    assert s.min() >= 0.1 and s.max() <= 0.3
    assert s.min() < 0.11 and s.max() > 0.29


def test_noise_add_mean_zero():
    img = np.full((256, 256, 3), 0.5, np.float32)
    rng = np.random.default_rng(0)
    out = gn.noise_add(img, std=0.05, rng=rng)
    assert abs((out - img).mean()) < 1e-3
    assert abs((out - img).std() - 0.05) < 2e-3


def test_noise_mul_mean_one():
    img = np.full((256, 256, 3), 0.5, np.float32)
    rng = np.random.default_rng(0)
    out = gn.noise_mul(img, std=0.05, rng=rng)
    ratio = out / img
    assert abs(ratio.mean() - 1.0) < 1e-3
    assert abs(ratio.std() - 0.05) < 2e-3


@pytest.mark.parametrize("fn", [gn.noise_add, gn.noise_mul])
def test_random_sigma_per_image_empirical(fn):
    img = np.full((128, 128, 3), 0.5, np.float32)
    rng = np.random.default_rng(1)
    stds = []
    for _ in range(300):
        out = fn(img, rng=rng)
        d = out - img if fn is gn.noise_add else out / img - 1.0
        stds.append(d.std())
    stds = np.array(stds)
    # Clipping at 0/1 (0.5 +- >=1.67 sigma for sigma=.3) slightly shrinks std; allow tolerance.
    assert stds.min() > 0.095, stds.min()
    assert stds.max() < 0.305, stds.max()
    assert stds.max() - stds.min() > 0.12, "sigma does not vary per image"


@pytest.mark.parametrize("fn", [gn.noise_add, gn.noise_mul])
def test_noise_clipped_and_dtype(fn):
    img = gi.generate_image(rng=np.random.default_rng(0))
    out = fn(img, std=0.3)
    assert out.dtype == np.float32 and out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert not np.array_equal(out, img)


def test_noise_mul_proportional():
    black = np.zeros((64, 64, 3), np.float32)
    assert np.all(gn.noise_mul(black, std=0.3) == 0.0)
    rng = np.random.default_rng(0)
    for v in [0.1, 0.2, 0.4]:
        img = np.full((256, 256, 3), v, np.float32)
        d = gn.noise_mul(img, std=0.1, rng=rng) - img
        assert abs(d.std() - 0.1 * v) < 0.1 * v * 0.05


def test_noise_input_not_modified():
    img = np.full((32, 32, 3), 0.5, np.float32)
    c = img.copy()
    gn.noise_add(img)
    gn.noise_mul(img)
    assert np.array_equal(img, c)


# ----------------------------------------------------------------------------- network
def test_branch1_conv():
    m = nnm.EPSFilterNet()
    f = m.filter_0
    assert isinstance(f, nn.Conv2d)
    assert f.in_channels == 1 and f.out_channels == 8 and f.kernel_size == (11, 11)


def test_branch1_per_channel_linear():
    torch.manual_seed(0)
    m = nnm.EPSFilterNet().eval()
    x = torch.rand(2, 3, 40, 50)
    y = m.filter_branch(x)
    assert y.shape == (2, 3, 8, 40, 50)
    for c in range(3):
        yc = m.filter_0(x[:, c:c + 1])
        assert torch.allclose(y[:, c], yc, atol=1e-6)
    # linearity
    x2 = torch.rand(2, 3, 40, 50)
    assert torch.allclose(m.filter_branch(2 * x + x2), 2 * y + m.filter_branch(x2), atol=1e-5)


@pytest.mark.parametrize("hw", [(256, 256), (101, 77), (33, 64)])
def test_output_size(hw):
    m = nnm.EPSFilterNet().eval()
    x = torch.rand(1, 3, *hw)
    out, w = m(x)
    assert out.shape == (1, 3, *hw)
    assert w.shape == (1, 8, *hw)


def test_branch2_structure():
    m = nnm.EPSFilterNet()
    blocks = [b for b in m.resnet if isinstance(b, nnm.ResNetBlock)]
    assert len(blocks) == 3 and len(m.resnet) == 3
    for b in blocks:
        assert b.conv1.out_channels == 32 and b.conv2.out_channels == 32
        assert b.conv1.kernel_size == (3, 3) and b.conv2.kernel_size == (3, 3)
        assert isinstance(b.norm1, nn.BatchNorm2d) and isinstance(b.norm2, nn.BatchNorm2d)
        assert isinstance(b.relu, nn.ReLU)
    assert m.classifier.in_channels == 32 and m.classifier.out_channels == 8
    assert m.classifier.kernel_size == (1, 1)
    assert isinstance(m.softmax, nn.Softmax) and m.softmax.dim == 1


def test_residual_connection():
    torch.manual_seed(0)
    b = nnm.ResNetBlock(32, 32).eval()
    x = torch.randn(1, 32, 16, 16)
    y_manual = torch.relu(b.norm2(b.conv2(torch.relu(b.norm1(b.conv1(x))))) + x)
    assert torch.allclose(b(x), y_manual, atol=1e-6)
    # Zeroing conv2 -> block output must be relu(x + bn bias term) i.e. identity path present
    with torch.no_grad():
        b.conv2.weight.zero_(); b.conv2.bias.zero_()
        b.norm2.weight.zero_(); b.norm2.bias.zero_()
    assert torch.allclose(b(x), torch.relu(x), atol=1e-6)


def test_softmax_weights():
    m = nnm.EPSFilterNet().eval()
    _, w = m(torch.rand(2, 3, 64, 64))
    assert (w >= 0).all()
    assert torch.allclose(w.sum(1), torch.ones(2, 64, 64), atol=1e-5)


def test_forward_matches_manual():
    torch.manual_seed(0)
    m = nnm.EPSFilterNet().eval()
    # make branch-2 nontrivial
    with torch.no_grad():
        m.classifier.weight.normal_(0, 1)
    x = torch.rand(1, 3, 37, 29, dtype=torch.float64)
    m = m.double()
    out, w = m(x)
    # independent implementation with numpy/torch primitives
    W = m.filter_0.weight.detach()  # (8,1,11,11)
    xp = torch.nn.functional.pad(x, (5, 5, 5, 5), mode="reflect")
    filt = torch.zeros(1, 3, 8, 37, 29, dtype=torch.float64)
    xn = xp.numpy()
    Wn = W.numpy()
    for k in range(8):
        for c in range(3):
            acc = np.zeros((37, 29))
            for i in range(11):
                for j in range(11):
                    acc += Wn[k, 0, i, j] * xn[0, c, i:i + 37, j:j + 29]
            filt[0, c, k] = torch.from_numpy(acc)
    h = x
    for b in m.resnet:
        h = b(h)
    ww = torch.softmax(m.classifier(h), dim=1)
    assert torch.allclose(ww, w, atol=1e-10)
    manual = torch.stack([(filt[0, c] * ww[0]).sum(0) for c in range(3)])[None]
    assert torch.allclose(out, manual, atol=1e-9), (out - manual).abs().max()


def test_gradients_flow():
    m = nnm.EPSFilterNet().train()
    x = torch.rand(2, 3, 32, 32)
    out, _ = m(x)
    ((out - x) ** 2).mean().backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, n
        assert p.grad.abs().sum() > 0, f"zero grad for {n}"


# ----------------------------------------------------------------------------- metrics
def test_psnr_constant_error():
    a = np.full((10, 10, 3), 0.5)
    assert nnm.psnr(a, a + 0.1) == pytest.approx(20.0, abs=1e-9)
    assert nnm.psnr(a, a - 0.01) == pytest.approx(40.0, abs=1e-9)


def test_snr_known():
    a = np.ones((4, 4))
    assert nnm.snr(a, a + 0.1) == pytest.approx(20.0, abs=1e-9)
    a = np.full((4, 4), 0.5)
    # signal power 0.25, noise 0.0025 -> 20 dB
    assert nnm.snr(a, a + 0.05) == pytest.approx(20.0, abs=1e-9)


def test_metrics_identical_finite():
    a = np.random.rand(8, 8, 3)
    assert np.isfinite(nnm.psnr(a, a)) and np.isfinite(nnm.snr(a, a))


# ----------------------------------------------------------------------------- training
@pytest.fixture(scope="module")
def trained():
    res = {}
    for name, fn in [("add", gn.noise_add), ("mul", gn.noise_mul)]:
        torch.manual_seed(0)
        m = nnm.EPSFilterNet()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        hist = nnm.nn_train(m, opt, nn.MSELoss(), 1000, (256, 256), fn, batch_size=16,
                            val_every=10, verbose=False)
        res[name] = (m, hist, fn)
    return res


@pytest.mark.parametrize("name", ["add", "mul"])
def test_training_improves(trained, name):
    m, hist, fn = trained[name]
    assert len(hist["loss"]) == 62
    vx, vy = nnm.make_batch(32, (256, 256), fn, rng=np.random.default_rng(12345))
    noisy_psnr = np.mean([nnm.psnr(vy[i].numpy(), vx[i].numpy()) for i in range(32)])
    print(f"\n[{name}] noisy PSNR {noisy_psnr:.2f}  val PSNR first {hist['val_psnr'][0]:.2f} "
          f"last {hist['val_psnr'][-1]:.2f}  time {hist['time_s']:.1f}s")
    assert hist["val_psnr"][-1] > noisy_psnr
    assert hist["val_psnr"][-1] > hist["val_psnr"][0]


@pytest.mark.parametrize("name", ["add", "mul"])
def test_nn_eval(trained, name):
    m, _, fn = trained[name]
    r = nnm.nn_eval(m, (256, 256), 50, fn)
    for k in ["snr_noise", "psnr_noise", "snr_filt", "psnr_filt"]:
        assert len(r[k]) == 50
    print(f"\n[{name}] eval PSNR noisy {r['psnr_noise'].mean():.2f} filt {r['psnr_filt'].mean():.2f} "
          f"SNR noisy {r['snr_noise'].mean():.2f} filt {r['snr_filt'].mean():.2f}")
    assert r["psnr_filt"].mean() > r["psnr_noise"].mean()
    assert r["snr_filt"].mean() > r["snr_noise"].mean()


def test_nn_test_and_denoise(trained):
    m, _, fn = trained["add"]
    out = nnm.nn_test(m, (101, 77), fn, rng=np.random.default_rng(0))
    assert out[2].shape == (101, 77, 3)
    assert out[2].min() >= 0 and out[2].max() <= 1
