"""Testi za vajo Semantična segmentacija (dataset, neural_network, helper, train).

Vse teče na procesorju z malo nitmi, da ne moti morebitnega učenja na grafični kartici.
Datoteke, ki jih testi ustvarijo, gredo samo v začasno mapo (tmp_path).
"""
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'       # pred uvozom knjižnice torch

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import dataset as ds  # noqa: E402
import helper  # noqa: E402
import neural_network as nnm  # noqa: E402
import train as tr  # noqa: E402

torch.set_num_threads(2)
cv2.setNumThreads(1)

DIV2K = ROOT / 'datasets' / 'DIV2K'
needs_div2k = pytest.mark.skipif(
    not (DIV2K / 'train').is_dir() or not (DIV2K / 'val').is_dir(), reason="ni zbirke DIV2K")

# Barve enobarvnih "fotografij": iz barve piksla natanko vemo, iz katere fotografije je.
COLORS = [(200, 210, 220), (40, 50, 60), (240, 100, 30), (90, 180, 250), (130, 20, 160)]


@pytest.fixture(scope='module')
def flat_photos(tmp_path_factory):
    """Enobarvne fotografije."""
    folder = tmp_path_factory.mktemp('flat')
    paths = []
    for k, color in enumerate(COLORS):
        np.save(folder / f'{k}.npy', np.full((520, 530, 3), color, np.uint8))
        paths.append(str(folder / f'{k}.npy'))
    return paths


@pytest.fixture(scope='module')
def noise_photos(tmp_path_factory):
    """Fotografije iz naključnih pikslov (brez vrednosti 0, da črn rob izstopa)."""
    folder = tmp_path_factory.mktemp('noise')
    rng = np.random.default_rng(0)
    paths = []
    for k in range(4):
        np.save(folder / f'{k}.npy', rng.integers(60, 256, (600, 560, 3), dtype=np.uint8))
        paths.append(str(folder / f'{k}.npy'))
    return paths


def to_uint8(x):
    return np.round(x.numpy().transpose(1, 2, 0) * 255).astype(int)


def force_augmentation(monkeypatch, *params):
    monkeypatch.setattr(ds, 'random_augmentation', lambda rng: params)


# ------------------------------------------------------------------------------- generator
def test_shapes_dtype_range_binary(noise_photos):
    data = ds.data_generator(noise_photos, 256, 20, seed=3)
    assert len(data) == 20
    for i in range(20):
        x, y = data[i]
        assert x.shape == (3, 256, 256) and y.shape == (1, 256, 256)
        assert x.dtype == torch.float32 and y.dtype == torch.float32
        assert 0 <= x.min() and 0.5 < x.max() <= 1
        assert set(y.unique().tolist()) == {0.0, 1.0}
        assert y.sum() >= ds.MIN_TEXT_PIXELS


def test_reproducible_by_seed_and_index(noise_photos):
    a = ds.data_generator(noise_photos, 256, 5, seed=1)
    b = ds.data_generator(noise_photos, 256, 5, seed=1)
    c = ds.data_generator(noise_photos, 256, 5, seed=2)
    a[4]                                        # vrstni red klicev ne sme vplivati
    assert torch.equal(a[2][0], b[2][0]) and torch.equal(a[2][1], b[2][1])
    assert not torch.equal(a[2][1], a[3][1])
    assert not torch.equal(a[2][1], c[2][1])


def test_worker_process_gives_same_images(noise_photos):
    data = ds.data_generator(noise_photos, 256, 4, seed=1)
    loader = DataLoader(data, batch_size=2, num_workers=1, worker_init_fn=ds.worker_init)
    x = torch.cat([b[0] for b in loader])
    y = torch.cat([b[1] for b in loader])
    for i in range(4):
        assert torch.equal(x[i], data[i][0]) and torch.equal(y[i], data[i][1])


def test_background_and_texture_are_different_photos(flat_photos, monkeypatch):
    """Prvi izrez je ozadje, drugi tekstura. Preverimo izbiro in barve na končni sliki."""
    used = []
    real_crop = ds.random_crop
    monkeypatch.setattr(ds, 'random_crop',
                        lambda path, *a: used.append(path) or real_crop(path, *a))
    data = ds.data_generator(flat_photos, 256, 80, seed=0, effects=False)
    pairs = set()
    for i in range(80):
        used.clear()
        x, y = data[i]
        assert len(used) == 2 and used[0] != used[1]
        bg, fg = (np.array(COLORS[flat_photos.index(p)]) for p in used)
        pairs.add(tuple(used))
        # Vsak piksel besedila je bližje barvi teksture, vsak drug piksel barvi ozadja.
        img, label = to_uint8(x), y[0].numpy() > 0
        closer_to_fg = np.linalg.norm(img - fg, axis=2) < np.linalg.norm(img - bg, axis=2)
        assert (closer_to_fg == label).mean() > 0.995
    assert len({p[0] for p in pairs}) == len(COLORS), "ozadje ni naključno"
    assert len({p[1] for p in pairs}) == len(COLORS), "tekstura ni naključna"


def test_two_photos_never_same(flat_photos):
    """Najtesnejši primer: samo dve fotografiji. Ena sama mora javiti napako."""
    data = ds.data_generator(flat_photos[:2], 256, 15, seed=0, effects=False)
    for i in range(15):
        img = to_uint8(data[i][0]).reshape(-1, 3)
        assert (img == COLORS[0]).all(1).any() and (img == COLORS[1]).all(1).any()
    with pytest.raises(ValueError):
        ds.data_generator(flat_photos[:1], 256, 1)


def test_image_equals_background_outside_text(noise_photos, monkeypatch):
    """Brez augmentacije: kjer je M = 0, je I = B do piksla natančno; drugod velja enačba."""
    crops, masks = [], []
    real_crop, real_mask = ds.random_crop, ds.random_text_mask

    def spy_crop(*a):
        crops.append(real_crop(*a))
        return crops[-1].copy()

    def spy_mask(*a):
        masks.append(real_mask(*a))
        return masks[-1].copy()

    monkeypatch.setattr(ds, 'random_crop', spy_crop)
    monkeypatch.setattr(ds, 'random_text_mask', spy_mask)
    data = ds.data_generator(noise_photos, 256, 10, seed=0, augment=False, effects=False)
    for i in range(10):
        crops.clear(), masks.clear()
        img, label = to_uint8(data[i][0]), data[i][1][0].numpy()
        B, F, M = crops[0].astype(float), crops[1].astype(float), masks[-1] / 255.0
        ys, xs = np.nonzero(masks[-1])
        full_F = np.zeros_like(B)
        full_F[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = F
        expected = (1 - M[..., None]) * B + M[..., None] * full_F
        c = slice(128, 384)
        outside = masks[-1][c, c] == 0
        assert np.array_equal(img[outside], crops[0][c, c][outside])
        assert np.abs(img - expected[c, c]).max() <= 0.51
        assert np.array_equal(label > 0, M[c, c] >= 0.5)


def expected_label(mask, angle, scale, flip_h, flip_v, size=256):
    """Neodvisen izračun: vsak izhodni piksel preslikamo nazaj na platno (brez funkcij cv2)."""
    canvas = mask.shape[0]
    c, off = (canvas - 1) / 2, (canvas - size) / 2
    y, x = np.mgrid[0:size, 0:size] + off
    u, v = x - c, y - c
    u, v = (-u if flip_h else u), (-v if flip_v else v)
    t = np.deg2rad(angle)
    sx = (np.cos(t) * u - np.sin(t) * v) / scale + c
    sy = (np.sin(t) * u + np.cos(t) * v) / scale + c
    assert 0 <= min(sx.min(), sy.min()) and max(sx.max(), sy.max()) <= canvas - 1
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy, m = sx - x0, sy - y0, mask.astype(float)
    x1, y1 = np.minimum(x0 + 1, canvas - 1), np.minimum(y0 + 1, canvas - 1)
    return ((1 - fy) * ((1 - fx) * m[y0, x0] + fx * m[y0, x1])
            + fy * ((1 - fx) * m[y1, x0] + fx * m[y1, x1])) >= 127.5


AUGMENTATIONS = [
    (0, 1.0, False, False), (30, 1.0, False, False), (-75, 1.3, False, False),
    (45, 0.72, False, False), (0, 1.0, True, False), (0, 1.0, False, True),
    (20, 0.8, True, False), (-160, 1.4, False, True), (110, 0.9, True, True),
]


@pytest.mark.parametrize('params', AUGMENTATIONS)
def test_mask_aligned_with_text(flat_photos, monkeypatch, params):
    masks = []
    real_mask = ds.random_text_mask
    monkeypatch.setattr(ds, 'random_text_mask',
                        lambda *a: masks.append(real_mask(*a)) or masks[-1].copy())
    force_augmentation(monkeypatch, *params)
    data = ds.data_generator(flat_photos[:2], 256, 5, seed=7, effects=False)
    for i in range(5):
        x, y = data[i]
        label = y[0].numpy() > 0

        # 1. Oznaka proti sliki: iz barve izračunamo M. Ozadje je tista od dveh barv,
        #    ki prevladuje na delu platna brez besedila.
        img = to_uint8(x).astype(float)
        c0, c1 = np.array(COLORS[0], float), np.array(COLORS[1], float)
        alpha = ((img - c0) @ (c1 - c0)) / ((c1 - c0) @ (c1 - c0))
        if alpha[~label].mean() > 0.5:
            alpha = 1 - alpha
        assert np.all(alpha[label] > 0.48) and np.all(alpha[~label] < 0.52)

        # 2. Oznaka proti neodvisno izračunani geometriji.
        expected = expected_label(masks[-1], *params)
        # cv2 položaj zaokroži na 1/32 piksla, zato se sme razlikovati nekaj robnih pikslov.
        iou = (expected & label).sum() / (expected | label).sum()
        assert iou > 0.97, f"IoU {iou:.3f}"


def test_no_border_pixels_at_any_angle():
    """Povsem belo platno mora ostati povsem belo; ena siva točka bi bila rob."""
    white = np.full((512, 512), 255, np.uint8)
    low, high = ds.SCALE_RANGE
    for angle in list(range(-180, 181, 5)) + [44.9, 45.1, 134.7]:
        for scale in (low, 1.0, high):
            for flips in ((False, False), (True, False), (False, True), (True, True)):
                M = ds.augment_matrix(512, 256, angle, scale, *flips)
                assert cv2.warpAffine(white, M, (256, 256)).min() == 255, (angle, scale, flips)


def test_no_border_pixels_in_generated_images(noise_photos, monkeypatch):
    force_augmentation(monkeypatch, 45, ds.SCALE_RANGE[0], True, False)
    data = ds.data_generator(noise_photos, 256, 6, seed=0, effects=False)
    for i in range(6):
        assert to_uint8(data[i][0]).min() >= 60      # najtemnejši piksel fotografij je 60


def test_augmentation_ranges():
    rng = np.random.default_rng(0)
    p = np.array([ds.random_augmentation(rng) for _ in range(4000)], float)
    assert -180 <= p[:, 0].min() < -170 and 170 < p[:, 0].max() <= 180
    assert ds.SCALE_RANGE[0] <= p[:, 1].min() and p[:, 1].max() <= ds.SCALE_RANGE[1]
    assert 0.07 < p[:, 2].mean() < 0.13 and 0.07 < p[:, 3].mean() < 0.13


def test_camera_effects_change_image_but_not_mask(noise_photos):
    """Učinki kamere veljajo samo za sliko: maska mora ostati enaka kot brez njih."""
    with_fx = ds.data_generator(noise_photos, 256, 20, seed=5)
    without = ds.data_generator(noise_photos, 256, 20, seed=5, effects=False)
    assert all(torch.equal(with_fx[i][1], without[i][1]) for i in range(20))
    assert sum(not torch.equal(with_fx[i][0], without[i][0]) for i in range(20)) >= 15


def test_camera_effects_range_and_position():
    """Velikost in tip ostaneta, črke se ne premaknejo."""
    image = np.full((256, 256, 3), 60, np.uint8)
    image[100:140, 80:180] = 200
    rng = np.random.default_rng(0)
    changed = 0
    for _ in range(200):
        out = ds.camera_effects(image, rng)
        assert out.shape == image.shape and out.dtype == np.uint8
        gray = cv2.GaussianBlur(out, (0, 0), 2).mean(2)
        half = (gray[120, 130] + gray[20, 20]) / 2
        box = gray > half
        expected = image[..., 0] > 130
        assert (box & expected).sum() / (box | expected).sum() > 0.9
        changed += not np.array_equal(out, image)
    assert changed > 150


def test_photo_texture(noise_photos):
    """Prava velikost; del tekstur je skoraj enobarven, del pa podroben."""
    rng = np.random.default_rng(0)
    detail = []
    for _ in range(60):
        t = ds.photo_texture(noise_photos[0], 90, 200, rng)
        assert t.shape == (90, 200, 3) and t.dtype == np.uint8
        detail.append(np.abs(np.diff(t.astype(int), axis=1)).mean())
    assert 0.3 < np.mean(np.array(detail) < 30) < 0.7


def test_p_empty(flat_photos):
    all_empty = ds.data_generator(flat_photos, 256, 5, p_empty=1.0, effects=False)
    for x, y in (all_empty[i] for i in range(5)):
        assert y.sum() == 0
        img = to_uint8(x).reshape(-1, 3)
        assert np.all(img == img[0]), "na prazni sliki je sled besedila"
    some = ds.data_generator(flat_photos, 256, 200, seed=0, p_empty=0.3)
    share = np.mean([some[i][1].sum().item() == 0 for i in range(200)])
    assert 0.2 < share < 0.4
    none = ds.data_generator(flat_photos, 256, 60, seed=0)
    assert all(none[i][1].sum() > 0 for i in range(60))


def test_random_text_characters():
    rng = np.random.default_rng(0)
    texts = [ds.random_text(int(rng.integers(1, 26)), rng) for _ in range(2000)]
    chars = set(''.join(texts))
    allowed = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ')
    assert chars == allowed, "manjka ali je odveč kakšen znak"
    assert all(t.strip() for t in texts)
    assert [len(ds.random_text(n, rng)) for n in (1, 7, 25)] == [1, 7, 25]


def test_size_thickness_font_vary(monkeypatch):
    hershey, truetype, strokes = [], [], []
    real_put, real_tt = cv2.putText, ds.ImageFont.truetype
    real_multi = ds.ImageDraw.ImageDraw.multiline_text

    def put(mask, text, pos, font, scale, color, thickness, line):
        hershey.append((font, scale, thickness))
        return real_put(mask, text, pos, font, scale, color, thickness, line)

    def tt(path, size):
        truetype.append((path, size))
        return real_tt(path, size)

    def multi(self, *a, **k):
        strokes.append(k['stroke_width'])
        return real_multi(self, *a, **k)

    monkeypatch.setattr(ds.cv2, 'putText', put)
    monkeypatch.setattr(ds.ImageFont, 'truetype', tt)
    monkeypatch.setattr(ds.ImageDraw.ImageDraw, 'multiline_text', multi)
    rng = np.random.default_rng(0)
    for _ in range(250):
        mask = ds.random_text_mask(512, 1.0, rng)
        assert mask.shape == (512, 512) and mask.dtype == np.uint8
    assert {h[0] for h in hershey} == set(ds.HERSHEY_FONTS)
    assert len({h[1] for h in hershey}) > 20 and len({h[2] for h in hershey}) > 5
    if ds.TRUETYPE_FONTS:
        assert {t[0] for t in truetype} == set(ds.TRUETYPE_FONTS)
        sizes = [t[1] for t in truetype]
        assert min(sizes) < 30 and max(sizes) > 120
        assert len(set(strokes)) > 3


def test_mask_is_antialiased_and_blended(flat_photos):
    """Robovi morajo biti mehki: na sliki so vmesne barve med ozadjem in teksturo."""
    x, _ = ds.data_generator(flat_photos[:2], 256, 1, seed=0, augment=False, effects=False)[0]
    red = to_uint8(x)[..., 0]
    assert ((red > 60) & (red < 180)).sum() > 50


def test_load_dataset_cache_small_and_order(tmp_path):
    folder = tmp_path / 'DIV2K' / 'train'
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    originals = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                 for h, w in ((520, 600), (300, 700), (700, 513))]
    for k, img in enumerate(originals):
        cv2.imwrite(str(folder / f'{k:04d}.png'), img[..., ::-1])      # RGB -> BGR
    (folder / 'opis.txt').write_text('ni slika')
    paths = ds.load_dataset(folder)
    assert [Path(p).stem for p in paths] == ['0000', '0001', '0002']
    assert np.array_equal(np.load(paths[0]), originals[0])             # vrstni red RGB
    assert min(np.load(paths[1]).shape[:2]) >= 512                     # premajhno povečamo
    assert ds.load_dataset(folder, 1, 2) == paths[1:2]
    with pytest.raises(FileNotFoundError):
        ds.load_dataset(folder, 10)
    crop = ds.random_crop(paths[0], 512, 512, rng)
    assert crop.shape == (512, 512, 3) and crop.flags.writeable


@needs_div2k
def test_splits_disjoint():
    def photos(folder, start=0, stop=None):
        names = sorted(p for p in (DIV2K / folder).iterdir() if p.suffix == '.png')
        return names[start:stop]

    n = ds.N_TRAIN_PHOTOS
    train, test, val = photos('train', 0, n), photos('train', n), photos('val')
    assert (len(train), len(test), len(val)) == (700, 100, 100)
    # Ista fotografija pod drugim imenom bi imela enako velikost datoteke.
    sizes = [{p.stat().st_size for p in part} for part in (train, test, val)]
    names = [{p.name for p in part} for part in (train, test, val)]
    for sets in (sizes, names):
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


@needs_div2k
def test_real_photo_cache_and_sample():
    paths = ds.load_dataset(DIV2K / 'val', 0, 2)
    png = cv2.imread(str(DIV2K / 'val' / (Path(paths[0]).stem + '.png')))[..., ::-1]
    assert np.array_equal(np.load(paths[0]), png)
    x, y = ds.data_generator(paths, 256, 1)[0]
    assert x.shape == (3, 256, 256) and y.sum() > 0


# ----------------------------------------------------------------------------- arhitektura
def check_double_conv(block, c_in, c_out):
    layers = list(block.layers)
    assert [type(m) for m in layers] == [nn.Conv2d, nn.BatchNorm2d, nn.ReLU] * 2
    for conv, cin in ((layers[0], c_in), (layers[3], c_out)):
        assert (conv.in_channels, conv.out_channels) == (cin, c_out)
        assert conv.kernel_size == (3, 3) and conv.stride == (1, 1) and conv.padding == (1, 1)
    assert layers[1].num_features == layers[4].num_features == c_out


def test_architecture_layers():
    net = nnm.UNet()
    for block, cin, cout in ((net.down1, 3, 32), (net.down2, 32, 64), (net.down3, 64, 128)):
        check_double_conv(block.conv, cin, cout)
        assert isinstance(block.pool, nn.MaxPool2d)
        assert block.pool.kernel_size == 2 and block.pool.stride == 2
    check_double_conv(net.bottleneck, 128, 256)
    for block, cin, cout in ((net.up3, 256, 128), (net.up2, 128, 64), (net.up1, 64, 32)):
        assert isinstance(block.up, nn.ConvTranspose2d)
        assert block.up.kernel_size == (2, 2) and block.up.stride == (2, 2)
        assert (block.up.in_channels, block.up.out_channels) == (cin, cout)
        check_double_conv(block.conv, 2 * cout, cout)
    assert isinstance(net.out, nn.Conv2d) and net.out.kernel_size == (1, 1)
    assert (net.out.in_channels, net.out.out_channels) == (32, 1)
    kinds = [type(m) for m in net.modules()]
    assert kinds.count(nn.Conv2d) == 15 and kinds.count(nn.BatchNorm2d) == 14
    assert kinds.count(nn.MaxPool2d) == kinds.count(nn.ConvTranspose2d) == 3
    assert nn.Sigmoid not in kinds and nn.Softmax not in kinds
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 1_927_009


def test_tensor_sizes_and_skip_connections():
    """Velikosti s slike v navodilih in dejanska vsebina konkatenacije."""
    net = nnm.UNet().eval()
    seen = {}

    def hook(name):
        def save(module, inputs, output):
            seen[name] = (inputs[0].detach().clone(), output.detach().clone())
        return save

    for k in (1, 2, 3):
        down, up = getattr(net, f'down{k}'), getattr(net, f'up{k}')
        down.conv.register_forward_hook(hook(f'skip{k}'))
        down.pool.register_forward_hook(hook(f'pool{k}'))
        up.up.register_forward_hook(hook(f'up{k}'))
        up.conv.register_forward_hook(hook(f'conv{k}'))
    net.bottleneck.register_forward_hook(hook('mid'))
    with torch.no_grad():
        out = net(torch.rand(1, 3, 256, 256))

    sizes = {'skip1': (32, 256), 'pool1': (32, 128), 'skip2': (64, 128), 'pool2': (64, 64),
             'skip3': (128, 64), 'pool3': (128, 32), 'mid': (256, 32), 'up3': (128, 64),
             'conv3': (128, 64), 'up2': (64, 128), 'conv2': (64, 128), 'up1': (32, 256),
             'conv1': (32, 256)}
    for name, (c, s) in sizes.items():
        assert seen[name][1].shape == (1, c, s, s), name
    assert out.shape == (1, 1, 256, 256)
    for k, c in ((1, 32), (2, 64), (3, 128)):
        joined = seen[f'conv{k}'][0]
        assert joined.shape[1] == 2 * c
        parts = joined[:, :c], joined[:, c:]
        skip, up = seen[f'skip{k}'][1], seen[f'up{k}'][1]
        assert (torch.equal(parts[0], skip) and torch.equal(parts[1], up)
                or torch.equal(parts[0], up) and torch.equal(parts[1], skip))
        assert skip.min() >= 0                      # izhod drugega sloja ReLU
        assert torch.equal(seen[f'pool{k}'][0], skip)


def test_output_is_logits():
    net = nnm.UNet(base_filters=4).eval()
    nn.init.constant_(net.out.bias, -7.0)
    nn.init.zeros_(net.out.weight)
    assert torch.allclose(net(torch.rand(1, 3, 16, 16)), torch.tensor(-7.0))


def test_all_parameters_get_gradient():
    net = nnm.UNet(base_filters=4)
    net(torch.rand(2, 3, 32, 32)).square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


# -------------------------------------------------------------------------------- metrike
def test_metrics_by_hand():
    a = torch.tensor([[1, 1, 0], [0, 0, 0]])
    b = torch.tensor([[0, 1, 1], [1, 0, 0]])
    assert helper.calculate_iou(a, b) == pytest.approx(1 / 4)
    assert helper.calculate_dice_coeff(a, b) == pytest.approx(2 / 5)
    assert helper.calculate_pixel_accuracy(a, b) == pytest.approx(3 / 6)
    zero, one = torch.zeros(4, 4), torch.ones(4, 4)
    for metric in (helper.calculate_iou, helper.calculate_dice_coeff):
        assert metric(zero, zero) == 1 and metric(one, one) == 1
        assert metric(zero, one) == 0 and metric(one, zero) == 0
        assert metric(np.ones((2, 2), bool), torch.ones(2, 2)) == 1


def test_dice_iou_relation():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.random((20, 20)) < rng.random()
        b = rng.random((20, 20)) < rng.random()
        iou, dice = helper.calculate_iou(a, b), helper.calculate_dice_coeff(a, b)
        assert dice == pytest.approx(2 * iou / (1 + iou))
        assert 0 <= iou <= dice <= 1
        assert iou == helper.calculate_iou(b, a)


class FirstChannel(nn.Module):
    """Nadomestna mreža: logit je pozitiven tam, kjer je prvi kanal vhoda večji od 0,5."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return (x[:, :1] - 0.5) * 0.1 * self.w


def test_evaluate_and_validate_per_image():
    x = torch.zeros(5, 3, 8, 8)
    y = torch.zeros(5, 1, 8, 8)
    x[0, 0, :4] = y[0, 0, :4] = 1               # popolna napoved
    x[1, 0, :4] = y[1, 0, 2:6] = 1              # IoU 1/3, Dice 1/2
    x[2, 0, :1] = 1                             # napačno najdeno besedilo
    y[4, 0] = 1                                 # spregledano besedilo (3: obe prazni)
    loader = DataLoader(list(zip(x, y)), batch_size=2)      # zadnji paket je manjši
    ious, dices = helper.evaluate(FirstChannel(), loader, 'cpu')
    assert ious == pytest.approx([1, 1 / 3, 0, 1, 0])
    assert dices == pytest.approx([1, 1 / 2, 0, 1, 0])
    loss_fn = nn.BCEWithLogitsLoss()
    loss, acc, iou = nnm.validate(FirstChannel(), loader, loss_fn)
    assert iou == pytest.approx(np.mean(ious))
    assert loss == pytest.approx(loss_fn(FirstChannel()(x), y).item(), rel=1e-5)
    assert acc == pytest.approx(((x[:, :1] > 0.5) == (y > 0.5)).float().mean().item())


# --------------------------------------------------------------------------------- učenje
KEYS = {'train_loss', 'val_loss', 'train_acc', 'val_acc', 'val_iou'}


def toy_loader(n=4, batch=4, seed=0):
    """Svetli pravokotniki na temnem šumu."""
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n):
        x = rng.random((3, 32, 32), dtype=np.float32) * 0.4
        y = np.zeros((1, 32, 32), np.float32)
        r, c = rng.integers(2, 14, 2)
        y[0, r:r + 14, c:c + 14] = 1
        x[:, y[0] > 0] += 0.5
        items.append((torch.from_numpy(x), torch.from_numpy(y)))
    return DataLoader(items, batch_size=batch)


def toy_model(lr=1e-2):
    torch.manual_seed(0)
    model = nnm.UNet(base_filters=4)
    return model, torch.optim.Adam(model.parameters(), lr=lr)


def test_overfits_small_batch():
    model, opt = toy_model()
    loader = toy_loader()
    history = nnm.nn_train(model, loader, loader, 80, opt, nn.BCEWithLogitsLoss(), {})
    assert set(history) == KEYS and all(len(v) == 80 for v in history.values())
    assert history['train_loss'][-1] < 0.2 * history['train_loss'][0]
    assert history['val_iou'][-1] > 0.95 and history['train_acc'][-1] > 0.98
    assert all(np.isfinite(v).all() for v in history.values())


def test_validation_changes_nothing():
    model, _ = toy_model()
    model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    nnm.validate(model, toy_loader(), nn.BCEWithLogitsLoss())
    helper.evaluate(model, toy_loader(), 'cpu')
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_model_in_train_mode_every_epoch():
    """Validacija preklopi v eval; naslednja epoha mora spet učiti v načinu train."""
    model, opt = toy_model()
    modes = []
    model.register_forward_hook(lambda m, i, o: modes.append(m.training))
    nnm.nn_train(model, toy_loader(), toy_loader(), 3, opt, nn.BCEWithLogitsLoss(), {})
    assert modes == [True, False] * 3


def test_epoch_loss_is_mean_per_image():
    """Zadnji paket je manjši; povprečje mora biti po slikah in ne po paketih."""
    model, _ = toy_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    loader, loss_fn = toy_loader(n=5, batch=4), nn.BCEWithLogitsLoss()
    model.train()
    losses = [(loss_fn(model(x), y).item(), len(x)) for x, y in loader]
    history = nnm.nn_train(model, loader, loader, 1, opt, loss_fn, {})
    assert history['train_loss'][0] == pytest.approx(sum(a * b for a, b in losses) / 5, rel=1e-4)


def test_resume_equals_uninterrupted(tmp_path, monkeypatch):
    """4 epohe naenkrat = 2 epohi + nov zagon iz checkpointa + 2 epohi. Hkrati posnetki."""
    monkeypatch.setattr(nnm, 'SNAPSHOT_EPOCHS', (1, 3))
    loss_fn, loader = nn.BCEWithLogitsLoss(), toy_loader()
    full, opt = toy_model()
    h_full = nnm.nn_train(full, loader, loader, 4, opt, loss_fn, {})

    model, opt = toy_model()
    nnm.nn_train(model, loader, loader, 2, opt, loss_fn, {}, out_dir=tmp_path)
    assert (tmp_path / 'model_1.pt').exists() and not (tmp_path / 'model_3.pt').exists()

    torch.manual_seed(99)                           # nov zagon: druge začetne uteži
    model = nnm.UNet(base_filters=4)
    opt = torch.optim.Adam(model.parameters(), lr=0.5)
    scaler = nnm.make_scaler(torch.device('cpu'))
    history, best = nnm.load_checkpoint(tmp_path / 'checkpoint.pt', model, opt, scaler)
    assert len(history['train_loss']) == 2 and best == min(history['val_loss'])
    assert opt.param_groups[0]['lr'] == 1e-2
    nnm.nn_train(model, loader, loader, 4, opt, loss_fn, history, scaler, tmp_path, best)

    assert all(len(history[k]) == 4 for k in KEYS)
    for k in KEYS:
        assert history[k] == pytest.approx(h_full[k], rel=1e-4)
    for a, b in zip(full.state_dict().values(), model.state_dict().values()):
        assert torch.allclose(a.float(), b.float(), atol=1e-5)

    files = {p.name for p in tmp_path.iterdir()}
    assert files == {'model_1.pt', 'model_3.pt', 'model_best.pt', 'checkpoint.pt', 'history.json'}
    x = next(iter(loader))[0]
    for name in ('model_1.pt', 'model_3.pt', 'model_best.pt'):
        loaded = nnm.load_model(tmp_path / name)
        assert not loaded.training and loaded(x).shape == (4, 1, 32, 32)
    # Najboljši model mora res imeti najmanjšo validacijsko izgubo.
    best_loss = nnm.validate(nnm.load_model(tmp_path / 'model_best.pt'), loader, loss_fn)[0]
    assert best_loss == pytest.approx(min(history['val_loss']), rel=1e-4)


def test_finished_training_does_not_continue(tmp_path):
    model, opt = toy_model()
    history = {k: [0.5] * 3 for k in KEYS}
    before = [p.clone() for p in model.parameters()]
    nnm.nn_train(model, toy_loader(), toy_loader(), 3, opt, nn.BCEWithLogitsLoss(), history)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert len(history['train_loss']) == 3


def test_default_snapshot_epochs_and_parameters():
    assert {500, 1000} <= set(nnm.SNAPSHOT_EPOCHS)
    assert tr.IMG_SIZE == 256 and tr.BATCH_SIZE == 32 and tr.LR == 1e-4
    assert tr.N_TRAIN >= 1024 and tr.N_VAL >= 256
    assert tr.TRAIN_SEED != tr.VAL_SEED


def test_epoch_sampler():
    sampler = tr.EpochSampler(8)
    epochs = []
    for e in range(3):
        sampler.set_epoch(e)
        epochs.append(list(sampler))
    assert len(sampler) == 8 and sum(epochs, []) == list(range(24))


def test_nn_train_sets_epoch_in_loader(noise_photos):
    """Prek DataLoaderja: vsaka epoha dobi nove slike, tudi po nadaljevanju."""
    seen = []

    class Spy(torch.utils.data.Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            seen.append(i)
            return torch.rand(3, 16, 16), torch.zeros(1, 16, 16)

    model, opt = toy_model()
    loader = DataLoader(Spy(), batch_size=2, sampler=tr.EpochSampler(4))
    val = DataLoader([(torch.rand(3, 16, 16), torch.zeros(1, 16, 16))])
    history = {k: [0.5] * 5 for k in KEYS}
    nnm.nn_train(model, loader, val, 7, opt, nn.BCEWithLogitsLoss(), history)
    assert seen == list(range(20, 28))


@needs_div2k
def test_train_script_end_to_end(tmp_path, monkeypatch):
    """train.main z majhnimi številkami: zagon, nato nadaljevanje."""
    for name, value in (('N_TRAIN', 4), ('N_VAL', 2), ('BATCH_SIZE', 2)):
        monkeypatch.setattr(tr, name, value)
    monkeypatch.setattr(nnm, 'SNAPSHOT_EPOCHS', (2,))
    lengths = []
    real = tr.nn_train

    def spy(model, train_loader, val_loader, epochs, optimizer, loss_fn, history, **k):
        lengths.append(len(history.get('train_loss', [])))
        assert isinstance(loss_fn, nn.BCEWithLogitsLoss)
        assert isinstance(optimizer, torch.optim.Adam)
        assert not set(train_loader.dataset.imgs) & set(ds.load_dataset(DIV2K / 'train', 700))
        return real(model, train_loader, val_loader, epochs, optimizer, loss_fn, history, **k)

    monkeypatch.setattr(tr, 'nn_train', spy)
    for epochs in (1, 2):
        monkeypatch.setattr(sys, 'argv', ['train.py', '--epochs', str(epochs), '--workers', '0',
                                          '--out', str(tmp_path)])
        tr.main()
    assert lengths == [0, 1]
    assert (tmp_path / 'model_2.pt').exists()


# ------------------------------------------------------------------------------- uporaba
@pytest.mark.parametrize('size', [(64, 64), (61, 83), (1, 1), (7, 200), (3, 5)])
def test_predict_odd_sizes(size):
    model, _ = toy_model()
    img = np.random.default_rng(0).integers(0, 256, (*size, 3), dtype=np.uint8)
    prob = nnm.predict(model, img)
    assert prob.shape == size and prob.dtype == np.float32
    assert 0 <= prob.min() and prob.max() <= 1
    assert not model.training


@pytest.mark.parametrize('size, max_side', [((300, 201), 100), ((99, 400), 128), ((50, 60), 100),
                                            ((2, 900), 64)])
def test_predict_resizing(size, max_side):
    model = FirstChannel()
    shapes = []
    model.register_forward_hook(lambda m, i, o: shapes.append(i[0].shape))
    img = np.zeros((*size, 3), np.uint8)
    img[:, size[1] // 2:] = 255
    prob = nnm.predict(model, img, max_side=max_side)
    assert prob.shape == size
    assert max(shapes[0][2:]) <= max_side + 7 and all(s % 8 == 0 for s in shapes[0][2:])
    # Robovi polovic morajo po povečavi ostati na pravem mestu.
    q = size[1] // 4
    assert np.all(prob[:, :q] < 0.5) and np.all(prob[:, -q:] > 0.5)


def test_predict_matches_network_without_shift():
    """Dopolnjevanje do večkratnika 8 ne sme premakniti rezultata."""
    img = np.random.default_rng(0).integers(0, 256, (61, 83, 3), dtype=np.uint8)
    prob = nnm.predict(FirstChannel(), img)
    assert np.array_equal(prob > 0.5, img[..., 0] / 255.0 > 0.5)
