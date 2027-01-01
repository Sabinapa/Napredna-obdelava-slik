"""Testi za vajo Doslikava (dataset, neural_network, helper, train).

Skoraj vse teče na procesorju z malo nitmi, da ne moti morebitnega učenja na grafični
kartici; kartico uporabita samo dva zelo majhna testa. Datoteke, ki jih testi ustvarijo,
gredo samo v začasno mapo (tmp_path).

Zagon iz mape naloge:  python -m pytest tests -q
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import dataset as ds  # noqa: E402
import helper  # noqa: E402
import neural_network as nnm  # noqa: E402
import train as tr  # noqa: E402

torch.set_num_threads(2)
cv2.setNumThreads(1)

DIV2K = ds.find_div2k()
CACHE = DIV2K.parent / 'cache'


def _cached(name, n):
    return (CACHE / name).is_dir() and len(list((CACHE / name).glob('*.npy'))) >= n


# Test ne sme ničesar zapisati v mapo s podatki, zato zahtevamo že pripravljen predpomnilnik.
needs_div2k = pytest.mark.skipif(
    not (DIV2K / 'train').is_dir() or not _cached('train', 800) or not _cached('val', 100),
    reason="ni zbirke DIV2K ali njenega predpomnilnika")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="ni grafične kartice")


@pytest.fixture(scope='module')
def photos(tmp_path_factory):
    """Fotografije iz naključnih pikslov brez vrednosti 0: črna je zato samo luknja."""
    folder = tmp_path_factory.mktemp('foto')
    rng = np.random.default_rng(0)
    paths = []
    for k in range(4):
        np.save(folder / f'{k}.npy', rng.integers(40, 256, (300, 320, 3), dtype=np.uint8))
        paths.append(str(folder / f'{k}.npy'))
    return paths


@pytest.fixture(scope='module')
def smooth_photos(tmp_path_factory):
    """Gladki barvni prelivi, ki se jih mreža lahko hitro nauči."""
    folder = tmp_path_factory.mktemp('preliv')
    y, x = np.mgrid[0:80, 0:80] / 79
    paths = []
    for k, img in enumerate([np.stack([x, y, x * y], 2), np.stack([1 - x, x, y], 2)]):
        np.save(folder / f'{k}.npy', (20 + 220 * img).astype(np.uint8))
        paths.append(str(folder / f'{k}.npy'))
    return paths


def new_model(seed=0):
    torch.manual_seed(seed)
    return nnm.PartialUNet()


def random_batch(n=2, size=64, seed=0):
    """Naključne slike in maske iz generatorja mask."""
    rng = np.random.default_rng(seed)
    image = torch.from_numpy(rng.random((n, 3, size, size), np.float32))
    mask = np.stack([ds.random_mask(size, size, rng) for _ in range(n)]).astype(np.float32)
    mask = torch.from_numpy(mask).unsqueeze(1)
    return image, image * mask, mask


# ------------------------------------------------------------------------------- podatki
def test_maska_je_binarna_in_ima_luknjo():
    for seed in range(200):
        mask = ds.random_mask(256, 256, np.random.default_rng(seed))
        assert mask.shape == (256, 256) and mask.dtype == np.uint8
        assert set(np.unique(mask)) == {0, 1}           # luknja obstaja in ni cela slika
        assert 0.002 < (mask == 0).mean() < 0.5         # črta je manjšina slike


def test_luknja_je_debela_crta(monkeypatch):
    """Nič je na črti in ne v ozadju; črta je debela vsaj toliko, kot je nastavljeno."""
    monkeypatch.setattr(ds, 'THICKNESS', (9, 9))
    for seed in range(50):
        hole = 1 - ds.random_mask(256, 256, np.random.default_rng(seed))
        # Dvakratna polmerna razdalja do roba je približno debelina črte.
        width = 2 * cv2.distanceTransform(hole, cv2.DIST_L2, 5).max()
        assert width >= 8


def test_maskirana_slika_je_crna_samo_v_luknji():
    rng = np.random.default_rng(1)
    image = rng.integers(1, 256, (40, 50, 3), dtype=np.uint8)
    mask = ds.random_mask(40, 50, rng)
    original = image.copy()
    masked = ds.apply_mask(image, mask)
    assert (masked[mask == 0] == 0).all()
    assert np.array_equal(masked[mask == 1], image[mask == 1])
    assert np.array_equal(image, original)              # vhod ostane nespremenjen


def test_generator_oblike_tipi_obmocje(photos):
    data = ds.data_generator(photos, 256, 10, seed=3)
    assert len(data) == 10
    for i in range(10):
        image, masked, mask = data[i]
        assert image.shape == masked.shape == (3, 256, 256) and mask.shape == (1, 256, 256)
        assert image.dtype == masked.dtype == mask.dtype == torch.float32
        assert 0 <= image.min() and 0.9 < image.max() <= 1
        assert set(mask.unique().tolist()) == {0.0, 1.0}
        assert torch.equal(masked, image * mask)


def test_izrez_je_res_iz_fotografije_v_pravem_vrstnem_redu_barv(tmp_path):
    """Koordinati piksla zapišemo v barvo, zato iz izreza preberemo njegovo mesto."""
    y, x = np.mgrid[0:250, 0:240]
    np.save(tmp_path / 'a.npy', np.stack([y, x, np.full_like(x, 7)], 2).astype(np.uint8))
    data = ds.data_generator([str(tmp_path / 'a.npy')], 64, 20)
    corners = set()
    for i in range(20):
        image = (data[i][0] * 255).round().int()
        y0, x0 = image[0, 0, 0].item(), image[1, 0, 0].item()
        assert torch.equal(image[0], torch.arange(y0, y0 + 64).int()[:, None].expand(64, 64))
        assert torch.equal(image[1], torch.arange(x0, x0 + 64).int()[None].expand(64, 64))
        assert (image[2] == 7).all()
        corners.add((y0, x0))
    assert len(corners) > 15                            # mesto izreza je naključno


def test_izrez_iz_fotografije_enake_velikosti(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    np.save(tmp_path / 'a.npy', img)
    crop = ds.random_crop(str(tmp_path / 'a.npy'), 32, 32, np.random.default_rng(0))
    assert np.array_equal(crop, img)


def test_ponovljivost_po_semenu_in_indeksu(photos):
    a = ds.data_generator(photos, 64, 30, seed=1)
    b = ds.data_generator(photos, 64, 30, seed=1)
    c = ds.data_generator(photos, 64, 30, seed=2)
    a[4]                                                # vrstni red klicev ne sme vplivati
    assert all(torch.equal(p, q) for p, q in zip(a[2], b[2]))
    assert not torch.equal(a[2][0], c[2][0]) and not torch.equal(a[2][2], c[2][2])
    images = {a[i][0].numpy().tobytes() for i in range(30)}
    masks = {a[i][2].numpy().tobytes() for i in range(30)}
    assert len(images) == 30 and len(masks) == 30


def test_load_dataset_razrez_predpomnilnik_in_barve(tmp_path):
    folder = tmp_path / 'DIV2K' / 'train'
    folder.mkdir(parents=True)
    for k in range(5):
        bgr = np.full((520, 530, 3), (10 * k, 100, 200), np.uint8)
        cv2.imwrite(str(folder / f'{k:04d}.png'), bgr)
    first, rest = ds.load_dataset(folder, 0, 3), ds.load_dataset(folder, 3)
    assert [Path(p).stem for p in first] == ['0000', '0001', '0002']
    assert [Path(p).stem for p in rest] == ['0003', '0004']
    assert np.load(rest[0])[0, 0].tolist() == [200, 100, 30]    # RGB in ne BGR
    assert not list((tmp_path / 'cache' / 'train').glob('*.tmp'))


def test_majhna_fotografija_se_poveca(tmp_path):
    folder = tmp_path / 'DIV2K' / 'val'
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / 'a.png'), np.full((100, 150, 3), 50, np.uint8))
    assert np.load(ds.load_dataset(folder)[0]).shape == (512, 768, 3)


def test_prazna_mapa_javi_napako(tmp_path):
    with pytest.raises(FileNotFoundError):
        ds.load_dataset(tmp_path)


@needs_div2k
def test_div2k_mnozice_so_locene():
    train = ds.load_dataset(DIV2K / 'train', 0, ds.N_TRAIN_PHOTOS)
    test = ds.load_dataset(DIV2K / 'train', ds.N_TRAIN_PHOTOS)
    val = ds.load_dataset(DIV2K / 'val')
    assert (len(train), len(test), len(val)) == (700, 100, 100)
    assert len(set(train) | set(test) | set(val)) == 900


@needs_div2k
def test_div2k_primer():
    data = ds.data_generator(ds.load_dataset(DIV2K / 'train', 700), 256, 1000, seed=2)
    image, masked, mask = data[999]
    assert image.shape == (3, 256, 256) and image.std() > 0
    assert torch.equal(masked, image * mask)


def test_epoch_sampler_vsako_epoho_novi_indeksi():
    sampler = tr.EpochSampler(4)
    assert list(sampler) == [0, 1, 2, 3]
    sampler.set_epoch(2)
    assert list(sampler) == [8, 9, 10, 11] and len(sampler) == 4


def test_parametri_ucenja_po_navodilih():
    assert tr.IMG_SIZE == 256 and tr.BATCH_SIZE == 32 and tr.LR == 1e-4
    assert tr.N_TRAIN >= 1024


# --------------------------------------------------------------------- delna konvolucija
def reference_partial_conv(x, mask, weight, bias, stride):
    """Počasna delna konvolucija: formula iz navodil, zapisana piksel za pikslom."""
    c_out, (h, w) = weight.shape[0], x.shape[1:]
    xp = np.pad(x * mask, ((0, 0), (1, 1), (1, 1)))
    mp = np.pad(mask[0], 1)
    rows, cols = range(0, h, stride), range(0, w, stride)
    out = np.zeros((c_out, len(rows), len(cols)))
    new = np.zeros((1, len(rows), len(cols)))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            count = mp[r:r + 3, c:c + 3].sum()
            if count > 0:
                new[0, i, j] = 1
                for k in range(c_out):
                    value = (weight[k] * xp[:, r:r + 3, c:c + 3]).sum() + bias[k]
                    out[k, i, j] = value * 9 / count
    return out, new


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('density', [0.05, 0.3, 0.9])
def test_delna_konvolucija_je_enaka_referencni(stride, density):
    torch.manual_seed(0)
    layer = nnm.PartialConv2d(3, 4, stride).double()
    rng = np.random.default_rng(int(density * 100))
    x = rng.normal(size=(2, 3, 12, 10))
    mask = (rng.random((2, 1, 12, 10)) < density).astype(float)
    with torch.no_grad():
        out, new = layer(torch.from_numpy(x), torch.from_numpy(mask))
    weight, bias = layer.conv.weight.detach().numpy(), layer.conv.bias.detach().numpy()
    for b in range(2):
        ref_out, ref_new = reference_partial_conv(x[b], mask[b], weight, bias, stride)
        np.testing.assert_allclose(out[b].numpy(), ref_out, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(new[b].numpy(), ref_new)


@pytest.mark.parametrize('stride', [1, 2])
def test_skriti_piksli_ne_vplivajo(stride):
    layer = nnm.PartialConv2d(3, 4, stride)
    image, _, mask = random_batch(1, 32)
    garbage = torch.where(mask == 1, image, torch.full_like(image, 1e4))
    assert torch.equal(layer(image, mask)[0], layer(garbage, mask)[0])


def test_polna_maska_je_navadna_konvolucija():
    layer = nnm.PartialConv2d(3, 4)
    x = torch.rand(1, 3, 16, 16)
    out, new = layer(x, torch.ones(1, 1, 16, 16))
    plain = layer.conv(x)
    torch.testing.assert_close(out[..., 1:-1, 1:-1], plain[..., 1:-1, 1:-1])
    # Na robu slike je veljavnih le 6 od 9 vrednosti, v kotu 4 od 9.
    torch.testing.assert_close(out[..., 0, 5], plain[..., 0, 5] * 9 / 6)
    torch.testing.assert_close(out[..., 0, 0], plain[..., 0, 0] * 9 / 4)
    assert (new == 1).all()


def test_sama_luknja_da_natanko_nic():
    layer = nnm.PartialConv2d(3, 4)
    mask = torch.ones(1, 1, 20, 20)
    mask[..., 5:15, 5:15] = 0
    out, new = layer(torch.rand(1, 3, 20, 20), mask)
    assert (out[..., 6:14, 6:14] == 0).all() and out.isfinite().all()
    assert (new[..., 6:14, 6:14] == 0).all() and new.sum() == 400 - 64  # ožja za 1 piksel
    out, new = layer(torch.rand(1, 3, 20, 20), torch.zeros(1, 1, 20, 20))
    assert (out == 0).all() and (new == 0).all()


@needs_cuda
def test_sama_luknja_na_kartici_v_bfloat16():
    layer = nnm.PartialConv2d(3, 4).cuda()
    mask = torch.ones(1, 1, 20, 20, device='cuda')
    mask[..., 5:15, 5:15] = 0
    x = torch.rand(1, 3, 20, 20, device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out, new = layer(x, mask)
        zero, _ = layer(x, torch.zeros_like(mask))
    assert out.isfinite().all() and (zero == 0).all()
    assert (out[..., 6:14, 6:14] == 0).all() and new.sum() == 400 - 64
    # Štetje pikslov mora ostati natančno, odstopa lahko le konvolucija.
    exact, exact_mask = layer(x, mask)
    assert torch.equal(new, exact_mask)
    torch.testing.assert_close(out.float(), exact, atol=0.05, rtol=0.05)


def test_jedro_iz_enic_se_ne_uci():
    layer = nnm.PartialConv2d(3, 4)
    assert (layer.conv_all_ones == 1).all() and layer.conv_all_ones.numel() == 9
    assert [name for name, _ in layer.named_parameters()] == ['conv.weight', 'conv.bias']


def test_blok_je_konvolucija_batchnorm_relu():
    block = nnm.PartialBlock(3, 4, stride=2)
    x, mask = torch.rand(2, 3, 16, 16), torch.ones(2, 1, 16, 16)
    out, _ = block(x, mask)
    y, _ = block.conv(x, mask)
    expected = (y - y.mean((0, 2, 3), keepdim=True)) / (
        y.var((0, 2, 3), keepdim=True, unbiased=False) + block.bn.eps).sqrt()
    torch.testing.assert_close(out, expected.clamp(min=0), atol=1e-5, rtol=1e-4)


# --------------------------------------------------------------------------------- mreža
def test_stevilo_parametrov():
    assert sum(p.numel() for p in nnm.PartialUNet().parameters()) == 427875


def test_velikosti_blokov_in_preskocne_povezave():
    """Velikosti so s slike v navodilih; vhod dekoderja je [UpSample, preskočna povezava]."""
    model = new_model().eval()
    seen = {}
    for name, layer in model.named_children():
        layer.register_forward_hook(lambda _, inp, out, name=name: seen.update({name: (inp, out)}))
    _, masked, mask = random_batch(1, 256)
    with torch.no_grad():
        predicted, _ = model(masked, mask)

    sizes = {name: tuple(out[0].shape[1:]) for name, (_, out) in seen.items()}
    assert sizes == {'enc1': (32, 256, 256), 'enc2': (64, 128, 128), 'enc3': (128, 64, 64),
                     'enc4': (128, 32, 32), 'dec3': (64, 64, 64), 'dec2': (32, 128, 128),
                     'out': (3, 256, 256)}
    inputs = {name: tuple(seen[name][0][0].shape[1:]) for name in ('dec3', 'dec2', 'out')}
    assert inputs == {'dec3': (256, 64, 64), 'dec2': (128, 128, 128), 'out': (64, 256, 256)}

    for deep, skip, decoder in (('enc4', 'enc3', 'dec3'), ('dec3', 'enc2', 'dec2'),
                                ('dec2', 'enc1', 'out')):
        (x, m), (deep_x, deep_m), (skip_x, skip_m) = seen[decoder][0], seen[deep][1], seen[skip][1]
        up = lambda t: t.repeat_interleave(2, 2).repeat_interleave(2, 3)
        assert torch.equal(x, torch.cat([up(deep_x), skip_x], 1))
        assert torch.equal(m, torch.maximum(up(deep_m), skip_m))    # združena maska
    assert torch.equal(predicted, torch.sigmoid(seen['out'][1][0]))


@pytest.mark.parametrize('name', ['enc1', 'enc2', 'enc3'])
def test_preskocna_povezava_vpliva_na_izhod(name):
    """Spremenimo samo del vhoda dekoderja, ki pride po preskočni povezavi."""
    model = new_model().eval()
    decoder, n = {'enc1': ('out', 32), 'enc2': ('dec2', 64), 'enc3': ('dec3', 128)}[name]
    _, masked, mask = random_batch(1, 64)
    with torch.no_grad():
        before = model(masked, mask)[0]

        def drop_skip(_, inp):
            x = inp[0].clone()
            x[:, -n:] = 0
            return x, inp[1]
        getattr(model, decoder).register_forward_pre_hook(drop_skip)
        assert (model(masked, mask)[0] - before).abs().max() > 1e-4


def test_izhod_med_0_in_1_in_skriti_piksli():
    model = new_model().eval()
    image, masked, mask = random_batch(2, 64)
    with torch.no_grad():
        out = model(masked * 50, mask)[0]
        assert out.min() >= 0 and out.max() <= 1
        # Mreža ne more goljufati: prava vsebina luknje izhoda ne spremeni.
        assert torch.equal(model(image, mask)[0], model(masked, mask)[0])


def test_maska_se_skozi_mrezo_krci():
    model = new_model().eval()
    masks = {}
    for name, layer in model.named_children():
        layer.register_forward_hook(lambda _, i, out, name=name: masks.update({name: out[1]}))
    mask = torch.ones(1, 1, 128, 128)
    mask[..., 24:104, 24:104] = 0                       # prevelika luknja, da bi izginila
    with torch.no_grad():
        out, final = model(torch.rand(1, 3, 128, 128) * mask, mask)
    holes = [1 - mask.mean()] + [1 - masks[k].mean() for k in
                                 ('enc1', 'enc2', 'enc3', 'enc4', 'dec3', 'dec2', 'out')]
    assert all(a > b for a, b in zip(holes, holes[1:])) and holes[-1] > 0
    # Kjer ni nobenega podatka, je izhod sigmoid(0) = 0,5 (siva).
    assert (out[(final == 0).expand_as(out)] == 0.5).all()


@pytest.mark.parametrize('offset', range(8))
def test_kako_siroko_luknjo_mreza_zapolni(offset):
    """Navpični pas do 24 pikslov se zapolni vedno, 32 nikoli; vmes odloča lega glede na
    mrežo korakov 2 (izmerjeno: širina 29 se zapolni pri 3 od 8 leg)."""
    model = new_model().eval()
    for width, filled in ((24, True), (32, False)):
        mask = torch.ones(1, 1, 128, 128)
        mask[..., 40 + offset:40 + offset + width] = 0
        with torch.no_grad():
            final = model(mask.expand(1, 3, -1, -1), mask)[1]
        assert bool((final == 1).all()) == filled


def test_gradienti_so_koncni_in_pridejo_povsod():
    model = new_model()
    image, masked, mask = random_batch(2, 64)
    mask[0, :, 4:60, 4:60] = 0                          # tudi območje brez podatkov
    nnm.loss_fn(model(image * mask, mask)[0], image, mask).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
        assert p.grad.abs().sum() > 0, name


# ------------------------------------------------------------------------ izguba, metrike
def professor_loss(predicted, image, mask):
    """Prepis funkcije iz navodil."""
    hole = 1 - mask
    return ((predicted-image).abs() * hole).sum() / (hole.sum() + 1e-8)


def test_izguba_je_enaka_profesorjevi():
    image, _, mask = random_batch(3, 32)
    predicted = torch.rand_like(image)
    assert torch.equal(nnm.loss_fn(predicted, image, mask), professor_loss(predicted, image, mask))
    # Na roko: dva piksla luknje, razlike 0,1 + 0,2 + 0,3 in 0,4 + 0 + 0; (0,6 + 0,4) / 2.
    image, predicted = torch.zeros(1, 3, 2, 2), torch.zeros(1, 3, 2, 2)
    mask = torch.tensor([[[[0., 0.], [1., 1.]]]])
    predicted[0, :, 0, 0] = torch.tensor([0.1, 0.2, 0.3])
    predicted[0, 0, 0, 1] = -0.4
    assert nnm.loss_fn(predicted, image, mask).item() == pytest.approx(0.5)


def test_izguba_ne_gleda_znanih_pikslov():
    image, _, mask = random_batch(2, 32)
    predicted = torch.rand_like(image)
    changed = predicted + 5 * mask
    assert torch.equal(nnm.loss_fn(predicted, image, mask), nnm.loss_fn(changed, image, mask))
    assert nnm.loss_fn(image + 5 * mask, image, mask) == 0
    assert nnm.loss_fn(predicted, image, torch.ones_like(mask)) == 0    # brez luknje ni NaN


def test_l1_in_psnr_na_roko():
    image = np.zeros((8, 8, 3), np.float32)
    mask = np.ones((8, 8), np.float32)
    mask[0, :2] = 0
    result = image.copy()
    result[0, 0] = 0.1
    result[0, 1] = 0.3
    result[5, 5] = 1                                    # znan piksel, ne sme šteti
    assert helper.calculate_l1(result, image, mask) == pytest.approx(0.2)
    # MSE = (0,01 + 0,09) / 2 = 0,05  ->  PSNR = 13,0103 dB
    assert helper.calculate_psnr(result, image, mask) == pytest.approx(13.0103, abs=1e-3)
    assert helper.calculate_psnr(image, image, mask) == pytest.approx(100)


def test_ssim_na_roko():
    mask = np.ones((16, 16), np.float32)
    mask[4:9, 4:9] = 0
    a, b = np.full((16, 16, 3), 0.5, np.float32), np.full((16, 16, 3), 0.7, np.float32)
    # Enobarvni sliki imata varianco 0, ostane samo člen s povprečji.
    c1 = 0.01 ** 2
    expected = (2 * 0.5 * 0.7 + c1) / (0.5 ** 2 + 0.7 ** 2 + c1)
    assert helper.calculate_ssim(b, a, mask) == pytest.approx(expected, abs=1e-4)
    assert helper.calculate_ssim(a, a, mask) == pytest.approx(1)


def test_ssim_povpreci_samo_luknjo():
    rng = np.random.default_rng(0)
    image = rng.random((32, 32, 3)).astype(np.float32)
    mask = np.ones((32, 32), np.float32)
    mask[2:6, 2:6] = 0
    far = image.copy()
    far[20:, 20:] = 0                                   # napaka daleč od luknje
    assert helper.calculate_ssim(far, image, mask) == pytest.approx(1)
    near = image.copy()
    near[2:6, 2:6] = 0
    full = structural_similarity(image, near, channel_axis=2, data_range=1.0)
    assert helper.calculate_ssim(near, image, mask) < full


def test_hole_psnr_se_ujema_z_metriko():
    image, _, mask = random_batch(3, 32)
    predicted = torch.rand_like(image)
    to_hwc = lambda t: t.permute(1, 2, 0).numpy()
    expected = np.mean([helper.calculate_psnr(to_hwc(p), to_hwc(i), m[0].numpy())
                        for p, i, m in zip(predicted, image, mask)])
    assert nnm.hole_psnr(predicted, image, mask).item() == pytest.approx(expected, abs=1e-3)


def test_sestavljena_slika_ohrani_znane_piksle():
    image, _, mask = random_batch(2, 32)
    predicted = torch.rand_like(image)
    result = helper.composite(image, predicted, mask)
    hole = (mask == 0).expand_as(image)
    assert torch.equal(result[~hole], image[~hole]) and torch.equal(result[hole], predicted[hole])


def test_evaluate_vrne_vrstico_za_vsako_sliko(photos):
    data = ds.data_generator(photos, 64, 5)
    loader = DataLoader(data, batch_size=2)             # zadnji paket je manjši
    constant = lambda masked, mask: torch.full_like(masked, 0.5)
    scores = helper.evaluate(constant, loader)
    assert scores.shape == (5, len(helper.METRICS)) == (5, 3)
    for i, row in enumerate(scores):                    # vrstni red slik se ohrani
        image, _, mask = data[i]
        diff = (image - 0.5)[:, mask[0] == 0].double()
        assert row[0] == pytest.approx(diff.abs().mean().item(), abs=1e-5)
        assert row[1] == pytest.approx(-10 * np.log10((diff ** 2).mean().item()), abs=1e-3)


def test_primerjalne_metode(smooth_photos):
    data = ds.data_generator(smooth_photos, 64, 6)
    loader = DataLoader(data, batch_size=3)
    for method in (helper.opencv_method, helper.mean_color_method,
                   helper.network_method(new_model().eval())):
        scores = helper.evaluate(method, loader)
        assert scores.shape == (6, 3) and np.isfinite(scores).all()
    # Na gladkem prelivu je klasična metoda boljša od povprečne barve.
    assert (helper.evaluate(helper.opencv_method, loader)[:, 0].mean()
            < helper.evaluate(helper.mean_color_method, loader)[:, 0].mean())
    _, masked, mask = next(iter(loader))
    mean = helper.mean_color_method(masked, mask)
    expected = masked[0, 1][mask[0, 0] == 1].mean()
    assert mean[0, 1, 3, 3].item() == pytest.approx(expected.item(), abs=1e-5)


# -------------------------------------------------------------------------------- učenje
def small_training(photos, seed=0, n=8, lr=1e-3):
    """Mreža, optimizator in nalagalnika za zelo majhno učenje na procesorju."""
    model = new_model(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train = DataLoader(ds.data_generator(photos, 32, n), batch_size=4, sampler=tr.EpochSampler(n))
    val = DataLoader(ds.data_generator(photos, 32, 6, seed=1), batch_size=4)
    return model, optimizer, train, val


def test_izguba_pade_na_majhni_mnozici(smooth_photos):
    model, optimizer, _, _ = small_training(smooth_photos)
    data = ds.data_generator(smooth_photos, 32, 8)
    fixed = DataLoader([data[i] for i in range(8)], batch_size=4)
    history = nnm.nn_train(model, fixed, 40, optimizer, {})
    assert len(history['train_loss']) == len(history['train_psnr']) == 40
    assert history['val_loss'] == []                    # brez validacijske množice
    assert history['train_loss'][-1] < 0.4 * history['train_loss'][0]
    assert history['train_psnr'][-1] > history['train_psnr'][0] + 3


def test_zgodovina_in_shranjene_datoteke(smooth_photos, tmp_path, monkeypatch):
    monkeypatch.setattr(nnm, 'SNAPSHOT_EPOCHS', (2,))
    model, optimizer, train, val = small_training(smooth_photos)
    history = nnm.nn_train(model, train, 3, optimizer, {}, val_loader=val, out_dir=tmp_path)
    assert {k: len(v) for k, v in history.items()} == dict.fromkeys(
        ('train_loss', 'train_psnr', 'val_loss', 'val_psnr'), 3)
    assert json.loads((tmp_path / 'history.json').read_text()) == history
    assert {p.name for p in tmp_path.iterdir()} == {
        'checkpoint.pt', 'model_best.pt', 'model_2.pt', 'history.json'}
    # Zadnja validacijska izguba v zgodovini pripada končnim utežem.
    assert nnm.validate(model, val)[0] == pytest.approx(history['val_loss'][-1], rel=1e-6)


def test_najboljsi_model_je_res_najboljsi(smooth_photos, tmp_path, monkeypatch):
    """Validacijske izgube predpišemo: najboljša je druga epoha, pozneje je slabše."""
    losses = iter([0.5, 0.2, 0.4, 0.3])
    weights = []

    def fake_validate(model, loader):
        weights.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(losses), 10.0
    monkeypatch.setattr(nnm, 'validate', fake_validate)
    model, optimizer, train, val = small_training(smooth_photos)
    nnm.nn_train(model, train, 4, optimizer, {}, val_loader=val, out_dir=tmp_path)
    best = nnm.load_model(tmp_path / 'model_best.pt')
    assert not best.training
    assert all(torch.equal(v, weights[1][k]) for k, v in best.state_dict().items())
    assert not torch.equal(best.out.conv.weight, model.out.conv.weight)


def test_nadaljevanje_je_enako_neprekinjenemu_ucenju(smooth_photos, tmp_path):
    full, optimizer, train, val = small_training(smooth_photos)
    full_history = nnm.nn_train(full, train, 4, optimizer, {}, val, tmp_path / 'a')

    model, optimizer, train, val = small_training(smooth_photos)
    nnm.nn_train(model, train, 2, optimizer, {}, val, tmp_path / 'b')
    # Nov program: druga začetna inicializacija, vse pride iz datoteke.
    model, optimizer, train, val = small_training(smooth_photos, seed=99)
    history, best = nnm.load_checkpoint(tmp_path / 'b' / 'checkpoint.pt', model, optimizer)
    assert best == min(history['val_loss'])
    history = nnm.nn_train(model, train, 4, optimizer, history, val, tmp_path / 'b', best)

    assert history == full_history
    for (name, a), b in zip(full.state_dict().items(), model.state_dict().values()):
        assert torch.equal(a, b), name
    a, b = (nnm.load_model(tmp_path / d / 'model_best.pt') for d in 'ab')
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_vsaka_epoha_dobi_nove_slike(smooth_photos, monkeypatch):
    model, optimizer, _, _ = small_training(smooth_photos)
    data, used = ds.data_generator(smooth_photos, 32, 4), []
    original = ds.InpaintingDataset.__getitem__
    monkeypatch.setattr(ds.InpaintingDataset, '__getitem__',
                        lambda self, i: used.append(i) or original(self, i))
    loader = DataLoader(data, batch_size=4, sampler=tr.EpochSampler(4))
    nnm.nn_train(model, loader, 3, optimizer, {})
    assert used == list(range(12))


def test_validacija_ne_spreminja_mreze(smooth_photos):
    model, _, _, val = small_training(smooth_photos)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    nnm.validate(model.train(), val)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@needs_cuda
def test_korak_ucenja_na_kartici(monkeypatch):
    """En paket v bfloat16: izguba, gradienti in uteži ostanejo končni."""
    # Iskanje najhitrejšega algoritma (vklopi ga nn_train) bi kartico po nepotrebnem obremenilo.
    monkeypatch.setattr(torch.backends.cudnn, 'benchmark', False)
    model = new_model().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    image, masked, mask = (t.cuda() for t in random_batch(2, 64))
    predicted, loss = nnm._forward(model, image, masked, mask)
    loss.backward()
    optimizer.step()
    assert predicted.dtype == torch.float32 and loss.isfinite()
    for p in model.parameters():
        assert p.dtype == torch.float32 and p.isfinite().all() and p.grad.isfinite().all()


# ------------------------------------------------------------------- poljubna fotografija
@pytest.mark.parametrize('size', [(61, 83), (64, 65), (100, 40), (9, 15)])
def test_inpaint_poljubna_velikost(size):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    mask = ds.random_mask(*size, rng)
    raw, final = nnm.inpaint(new_model(), image, mask)
    assert raw.shape == final.shape == (*size, 3) and final.dtype == np.float32
    assert np.array_equal(np.round(final * 255)[mask == 1], image[mask == 1])
    assert np.array_equal(final[mask == 0], raw[mask == 0])
    assert final.min() >= 0 and final.max() <= 1


def test_inpaint_256_je_enak_klicu_mreze():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    mask = ds.random_mask(256, 256, rng)
    model = new_model().eval()
    raw, _ = nnm.inpaint(model, image, mask)
    x = torch.from_numpy(ds.apply_mask(image, mask).astype(np.float32) / 255).permute(2, 0, 1)
    with torch.no_grad():
        direct = model(x[None], torch.from_numpy(mask.astype(np.float32))[None, None])[0][0]
    np.testing.assert_allclose(raw, direct.permute(1, 2, 0).numpy(), atol=1e-6)
