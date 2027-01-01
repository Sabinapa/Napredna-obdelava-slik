"""Metrike za doslikavo in ovrednotenje na testni množici.

Mreža mora uganiti samo luknje, zato L1, PSNR in SSIM računamo SAMO na pikslih lukenj.
Na celi sliki bi bili rezultati videti precej boljši, ker je večina pikslov znanih.

    L1    povprečna absolutna razlika                     (manj je bolje)
    PSNR  10 * log10(1 / MSE) v decibelih                 (več je bolje)
    SSIM  podobnost strukture v okolici piksla, največ 1  (več je bolje)
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

METRICS = ('L1', 'PSNR', 'SSIM')


def composite(image, predicted, mask):
    """Končna slika: znani piksli ostanejo izvirni, iz mreže vzamemo samo luknje."""
    return image * mask + predicted * (1 - mask)


def _hole_diff(result, image, mask):
    """Razlike vseh barvnih kanalov na pikslih lukenj. Slike (H, W, 3), maska (H, W)."""
    return (result.astype(np.float64) - image)[mask < 0.5]


def calculate_l1(result, image, mask):
    return float(np.abs(_hole_diff(result, image, mask)).mean())


def calculate_psnr(result, image, mask):
    mse = (_hole_diff(result, image, mask) ** 2).mean()
    # Popolno ujemanje bi dalo neskončno, zato MSE navzdol omejimo (PSNR največ 100 dB).
    return float(10 * np.log10(1 / max(mse, 1e-10)))


def calculate_ssim(result, image, mask):
    """SSIM izračunamo na celi sliki, povprečimo pa samo vrednosti v luknjah."""
    _, ssim_map = structural_similarity(image, result, channel_axis=2, data_range=1.0, full=True)
    return float(ssim_map[mask < 0.5].mean())


def calculate_metrics(result, image, mask):
    """(L1, PSNR, SSIM) ene slike. Vrednosti slik so med 0 in 1."""
    return (calculate_l1(result, image, mask), calculate_psnr(result, image, mask),
            calculate_ssim(result, image, mask))


def inpaint_opencv(masked, mask, radius=5):
    """Klasična doslikava za primerjavo (Telea): luknjo polni od roba proti sredini."""
    img = np.round(masked * 255).astype(np.uint8)
    hole = (mask < 0.5).astype(np.uint8)
    return cv2.inpaint(img, hole, radius, cv2.INPAINT_TELEA).astype(np.float32) / 255.0


def evaluate(method, loader):
    """Metrike za VSAKO sliko posebej: tabela (število slik, 3) v vrstnem redu METRICS.

    method(maskirane slike, maske) vrne doslikane slike, vse kot tenzorji (B, C, H, W).
    """
    scores = []
    with ThreadPoolExecutor(6) as pool:
        for image, masked, mask in loader:
            result = composite(image, method(masked, mask).cpu(), mask)
            to_hwc = lambda t: t.permute(0, 2, 3, 1).numpy()
            scores += pool.map(calculate_metrics, to_hwc(result), to_hwc(image), mask[:, 0].numpy())
    return np.array(scores)


def network_method(model):
    """Mreža v obliki, ki jo pričakuje evaluate."""
    device = next(model.parameters()).device
    model.eval()                # BatchNorm naj uporabi povprečja iz učenja

    @torch.no_grad()
    def method(masked, mask):
        return model(masked.to(device), mask.to(device))[0]
    return method


def opencv_method(masked, mask):
    """Klasična doslikava v obliki, ki jo pričakuje evaluate."""
    out = [inpaint_opencv(x.permute(1, 2, 0).numpy(), m[0].numpy()) for x, m in zip(masked, mask)]
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2)


def mean_color_method(masked, mask):
    """Najpreprostejša primerjava: luknjo pobarvamo s povprečno barvo znanih pikslov."""
    mean = masked.sum((2, 3), keepdim=True) / mask.sum((2, 3), keepdim=True)
    return mean.expand_as(masked)
