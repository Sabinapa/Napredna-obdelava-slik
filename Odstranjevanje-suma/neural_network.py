"""Nevronska mreža za odstranjevanje šuma, zgledovana po filtriranju z ohranjanjem robov.

Arhitektura (EPSFilterNet = Edge Preserving Smoothing Filter Network):

  Prva veja (filtriranje):
    sliko razrežemo na kanale R, G, B; vsak kanal ločeno filtriramo z 8
    naučljivimi konvolucijskimi filtri 11x11 z linearno prenosno funkcijo
    (brez aktivacije). Isti nabor 8 filtrov uporabimo za vse tri kanale.
    Padding = 5 (polovica jedra) ohrani velikost slike.

  Druga veja (izbira filtra za vsak piksel):
    3 ResNet bloki (32 kanalov, 3x3, BatchNorm, ReLU, residual povezava),
    nato konvolucija 1x1, ki 32 kanalov pretvori v 8 razredov, in softmax
    preko teh 8 kanalov -> za vsak piksel dobimo 8 uteži, ki se seštejejo v 1.

  Združitev:
    za vsak barvni kanal pomnožimo 8 filtriranih slik z 8 utežmi in seštejemo
    preko kanalov -> 1 kanal. Tri kanale konkateniramo nazaj v RGB sliko.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from generate_image import generate_image

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


# --------------------------------------------------------------------------------------
# Arhitektura
# --------------------------------------------------------------------------------------
class ResNetBlock(nn.Module):
    """Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> (+ vhod) -> ReLU.

    Če se število vhodnih in izhodnih kanalov razlikuje (prvi blok: 3 -> 32),
    residual povezavo prilagodimo s konvolucijo 1x1, sicer je to identiteta.
    """

    def __init__(self, in_channels, out_channels, use_dropout=False, p=0.1):
        super().__init__()
        norm = (lambda c: nn.Dropout2d(p)) if use_dropout else (lambda c: nn.BatchNorm2d(c))
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding='same')
        self.norm1 = norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same')
        self.norm2 = norm(out_channels)
        self.relu = nn.ReLU()
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.relu(y + self.skip(x))


class EPSFilterNet(nn.Module):
    def __init__(self, n_filts=8, resnet_filters=(32, 32, 32), kernel_size=11,
                 use_dropout=False, padding_mode='reflect'):
        super().__init__()
        self.n_filts = n_filts
        # --- prva veja: 8 linearnih filtrov 11x11, en vhodni kanal (en barvni kanal naenkrat)
        # padding = kernel_size // 2 ohrani velikost; 'reflect' prepreči temne robove,
        # ki bi jih povzročil padding z ničlami.
        self.filter_0 = nn.Conv2d(1, n_filts, kernel_size=kernel_size,
                                  padding=kernel_size // 2, padding_mode=padding_mode, bias=False)
        # Inicializacija: vsi filtri približno povprečni filter + malo šuma, da se razlikujejo.
        with torch.no_grad():
            self.filter_0.weight.normal_(1.0 / kernel_size ** 2, 0.01)

        # --- druga veja: ResNet bloki -> 1x1 conv v n_filts razredov -> softmax
        blocks = []
        in_ch = 3
        for ch in resnet_filters:
            blocks.append(ResNetBlock(in_ch, ch, use_dropout=use_dropout))
            in_ch = ch
        self.resnet = nn.Sequential(*blocks)
        self.classifier = nn.Conv2d(in_ch, n_filts, kernel_size=1)
        self.softmax = nn.Softmax(dim=1)

    def filter_branch(self, x):
        """(B, 3, H, W) -> (B, 3, n_filts, H, W): vsak kanal ločeno skozi iste filtre."""
        b, c, h, w = x.shape
        y = self.filter_0(x.reshape(b * c, 1, h, w))        # (B*3, 8, H, W)
        return y.reshape(b, c, self.n_filts, h, w)

    def weight_branch(self, x):
        """(B, 3, H, W) -> (B, n_filts, H, W): verjetnost (utež) vsakega filtra za vsak piksel."""
        return self.softmax(self.classifier(self.resnet(x)))

    def forward(self, x):
        filtered = self.filter_branch(x)                    # (B, 3, 8, H, W)
        weights = self.weight_branch(x)                     # (B, 8, H, W)
        # Za vsak barvni kanal: pomnoži z utežmi in seštej preko 8 filtrov.
        out = (filtered * weights.unsqueeze(1)).sum(dim=2)  # (B, 3, H, W)
        return out, weights


# --------------------------------------------------------------------------------------
# Metrike
# --------------------------------------------------------------------------------------
def snr(clean, test):
    """SNR [dB] = 10 log10( sum(clean^2) / sum((clean - test)^2) )."""
    clean = np.asarray(clean, dtype=np.float64)
    err = np.sum((clean - np.asarray(test, dtype=np.float64)) ** 2)
    return float(10 * np.log10(np.sum(clean ** 2) / max(err, 1e-12)))


def psnr(clean, test, peak=1.0):
    """PSNR [dB] = 10 log10( peak^2 / MSE ), peak = 1 za slike v [0, 1]."""
    mse = np.mean((np.asarray(clean, dtype=np.float64) - np.asarray(test, dtype=np.float64)) ** 2)
    return float(10 * np.log10(peak ** 2 / max(mse, 1e-12)))


# --------------------------------------------------------------------------------------
# Podatki
# --------------------------------------------------------------------------------------
def to_tensor(imgs):
    """Seznam/tabela slik (H, W, 3) -> tenzor (B, 3, H, W)."""
    arr = np.stack(imgs) if isinstance(imgs, (list, tuple)) else np.asarray(imgs)
    if arr.ndim == 3:
        arr = arr[np.newaxis]
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).float()


def to_image(t):
    """Tenzor (3, H, W) ali (1, 3, H, W) -> numpy (H, W, 3), omejen na [0, 1]."""
    if t.ndim == 4:
        t = t[0]
    return np.clip(t.detach().cpu().numpy().transpose(1, 2, 0), 0, 1)


def make_batch(batch_size, img_size, noise_fn, rng=None):
    """Ustvari par (zašumljene, čiste) slike. Vsaka slika ima 5 likov vsake vrste
    in svoj naključen sigma šuma iz [0.1, 0.3]."""
    h, w = img_size
    clean = [generate_image(h, w, 5, 5, 5, 5, rng=rng) for _ in range(batch_size)]
    noisy = [noise_fn(c, rng=rng) for c in clean]
    return to_tensor(noisy), to_tensor(clean)


# --------------------------------------------------------------------------------------
# Učenje, testiranje, evalvacija
# --------------------------------------------------------------------------------------
def nn_train(model, optimizer, loss_fn, n_samples, img_size, noise_fn, batch_size=16,
             scheduler=None, val_every=50, val_size=32, seed=0, verbose=True):
    """Učenje na sproti generiranih slikah (vsak vzorec je nova slika -> ni prekomernega prileganja).

    n_samples: skupno število učnih vzorcev (slik); korakov je n_samples // batch_size.
    Vrne zgodovino: izguba po korakih in PSNR na fiksni validacijski množici.
    """
    model.to(device)
    rng = np.random.default_rng(seed)
    val_x, val_y = make_batch(val_size, img_size, noise_fn, rng=np.random.default_rng(12345))
    val_x, val_y = val_x.to(device), val_y.to(device)

    n_steps = max(1, n_samples // batch_size)
    hist = {'step': [], 'loss': [], 'val_step': [], 'val_psnr': [], 'val_loss': []}
    t0 = time.time()
    for step in range(1, n_steps + 1):
        model.train()
        x, y = make_batch(batch_size, img_size, noise_fn, rng=rng)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out, _ = model(x)
        loss = loss_fn(out, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        hist['step'].append(step)
        hist['loss'].append(loss.item())

        if step % val_every == 0 or step == n_steps:
            model.eval()
            with torch.no_grad():
                vout, _ = model(val_x)
                vout = vout.clamp(0, 1)
                mse = F.mse_loss(vout, val_y, reduction='none').mean(dim=(1, 2, 3))
                vpsnr = (10 * torch.log10(1.0 / mse)).mean().item()
                vloss = loss_fn(vout, val_y).item()
            hist['val_step'].append(step)
            hist['val_psnr'].append(vpsnr)
            hist['val_loss'].append(vloss)
            if verbose and (step % (val_every * 10) == 0 or step == n_steps):
                print(f"korak {step:6d}/{n_steps} | vzorcev {step * batch_size:7d} | "
                      f"izguba {loss.item():.5f} | val PSNR {vpsnr:.2f} dB | {time.time() - t0:.0f} s")
    hist['time_s'] = time.time() - t0
    return hist


@torch.no_grad()
def denoise(model, img):
    """Filtrira eno sliko (H, W, 3) v [0, 1]. Vrne (filtrirana slika, uteži (8, H, W))."""
    model.eval()
    x = to_tensor(img).to(device)
    out, w = model(x)
    return to_image(out), w[0].cpu().numpy()


def nn_test(model, img_size, noise_fn, rng=None):
    """Ena testna slika: vrne čisto, zašumljeno, filtrirano sliko ter SNR/PSNR obeh."""
    h, w = img_size
    img = generate_image(h, w, 5, 5, 5, 5, rng=rng)
    img_noise = noise_fn(img, rng=rng)
    img_filt, _ = denoise(model, img_noise)
    return (img, img_noise, img_filt,
            snr(img, img_filt), psnr(img, img_filt),
            snr(img, img_noise), psnr(img, img_noise))


@torch.no_grad()
def nn_eval(model, img_size, n_images, noise_fn, batch_size=25, seed=2024):
    """Ovrednotenje na n_images novih generiranih slikah (ki jih mreža ni videla).

    Vrne slovar z metrikami za vsako sliko: SNR/PSNR zašumljene in filtrirane slike.
    """
    model.eval()
    model.to(device)
    rng = np.random.default_rng(seed)
    res = {'snr_noise': [], 'psnr_noise': [], 'snr_filt': [], 'psnr_filt': []}
    done = 0
    while done < n_images:
        bs = min(batch_size, n_images - done)
        x, y = make_batch(bs, img_size, noise_fn, rng=rng)
        out, _ = model(x.to(device))
        out = out.clamp(0, 1).cpu().numpy()
        x, y = x.numpy(), y.numpy()
        for i in range(bs):
            res['snr_noise'].append(snr(y[i], x[i]))
            res['psnr_noise'].append(psnr(y[i], x[i]))
            res['snr_filt'].append(snr(y[i], out[i]))
            res['psnr_filt'].append(psnr(y[i], out[i]))
        done += bs
    return {k: np.array(v) for k, v in res.items()}


# --------------------------------------------------------------------------------------
# Shranjevanje
# --------------------------------------------------------------------------------------
def save_model(model, path, history=None, config=None):
    """Shrani uteži modela skupaj z zgodovino učenja in konfiguracijo."""
    torch.save({'state_dict': model.state_dict(), 'history': history, 'config': config}, path)


def load_model(path, **kwargs):
    """Naloži model, shranjen s save_model. Arhitekturo zgradi iz shranjene konfiguracije.

    Vrne (model v načinu eval na napravi `device`, zgodovina učenja).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ckpt.get('config') or {})
    cfg = {k: v for k, v in cfg.items() if k in ('n_filts', 'resnet_filters', 'kernel_size', 'use_dropout', 'padding_mode')}
    cfg.update(kwargs)
    model = EPSFilterNet(**cfg)
    model.load_state_dict(ckpt['state_dict'])
    model.to(device).eval()
    return model, ckpt.get('history')
