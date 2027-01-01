"""Zmanjšana mreža U-Net z delno konvolucijo (partial convolution), njeno učenje in uporaba.

Zgled: G. Liu in sod., Image Inpainting for Irregular Holes Using Partial Convolutions.
Arhitektura (število filtrov, / 2 pomeni korak 2):

    Block(32) -> Block(64) / 2 -> Block(128) / 2 -> Block(128) / 2
    -> UpSample + povezava -> Block(64) -> UpSample + povezava -> Block(32)
    -> UpSample + povezava -> PartialConv2d(3) -> sigmoida

Skozi mrežo poleg slike potuje tudi maska. Delna konvolucija računa samo z znanimi
piksli, luknja v maski pa se z vsako plastjo zoži.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SNAPSHOT_EPOCHS = (50, 100, 300, 500, 1000)     # po teh epohah posebej shranimo model


# --------------------------------------------------------------------------------------
# Arhitektura
# --------------------------------------------------------------------------------------
class PartialConv2d(nn.Module):
    """Konvolucija 3x3, ki upošteva samo veljavne piksle (maska = 1)."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # padding=1 pri jedru 3x3 in koraku 1 ohrani širino in višino.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        # Jedro iz samih enic se ne uči, zato je buffer in ne parameter.
        self.register_buffer('conv_all_ones', torch.ones(1, 1, 3, 3), persistent=False)

    def forward(self, x, mask):
        # 1. Na x apliciramo masko in nato klasično konvolucijo.
        x = self.conv(x * mask)

        # 2. Konvolucija maske z enicami prešteje veljavne vrednosti pod jedrom (0 do 9).
        #    Maska ni učljiva, zato gradienta ne potrebujemo.
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            mask_sum = F.conv2d(mask, self.conv_all_ones, stride=self.conv.stride, padding=1)
            # 3. Nova maska: dovolj je en veljaven piksel pod jedrom. Luknja se zato zoži.
            mask_new = (mask_sum > 0).float()
            # 4. Normalizacija: če je veljavnih le k od 9 vrednosti, rezultat pomnožimo z 9/k.
            scale = self.conv_all_ones.numel() / (mask_sum + 1e-8) * mask_new

        return x * scale, mask_new


class PartialBlock(nn.Module):
    """PartialConv2d -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = PartialConv2d(in_channels, out_channels, stride)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, mask):
        x, mask = self.conv(x, mask)
        return F.relu(self.bn(x)), mask


def up_and_concat(x, mask, skip, skip_mask):
    """UpSample (x2) in konkatenacija s preskočno povezavo. Maski združimo v eno.

    Združena maska je 1, kjer je veljavna vsaj ena od obeh (maksimum). Maska iz globine
    je luknjo že zapolnila; če bi zahtevali, da sta veljavni obe, bi se luknja vrnila.
    """
    x = F.interpolate(x, scale_factor=2, mode='nearest')
    mask = F.interpolate(mask, scale_factor=2, mode='nearest')
    return torch.cat([x, skip], dim=1), torch.maximum(mask, skip_mask)


class PartialUNet(nn.Module):
    """Višina in širina vhoda morata biti večkratnika 8 (trikrat uporabimo korak 2)."""

    def __init__(self):
        super().__init__()
        # Enkoder                                       izhod pri vhodu 256 x 256
        self.enc1 = PartialBlock(3, 32, stride=1)     # 32 x 256 x 256
        self.enc2 = PartialBlock(32, 64, stride=2)    # 64 x 128 x 128
        self.enc3 = PartialBlock(64, 128, stride=2)   # 128 x 64 x 64
        self.enc4 = PartialBlock(128, 128, stride=2)  # 128 x 32 x 32
        # Dekoder: število vhodnih kanalov je vsota obeh konkateniranih delov.
        self.dec3 = PartialBlock(128 + 128, 64)       # 64 x 64 x 64
        self.dec2 = PartialBlock(64 + 64, 32)         # 32 x 128 x 128
        self.out = PartialConv2d(32 + 32, 3)          # 3 x 256 x 256

    def forward(self, x, mask):
        x1, m1 = self.enc1(x, mask)
        x2, m2 = self.enc2(x1, m1)
        x3, m3 = self.enc3(x2, m2)
        x, m = self.enc4(x3, m3)

        x, m = self.dec3(*up_and_concat(x, m, x3, m3))
        x, m = self.dec2(*up_and_concat(x, m, x2, m2))
        x, m = self.out(*up_and_concat(x, m, x1, m1))
        # Sigmoida omeji barve na območje med 0 in 1.
        return torch.sigmoid(x), m


# --------------------------------------------------------------------------------------
# Shranjevanje in nalaganje
# --------------------------------------------------------------------------------------
def _atomic_write(path, write):
    """write(začasna pot), nato preimenovanje: ob prekinitvi ostane stara, cela datoteka."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    write(tmp)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows ne dovoli zamenjave, dokler datoteko bere drug program (npr. zvezek).
            if attempt == 19:
                raise
            time.sleep(0.25)


def save_model(model, path):
    _atomic_write(path, lambda p: torch.save(model.state_dict(), p))


def load_model(path, device='cpu'):
    """Zgradi mrežo, naloži uteži in jo preklopi v način eval."""
    model = PartialUNet()
    # weights_only=True dovoli samo tenzorje in osnovne tipe, ne pa poljubne kode.
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def save_checkpoint(path, model, optimizer, history, best):
    """Vse, kar potrebujemo za nadaljevanje učenja tam, kjer se je ustavilo."""
    data = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'history': history, 'best': best}
    _atomic_write(path, lambda p: torch.save(data, p))


def load_checkpoint(path, model, optimizer):
    """Obnovi stanje mreže in optimizatorja. Vrne (zgodovina, najboljša val. izguba)."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(data['model'])
    optimizer.load_state_dict(data['optimizer'])
    return data['history'], data['best']


# --------------------------------------------------------------------------------------
# Učenje
# --------------------------------------------------------------------------------------
def loss_fn(predicted, image, mask):
    """L1 samo v luknjah (funkcija iz navodil).

    Števec sešteje napake vseh treh barvnih kanalov, imenovalec pa šteje piksle. Vrednost
    je zato trikrat večja od povprečne napake na kanal, na učenje pa to ne vpliva bistveno.
    """
    hole = 1 - mask
    return ((predicted - image).abs() * hole).sum() / (hole.sum() + 1e-8)


def hole_psnr(predicted, image, mask):
    """Natančnost med učenjem: povprečni PSNR (dB) v luknjah po slikah paketa."""
    hole = 1 - mask
    mse = ((predicted - image) ** 2 * hole).sum((1, 2, 3)) / (3 * hole.sum((1, 2, 3)) + 1e-8)
    return (-10 * torch.log10(mse.clamp(min=1e-10))).mean()


def _forward(model, image, masked, mask):
    """Napoved in izguba. Konvolucije tečejo v bfloat16 (hitreje), izguba v float32."""
    device = image.device.type
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        predicted, _ = model(masked, mask)
    predicted = predicted.float()
    return predicted, loss_fn(predicted, image, mask)


@torch.no_grad()
def validate(model, loader):
    """Povprečna izguba in PSNR na validacijski množici. Uteži se pri tem ne spreminjajo."""
    device = next(model.parameters()).device
    # eval: BatchNorm uporabi med učenjem zbrana povprečja in ne statistike trenutnega paketa.
    model.eval()
    loss_sum, psnr_sum, n = 0.0, 0.0, 0
    for batch in loader:
        image, masked, mask = (t.to(device, non_blocking=True) for t in batch)
        predicted, loss = _forward(model, image, masked, mask)
        loss_sum += loss.item() * len(image)
        psnr_sum += hole_psnr(predicted, image, mask).item() * len(image)
        n += len(image)
    return loss_sum / n, psnr_sum / n


def nn_train(model, train_loader, epochs, optimizer, history, val_loader=None,
             out_dir=None, best=float('inf')):
    """Paketno učenje, po vsaki epohi sledi validacija.

    epochs:  SKUPNO število epoh; učenje se nadaljuje od epohe len(history['train_loss']).
    history: slovar, v katerega dopisujemo vrednosti po epohah.
    out_dir: mapa za checkpoint.pt, model_best.pt, model_<epoha>.pt in history.json
             (None = ne shranjujemo).
    """
    device = next(model.parameters()).device
    for key in ('train_loss', 'train_psnr', 'val_loss', 'val_psnr'):
        history.setdefault(key, [])
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    # Vhodi so vedno enako veliki, zato naj cuDNN poišče najhitrejši algoritem za konvolucije.
    torch.backends.cudnn.benchmark = True

    for epoch in range(len(history['train_loss']), epochs):
        t0 = time.time()
        # Vsaka epoha dobi svoje indekse in s tem nove umetne slike.
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        # Vsote ostanejo na grafični kartici: .item() po vsakem paketu bi jo ustavljal.
        loss_sum = torch.zeros((), device=device)
        psnr_sum = torch.zeros((), device=device)
        n = 0
        for batch in train_loader:
            image, masked, mask = (t.to(device, non_blocking=True) for t in batch)

            optimizer.zero_grad(set_to_none=True)
            predicted, loss = _forward(model, image, masked, mask)
            loss.backward()
            optimizer.step()

            # Množimo z velikostjo paketa, da je končno povprečje res na sliko.
            loss_sum += loss.detach() * len(image)
            psnr_sum += hole_psnr(predicted.detach(), image, mask) * len(image)
            n += len(image)
        history['train_loss'].append(loss_sum.item() / n)
        history['train_psnr'].append(psnr_sum.item() / n)
        line = f"izguba {history['train_loss'][-1]:.4f} | PSNR {history['train_psnr'][-1]:.2f} dB"

        # Brez validacijske množice za izbiro najboljšega modela uporabimo učno izgubo.
        score = history['train_loss'][-1]
        if val_loader is not None:
            score, val_psnr = validate(model, val_loader)
            history['val_loss'].append(score)
            history['val_psnr'].append(val_psnr)
            line += f" | val izguba {score:.4f} | val PSNR {val_psnr:.2f} dB"

        done = epoch + 1
        is_best = score < best
        best = min(best, score)
        if out_dir is not None:
            if is_best:
                save_model(model, out_dir / 'model_best.pt')
            if done in SNAPSHOT_EPOCHS:
                save_model(model, out_dir / f'model_{done}.pt')
            _atomic_write(out_dir / 'history.json', lambda p: p.write_text(json.dumps(history)))
            # Checkpoint je zadnji: če se program ustavi prej, se epoha preprosto ponovi.
            save_checkpoint(out_dir / 'checkpoint.pt', model, optimizer, history, best)

        print(f"epoha {done:4d}/{epochs} | {line} | {time.time() - t0:.1f} s"
              f"{' *' if is_best else ''}", flush=True)
    return history


# --------------------------------------------------------------------------------------
# Uporaba na poljubni fotografiji
# --------------------------------------------------------------------------------------
@torch.no_grad()
def inpaint(model, image, mask):
    """Doslika fotografijo poljubne velikosti.

    image: (H, W, 3) uint8, mask: (H, W) z vrednostmi 1 = znano, 0 = luknja.
    Vrne (surov izhod mreže, končna slika), obe (H, W, 3) float32 med 0 in 1.
    Končna slika ima znane piksle iz izvirnika, iz mreže so samo luknje.
    """
    device = next(model.parameters()).device
    model.eval()
    h, w = mask.shape
    m = mask.astype(np.float32)
    known = image.astype(np.float32) / 255.0 * m[:, :, np.newaxis]

    x = torch.from_numpy(known).permute(2, 0, 1).unsqueeze(0)
    mt = torch.from_numpy(m)[None, None]
    # Mreža sliko trikrat razpolovi, zato jo dopolnimo do večkratnika 8. Dodani rob ima
    # masko 0, torej ga delna konvolucija ne upošteva.
    pad = (0, -w % 8, 0, -h % 8)
    out, _ = model(F.pad(x, pad).to(device), F.pad(mt, pad).to(device))
    out = out[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
    return out, known + out * (1 - m[:, :, np.newaxis])
