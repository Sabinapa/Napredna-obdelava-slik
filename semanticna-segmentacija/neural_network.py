"""Manjša mreža U-Net za semantično segmentacijo besedila, njeno učenje in uporaba.

Arhitektura (v oklepaju število filtrov):

    Down(32) -> Down(64) -> Down(128) -> 2x Conv(256) -> Up(128) -> Up(64) -> Up(32) -> Conv 1x1 (1)

Down blok zmanjša sliko na polovico in poveča število kanalov: mreža vidi širšo okolico,
izgubi pa natančen položaj. Up blok sliko spet poveča. Natančen položaj robov dobi po
preskočni povezavi iz Down bloka z enakim številom filtrov.

Mreža vrne logite (brez sigmoide), ker BCEWithLogitsLoss sigmoido že vsebuje in je
tak izračun numerično stabilnejši. Verjetnosti dobimo s torch.sigmoid(izhod).
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from helper import calculate_iou

SNAPSHOT_EPOCHS = (100, 300, 500, 1000)     # po teh epohah posebej shranimo model


# --------------------------------------------------------------------------------------
# Arhitektura
# --------------------------------------------------------------------------------------
class Two_Conv2dBatchNorm2dReLU(nn.Module):
    """Dvakrat zapored: Conv2d 3x3 -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # padding=1 pri jedru 3x3 ohrani širino in višino slike.
        # bias=False: BatchNorm ima svoj odmik, zato bi bil odmik konvolucije odveč.
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class DownBlock(nn.Module):
    """2x Conv -> MaxPool. Vrne zmanjšano sliko in vrednosti PRED MaxPool (preskočna povezava)."""

    def __init__(self, in_channels, out_channels, pool_size=2):
        super().__init__()
        self.conv = Two_Conv2dBatchNorm2dReLU(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=pool_size, stride=pool_size)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class UpBlock(nn.Module):
    """ConvTranspose2d -> konkatenacija s preskočno povezavo -> 2x Conv."""

    def __init__(self, in_channels, out_channels, pool_size=2):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels,
                                     kernel_size=pool_size, stride=pool_size)
        # Po konkatenaciji je kanalov dvakrat več: polovica iz up, polovica iz Down bloka.
        self.conv = Two_Conv2dBatchNorm2dReLU(2 * out_channels, out_channels)

    def forward(self, x, skip):
        x = torch.cat([skip, self.up(x)], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Višina in širina vhoda morata biti večkratnika 8 (trikrat delimo z 2)."""

    def __init__(self, in_channels=3, out_channels=1, base_filters=32, pool_size=2):
        super().__init__()
        # Nastavitve shranimo skupaj z utežmi, da zna load_model zgraditi enako mrežo.
        self.config = dict(in_channels=in_channels, out_channels=out_channels,
                           base_filters=base_filters, pool_size=pool_size)
        f = base_filters
        self.down1 = DownBlock(in_channels, f, pool_size)       # 256 -> 128
        self.down2 = DownBlock(f, 2 * f, pool_size)             # 128 -> 64
        self.down3 = DownBlock(2 * f, 4 * f, pool_size)         # 64 -> 32
        self.bottleneck = Two_Conv2dBatchNorm2dReLU(4 * f, 8 * f)
        self.up3 = UpBlock(8 * f, 4 * f, pool_size)             # 32 -> 64
        self.up2 = UpBlock(4 * f, 2 * f, pool_size)             # 64 -> 128
        self.up1 = UpBlock(2 * f, f, pool_size)                 # 128 -> 256
        self.out = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x):
        x, skip1 = self.down1(x)
        x, skip2 = self.down2(x)
        x, skip3 = self.down3(x)
        x = self.bottleneck(x)
        x = self.up3(x, skip3)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)
        return self.out(x)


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
    """Shrani uteži in nastavitve mreže."""
    data = {'state_dict': model.state_dict(), 'config': model.config}
    _atomic_write(path, lambda p: torch.save(data, p))


def load_model(path, device='cpu'):
    """Zgradi mrežo iz shranjenih nastavitev, naloži uteži in jo preklopi v način eval."""
    # weights_only=True dovoli samo tenzorje in osnovne tipe, ne pa poljubne kode.
    data = torch.load(path, map_location=device, weights_only=True)
    model = UNet(**data['config'])
    model.load_state_dict(data['state_dict'])
    return model.to(device).eval()


def save_checkpoint(path, model, optimizer, scaler, history, best):
    """Vse, kar potrebujemo za nadaljevanje učenja tam, kjer se je ustavilo."""
    data = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(), 'epoch': len(history['train_loss']),
            'history': history, 'best': best}
    _atomic_write(path, lambda p: torch.save(data, p))


def load_checkpoint(path, model, optimizer, scaler):
    """Obnovi stanje mreže, optimizatorja in skaliranja. Vrne (zgodovina, najboljša val. izguba)."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(data['model'])
    optimizer.load_state_dict(data['optimizer'])
    scaler.load_state_dict(data['scaler'])
    return data['history'], data['best']


# --------------------------------------------------------------------------------------
# Učenje
# --------------------------------------------------------------------------------------
def _accuracy(outputs, targets):
    """Delež pravilnih pikslov. Logit > 0 je isto kot verjetnost sigmoid(logit) > 0,5."""
    return ((outputs > 0) == (targets > 0.5)).float().mean()


def make_scaler(device):
    """GradScaler za računanje v float16.

    Majhni gradienti bi se v float16 zaokrožili na 0, zato izgubo pred vzvratnim
    prehodom pomnoži z velikim številom, pred korakom optimizatorja pa gradiente deli nazaj.
    """
    return torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')


@torch.no_grad()
def validate(model, loader, loss_fn):
    """Povprečna izguba, natančnost in IoU na sliko. Uteži se pri tem ne spreminjajo."""
    device = next(model.parameters()).device
    # eval: BatchNorm uporabi med učenjem zbrana povprečja in ne statistike trenutnega paketa.
    model.eval()
    loss_sum, acc_sum, iou_sum, n = 0.0, 0.0, 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            out = model(x)
            loss = loss_fn(out, y)
        loss_sum += loss.item() * len(x)
        acc_sum += _accuracy(out, y).item() * len(x)
        iou_sum += sum(calculate_iou(o > 0, t) for o, t in zip(out, y))
        n += len(x)
    return loss_sum / n, acc_sum / n, iou_sum / n


def nn_train(model, train_loader, val_loader, epochs, optimizer, loss_fn, history,
             scaler=None, out_dir=None, best=float('inf')):
    """Paketno učenje z validacijo po vsaki epohi.

    epochs:  SKUPNO število epoh; učenje se nadaljuje od epohe len(history['train_loss']).
    history: slovar, v katerega dopisujemo vrednosti po epohah.
    out_dir: mapa za checkpoint.pt, model_best.pt, model_<epoha>.pt in history.json
             (None = ne shranjujemo).
    """
    device = next(model.parameters()).device
    use_amp = device.type == 'cuda'
    scaler = scaler or make_scaler(device)
    for key in ('train_loss', 'val_loss', 'train_acc', 'val_acc', 'val_iou'):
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
        acc_sum = torch.zeros((), device=device)
        n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            # Mešana natančnost: konvolucije v float16 (hitreje, manj pomnilnika), izguba v float32.
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Množimo z velikostjo paketa, da je končno povprečje res na sliko.
            loss_sum += loss.detach() * len(x)
            acc_sum += _accuracy(out.detach(), y) * len(x)
            n += len(x)

        val_loss, val_acc, val_iou = validate(model, val_loader, loss_fn)
        history['train_loss'].append(loss_sum.item() / n)
        history['train_acc'].append(acc_sum.item() / n)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_iou'].append(val_iou)

        done = epoch + 1
        is_best = val_loss < best
        if is_best:
            best = val_loss
        if out_dir is not None:
            if is_best:
                save_model(model, out_dir / 'model_best.pt')
            if done in SNAPSHOT_EPOCHS:
                save_model(model, out_dir / f'model_{done}.pt')
            _atomic_write(out_dir / 'history.json', lambda p: p.write_text(json.dumps(history)))
            # Checkpoint je zadnji: če se program ustavi prej, se epoha preprosto ponovi.
            save_checkpoint(out_dir / 'checkpoint.pt', model, optimizer, scaler, history, best)

        print(f"epoha {done:4d}/{epochs} | izguba {history['train_loss'][-1]:.4f} | "
              f"val izguba {val_loss:.4f} | nat. {history['train_acc'][-1]:.4f} | "
              f"val nat. {val_acc:.4f} | val IoU {val_iou:.4f} | {time.time() - t0:.1f} s"
              f"{' *' if is_best else ''}", flush=True)
    return history


# --------------------------------------------------------------------------------------
# Uporaba na poljubni fotografiji
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, image, max_side=None):
    """Verjetnost besedila za vsak piksel slike (H, W, 3) uint8. Vrne float32 (H, W).

    max_side: če je daljša stranica večja, sliko pred mrežo pomanjšamo (mreža pozna črke,
              visoke približno 14-110 pikslov), rezultat pa povečamo nazaj.
    """
    device = next(model.parameters()).device
    model.eval()
    h, w = image.shape[:2]
    img = image[:, :, :3]
    if max_side is not None and max(h, w) > max_side:
        f = max_side / max(h, w)
        img = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))),
                         interpolation=cv2.INTER_AREA)
    ph, pw = img.shape[:2]

    # Mreža sliko trikrat razpolovi, zato jo dopolnimo do večkratnika 8. Zrcaljenje
    # roba je boljše od ničel, ker ne ustvari umetnega črnega roba.
    img = cv2.copyMakeBorder(img, 0, -ph % 8, 0, -pw % 8, cv2.BORDER_REFLECT_101)
    x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    prob = torch.sigmoid(model(x.to(device)))[0, 0].cpu().numpy()

    prob = prob[:ph, :pw]                       # odstranimo dopolnjeni rob
    if (ph, pw) != (h, w):
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob
