"""Učenje mreže U-Net (dolgotrajni del naloge), ločeno od zvezka.

Uporaba (iz mape naloge):
    python train.py                     # 1000 epoh
    python train.py --epochs 500 --workers 6 --out models

Učenje lahko kadarkoli prekinemo (Ctrl+C). Ob ponovnem zagonu z istim ukazom se
nadaljuje iz datoteke <out>/checkpoint.pt.
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

from dataset import N_TRAIN_PHOTOS, data_generator, load_dataset, worker_init
from neural_network import UNet, load_checkpoint, make_scaler, nn_train

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'datasets' / 'DIV2K'

IMG_SIZE = 256
BATCH_SIZE = 32
LR = 1e-4
N_TRAIN = 1024          # učnih slik na epoho
N_VAL = 256             # validacijskih slik na epoho (vedno iste)
P_EMPTY = 0.05          # delež učnih slik brez besedila
TRAIN_SEED = 0
VAL_SEED = 1


class EpochSampler(Sampler):
    """Epoha e dobi indekse e*n ... e*n + n - 1, torej vsakič nove umetne slike.

    Ker je slika določena z indeksom, se po prekinitvi zaporedje nadaljuje, kot da
    prekinitve ne bi bilo. Mešanje ni potrebno, saj so slike med seboj neodvisne.
    """

    def __init__(self, n):
        self.n = n
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        return iter(range(self.epoch * self.n, (self.epoch + 1) * self.n))

    def __len__(self):
        return self.n


def make_loaders(workers):
    train_imgs = load_dataset(DATA_DIR / 'train', 0, N_TRAIN_PHOTOS)
    val_imgs = load_dataset(DATA_DIR / 'val')

    train_set = data_generator(train_imgs, IMG_SIZE, N_TRAIN, seed=TRAIN_SEED, p_empty=P_EMPTY)
    # persistent_workers: zagon procesov je na sistemu Windows počasen, zato ostanejo
    # živi med epohami.
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, sampler=EpochSampler(N_TRAIN),
                              num_workers=workers, persistent_workers=workers > 0,
                              worker_init_fn=worker_init, pin_memory=True)

    # Validacijske slike so vedno iste, zato jih ustvarimo enkrat in hranimo v pomnilniku (~270 MB).
    val_set = data_generator(val_imgs, IMG_SIZE, N_VAL, seed=VAL_SEED)
    val_loader = DataLoader([val_set[i] for i in range(N_VAL)], batch_size=BATCH_SIZE)
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Učenje mreže U-Net za segmentacijo besedila")
    parser.add_argument('--epochs', type=int, default=1000, help="skupno število epoh")
    parser.add_argument('--workers', type=int, default=4, help="procesi za pripravo slik")
    parser.add_argument('--out', default=str(ROOT / 'models'), help="izhodna mapa")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)        # enaka začetna inicializacija uteži ob vsakem zagonu
    model = UNet(3, 1, 32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scaler = make_scaler(device)
    history, best = {}, float('inf')

    checkpoint = Path(args.out) / 'checkpoint.pt'
    if checkpoint.exists():
        history, best = load_checkpoint(checkpoint, model, optimizer, scaler)
        print(f"Nadaljujem po epohi {len(history['train_loss'])} iz {checkpoint}", flush=True)

    print("Pripravljam podatke ...", flush=True)
    train_loader, val_loader = make_loaders(args.workers)
    print(f"Naprava: {device}, učnih fotografij: {len(train_loader.dataset.imgs)}", flush=True)
    nn_train(model, train_loader, val_loader, args.epochs, optimizer, nn.BCEWithLogitsLoss(),
             history, scaler=scaler, out_dir=args.out, best=best)


# Windows delovne procese zažene znova iz te datoteke (spawn); brez tega pogoja bi vsak
# od njih začel svoje učenje.
if __name__ == '__main__':
    main()
