"""Učenje modelov (dolgotrajni del naloge), ločeno od zvezka.

Uporaba (iz mape naloge):
    python train.py experiments   # kratki poskusi: lr, funkcija izgube, Adam/AdamW, BN/Dropout
    python train.py final         # polno učenje modelov za aditivni in multiplikativni šum

Rezultati se shranijo v mapo models/:
    experiments.json, model_noise_add.pt, model_noise_mul.pt
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

from generate_noise import noise_add, noise_mul
from neural_network import EPSFilterNet, nn_train, save_model

MODEL_DIR = Path(__file__).resolve().parent / 'models'
IMG_SIZE = (256, 256)
BATCH = 16

# Vhodi so vedno enake velikosti, zato naj cuDNN izbere najhitrejši algoritem za konvolucije.
torch.backends.cudnn.benchmark = True


class RMSELoss(nn.Module):
    """Koren srednje kvadratne napake (RMSE)."""

    def forward(self, a, b):
        # Majhna konstanta prepreči neskončen gradient korena pri napaki 0.
        return torch.sqrt(nn.functional.mse_loss(a, b) + 1e-12)


LOSSES = {'MSE': nn.MSELoss, 'MAE': nn.L1Loss, 'RMSE': RMSELoss}
OPTIMS = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW}

EXPERIMENTS = [
    dict(name='Adam, lr=1e-3, MSE, BN', optim='Adam', lr=1e-3, loss='MSE', dropout=False),
    dict(name='Adam, lr=3e-4, MSE, BN', optim='Adam', lr=3e-4, loss='MSE', dropout=False),
    dict(name='Adam, lr=3e-3, MSE, BN', optim='Adam', lr=3e-3, loss='MSE', dropout=False),
    dict(name='Adam, lr=1e-3, MAE, BN', optim='Adam', lr=1e-3, loss='MAE', dropout=False),
    dict(name='AdamW, lr=1e-3, MSE, BN', optim='AdamW', lr=1e-3, loss='MSE', dropout=False),
    dict(name='Adam, lr=1e-3, MSE, Dropout', optim='Adam', lr=1e-3, loss='MSE', dropout=True),
    dict(name='Adam, lr=1e-3, RMSE, BN', optim='Adam', lr=1e-3, loss='RMSE', dropout=False),
]


def run_experiments(n_samples=16_000, only=None):
    """Vsako nastavitev iz EXPERIMENTS učimo na 16 000 vzorcih (1000 korakov) z aditivnim šumom.

    `only`: seznam imen nastavitev, ki jih (ponovno) izvedemo; ostali rezultati v
    experiments.json ostanejo nespremenjeni.
    """
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / 'experiments.json'
    done = {}
    if only is not None and path.exists():
        done = {r['name']: r for r in json.loads(path.read_text())}
    for e in EXPERIMENTS:
        if only is not None and e['name'] not in only:
            continue
        print('===', e['name'])
        torch.manual_seed(0)  # enaka začetna inicializacija za pošteno primerjavo
        model = EPSFilterNet(use_dropout=e['dropout'])
        opt = OPTIMS[e['optim']](model.parameters(), lr=e['lr'])
        hist = nn_train(model, opt, LOSSES[e['loss']](), n_samples, IMG_SIZE, noise_add,
                        batch_size=BATCH, val_every=50, seed=0)
        done[e['name']] = {**e, 'history': hist}
        # Sproti shranjujemo (v vrstnem redu EXPERIMENTS), da se rezultati ohranijo tudi ob prekinitvi.
        results = [done[x['name']] for x in EXPERIMENTS if x['name'] in done]
        path.write_text(json.dumps(results))


def run_final(n_samples=100_000, optim='Adam', lr=1e-3, loss='MSE', noises=('noise_add', 'noise_mul')):
    """Končna modela za izbrane tipe šuma (privzeto oba), vsak na `n_samples` vzorcih."""
    MODEL_DIR.mkdir(exist_ok=True)
    noise_fns = {'noise_add': noise_add, 'noise_mul': noise_mul}
    for noise_fn in (noise_fns[n] for n in noises):
        print('=== Končno učenje:', noise_fn.__name__)
        torch.manual_seed(0)
        model = EPSFilterNet(n_filts=8, resnet_filters=[32, 32, 32])
        opt = OPTIMS[optim](model.parameters(), lr=lr)
        n_steps = n_samples // BATCH
        # Kosinusno zmanjševanje stopnje učenja proti koncu umiri končne uteži.
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)
        hist = nn_train(model, opt, LOSSES[loss](), n_samples, IMG_SIZE, noise_fn,
                        batch_size=BATCH, scheduler=sched, val_every=100, seed=1)
        cfg = dict(n_filts=8, resnet_filters=[32, 32, 32], kernel_size=11, use_dropout=False,
                   padding_mode='reflect', optim=optim, lr=lr, loss=loss, batch_size=BATCH,
                   n_samples=n_samples, scheduler='cosine', noise=noise_fn.__name__)
        save_model(model, MODEL_DIR / f'model_{noise_fn.__name__}.pt', hist, cfg)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'final'
    if what == 'experiments':
        # Neobvezni dodatni argumenti: imena nastavitev, npr. "Adam, lr=1e-3, RMSE, BN"
        run_experiments(only=sys.argv[2:] or None)
    elif what == 'final':
        # Neobvezen drugi argument: JSON s parametri, npr. '{"lr": 3e-3}'
        run_final(**(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}))
    else:
        sys.exit(f'Neznan ukaz: {what} (možnosti: experiments, final)')
