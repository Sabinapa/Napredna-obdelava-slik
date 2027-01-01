"""Dodatne razlagalne slike za Word dokumente (niso v poročilu)."""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IMG = HERE / 'slike'


def _grid(ax, a, title, fmt='{:.0f}', cmap='gray', vmin=0, vmax=1):
    """Tabela števil, pobarvana po vrednosti."""
    a = np.asarray(a, float)
    ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
    for (r, c), v in np.ndenumerate(a):
        dark = (v - vmin) / (vmax - vmin) < 0.5
        ax.text(c, r, fmt.format(v).replace('.', ','), ha='center', va='center', fontsize=15, color='white' if dark else 'black')
    ax.set_xticks(np.arange(-.5, a.shape[1]), []); ax.set_yticks(np.arange(-.5, a.shape[0]), [])
    ax.grid(color='tab:gray', lw=1); ax.tick_params(length=0)
    ax.set_title(title, fontsize=13)


def delna_konvolucija():
    """Račun delne konvolucije za eno okence 3 x 3."""
    x = np.array([[.6, .6, 0], [.6, .6, 0], [.6, 0, 0]])
    m = (x > 0).astype(float)
    _, ax = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={'width_ratios': [1, 1, 1.5]})
    _grid(ax[0], x, 'vrednosti pod okencem\n(črno = luknja)', '{:.1f}')
    _grid(ax[1], m, 'maska pod okencem\n(veljavnih je s = 5)')
    ax[2].axis('off')
    ax[2].text(0, .5, 'vse uteži so 1/9 (povprečje)\n\nnavadna:  5 · 0,6 / 9 = 0,33   ✗\n\n'
                      'popravek:  9 / s = 9 / 5 = 1,8\n\ndelna:  0,33 · 1,8 = 0,60   ✓\n\nnova maska: s > 0, torej 1', fontsize=14, va='center')
    plt.tight_layout(); plt.savefig(IMG / 'dodatna_delna_konvolucija.png', dpi=130, bbox_inches='tight'); plt.close()


def upsample():
    a = np.array([[.2, .9], [.6, .4]])
    _, ax = plt.subplots(1, 2, figsize=(7, 3.7))
    _grid(ax[0], a, 'pred: 2 × 2', '{:.1f}')
    _grid(ax[1], a.repeat(2, 0).repeat(2, 1), 'po UpSample: 4 × 4', '{:.1f}')
    plt.tight_layout(); plt.savefig(IMG / 'dodatna_upsample.png', dpi=130, bbox_inches='tight'); plt.close()


def zdruzena_maska():
    """Zakaj v dekoderju vzamemo maksimum obeh mask."""
    a = np.ones((5, 7)); b = a.copy(); b[:, 2:5] = 0
    _, ax = plt.subplots(1, 4, figsize=(15, 3.2))
    _grid(ax[0], a, 'maska iz globine\n(luknja je že zaprta)'); _grid(ax[1], b, 'maska preskočne povezave\n(luknja je še odprta)')
    _grid(ax[2], np.maximum(a, b), 'maksimum (uporabljeno)\nluknja ostane zaprta'); _grid(ax[3], np.minimum(a, b), 'če bi zahtevali obe\nluknja se vrne')
    plt.tight_layout(); plt.savefig(IMG / 'dodatna_zdruzena_maska.png', dpi=130, bbox_inches='tight'); plt.close()


def psnr():
    """Zveza med povprečno napako in PSNR."""
    e = np.linspace(.005, .3, 300)
    _, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(e, -20 * np.log10(e))
    for v in (.1, .05, .02):
        ax.plot(v, -20 * np.log10(v), 'o', color='tab:red')
        ax.annotate(f'napaka {v:.2f} → {-20 * np.log10(v):.0f} dB'.replace('.', ','), (v, -20 * np.log10(v)), (v + .01, -20 * np.log10(v) + 1.5), fontsize=11)
    ax.set_xlabel('tipična napaka barve (koren MSE)'); ax.set_ylabel('PSNR [dB]'); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(IMG / 'dodatna_psnr.png', dpi=130, bbox_inches='tight'); plt.close()


def vse():
    IMG.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE.parent / 'navodila' / 'img.png', IMG / 'arhitektura.png')
    delna_konvolucija(); upsample(); zdruzena_maska(); psnr()


if __name__ == '__main__':
    vse()
