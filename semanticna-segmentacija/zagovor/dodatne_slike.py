"""Dodatne razlagalne slike za Word dokumente (niso del poročila)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from docx_orodja import IMG, ROOT


def _grid(ax, a, title, cmap='gray', vmin=0, vmax=1, text=None):
    ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(-.5, a.shape[1], 1)); ax.set_yticks(np.arange(-.5, a.shape[0], 1))
    ax.grid(color='gray', lw=1); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(length=0)
    ax.set_title(title, fontsize=11)
    if text is not None:
        for (y, x), v in np.ndenumerate(text):
            ax.text(x, y, v, ha='center', va='center', fontsize=12)


def _save(fig, name):
    IMG.mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(IMG / name, dpi=150); plt.close(fig)


def iou():
    a = np.zeros((6, 6)); a[1:4, 1:5] = 1      # 12 pikslov
    b = np.zeros((6, 6)); b[2:5, 1:5] = 1      # 12 pikslov
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
    _grid(ax[0], a, 'A: napoved mreže (12)', 'Blues', 0, 1.6)
    _grid(ax[1], b, 'B: prava maska (12)', 'Oranges', 0, 1.6)
    _grid(ax[2], a * b, 'presek (8)', 'Greens', 0, 1.6)
    _grid(ax[3], np.maximum(a, b), 'unija (16)', 'Purples', 0, 1.6)
    fig.suptitle('IoU = 8 / 16 = 0,50        Dice = 2 · 8 / (12 + 12) = 0,67', fontsize=13)
    _save(fig, 'dodatna_iou.png')


def sigmoid():
    z = np.linspace(-6, 6, 200); p = np.linspace(0.01, 1, 200)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].plot(z, 1 / (1 + np.exp(-z))); ax[0].axhline(.5, ls='--', c='gray'); ax[0].axvline(0, ls='--', c='gray')
    ax[0].set_title('Sigmoida: logit → verjetnost'); ax[0].set_xlabel('logit (izhod mreže)'); ax[0].set_ylabel('verjetnost besedila')
    ax[1].plot(p, -np.log(p), c='tab:red'); ax[1].set_title('Kazen, kadar je piksel res besedilo')
    ax[1].set_xlabel('napovedana verjetnost besedila'); ax[1].set_ylabel('kazen: −ln(p)')
    for a in ax: a.grid(alpha=.3)
    _save(fig, 'dodatna_sigmoida.png')


def maxpool():
    a = np.array([[1, 3, 2, 0], [5, 2, 1, 1], [0, 1, 7, 4], [2, 2, 3, 6]])
    b = a.reshape(2, 2, 2, 2).max((1, 3))
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.4))
    _grid(ax[0], np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]]), 'pred MaxPool (4 × 4)', 'Pastel1', 0, 8, a)
    _grid(ax[1], np.array([[0, 1], [2, 3]]), 'po MaxPool (2 × 2): največji iz barve', 'Pastel1', 0, 8, b)
    _save(fig, 'dodatna_maxpool.png')


def arhitekturi():
    src = ROOT / 'mapa navodila'
    for ime, cilj in [('vizualna-predstavitev-modificirane-arhitekture-nevronske-mreze.png', 'arhitektura_nasa.png'),
                      ('izvorna-arhitektura.webp', 'arhitektura_izvorna.png')]:
        slika = Image.open(src / ime).convert('RGBA')
        # Prosojno ozadje zamenjamo z belim, sicer so robovi črk nečitljivi.
        Image.alpha_composite(Image.new('RGBA', slika.size, 'white'), slika).convert('RGB').save(IMG / cilj)


def vse():
    iou(); sigmoid(); maxpool(); arhitekturi()
