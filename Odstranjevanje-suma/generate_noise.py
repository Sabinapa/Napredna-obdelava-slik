"""Dodajanje šuma v slike.

- Aditivni (Gaussov) šum:    y = x + n,  n ~ N(0, sigma)
- Multiplikativni (pegast):   y = x * n,  n ~ N(1, sigma)

Standardni odklon sigma se za vsako sliko naključno izbere iz [0.1, 0.3],
razen če ga podamo sami. Ker je slika v območju [0, 1], rezultat po dodajanju
šuma omejimo (clip) nazaj na [0, 1] - to so edine smiselne vrednosti pikslov.
"""
import numpy as np

_RNG = np.random.default_rng()

SIGMA_MIN = 0.1
SIGMA_MAX = 0.3


def _rng(rng):
    return _RNG if rng is None else rng


def random_sigma(rng=None):
    """Naključen standardni odklon šuma iz [SIGMA_MIN, SIGMA_MAX]."""
    return float(_rng(rng).uniform(SIGMA_MIN, SIGMA_MAX))


def noise_add(img, std=None, rng=None):
    """Aditivni Gaussov šum s povprečjem 0. Šum je neodvisen za vsak piksel in kanal."""
    rng = _rng(rng)
    if std is None:
        std = random_sigma(rng)
    noise = rng.normal(0.0, std, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def noise_mul(img, std=None, rng=None):
    """Multiplikativni (pegast, "speckle") šum s povprečjem 1.

    Ker sliko množimo, je šum sorazmeren svetlosti: temni piksli (blizu 0)
    so skoraj nespremenjeni, svetli pa so zelo zašumljeni.
    """
    rng = _rng(rng)
    if std is None:
        std = random_sigma(rng)
    noise = rng.normal(1.0, std, size=img.shape).astype(np.float32)
    return np.clip(img * noise, 0.0, 1.0).astype(np.float32)
