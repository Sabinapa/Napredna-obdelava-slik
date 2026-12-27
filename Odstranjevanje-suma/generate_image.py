"""Generiranje umetnih učnih slik z naključnimi liki.

Slika ima naključno barvo ozadja, nanjo pa narišemo trikotnike, štirikotnike,
elipse in zvezde (iz črt), vsak lik v svoji naključni barvi. Rišemo z OpenCV
in anti-aliasingom (cv2.LINE_AA), da so robovi podobni robovom na fotografijah.

Vse funkcije sprejmejo neobvezen `rng` (np.random.Generator) za ponovljivost.
Slike vračamo kot float32 RGB v območju [0, 1], oblike (H, W, 3).
"""
import cv2
import numpy as np

_RNG = np.random.default_rng()

# OpenCV riše v celoštevilskih koordinatah. S parametrom shift=4 podamo koordinate
# v enotah 1/16 piksla, kar da pri anti-aliasingu bolj gladke robove.
_SHIFT = 4
_SCALE = 1 << _SHIFT


def _rng(rng):
    return _RNG if rng is None else rng


def _fixed(pts):
    """Koordinate (float) -> celoštevilske koordinate v enotah 1/16 piksla."""
    return np.round(np.asarray(pts, dtype=np.float64) * _SCALE).astype(np.int32)


def _point(p):
    return tuple(int(v) for v in _fixed(p))


def random_color(rng=None):
    """Naključna RGB barva kot trojica celih števil v [0, 255]."""
    return tuple(int(c) for c in _rng(rng).integers(0, 256, size=3))


def draw_polygon(img, n_points, rng=None):
    """Zapolnjen poligon iz `n_points` naključnih točk (3 = trikotnik, 4 = štirikotnik)."""
    rng = _rng(rng)
    h, w = img.shape[:2]
    # Točke izberemo okoli naključnega središča, da liki niso razvlečeni čez celo sliko.
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    r = rng.uniform(15, 0.35 * min(h, w))
    pts = np.stack([cx + rng.uniform(-r, r, n_points),
                    cy + rng.uniform(-r, r, n_points)], axis=1)
    # Ureditev po kotu okoli težišča prepreči, da bi se stranice štirikotnika sekale.
    angles = np.arctan2(pts[:, 1] - pts[:, 1].mean(), pts[:, 0] - pts[:, 0].mean())
    pts = pts[np.argsort(angles)]
    cv2.fillPoly(img, [_fixed(pts)], random_color(rng), lineType=cv2.LINE_AA, shift=_SHIFT)


def draw_triangle(img, rng=None):
    draw_polygon(img, 3, rng)


def draw_quadrilateral(img, rng=None):
    draw_polygon(img, 4, rng)


def draw_ellipse(img, rng=None):
    """Zapolnjena elipsa z naključnim središčem, kotom rotacije in dvema polmeroma."""
    rng = _rng(rng)
    h, w = img.shape[:2]
    center = (rng.uniform(0, w), rng.uniform(0, h))
    axes = (rng.uniform(5, 0.25 * w), rng.uniform(5, 0.25 * h))
    angle = rng.uniform(0, 180)
    cv2.ellipse(img, _point(center), _point(axes), angle, 0, 360, random_color(rng),
                thickness=-1, lineType=cv2.LINE_AA, shift=_SHIFT)


def draw_star(img, rng=None):
    """Zvezda s 4 ali 5 kraki; vsak krak je črta od središča do konice."""
    rng = _rng(rng)
    h, w = img.shape[:2]
    center = np.array([rng.uniform(0, w), rng.uniform(0, h)])
    n_rays = int(rng.integers(4, 6))
    length = rng.uniform(15, 0.3 * min(h, w))
    # Kraki so približno enakomerno razporejeni po krogu, z nekaj naključnega odmika.
    angles = (rng.uniform(0, 2 * np.pi) + np.arange(n_rays) * 2 * np.pi / n_rays
              + rng.uniform(-0.3, 0.3, n_rays))
    lengths = length * rng.uniform(0.7, 1.0, n_rays)
    thickness = int(rng.integers(1, 5))
    color = random_color(rng)
    for a, l in zip(angles, lengths):
        tip = center + l * np.array([np.cos(a), np.sin(a)])
        cv2.line(img, _point(center), _point(tip), color, thickness,
                 lineType=cv2.LINE_AA, shift=_SHIFT)


_DRAWERS = {
    'triangle': draw_triangle,
    'quadrilateral': draw_quadrilateral,
    'ellipse': draw_ellipse,
    'star': draw_star,
}


def generate_image(height=256, width=256, n_triangles=5, n_quads=5, n_ellipses=5, n_stars=5, rng=None):
    """Slika z naključnim ozadjem in podanim številom likov vsake vrste.

    Vrne np.float32 tabelo oblike (height, width, 3) z vrednostmi v [0, 1].
    """
    rng = _rng(rng)
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = random_color(rng)

    # Naključen vrstni red risanja: noben tip lika ni vedno na vrhu.
    order = (['triangle'] * n_triangles + ['quadrilateral'] * n_quads +
             ['ellipse'] * n_ellipses + ['star'] * n_stars)
    rng.shuffle(order)
    for shape in order:
        _DRAWERS[shape](img, rng)

    return img.astype(np.float32) / 255.0
