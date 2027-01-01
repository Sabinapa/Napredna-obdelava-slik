"""Podatki za doslikavo: izrezi fotografij DIV2K in naključne maske z debelimi črtami.

Vsak primer sestavljajo tri slike:
    slika          naključen izrez 256 x 256 iz naključne fotografije
    maska          1 = piksel poznamo, 0 = luknja (tu je zarisana črta)
    maskirana      slika * maska, luknje so zato črne

Delitev fotografij (nobena fotografija ni v dveh množicah):
    učna:          prvih 700 fotografij iz DIV2K/train    load_dataset(train, 0, 700)
    testna:        zadnjih 100 fotografij iz DIV2K/train  load_dataset(train, 700)
    validacijska:  100 fotografij iz DIV2K/val            load_dataset(val)
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

N_TRAIN_PHOTOS = 700            # fotografije train[0:700] so učne, train[700:800] testne

N_POINTS = (3, 6)               # lomljena črta ima 3 do 6 točk, torej 2 do 5 odsekov
THICKNESS = (6, 12)             # debelina črte v pikslih, razlaga meje je v random_mask


# --------------------------------------------------------------------------------------
# Nalaganje fotografij
# --------------------------------------------------------------------------------------
def find_div2k():
    """Mapa z zbirko DIV2K (podmapi train in val).

    Zbirka je velika, zato uporabimo tudi kopijo iz vaje 2, če je v tej mapi ni.
    Drugo mesto lahko podamo s spremenljivko okolja DIV2K_DIR.
    """
    here = Path(__file__).resolve().parent
    default = here / 'datasets' / 'DIV2K'
    candidates = [default, here.parent / 'semanticna-segmentacija' / 'datasets' / 'DIV2K']
    if os.environ.get('DIV2K_DIR'):
        candidates.insert(0, Path(os.environ['DIV2K_DIR']))
    return next((p for p in candidates if (p / 'train').is_dir()), default)


def _cache_image(img_path, npy_path, min_side=512):
    """Fotografijo PNG enkrat dekodira in shrani kot uint8 RGB tabelo .npy."""
    if npy_path.exists():
        return
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Slike ni mogoče prebrati: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Premajhno fotografijo povečamo, da je izrez 256 x 256 vedno mogoč.
    f = min_side / min(img.shape[:2])
    if f > 1:
        h, w = img.shape[:2]
        img = cv2.resize(img, (max(min_side, round(w * f)), max(min_side, round(h * f))))
    # Pišemo v začasno datoteko in jo šele nato preimenujemo: če program med pisanjem
    # prekinemo, v predpomnilniku ne ostane napol zapisana slika.
    tmp = npy_path.with_suffix(f'.{os.getpid()}.tmp')
    with open(tmp, 'wb') as file:
        np.save(file, img)
    os.replace(tmp, npy_path)


def load_dataset(path, start=0, stop=None):
    """Pripravi fotografije [start:stop] (urejene po imenu) iz mape `path`.

    Dekodiranje velikih slik PNG je počasno, zato jih ob prvem klicu shranimo
    nestisnjene v mapo cache/<ime mape>/ poleg mape DIV2K. Vrne seznam POTI do datotek
    .npy in ne samih slik, ker je slik za več GB.
    """
    path = Path(path).resolve()
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    files = files[start:stop]
    if not files:
        raise FileNotFoundError(f"V mapi ni slik: {path}")

    cache_dir = path.parent.parent / 'cache' / path.name
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = [cache_dir / (p.stem + '.npy') for p in files]
    # Niti zadoščajo, ker OpenCV med dekodiranjem sprosti Pythonov GIL.
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(_cache_image, files, cached))
    return [str(p) for p in cached]


def random_crop(npy_path, height, width, rng):
    """Naključen izrez height x width. Z mmap se z diska preberejo samo potrebne vrstice."""
    img = np.load(npy_path, mmap_mode='r')
    y = rng.integers(0, img.shape[0] - height + 1)
    x = rng.integers(0, img.shape[1] - width + 1)
    return np.array(img[y:y + height, x:x + width])


# --------------------------------------------------------------------------------------
# Maska
# --------------------------------------------------------------------------------------
def random_mask(height, width, rng):
    """Maska (H, W) uint8: povsod 1, na naključni lomljeni črti 0.

    Zaporedne naključne točke povežemo z debelimi črtami. Črt ne mehčamo (LINE_8),
    ker mora biti maska binarna: piksel poznamo ali pa ne.

    V notranjosti slike mreža vedno zapolni luknjo, široko do 24 pikslov, ob robu pa le
    ožjo, ker podatek pride samo z ene strani. Nezapolnjen del ostane siv. Pri debelini
    do 16 je takih primerov približno 5 %, pri debelini do 12 pa približno 1 %.
    """
    mask = np.ones((height, width), np.uint8)
    n = rng.integers(N_POINTS[0], N_POINTS[1] + 1)
    thickness = int(rng.integers(THICKNESS[0], THICKNESS[1] + 1))
    points = np.stack([rng.integers(0, width, n), rng.integers(0, height, n)], axis=1)
    for a, b in zip(points[:-1], points[1:]):
        cv2.line(mask, tuple(map(int, a)), tuple(map(int, b)), 0, thickness, cv2.LINE_8)
    return mask


def apply_mask(image, mask):
    """Piksli, kjer je maska 0, postanejo črni. Slika (H, W, 3), maska (H, W)."""
    return image * mask[:, :, np.newaxis]


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------
class InpaintingDataset(Dataset):
    """Primer številka idx je v celoti določen s parom (seed, idx).

    Zato sta validacijska in testna množica pri vsakem zagonu enaki, učna pa dobi
    nove primere, če ji podamo nove indekse (glej EpochSampler v train.py).
    """

    def __init__(self, imgs, img_size, n, seed=0):
        self.imgs = imgs
        self.img_size = img_size
        self.n = n
        self.seed = seed

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, int(idx)])
        size = self.img_size

        # 1. Naključna fotografija, naključno mesto izreza.
        image = random_crop(self.imgs[rng.integers(len(self.imgs))], size, size, rng)
        # 2. Naključna maska in maskirana slika.
        mask = random_mask(size, size, rng)
        masked = apply_mask(image, mask)

        # 3. Vrednosti [0, 255] -> [0, 1], vrstni red (V, Š, kanali) -> (kanali, V, Š).
        image = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
        masked = torch.from_numpy(masked.astype(np.float32) / 255.0).permute(2, 0, 1)
        mask = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        return image, masked, mask


def data_generator(imgs, img_size, n, seed=0):
    """Zbirka n primerov (slika 3 x H x W, maskirana slika 3 x H x W, maska 1 x H x W).

    imgs: seznam, ki ga vrne load_dataset
    """
    return InpaintingDataset(imgs, img_size, n, seed)


def worker_init(worker_id):
    """Vsak delovni proces DataLoaderja naj uporablja eno nit, sicer se procesi ovirajo."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
