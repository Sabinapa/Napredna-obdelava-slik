"""Podatki za semantično segmentacijo besedila: umetne slike iz fotografij DIV2K.

Vsaka slika nastane iz dveh naključnih fotografij: prva (B) je ozadje, druga (F) je
tekstura črk. Maska M pove, kje je besedilo. Sestavimo ju z linearno interpolacijo

    I = (1 - M) * B + M * F

zato robovi črk ostanejo mehki (anti-aliasing), tako kot na pravih fotografijah.

Delitev fotografij (nobena fotografija ni v dveh množicah):
    učna:          prvih 700 fotografij iz DIV2K/train    load_dataset(train, 0, 700)
    testna:        zadnjih 100 fotografij iz DIV2K/train  load_dataset(train, 700)
    validacijska:  100 fotografij iz DIV2K/val            load_dataset(val)
"""
import os
import string
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

N_TRAIN_PHOTOS = 700           # fotografije train[0:700] so učne, train[700:800] testne

CHARS = string.ascii_letters + string.digits
TEXT_HEIGHT = (14, 110)        # višina velike črke na končni sliki (v pikslih)
SCALE_RANGE = (0.72, 1.4)      # razpon skaliranja, spodnja meja je razložena v augment_matrix
MIN_TEXT_PIXELS = 150          # manj pikslov besedila pomeni, da je besedilo padlo iz izreza

HERSHEY_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX_SMALL,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
]
# Pisave TrueType iz sistema Windows. Tiste, ki jih na računalniku ni, izpustimo.
_FONT_DIR = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
TRUETYPE_FONTS = [str(_FONT_DIR / f) for f in (
    'arial.ttf', 'arialbd.ttf', 'ariali.ttf', 'times.ttf', 'timesbd.ttf', 'calibri.ttf',
    'calibrib.ttf', 'verdana.ttf', 'verdanab.ttf', 'impact.ttf', 'georgia.ttf',
    'consola.ttf', 'cour.ttf', 'courbd.ttf', 'trebuc.ttf', 'comic.ttf',
) if (_FONT_DIR / f).exists()]


# --------------------------------------------------------------------------------------
# Nalaganje fotografij
# --------------------------------------------------------------------------------------
def _cache_image(img_path, npy_path, min_side=512):
    """Fotografijo PNG enkrat dekodira in shrani kot uint8 RGB tabelo .npy."""
    if npy_path.exists():
        return
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Slike ni mogoče prebrati: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Iz vsake fotografije izrezujemo 512 x 512, zato premajhno fotografijo povečamo.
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
    nestisnjene v mapo datasets/cache/<ime mape>/.

    Vrne seznam POTI do datotek .npy in ne samih slik. Na sistemu Windows se podatki
    vsakemu delovnemu procesu DataLoaderja prekopirajo; poti so majhne, slik pa je
    za več GB.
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
# Besedilo
# --------------------------------------------------------------------------------------
def random_text(length, rng):
    """Naključne male in velike črke ter števke; približno vsak sedmi znak je presledek."""
    chars = [' ' if rng.random() < 0.15 else CHARS[rng.integers(len(CHARS))]
             for _ in range(length)]
    # Prvi znak ni presledek, da vrstica nikoli ni prazna.
    chars[0] = CHARS[rng.integers(len(CHARS))]
    return ''.join(chars)


def _draw_hershey(mask, lines, center, height, rng):
    """Izpis s cv2.putText: pisave Hershey so iz črt, zato jim lahko izberemo debelino."""
    font = HERSHEY_FONTS[rng.integers(len(HERSHEY_FONTS))]
    (_, h1), _ = cv2.getTextSize('H', font, 1.0, 1)
    font_scale = height / h1
    # Najmanj 2 piksla, sicer bi tanka črta po pomanjšanju padla pod prag maske 0,5.
    thickness = max(2, round(height * rng.uniform(0.05, 0.2)))
    step = height * rng.uniform(1.5, 2.0)                       # razmik med vrsticami
    y = center[1] - step * (len(lines) - 1) / 2 + height / 2    # osnovnica prve vrstice
    for line in lines:
        (w, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        cv2.putText(mask, line, (int(center[0] - w / 2), int(y)), font, font_scale,
                    255, thickness, cv2.LINE_AA)
        y += step
    return mask


def _draw_truetype(mask, lines, center, height, rng):
    """Izpis s knjižnico PIL: prave računalniške pisave, debelino dodamo z obrobo."""
    # Velika črka je visoka približno 0,7 nazivne velikosti pisave.
    font = ImageFont.truetype(TRUETYPE_FONTS[rng.integers(len(TRUETYPE_FONTS))],
                              round(height / 0.7))
    stroke = round(height * rng.uniform(0, 0.06))
    img = Image.fromarray(mask)
    ImageDraw.Draw(img).multiline_text(
        center, '\n'.join(lines), fill=255, font=font, anchor='mm',
        align=('left', 'center', 'right')[rng.integers(3)],
        spacing=height * rng.uniform(0.2, 0.7), stroke_width=stroke)
    return np.array(img)


def random_text_mask(canvas, scale, rng):
    """Mehka maska (uint8, 0..255) velikosti canvas x canvas z naključnim besedilom.

    `scale` je faktor poznejšega skaliranja. Z njim delimo višino črk, da je razpon
    TEXT_HEIGHT dosežen na končni sliki.
    """
    visible = canvas / 2                     # stranica končnega izreza
    # Logaritemska porazdelitev: majhne črke so enako pogoste kot velike.
    final_height = np.exp(rng.uniform(*np.log(TEXT_HEIGHT)))
    # Toliko znakov in vrstic, da besedilo večinoma zapolni izrez, včasih pa sega čez rob.
    max_chars = int(np.clip(1.3 * visible / (0.9 * final_height), 2, 25))
    max_lines = int(np.clip(0.9 * visible / (1.7 * final_height), 1, 6))
    lines = [random_text(rng.integers(1, max_chars + 1), rng)
             for _ in range(rng.integers(1, max_lines + 1))]

    # Središče besedila je blizu središča platna, ker po augmentaciji obdržimo sredino.
    offset = 0.3 * visible / scale
    center = tuple(canvas / 2 + rng.uniform(-offset, offset, 2))

    mask = np.zeros((canvas, canvas), np.uint8)
    use_truetype = TRUETYPE_FONTS and rng.random() < 0.6
    draw = _draw_truetype if use_truetype else _draw_hershey
    return draw(mask, lines, center, final_height / scale, rng)


# --------------------------------------------------------------------------------------
# Augmentacija
# --------------------------------------------------------------------------------------
def random_augmentation(rng):
    """Naključni parametri: (kot v stopinjah, skala, vodoravni preslik, navpični preslik)."""
    # Večina besedila na fotografijah je skoraj vodoravna, zato so veliki koti redki.
    angle = rng.uniform(-15, 15) if rng.random() < 0.85 else rng.uniform(-180, 180)
    scale = np.exp(rng.uniform(*np.log(SCALE_RANGE)))
    # Zrcaljeno besedilo v resnici skoraj ne nastopa, zato je verjetnost majhna.
    return angle, scale, rng.random() < 0.1, rng.random() < 0.1


def augment_matrix(canvas, img_size, angle, scale, flip_h, flip_v):
    """Afina matrika 2x3: rotacija, skaliranje in preslikava okoli središča + izrez sredine.

    Zakaj v izrez ne pridejo črni robni piksli: najbolj oddaljena točka izreza
    256 x 256 je njegov kot, 128 * sqrt(2) = 181 pikslov od središča. Na platnu
    pred skaliranjem je to 181 / scale. Platno 512 x 512 sega v vsako smer vsaj 256
    pikslov od središča, zato je pri POLJUBNEM kotu dovolj

        181 / scale <= 256   ->   scale >= 256 * sqrt(2) / 512 = 0,707.

    Uporabimo najmanj 0,72, da ostane rezerva še za sosede pri bilinearni interpolaciji.
    """
    c = (canvas - 1) / 2
    M = cv2.getRotationMatrix2D((c, c), angle, scale)
    # Preslikava okoli središča: x' = 2c - x (in enako za y).
    if flip_h:
        M[0] = -M[0]
        M[0, 2] += 2 * c
    if flip_v:
        M[1] = -M[1]
        M[1, 2] += 2 * c
    # Zamik za izrez sredine: warpAffine nato izračuna samo piksle, ki jih obdržimo.
    M[:, 2] -= (canvas - img_size) / 2
    return M


def photo_texture(npy_path, height, width, rng):
    """Tekstura črk height x width iz fotografije.

    V polovici primerov vzamemo izrez iste velikosti. V drugi polovici povečamo majhen
    izsek fotografije (4 do 32 pikslov): barva je tedaj skoraj enotna, kar je pri
    napisih na pravih fotografijah najpogostejše.
    """
    if rng.random() < 0.5:
        return random_crop(npy_path, height, width, rng)
    side = int(rng.integers(4, 33))
    return cv2.resize(random_crop(npy_path, side, side, rng), (width, height),
                      interpolation=cv2.INTER_LINEAR)


def camera_effects(image, rng):
    """Naključne spremembe, ki jih na pravi fotografiji povzročita kamera in shranjevanje.

    Brez njih so vse umetno dodane črke podobno ostre. Mreža se zato nauči iskati to
    ostrino namesto oblike črk in na pravih fotografijah odpove. Spremembe veljajo za
    CELO sliko (črke in ozadje enako), zato maska ostane nespremenjena.
    """
    image = image.astype(np.float32)
    if rng.random() < 0.5:                                      # svetlost in kontrast
        image = (image - 128) * rng.uniform(0.6, 1.3) + 128 + rng.uniform(-30, 30)
    if rng.random() < 0.6:                                      # neostrina
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.8))
    if rng.random() < 0.4:                                      # šum senzorja
        image = image + rng.normal(0, rng.uniform(1, 10), image.shape)
    image = np.clip(np.round(image), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:                                      # stiskanje JPEG
        quality = int(rng.integers(40, 96))
        _, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------
class TextSegmentationDataset(Dataset):
    """Slika številka idx je v celoti določena s parom (seed, idx).

    Zato sta validacijska in testna množica pri vsakem zagonu enaki, učna pa dobi
    nove slike, če ji podamo nove indekse (glej EpochSampler v train.py).
    """

    def __init__(self, imgs, img_size, n, seed=0, p_empty=0.0, augment=True, effects=True):
        if len(imgs) < 2:
            raise ValueError("Potrebni sta vsaj dve fotografiji (ozadje in tekstura).")
        self.imgs = imgs
        self.img_size = img_size
        self.n = n
        self.seed = seed
        self.p_empty = p_empty
        self.augment = augment
        self.effects = effects

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, int(idx)])
        size, canvas = self.img_size, 2 * self.img_size     # 256 in 512
        empty = rng.random() < self.p_empty

        # 1. Besedilo in augmentacija. Ponavljamo, dokler v izrezu ni dovolj besedila.
        while True:
            params = random_augmentation(rng) if self.augment else (0, 1.0, False, False)
            M = augment_matrix(canvas, size, *params)
            if empty:
                mask = np.zeros((canvas, canvas), np.uint8)
            else:
                mask = random_text_mask(canvas, params[1], rng)
            # Oznaka mora biti binarna, zato mehko masko po transformaciji upragovimo pri 0,5.
            label = cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_LINEAR) >= 128
            if empty or label.sum() >= MIN_TEXT_PIXELS:
                break

        # 2. Ozadje B in tekstura F iz dveh RAZLIČNIH fotografij.
        i = rng.integers(len(self.imgs))
        j = (i + rng.integers(1, len(self.imgs))) % len(self.imgs)
        image = random_crop(self.imgs[i], canvas, canvas, rng)
        if not empty:
            # Zunaj besedila je M = 0 in zato I = B. Računamo samo v pravokotniku, ki
            # obdaja besedilo, kar je precej hitreje kot na celem platnu.
            x, y, w, h = cv2.boundingRect(mask)
            B = image[y:y + h, x:x + w]
            texture = photo_texture if self.effects else random_crop
            F = texture(self.imgs[j], h, w, rng)
            soft = mask[y:y + h, x:x + w, np.newaxis].astype(np.float32) / 255.0
            image[y:y + h, x:x + w] = np.round((1 - soft) * B + soft * F)

        # 3. Ista transformacija kot pri maski, da se slika in oznaka ujemata.
        image = cv2.warpAffine(image, M, (size, size), flags=cv2.INTER_LINEAR)
        # 4. Učinki kamere na celi sliki.
        if self.effects:
            image = camera_effects(image, rng)
        image = image.astype(np.float32) / 255.0             # [0, 255] -> [0, 1]

        # PyTorch pričakuje vrstni red (kanali, višina, širina).
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        label = torch.from_numpy(label[np.newaxis].astype(np.float32))
        return image, label


def data_generator(imgs, img_size, n, seed=0, p_empty=0.0, augment=True, effects=True):
    """Podatkovna zbirka n umetnih slik (vhod 3 x H x W, oznaka 1 x H x W) za DataLoader.

    imgs:    seznam, ki ga vrne load_dataset
    p_empty: delež slik brez besedila (mreža se nauči, da besedila lahko tudi ni)
    effects: enobarvnejše črke in učinki kamere (False = samo osnovni postopek iz navodil)
    """
    return TextSegmentationDataset(imgs, img_size, n, seed, p_empty, augment, effects)


def worker_init(worker_id):
    """Vsak delovni proces DataLoaderja naj uporablja eno nit, sicer se procesi ovirajo."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
