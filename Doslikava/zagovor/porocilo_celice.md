# Doslikava slik z delno konvolucijo

**Sabina Paurič** – Napredna uporaba slik, vaja 3

Cilj naloge je mreža, ki zapolni **manjkajoče dele slike** (angl. *image inpainting*). Na fotografije narišemo debele črte, ki predstavljajo luknje, mreža pa iz okolice ugane, kaj je bilo pod njimi.

Izhodišče je članek Liu in sod., [*Image Inpainting for Irregular Holes Using Partial Convolutions*](https://arxiv.org/abs/1804.07723). Mreža je po navodilih močno zmanjšana.

Poročilo sledi navodilom:
1. podatkovna zbirka DIV2K,
2. generiranje slik in mask,
3. nevronska mreža z delno konvolucijo,
4. učenje,
5. testiranje na 10 in na 1000 umetnih slikah,
6. dodatni preizkus na lastnih fotografijah,
7. zaključek.

Zaledne funkcije so v ločenih datotekah:

| Datoteka | Vsebina |
|---|---|
| `dataset.py` | nalaganje fotografij, naključne maske, generator primerov |
| `neural_network.py` | delna konvolucija, mreža, funkcija izgube, učenje, uporaba na poljubni sliki |
| `helper.py` | metrike L1, PSNR in SSIM, metode za primerjavo, ovrednotenje |
| `train.py` | zagon celotnega učenja (1000 epoh) |

```python
import inspect
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchinfo
from IPython.display import Markdown, display
from torch.utils.data import DataLoader

import dataset as ds
import helper
import neural_network as net
import train as tr
from dataset import data_generator, load_dataset
from helper import METRICS, composite, evaluate
from neural_network import PartialConv2d, PartialUNet, inpaint, load_model, nn_train

# Slike v zvezku shranimo kot JPEG, da datoteka za oddajo ni prevelika.
%config InlineBackend.figure_formats = ['jpeg']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Naprava:', device)


def show_code(obj):
    """Izpiše izvorno kodo funkcije ali razreda iz .py datoteke, da je vidna tudi v poročilu."""
    display(Markdown(f'```python\n{inspect.getsource(obj)}\n```'))


def show_row(axes, images, titles=None):
    """V eno vrstico nariše slike; tenzorje (kanali, V, Š) pretvori v (V, Š, kanali)."""
    for k, (ax, im) in enumerate(zip(axes, images)):
        if torch.is_tensor(im):
            im = im.permute(1, 2, 0).numpy()
        ax.imshow(im, cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        if titles:
            ax.set_title(titles[k])
```

## 1 Podatkovna zbirka DIV2K

DIV2K vsebuje 800 učnih in 100 validacijskih fotografij visoke ločljivosti. Iz njih izrezujemo slike za doslikavo.

Fotografije razdelimo tako, da **nobena ni v dveh množicah**. Če bi mreža pri testu videla iste fotografije kot pri učenju, bi bila ocena preveč optimistična.

```python
DIV2K = ds.find_div2k()                      # mapa datasets/DIV2K
sets = {
    'učna':         load_dataset(DIV2K / 'train', 0, ds.N_TRAIN_PHOTOS),   # prvih 700
    'validacijska': load_dataset(DIV2K / 'val'),                           # 100
    'testna':       load_dataset(DIV2K / 'train', ds.N_TRAIN_PHOTOS),      # zadnjih 100
}

for name, imgs in sets.items():
    # Z mmap_mode preberemo samo velikost, ne pa vseh pikslov.
    h, w = np.array([np.load(p, mmap_mode='r').shape[:2] for p in imgs]).T
    print(f'{name:13s} {len(imgs)} fotografij | širina [{w.min()}, {w.max()}], povprečje {w.mean():.0f} ± {w.std():.0f}'
          f' | višina [{h.min()}, {h.max()}], povprečje {h.mean():.0f} ± {h.std():.0f}')

print('Skupne fotografije učne in testne množice:', len(set(sets['učna']) & set(sets['testna'])))

rng = np.random.default_rng(3)
_, axes = plt.subplots(1, 5, figsize=(14, 3))
for ax, i in zip(axes, rng.choice(len(sets['učna']), 5, replace=False)):
    ax.imshow(np.load(sets['učna'][i], mmap_mode='r')[::4, ::4])
    ax.axis('off')
plt.suptitle('Primeri fotografij DIV2K')
plt.tight_layout(); plt.show()
```

## 2 Generiranje slik in mask

### 2.1 Postopek

En primer nastane v štirih korakih:

1. **Slika:** iz naključne fotografije na naključnem mestu izrežemo 256 × 256 pikslov.
2. **Maska:** začnemo s samimi enicami. Od 3 do 6 naključnih točk zaporedoma povežemo z debelimi črtami, na katerih je vrednost **0 (luknja)**.
3. **Maskirana slika:** sliko pomnožimo z masko. Kjer je maska 0, postane slika črna.
4. **Priprava za mrežo:** vrednosti delimo z 255, da so med 0 in 1, vrstni red dimenzij pa spremenimo v (kanali, višina, širina), kot ga pričakuje PyTorch.

Maska je binarna, zato črt ne mehčamo: piksel bodisi poznamo bodisi ga ne.

```python
show_code(ds.random_mask)
show_code(ds.apply_mask)
show_code(ds.InpaintingDataset.__getitem__)
```

### 2.2 Zakaj je črta debela od 6 do 12 pikslov

Majhna mreža lahko zapolni samo luknjo do določene širine (razlaga je v poglavju 3.3), preostanek ostane siv. Težava nastane na dveh mestih: kjer se **križajo** debele črte in kjer črta poteka **tik ob robu slike**, saj tam znani piksli pridejo samo z ene strani. Spodaj za različne največje debeline preštejemo primere, pri katerih se to zgodi.

```python
def final_mask(mask):
    """Maska na izhodu mreže. Odvisna je samo od vhodne maske, ne pa od uteži."""
    with torch.no_grad():
        return PartialUNet().eval().to(device)(torch.zeros(len(mask), 3, *mask.shape[2:], device=device), mask.to(device))[1].cpu()


default = ds.THICKNESS
rows = []
for hi in (10, 12, 14, 16):
    ds.THICKNESS = (default[0], hi)
    masks = np.stack([ds.random_mask(256, 256, np.random.default_rng([9, i])) for i in range(2000)])
    masks = torch.from_numpy(masks).float().unsqueeze(1)
    unfilled = sum((final_mask(m).amin((1, 2, 3)) == 0).sum().item() for m in masks.split(50))
    rows.append(f'| {default[0]}–{hi} | {100 * (1 - masks.mean().item()):.1f} % | {100 * unfilled / len(masks):.1f} % |'.replace('.', ','))
ds.THICKNESS = default
display(Markdown('| debelina črte | povprečen delež luknje | primeri z nezapolnjenim delom luknje |\n|---|---|---|\n' + '\n'.join(rows)))
```

Izbrana je debelina 6–12 pikslov. Črte so še vedno debele, nezapolnjenih primerov pa je malo.

### 2.3 Lastnosti generiranih slik

Učni primeri so v vsaki epohi **novi**. Validacijski in testni so vedno isti (določeni s semenom), da so rezultati primerljivi.

```python
IMG_SIZE, BATCH = tr.IMG_SIZE, tr.BATCH_SIZE
N_TEST, TEST_SEED = 1000, 2

train_dataset = data_generator(sets['učna'], IMG_SIZE, tr.N_TRAIN, seed=tr.TRAIN_SEED)
test_dataset = data_generator(sets['testna'], IMG_SIZE, N_TEST, seed=TEST_SEED)

for name, t in zip(['slika', 'maskirana slika', 'maska'], train_dataset[0]):
    print(f'{name:16s} oblika {tuple(t.shape)}, {t.dtype}, vrednosti od {t.min():.2f} do {t.max():.2f}')
print('različne vrednosti v maski:', train_dataset[0][2].unique().tolist())

display(Markdown(f"""
| Lastnost | Vrednost |
|---|---|
| širina slik | {IMG_SIZE} |
| višina slik | {IMG_SIZE} |
| število učnih slik | {tr.N_TRAIN} na epoho, v 1000 epohah {f'{tr.N_TRAIN * 1000:,}'.replace(',', '.')} različnih |
| število validacijskih slik | {tr.N_VAL} |
| število testnih slik | {N_TEST} |
| število točk lomljene črte | {ds.N_POINTS[0]}–{ds.N_POINTS[1]} |
| debelina črte | {ds.THICKNESS[0]}–{ds.THICKNESS[1]} pikslov |
"""))
```

### 2.4 Primeri učnih slik

```python
_, axes = plt.subplots(3, 8, figsize=(18, 7))
for col in range(8):
    show_row(axes[:, col], train_dataset[col])
for ax, t in zip(axes[:, 0], ['izvorna slika', 'maskirana slika', 'maska']):
    ax.set_title(t, loc='left')
plt.tight_layout(); plt.show()
```

## 3 Nevronska mreža

### 3.1 Delna konvolucija

Navadna konvolucija upošteva vse piksle pod jedrom, tudi črne iz luknje. Rezultat ob robu luknje je zato napačen. **Delna konvolucija** računa samo z veljavnimi piksli:

1. vhod $x$ pomnožimo z masko $m$ in izvedemo klasično konvolucijo 3 × 3,
2. na maski izvedemo konvolucijo z jedrom iz samih enic in tako **preštejemo veljavne piksle** pod jedrom ($s$ od 0 do 9),
3. nova maska je 1, če je veljaven vsaj en piksel ($s > 0$), zato se luknja po robovih krči,
4. rezultat **normaliziramo**: pomnožimo ga z $9/s$, ker je bilo v vsoti namesto 9 samo $s$ vrednosti.

$$x' = \mathrm{conv}(x \cdot m)\cdot\frac{9}{s + 10^{-8}}\cdot m'$$

V kodi najprej zmnožimo $9/s$ in $m'$, šele nato pomnožimo z $x$. Rezultat je enak, v luknji ($s = 0$) pa se izognemo množenju z zelo velikim številom.

```python
show_code(PartialConv2d)
show_code(net.PartialBlock)
```

Preverimo na majhnem primeru. Slika ima povsod vrednost 0,6, desna polovica je luknja. Jedro je povprečje 3 × 3 (vse uteži 1/9), zato je pravilen rezultat povsod 0,6.

```python
mask = torch.ones(1, 1, 5, 6); mask[..., 3:] = 0
x = torch.full((1, 1, 5, 6), 0.6)

pc = PartialConv2d(1, 1)
torch.nn.init.constant_(pc.conv.weight, 1 / 9); torch.nn.init.zeros_(pc.conv.bias)
with torch.no_grad():
    plain = pc.conv(x * mask)                 # navadna konvolucija maskirane slike
    partial, new_mask = pc(x, mask)

_, axes = plt.subplots(1, 4, figsize=(16, 3.2))
for ax, im, t in zip(axes, [x * mask, plain, partial, new_mask],
                     ['maskirana slika', 'navadna konvolucija', 'delna konvolucija', 'nova maska']):
    im = im[0, 0].numpy()
    ax.imshow(im, cmap='gray', vmin=0, vmax=1); ax.set_title(t); ax.axis('off')
    for (r, c), v in np.ndenumerate(im):
        ax.text(c, r, f'{v:.1f}'.replace('.', ','), ha='center', va='center', color='white' if v < 0.5 else 'black')
plt.tight_layout(); plt.show()
```

Navadna konvolucija ob luknji in ob robu slike vrne premajhne vrednosti. Delna konvolucija vrne pravilnih 0,6 in hkrati zapolni prvi stolpec luknje.

### 3.2 Zgradba mreže

| Del | Sloji | Izhod |
|---|---|---|
| enkoder 1 | PartialBlock 32, korak 1 | 32 × 256 × 256 |
| enkoder 2 | PartialBlock 64, korak 2 | 64 × 128 × 128 |
| enkoder 3 | PartialBlock 128, korak 2 | 128 × 64 × 64 |
| enkoder 4 | PartialBlock 128, korak 2 | 128 × 32 × 32 |
| dekoder 3 | UpSample, povezava z enkoderjem 3, PartialBlock 64 | 64 × 64 × 64 |
| dekoder 2 | UpSample, povezava z enkoderjem 2, PartialBlock 32 | 32 × 128 × 128 |
| izhod | UpSample, povezava z enkoderjem 1, PartialConv2d 3, sigmoida | 3 × 256 × 256 |

- Namesto sloja MaxPool sliko zmanjša **korak 2** v konvoluciji, kot v članku.
- **Padding 1** pri jedru 3 × 3 in koraku 1 ohrani velikost, pri koraku 2 pa jo natanko razpolovi.
- **Preskočne povezave** v dekoder prenesejo podrobnosti, ki se pri zmanjševanju izgubijo.
- **Sigmoida** na koncu omeji barve na območje od 0 do 1.
- **Združena maska:** po konkatenaciji obdržimo eno masko namesto ločene za vsak kanal. Veljavna je tam, kjer je veljavna vsaj ena od obeh. Če bi zahtevali obe, bi se v dekoderju vrnila skoraj cela luknja iz prvega sloja.

```python
show_code(net.up_and_concat)
show_code(PartialUNet)
```

```python
print(torchinfo.summary(PartialUNet(), input_data=(torch.randn(1, 3, IMG_SIZE, IMG_SIZE), torch.ones(1, 1, IMG_SIZE, IMG_SIZE)),
                        depth=5, device='cpu'))
```

Velikosti izhodov se ujemajo s shemo iz navodil.

### 3.3 Kako se luknja zapira

Spodaj je maska za vsakim slojem enkoderja in na izhodu. Pri koraku 2 je slika vsakič pol manjša, zato en sloj v globini zapre dvakrat širši pas izvirne luknje. Zato mreža s samo sedmimi sloji v notranjosti slike vedno zapre luknje, široke do 24 pikslov. Pri širših je odvisno od položaja luknje glede na mrežo korakov 2. Tik ob robu slike je meja nižja, ker se luknja zapira samo z ene strani. Vse to na koncu celice izmerimo.

```python
mask = train_dataset[1][2].unsqueeze(0)
m = PartialUNet().eval()
steps = [mask]
with torch.no_grad():
    x = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
    for block in (m.enc1, m.enc2, m.enc3, m.enc4):
        x, new_mask = block(x, steps[-1])
        steps.append(new_mask)
steps.append(final_mask(mask))

_, axes = plt.subplots(1, 6, figsize=(18, 3.4))
show_row(axes, [s[0] for s in steps], ['vhodna maska\n256 × 256', 'po enkoderju 1\n256 × 256', 'po enkoderju 2\n128 × 128',
                                       'po enkoderju 3\n64 × 64', 'po enkoderju 4\n32 × 32', 'izhod mreže\n256 × 256'])
for ax in axes:                      # okvir, da je vidna tudi povsem bela maska
    ax.axis('on'); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()

def closed_positions(w):
    """Na koliko od 8 zaporednih položajev mreža v celoti zapre navpično luknjo širine w."""
    bands = torch.ones(8, 1, 64, 256)
    for p in range(8):
        bands[p, :, :, 100 + p:100 + p + w] = 0
    return int((final_mask(bands).amin((1, 2, 3)) == 1).sum())

closed = {w: closed_positions(w) for w in range(1, 41)}
print('Luknjo v notranjosti slike mreža zapre na vseh položajih do širine:', max(w for w in closed if closed[w] == 8), 'pikslov')
print('Luknjo v notranjosti slike mreža zapre vsaj na enem položaju do širine:', max(w for w in closed if closed[w] > 0), 'pikslov')

# Pas tik ob robu slike: znani piksli so samo na eni strani.
for name, columns in (('levem', lambda w: slice(0, w)), ('desnem', lambda w: slice(256 - w, 256))):
    bands = torch.ones(30, 1, 64, 256)
    for w in range(1, 31):
        bands[w - 1, :, :, columns(w)] = 0
    ok = final_mask(bands).amin((1, 2, 3)) == 1          # ok[w - 1]: ali se pas širine w zapre
    print(f'Pas ob {name} robu slike mreža zapre do širine:', int(ok.long().cumprod(0).sum()), 'pikslov')
```

## 4 Učenje

### 4.1 Parametri

```python
display(Markdown(f"""
| Parameter | Vrednost |
|---|---|
| optimizacijski algoritem | Adam |
| hitrost učenja | {str(tr.LR).replace('.', ',')} (stalna) |
| metrika izgube | L1 v luknjah |
| število epoh | 1000 |
| velikost paketa (batch) | {tr.BATCH_SIZE} |
| širina × višina slik | {tr.IMG_SIZE} × {tr.IMG_SIZE} |
| število učnih slik na epoho | {tr.N_TRAIN} (vsako epoho nove) |
| število validacijskih slik na epoho | {tr.N_VAL} (vedno iste) |
| število korakov optimizacije | {f'{1000 * tr.N_TRAIN // tr.BATCH_SIZE:,}'.replace(',', '.')} |
| natančnost računanja | mešana (bfloat16/float32) na grafični kartici |
""".replace('1e-04', '0,0001').replace('0.0001', '0,0001')))
show_code(net.loss_fn)
```

Funkcija izgube je enaka kot v navodilih. Gleda **samo luknje**, zato mreža ni kaznovana, če spremeni znane piksle. To ni težava, saj znane piksle na koncu vzamemo iz izvirne slike:

$$\text{končna slika} = m \cdot \text{slika} + (1 - m)\cdot\text{izhod mreže}$$

Celotno učenje izvede `python train.py`, ki po vsaki epohi naredi validacijo in shrani stanje. Zvezek naloži shranjeno zgodovino in modele. Koda, ki v zvezku požene enako učenje, je spodaj. Privzeto je izklopljena, ker traja približno uro in pol.

```python
RUN_TRAINING = False

if RUN_TRAINING:
    torch.manual_seed(0)
    train_loader, val_loader = tr.make_loaders(workers=4)
    model = PartialUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tr.LR)
    history = {}
    nn_train(model, train_loader, 1000, optimizer, history, val_loader=val_loader, out_dir='models/ponovno')   # shranjenih modelov ne prepišemo

show_code(nn_train)
```

### 4.2 Potek učenja

Poleg napake spremljamo še natančnost. Pri barvah ni smiseln delež „pravilnih“ pikslov, zato uporabimo **PSNR v luknjah**: več decibelov pomeni manjšo napako.

```python
history = json.load(open('models/history.json'))
epochs = np.arange(1, len(history['train_loss']) + 1)


def smooth(v, k=15):
    """Drseče povprečje, da je trend viden tudi pri nihanju med epohami."""
    v = np.pad(v, k // 2, mode='edge')
    return np.convolve(v, np.ones(k) / k, mode='valid')


_, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, key, title in [(axes[0], 'loss', 'Napaka učenja (loss, val loss)'), (axes[1], 'psnr', 'Natančnost: PSNR v luknjah [dB]')]:
    for part, label, color in [('train', 'učna', 'tab:blue'), ('val', 'validacijska', 'tab:orange')]:
        ax.plot(epochs, history[f'{part}_{key}'], color=color, alpha=0.25)
        ax.plot(epochs, smooth(history[f'{part}_{key}']), color=color, label=label)
    ax.set_title(title); ax.set_xlabel('epoha'); ax.grid(alpha=0.3); ax.legend()
# Visoke vrednosti prvih epoh bi stisnile graf, zato os y omejimo.
axes[0].set_ylim(0.12, 0.30); axes[1].set_ylim(19, 27)
plt.tight_layout(); plt.show()

best_epoch = int(np.argmin(history['val_loss'])) + 1
display(Markdown('| epoha | učna napaka | val. napaka | učni PSNR [dB] | val. PSNR [dB] |\n|---|---|---|---|---|\n' + '\n'.join(
    f"| {e} | {history['train_loss'][e-1]:.4f} | {history['val_loss'][e-1]:.4f} | {history['train_psnr'][e-1]:.2f} | "
    f"{history['val_psnr'][e-1]:.2f} |" for e in (1, 10, 50, 100, 300, 500, 1000)).replace('.', ',')))
print(f'Najnižja validacijska napaka: {min(history["val_loss"]):.4f} v epohi {best_epoch}')
for a, b in ((401, 500), (901, 1000)):
    print(f'povprečje epoh {a}–{b}: učna napaka {np.mean(history["train_loss"][a-1:b]):.4f}, val. napaka {np.mean(history["val_loss"][a-1:b]):.4f}')
```

- Napaka najhitreje pada v prvih 100 epohah, nato počasneje. Že po 50 epohah je validacijska napaka 0,172, kar potrjuje namig iz navodil, da so takrat rezultati že uporabni.
- Povprečna validacijska napaka pade z 0,1452 (epohe 401–500) na 0,1389 (epohe 901–1000). Mreža se torej ob koncu še vedno malo izboljšuje.
- Validacijska napaka je skoraj ves čas (v 975 od 1000 epoh) malo **nižja** od učne, zato ni znakov prekomernega prileganja. Možna razloga sta dva: učna napaka je povprečje med epoho, ko se uteži še spreminjajo in BatchNorm uporablja statistiko posameznega paketa, validacijske fotografije pa so lahko tudi nekoliko lažje.
- Učna krivulja bolj niha, ker so v vsaki epohi druge slike, validacijske pa so vedno iste.

## 5 Testiranje

Vse testne slike so izrezane iz 100 fotografij, ki jih mreža med učenjem ni videla. **Končni model** je tisti z najnižjo validacijsko napako, izbran torej brez testnih slik.

### 5.1 Deset umetnih slik

Za vsako sliko so prikazane izvorna slika, maskirana slika, maska in izhod nevronske mreže. Dodana je končna slika, pri kateri so iz mreže vzete samo luknje.

```python
model = load_model('models/model_best.pt', device)


@torch.no_grad()
def run(model, masked, mask):
    """Izhod mreže za en primer (3, V, Š)."""
    return model(masked[None].to(device), mask[None].to(device))[0][0].cpu()


def show_results(indices):
    _, axes = plt.subplots(len(indices), 5, figsize=(15, 3.1 * len(indices)), squeeze=False)
    for r, i in enumerate(indices):
        image, masked, mask = test_dataset[i]
        out = run(model, masked, mask)
        show_row(axes[r], [image, masked, mask, out, composite(image, out, mask)],
                 ['izvorna slika', 'maskirana slika', 'maska', 'izhod NM', 'končna slika'] if r == 0 else None)
    plt.tight_layout(); plt.show()

show_results(range(5))
show_results(range(5, 10))
```

- Na gladkih površinah (temna stena na sliki 1, kožuh na sliki 8, nebo na sliki 9) v končni sliki črt skoraj ni več videti.
- Mreža nadaljuje večje robove, na primer meje med listi na sliki 2. Pri široki luknji rob ni več raven: spodnji rob table na sliki 4 je nazobčan.
- Drobna tekstura (ornament na sliki 1, listje na sliki 3, kamen na sliki 7) je v luknjah zglajena. Izgubljenih številk „1000 €“ na sliki 4 mreža ne more uganiti.
- V stolpcu *izhod NM* ima okolica lukenj napačne barve. To je pričakovano, saj izguba upošteva samo luknje. Piksli znotraj lukenj pa imajo prave barve, zato se v končni sliki ujemajo z okolico.

### 5.2 Izbrane metrike

Vse tri metrike računamo **samo v luknjah**. Na celi sliki bi bili rezultati videti precej boljši, ker je večina pikslov znanih.

| Metrika | Pomen | Boljše |
|---|---|---|
| L1 | povprečna absolutna razlika barv, enako kot pri učenju, a na kanal | manj |
| PSNR | $10\log_{10}(1/MSE)$ v decibelih, velike napake kaznuje močneje | več |
| SSIM | podobnost svetlosti, kontrasta in strukture v okolici piksla, največ 1 | več |

L1 in PSNR primerjata posamezne piksle, SSIM pa pove, ali je ohranjena tudi struktura (robovi, tekstura). Zato se dopolnjujejo.

```python
show_code(helper.calculate_l1)
show_code(helper.calculate_psnr)
show_code(helper.calculate_ssim)
```

### 5.3 Tisoč umetnih slik

Metrike izračunamo za vsako sliko posebej, nato povprečje in standardni odklon po vseh 1000 slikah. Za primerjavo so dodani:
- **povprečna barva**: luknja dobi povprečno barvo znanih pikslov,
- **OpenCV (Telea)**: klasični postopek brez učenja, ki luknjo polni od roba proti sredini (polmer 5 pikslov),
- modeli po različnem številu epoh.

```python
test_loader = DataLoader(test_dataset, batch_size=50)

methods = {'povprečna barva': helper.mean_color_method, 'OpenCV (Telea)': helper.opencv_method}
for e in (50, 100, 300, 500, 1000):
    methods[f'mreža po {e} epohah'] = helper.network_method(load_model(f'models/model_{e}.pt', device))
methods[f'**končni model (epoha {best_epoch})**'] = helper.network_method(model)

test_batches = list(test_loader)                                  # iste slike za vse metode
results = {name: evaluate(method, test_batches) for name, method in methods.items()}

display(Markdown(f'Povprečje ± standardni odklon, {N_TEST} testnih slik, samo luknje:\n\n| Metoda | L1 | PSNR [dB] | SSIM |\n|---|---|---|---|\n' + '\n'.join(
    f'| {name} | {v[:, 0].mean():.4f} ± {v[:, 0].std():.4f} | {v[:, 1].mean():.2f} ± {v[:, 1].std():.2f} | {v[:, 2].mean():.3f} ± {v[:, 2].std():.3f} |'.replace('.', ',')
    for name, v in results.items())))
```

```python
final, telea = results[f'**končni model (epoha {best_epoch})**'], results['OpenCV (Telea)']

_, axes = plt.subplots(1, 3, figsize=(17, 3.8))
for k, (ax, name) in enumerate(zip(axes, ['L1', 'PSNR [dB]', 'SSIM'])):
    bins = np.linspace(min(final[:, k].min(), telea[:, k].min()), max(final[:, k].max(), telea[:, k].max()), 40)
    ax.hist(telea[:, k], bins, alpha=0.5, color='tab:gray', label='OpenCV (Telea)')
    ax.hist(final[:, k], bins, alpha=0.6, color='tab:blue', label='mreža')
    ax.axvline(final[:, k].mean(), color='tab:red', label=f'povprečje mreže {final[:, k].mean():.3f}'.replace('.', ','))
    ax.set_title(name); ax.set_ylabel('število slik'); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.show()

print('Delež slik, na katerih je mreža boljša od OpenCV:')
for k, name in enumerate(METRICS):
    better = final[:, k] < telea[:, k] if name == 'L1' else final[:, k] > telea[:, k]
    print(f'  {name:5s} {better.mean():.1%}'.replace('.', ','))

masks = torch.cat([b[2] for b in test_batches])
unfilled = torch.cat([(final_mask(m) == 0).sum((1, 2, 3)) for m in masks.split(50)])
inner = torch.cat([(final_mask(m)[:, :, 1:-1, 1:-1] == 0).sum((1, 2, 3)) for m in masks.split(50)])
edge = (unfilled > inner).sum()                                   # nezapolnjeni piksli segajo do roba slike
print(f'Primeri z nezapolnjenim delom luknje: {(unfilled > 0).sum()} od {N_TEST}, od tega ob robu slike: {edge}')

# Količina podrobnosti: odklon razlike med sliko in zglajeno sliko na znanih pikslih ob luknji.
detail = []
for image, masked, mask in test_batches:
    for im, m in zip(image.numpy(), mask[:, 0].numpy()):
        ring = (cv2.dilate((1 - m).astype(np.uint8), np.ones((15, 15), np.uint8)) == 1) & (m == 1)
        detail.append((im - cv2.blur(im.transpose(1, 2, 0), (9, 9)).transpose(2, 0, 1))[:, ring].std())
detail = np.array(detail); q = np.quantile(detail, [0, .25, .5, .75, 1])
print('Povprečni PSNR glede na količino drobnih podrobnosti ob luknji:')
for k, name in enumerate(['najmanj', 'manj', 'več', 'največ']):
    s = (detail >= q[k]) & (detail <= q[k + 1])
    print(f'  {name:8s} mreža {final[s, 1].mean():.2f} dB, OpenCV {telea[s, 1].mean():.2f} dB'.replace('.', ','))
```

- Končni model je v povprečju boljši od OpenCV po **vseh treh metrikah** in na približno 80 % slik. Prednost ni velika (PSNR 25,69 proti 25,06 dB), je pa mreža zelo majhna, luknje pa ozke, kar je za klasični postopek ugodno.
- Po 50 in 100 epohah je bila mreža slabša od OpenCV po vseh treh metrikah. Po PSNR je bila slabša še po 300 in 500 epohah, boljša pa je po 1000. Dolgo učenje je bilo torej potrebno.
- Na četrtini slik z najmanj podrobnostmi je boljši OpenCV (36,27 proti 35,63 dB). Za gladko površino je razširjanje barve z roba skoraj popolna rešitev. Na ostalih treh četrtinah je boljša mreža.
- **Standardni odklon je velik**, ker so slike različno težke: od gladkega neba (nad 40 dB) do vej in listja (pod 15 dB).
- Model po 1000 epohah in končni model sta praktično enaka. Izbran je po validacijski napaki, ne po testu.
- Pri 11 od 1000 slik ostane majhen del luknje nezapolnjen. Pri desetih je to tik ob robu slike, kjer znani piksli pridejo samo z ene strani, pri eni pa v notranjosti, kjer je luknja preširoka.

### 5.4 Najslabši primeri

Spodaj so tri slike z najnižjim PSNR.

```python
worst = np.argsort(final[:, 1])[:3]
print('PSNR [dB]:', final[worst, 1].round(2))
show_results(worst)
```

Vse tri slike prikazujejo **tanke veje ali liste pred svetlim nebom**. Sosednji piksli so izmenično temni in svetli, zato je že majhen premik veje velika napaka. Mreža nariše zamegljeno mešanico obeh barv, kar je pri izgubi L1 pričakovano: če pravega odgovora ne pozna, je najvarnejša vrednost na sredini možnih odgovorov (mediana).

## 6 Dodatni preizkus na lastnih fotografijah

Navodila tega ne zahtevajo. Zanima nas, ali mreža deluje tudi na slikah drugega izvora in drugačne velikosti. Na vsako fotografijo narišemo tri naključne lomljene črte enake debeline kot pri učenju. Zadnja slika ni fotografija, ampak digitalna grafika.

Mreža ima samo konvolucije, zato sprejme poljubno velikost. Stranici dopolnimo do večkratnika 8, dodani rob pa ima masko 0, zato ga delna konvolucija ne upošteva.

```python
show_code(inpaint)


def photo_example(path, seed, n_lines=3):
    """Vrne (fotografija, maska, maskirana, izhod mreže, končna slika), vrednosti med 0 in 1."""
    photo = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    rng = np.random.default_rng(seed)
    mask = np.min([ds.random_mask(*photo.shape[:2], rng) for _ in range(n_lines)], axis=0)
    out, final_img = inpaint(model, photo, mask)
    return photo / 255, mask, ds.apply_mask(photo / 255, mask), out, final_img


PHOTOS = ['knjigi_umorke', 'skatla_crochet', 'trgovina_mercator', 'bozicna_srecka']
photo_rows = []
for seed, name in enumerate(PHOTOS):
    photo, mask, masked, out, final_img = photo_example(f'slike/{name}.png', seed)
    _, axes = plt.subplots(1, 4, figsize=(20, 5))
    show_row(axes, [photo, masked, out, final_img], [name, 'maskirana slika', 'izhod NM', 'končna slika'])
    plt.tight_layout(); plt.show()
    a = helper.calculate_metrics(final_img.astype(np.float64), photo, mask)
    b = helper.calculate_metrics(helper.inpaint_opencv(masked, mask).astype(np.float64), photo, mask)
    photo_rows.append(f'| {name} | {a[0]:.4f} | {a[1]:.2f} | {a[2]:.3f} | {b[1]:.2f} | {b[2]:.3f} |'.replace('.', ','))
display(Markdown('| fotografija | L1 | PSNR [dB] | SSIM | OpenCV PSNR [dB] | OpenCV SSIM |\n|---|---|---|---|---|---|\n' + '\n'.join(photo_rows)))
```

Povečan izsek pokaže, kaj mreža zapolni dobro in kaj ne:

```python
_, axes = plt.subplots(2, 4, figsize=(16, 8))
for col, name in enumerate(PHOTOS):
    photo, mask, masked, out, final_img = photo_example(f'slike/{name}.png', col)
    # Izsek 140 x 140, v katerem je največ luknje.
    density = cv2.boxFilter(1.0 - mask, -1, (140, 140))
    half = 70
    y, x = np.unravel_index(np.argmax(density[half:-half, half:-half]), (mask.shape[0] - 2 * half, mask.shape[1] - 2 * half))
    show_row(axes[:, col], [masked[y:y + 140, x:x + 140], final_img[y:y + 140, x:x + 140]], [name, 'končna slika'])
plt.tight_layout(); plt.show()
```

- Mreža deluje tudi na slikah drugega izvora in velikosti. Po PSNR in SSIM je na vseh štirih nekoliko boljša od OpenCV. Štiri slike so premalo za splošen sklep, kažejo pa enako smer kot test na 1000 slikah.
- Najbolje je zapolnjena **škatla** (26,02 dB), kjer so površine večinoma gladke. Ob robu kapuce se vidi, da je rob pravilno povezan, pletenina pa je zglajena.
- Najslabši sta **knjigi** (14,79 dB) in **trgovina** (16,94 dB). Obe imata veliko ostrih prehodov med temnim in svetlim. Pri knjigah so črte blizu skupaj, zato ostane na enem križišču majhen siv, nezapolnjen del.
- **Prekritega besedila mreža ne obnovi.** Deli črk v naslovu UMORKE in v napisu „PODRGNI IN PREIZKUSI SREČO“ so zabrisani. Mreža nadaljuje barve in robove, ne pozna pa črk.
- Na **božični srečki** je rdeča površina lepo zapolnjena, zvezdice pa v luknjah manjkajo.

## 7 Zaključek

- Narejena je zmanjšana mreža U-Net z delno konvolucijo (427.875 parametrov) po shemi iz navodil. Učila se je 1000 epoh po 1024 novih slik.
- Na 1000 testnih slikah doseže v luknjah **L1 0,0444 ± 0,0316, PSNR 25,69 ± 7,11 dB in SSIM 0,691 ± 0,175**. V povprečju je malo boljša od klasičnega postopka OpenCV.
- Dobro zapolni gladke površine in večje robove. Drobno teksturo zgladi, besedila ne obnovi.

**Omejitve:**
- v notranjosti slike mreža vedno zapre le luknje, široke do 24 pikslov, tik ob robu pa le do približno 8,
- preizkušene so samo luknje v obliki črt, debelih 6–12 pikslov; za večje madeže rezultati ne veljajo,
- metrike primerjajo z izvirnikom, čeprav je možnih več smiselnih doslikav.

**Možne izboljšave:** globlja mreža, ki bi zaprla širše luknje in videla več okolice, dodatne izgube iz članka (*perceptual*, *style*, *total variation*) za ostrejšo teksturo ter daljše učenje, saj je napaka ob koncu še padala.
