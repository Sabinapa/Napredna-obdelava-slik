# Semantična segmentacija besedila z mrežo U-Net

**Sabina Paurič** – Napredna uporaba slik, vaja 2

Cilj naloge je mreža, ki za **vsak piksel** barvne slike pove, ali pripada besedilu (1) ali ozadju (0). Uči se na umetno generiranih slikah z besedilom, uporabna pa mora biti tudi na pravih fotografijah.

Poročilo sledi navodilom:
1. podatkovna zbirka DIV2K,
2. generiranje umetnih slik in augmentacija,
3. nevronska mreža,
4. učenje,
5. testiranje na 1000 umetnih slikah (IoU in Dice),
6. preizkus na fotografijah z besedilom,
7. zaključek.

Zaledne funkcije so v ločenih datotekah:

| Datoteka | Vsebina |
|---|---|
| `dataset.py` | nalaganje fotografij, izpis besedila, augmentacija, generator slik |
| `neural_network.py` | mreža U-Net, učenje z validacijo, uporaba na poljubni sliki |
| `helper.py` | metriki IoU in Dice, ovrednotenje |
| `train.py` | zagon celotnega učenja (1000 epoh) |

```python
import inspect
import json
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchinfo
from IPython.display import Markdown, display
from torch.utils.data import DataLoader

import dataset as ds
import train as tr
from dataset import data_generator, load_dataset
from helper import calculate_dice_coeff, calculate_iou, calculate_pixel_accuracy, evaluate
from neural_network import UNet, load_model, nn_train, predict

# Slike v zvezku shranimo kot JPEG, da datoteka za oddajo ni prevelika.
%config InlineBackend.figure_formats = ['jpeg']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Naprava:', device)


def show_code(obj):
    """Izpiše izvorno kodo funkcije ali razreda iz .py datoteke, da je vidna tudi v poročilu."""
    display(Markdown(f'```python\n{inspect.getsource(obj)}\n```'))
```

## 1 Podatkovna zbirka DIV2K

DIV2K vsebuje 800 učnih in 100 validacijskih fotografij visoke ločljivosti. Uporabimo jih kot ozadje in kot teksturo črk.

Fotografije razdelimo tako, da **nobena ni v dveh množicah**. Če bi mreža pri testu videla ista ozadja kot pri učenju, bi bila ocena preveč optimistična.

```python
sets = {
    'učna':         load_dataset('datasets/DIV2K/train/', 0, ds.N_TRAIN_PHOTOS),   # prvih 700
    'validacijska': load_dataset('datasets/DIV2K/val/'),                           # 100
    'testna':       load_dataset('datasets/DIV2K/train/', ds.N_TRAIN_PHOTOS),      # zadnjih 100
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

## 2 Generiranje umetnih slik

### 2.1 Postopek

Ena slika nastane v petih korakih:

1. **Ozadje B:** naključen izrez 512 × 512 iz naključne fotografije.
2. **Maska M:** na črno sliko izpišemo naključno besedilo (male in velike črke, števke, presledki) z naključno pisavo, velikostjo in debelino. Robovi so mehki (*anti-aliasing*), zato ima maska tudi vrednosti med 0 in 1.
3. **Tekstura F:** izrez iz **druge** fotografije. V polovici primerov je to majhen povečan izsek, zato so črke skoraj enobarvne, kot je pri napisih običajno. Sliko sestavimo z linearno interpolacijo $I = (1 - M)\cdot B + M\cdot F$.
4. **Augmentacija:** sliko in masko enako zavrtimo, skaliramo in včasih zrcalimo, nato obdržimo sredino 256 × 256.
5. **Učinki kamere:** sprememba svetlosti, neostrina, šum in stiskanje JPEG (poglavje 2.4).

Pisave so iz dveh virov: OpenCV (`cv.putText`, pisave Hershey) in pisave TrueType (Arial, Times, Impact …). Pisave Hershey so sestavljene iz črt, TrueType pa so take kot na pravih napisih, zato mreža vidi obe vrsti črk.

Spodaj so vmesni rezultati prvih štirih korakov, izračunani z istimi funkcijami, kot jih uporablja generator.

```python
rng = np.random.default_rng(21)
canvas, size = 512, 256
imgs = sets['učna']

angle, scale, flip_h, flip_v = 12, 1.0, False, False                 # za prikaz izberemo znane parametre
i, j = rng.choice(len(imgs), 2, replace=False)                       # dve različni fotografiji
B = ds.random_crop(imgs[i], canvas, canvas, rng)
F = ds.random_crop(imgs[j], canvas, canvas, rng)
mask = ds.random_text_mask(canvas, scale, rng)                       # 0..255, mehki robovi
M = mask[..., None].astype(np.float32) / 255

I = ((1 - M) * B + M * F).round().astype(np.uint8)                   # linearna interpolacija

A = ds.augment_matrix(canvas, size, angle, scale, flip_h, flip_v)
I_aug = cv2.warpAffine(I, A, (size, size))
M_aug = cv2.warpAffine(mask, A, (size, size)) >= 128                 # ciljna maska je binarna

_, axes = plt.subplots(1, 6, figsize=(18, 3.5))
for ax, im, t in zip(axes, [B, mask, F, I, I_aug, M_aug],
                     ['1. ozadje B\n512 × 512', '2. maska M\n512 × 512', '3. tekstura F\n512 × 512',
                      'I = (1 − M)·B + M·F\n512 × 512', '4. po augmentaciji: vhod\n256 × 256', 'ciljna maska\n256 × 256']):
    ax.imshow(im, cmap='gray'); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.show()
```

### 2.2 Mehki robovi

Če bi piksle besedila samo prekopirali tam, kjer je maska večja od praga, bi bili robovi nazobčani. Na pravih fotografijah takih robov ni, zato bi mreža na njih delovala slabše. Primerjava povečanega izseka:

```python
ys, xs = np.nonzero(mask > 128)
y0, x0 = max(ys.min() - 4, 0), max(xs.min() - 4, 0)
crop = np.s_[y0:y0 + 48, x0:x0 + 48]
hard = np.where(M >= 0.5, F, B)                                      # brez interpolacije

_, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, im, t in zip(axes, [mask, hard, I],
                     ['maska z mehkimi robovi', 'oster prenos pikslov', 'linearna interpolacija (uporabljeno)']):
    ax.imshow(im[crop], cmap='gray', interpolation='nearest'); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.show()
```

### 2.3 Augmentacija brez črnih robov

Pri rotaciji slike 256 × 256 bi v kote prišli črni piksli. Zato delamo na platnu 512 × 512 in obdržimo samo sredino. Oglišče izreza je od središča oddaljeno $128\sqrt{2} \approx 181$ pikslov, platno pa sega vsaj 256 pikslov daleč. Pri poljubnem kotu je zato dovolj, da je faktor skaliranja vsaj $181/256 \approx 0{,}707$. Uporabljeni razpon je od 0,72 do 1,4.

| Augmentacija | Vrednosti |
|---|---|
| rotacija | 85 % slik: od −15° do 15°, 15 % slik: poljuben kot |
| skaliranje | od 0,72 do 1,4 |
| vodoravna preslikava | verjetnost 10 % |
| navpična preslikava | verjetnost 10 % |

Velike rotacije in preslikave so redkejše, ker je večina besedila na fotografijah skoraj vodoravna in ni zrcaljena.

```python
small = cv2.resize(I, (256, 256), interpolation=cv2.INTER_AREA)
R = cv2.getRotationMatrix2D((127.5, 127.5), 35, 1.0)
naive = cv2.warpAffine(small, R, (256, 256))                          # rotacija slike 256 x 256

_, axes = plt.subplots(1, 5, figsize=(17, 3.8))
axes[0].imshow(naive); axes[0].set_title('neposredna rotacija 256 × 256\n(črni koti)')
for ax, p in zip(axes[1:], [(35, 1.0, False, False), (0, 0.72, False, False), (0, 1.4, False, False), (0, 1.0, True, False)]):
    ax.imshow(cv2.warpAffine(I, ds.augment_matrix(canvas, size, *p), (size, size)))
    ax.set_title(f'512 → 256: kot {p[0]}°, skala {p[1]}\nvod. preslikava: {"da" if p[2] else "ne"}')
for ax in axes: ax.axis('off')
plt.tight_layout(); plt.show()
```

### 2.4 Učinki kamere

Navodila kot primere augmentacije navajajo geometrijske spremembe. Dodane so še spremembe, ki jih na pravi fotografiji povzročita kamera in shranjevanje. Veljajo za **celo** sliko, maska pa ostane enaka.

| Učinek | Verjetnost | Vrednosti |
|---|---|---|
| svetlost in kontrast | 50 % | faktor kontrasta 0,6–1,3, premik do ±30 |
| neostrina (Gaussov filter) | 60 % | σ od 0,3 do 1,8 |
| šum | 40 % | standardni odklon od 1 do 10 |
| stiskanje JPEG | 50 % | kakovost od 40 do 95 |

Razlog za ta korak je bil poskus: model, naučen brez njega, je na umetnih slikah deloval odlično, na fotografijah pa skoraj ni našel besedila. Primerjava je v poglavju 6.

```python
rng = np.random.default_rng(4)
_, axes = plt.subplots(1, 6, figsize=(18, 3.5))
axes[0].imshow(I_aug); axes[0].set_title('brez učinkov')
for ax in axes[1:]:
    ax.imshow(ds.camera_effects(I_aug, rng)); ax.set_title('naključni učinki')
for ax in axes: ax.axis('off')
plt.tight_layout(); plt.show()
```

### 2.5 Lastnosti generiranih slik

Učne slike so v vsaki epohi **nove**, validacijske in testne pa vedno iste (določene s semenom), da so rezultati med epohami in modeli primerljivi.

```python
IMG_SIZE, BATCH = tr.IMG_SIZE, tr.BATCH_SIZE
N_TEST, TEST_SEED = 1000, 2

test_dataset = data_generator(sets['testna'], IMG_SIZE, N_TEST, seed=TEST_SEED)
train_dataset = data_generator(sets['učna'], IMG_SIZE, tr.N_TRAIN, seed=tr.TRAIN_SEED, p_empty=tr.P_EMPTY)

x, y = train_dataset[0]
print('vhod: ', tuple(x.shape), x.dtype, f'vrednosti [{x.min():.2f}, {x.max():.2f}]')
print('maska:', tuple(y.shape), y.dtype, 'vrednosti', y.unique().tolist())

display(Markdown(f"""
| Lastnost | Vrednost |
|---|---|
| širina slik | {IMG_SIZE} |
| višina slik | {IMG_SIZE} |
| število učnih slik | {tr.N_TRAIN} na epoho, v 1000 epohah {f'{tr.N_TRAIN * 1000:,}'.replace(',', '.')} različnih |
| število validacijskih slik | {tr.N_VAL} na epoho |
| število testnih slik | {N_TEST} |
| višina velikih črk | približno {ds.TEXT_HEIGHT[0]}–{ds.TEXT_HEIGHT[1]} pikslov |
| število pisav | {len(ds.HERSHEY_FONTS)} Hershey + {len(ds.TRUETYPE_FONTS)} TrueType |
| učne slike brez besedila | {100 * tr.P_EMPTY:.0f} % |
"""))
```

### 2.6 Primeri učnih slik

Zgoraj je vhod mreže, spodaj ciljna maska.

```python
def show_pairs(dataset, indices):
    _, axes = plt.subplots(2, len(indices), figsize=(2.4 * len(indices), 5))
    for col, i in enumerate(indices):
        x, y = dataset[i]
        axes[0, col].imshow(x.permute(1, 2, 0)); axes[1, col].imshow(y[0], cmap='gray')
        axes[0, col].axis('off'); axes[1, col].axis('off')
    plt.tight_layout(); plt.show()

show_pairs(train_dataset, range(0, 8))
show_pairs(train_dataset, range(8, 16))
```

Slike so raznolike po velikosti, pisavi, debelini, kotu in barvah. Pri nekaterih je tekstura črk zelo podobna ozadju. Take črke so težko vidne tudi človeku, zato popolnega rezultata ni mogoče pričakovati.

Glavni del generatorja:

```python
show_code(ds.TextSegmentationDataset.__getitem__)
show_code(ds.random_text_mask)
show_code(ds.camera_effects)
```

## 3 Nevronska mreža

Mreža je zmanjšana različica U-Net:

- **Pot navzdol (Down):** dvakrat konvolucija 3 × 3 → BatchNorm → ReLU, nato MaxPool 2 × 2. Slika je vsakič pol manjša, kanalov je več (32, 64, 128). Mreža tako vidi vedno širšo okolico.
- **Dno:** dve konvoluciji s 256 filtri na sliki 32 × 32.
- **Pot navzgor (Up):** ConvTranspose2d 2 × 2 sliko podvoji, nato ji dodamo (konkateniramo) vrednosti iz Down bloka z enakim številom filtrov, sledita dve konvoluciji.
- **Izhod:** konvolucija 1 × 1 z enim filtrom.

**Preskočne povezave** vrnejo natančen položaj robov, ki se pri zmanjševanju izgubi. Vzamemo jih pred slojem MaxPool. **Padding 1** pri jedru 3 × 3 ohrani širino in višino.

Uporabljen je 3. način iz navodil: mreža vrne *logite* (poljubna števila), sigmoida pa je vključena v funkcijo izgube `BCEWithLogitsLoss`, kar je numerično stabilnejše.

```python
import neural_network as net

for cls in (net.Two_Conv2dBatchNorm2dReLU, net.DownBlock, net.UpBlock, net.UNet):
    show_code(cls)
```

```python
model = UNet(3, 1, 32)
print(torchinfo.summary(model, (1, 3, IMG_SIZE, IMG_SIZE), depth=5, device='cpu'))
```

Velikosti izhodov se ujemajo s shemo iz navodil: preskočne povezave imajo 32 × 256 × 256, 64 × 128 × 128 in 128 × 64 × 64, dno 256 × 32 × 32, izhod pa 1 × 256 × 256.

## 4 Učenje

### 4.1 Parametri

```python
display(Markdown(f"""
| Parameter | Vrednost |
|---|---|
| optimizacijski algoritem | Adam |
| hitrost učenja | {tr.LR} (stalna) |
| metrika izgube | Binary Cross-Entropy with Logits |
| število epoh | 1000 |
| velikost paketa (batch) | {tr.BATCH_SIZE} |
| širina × višina slik | {tr.IMG_SIZE} × {tr.IMG_SIZE} |
| število učnih slik na epoho | {tr.N_TRAIN} (vsako epoho nove) |
| število validacijskih slik na epoho | {tr.N_VAL} |
| število korakov optimizacije | {f'{1000 * tr.N_TRAIN // tr.BATCH_SIZE:,}'.replace(',', '.')} |
| natančnost računanja | mešana (float16/float32) na grafični kartici |
"""))
```

Celotno učenje izvede `python train.py`, ki po vsaki epohi izvede validacijo in shrani stanje. Zvezek naloži shranjeno zgodovino in modele. Koda, ki v zvezku požene enako učenje, je spodaj. Privzeto je izklopljena, ker traja več kot uro.

```python
RUN_TRAINING = False

if RUN_TRAINING:
    torch.manual_seed(0)
    train_loader, val_loader = tr.make_loaders(workers=4)
    model = UNet(3, 1, 32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tr.LR)
    loss_fn = nn.BCEWithLogitsLoss()
    history = {}
    nn_train(model, train_loader, val_loader, 1000, optimizer, loss_fn, history, out_dir='models/ponovno')   # shranjenih modelov ne prepišemo

show_code(nn_train)
```

### 4.2 Potek učenja

```python
history = json.load(open('models/history.json'))
epochs = np.arange(1, len(history['train_loss']) + 1)


def smooth(v, k=15):
    """Drseče povprečje, da je trend viden tudi pri nihanju med epohami."""
    v = np.pad(v, k // 2, mode='edge')
    return np.convolve(v, np.ones(k) / k, mode='valid')


_, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, keys, title in [(axes[0], [('train_loss', 'učna'), ('val_loss', 'validacijska')], 'Napaka (loss, val loss)'),
                        (axes[1], [('train_acc', 'učna'), ('val_acc', 'validacijska')], 'Natančnost (delež pravilnih pikslov)'),
                        (axes[2], [('val_iou', 'validacijska')], 'IoU na validacijski množici')]:
    for (key, label), color in zip(keys, ['tab:blue', 'tab:orange'] if len(keys) == 2 else ['tab:orange']):
        ax.plot(epochs, history[key], color=color, alpha=0.25)
        ax.plot(epochs, smooth(history[key]), color=color, label=label)
    ax.set_title(title); ax.set_xlabel('epoha'); ax.grid(alpha=0.3); ax.legend()
# Posamezni skoki validacije na začetku bi stisnili graf, zato os y omejimo.
axes[0].set_ylim(0, 0.5); axes[1].set_ylim(0.9, 1)
plt.tight_layout(); plt.show()

best_epoch = int(np.argmin(history['val_loss'])) + 1
display(Markdown('| epoha | učna napaka | val. napaka | učna natančnost | val. natančnost | val. IoU |\n|---|---|---|---|---|---|\n' + '\n'.join(
    f"| {e} | {history['train_loss'][e-1]:.4f} | {history['val_loss'][e-1]:.4f} | {history['train_acc'][e-1]:.4f} | "
    f"{history['val_acc'][e-1]:.4f} | {history['val_iou'][e-1]:.3f} |" for e in (1, 10, 100, 300, 500, 1000)).replace('.', ',')))
print(f'Najnižja validacijska napaka: {min(history["val_loss"]):.4f} v epohi {best_epoch}')
```

**Razlaga:**
- Validacijska natančnost je že na začetku približno 0,93, ker je približno 93 % pikslov ozadje. Mreža takrat besedila še skoraj ne najde (IoU blizu 0). Natančnost sama zato ni dovolj dobro merilo.
- Napaka najhitreje pada v prvih 100 epohah, nato vse počasneje. Povprečni validacijski IoU zraste z 0,73 v epohah 401–500 na 0,78 v epohah 901–1000.
- Učna in validacijska napaka sta skoraj enaki, zato ni znakov prekomernega prileganja. To je pričakovano, saj so učne slike v vsaki epohi nove.
- Krivulja se do konca še rahlo izboljšuje, zato bi daljše učenje verjetno prineslo še malo boljši rezultat.

## 5 Testiranje na 1000 umetnih slikah

### 5.1 Metriki

Naj bo $A$ množica pikslov, ki jih je mreža označila kot besedilo, $B$ pa pravi piksli besedila.

$$IoU = \frac{|A \cap B|}{|A \cup B|} \qquad Dice = \frac{2\,|A \cap B|}{|A| + |B|}$$

Obe sta med 0 (nič skupnega) in 1 (popolno ujemanje) in povezani z $Dice = \frac{2\,IoU}{1 + IoU}$. Izhod mreže pretvorimo s sigmoido v verjetnost in uporabimo prag 0,5.

```python
show_code(calculate_iou)
show_code(calculate_dice_coeff)
```

### 5.2 Rezultati

Metriki izračunamo za vsako sliko posebej, nato povprečje in standardni odklon po vseh 1000 slikah. Za primerjavo so dodani modeli po 100, 300, 500 in 1000 epohah. **Končni model** je tisti z najnižjo validacijsko napako, izbran torej brez testnih slik.

```python
test_loader = DataLoader(test_dataset, batch_size=BATCH)

results = {}
for name in ['100', '300', '500', '1000', 'best']:
    results[name] = [np.array(v) for v in evaluate(load_model(f'models/model_{name}.pt', device), test_loader, device)]

rows = []
for name, (iou, dice) in results.items():
    label = f'**končni model (epoha {best_epoch})**' if name == 'best' else f'po {name} epohah'
    rows.append(f'| {label} | {iou.mean():.3f} ± {iou.std():.3f} | {dice.mean():.3f} ± {dice.std():.3f} | {np.median(iou):.3f} |'.replace('.', ','))
display(Markdown(f'Povprečje ± standardni odklon, {len(iou)} testnih slik:\n\n'
                 '| Model | IoU | Dice | mediana IoU |\n|---|---|---|---|\n' + '\n'.join(rows)))

iou, dice = results['best']
model = load_model('models/model_best.pt', device)
```

```python
_, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, v, t in zip(axes, [iou, dice], ['IoU', 'Dice']):
    ax.hist(v, bins=40, range=(0, 1)); ax.axvline(v.mean(), color='tab:red', label=f'povprečje {v.mean():.3f}')
    ax.set_title(f'{t} končnega modela na {len(v)} testnih slikah'); ax.set_xlabel(t); ax.set_ylabel('število slik'); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

print(f'Slik z IoU > 0,9: {(iou > 0.9).mean():.1%}   |   slik z IoU < 0,5: {(iou < 0.5).mean():.1%}')

# Kontrast: razlika med povprečno barvo besedila in ozadja tik ob njem.
contrast = []
for i in range(N_TEST):
    x, y = test_dataset[i]
    t = y[0].numpy().astype(np.uint8)
    ring = cv2.dilate(t, np.ones((9, 9), np.uint8)) - t
    im = x.numpy()
    contrast.append(np.abs(im[:, t == 1].mean(1) - im[:, ring == 1].mean(1)).mean())
contrast = np.array(contrast)
q = np.quantile(contrast, [0, .25, .5, .75, 1])
print('Povprečni IoU glede na kontrast med črkami in okolico:')
for k, name in enumerate(['najnižji', 'nižji', 'višji', 'najvišji']):
    s = (contrast >= q[k]) & (contrast <= q[k + 1])
    print(f'  {name:9s} kontrast ({q[k]:.2f}–{q[k + 1]:.2f}): IoU = {iou[s].mean():.3f}')

# Lažne zaznave: slike brez besedila iz testnih fotografij, pravilna maska je povsem črna.
empty = data_generator(sets['testna'], IMG_SIZE, 300, seed=3, p_empty=1.0)
with torch.no_grad():
    false_px = np.concatenate([(model(x.to(device)) > 0).sum((1, 2, 3)).cpu().numpy() for x, _ in DataLoader(empty, batch_size=BATCH)])
print(f'Slike brez besedila: {(false_px > 0).mean():.1%} jih ima vsaj en napačno označen piksel, {(false_px > 150).mean():.1%} več kot 150')
```

### 5.3 Primeri

Prvih šest testnih slik (brez izbiranja) in primerjava modelov po različnem številu epoh:

```python
def show_results(indices, names=('100', '300', '1000', 'best')):
    models = {n: load_model(f'models/model_{n}.pt', device) for n in names}
    _, axes = plt.subplots(len(indices), 2 + len(names), figsize=(2.5 * (2 + len(names)), 2.7 * len(indices)), squeeze=False)
    for row, i in zip(axes, indices):
        x, y = test_dataset[int(i)]
        row[0].imshow(x.permute(1, 2, 0)); row[0].set_title(f'vhod (slika {i})', fontsize=9)
        row[1].imshow(y[0], cmap='gray', vmin=0, vmax=1); row[1].set_title('prava maska', fontsize=9)
        for ax, n in zip(row[2:], names):
            with torch.no_grad():
                out = torch.sigmoid(models[n](x[None].to(device)))[0].cpu() > 0.5
            ax.imshow(out[0], cmap='gray', vmin=0, vmax=1)
            ax.set_title(f'{"končni" if n == "best" else n + " epoh"}\nIoU {calculate_iou(out, y):.2f}, Dice {calculate_dice_coeff(out, y):.2f}', fontsize=9)
        for ax in row: ax.axis('off')
    plt.tight_layout(); plt.show()

show_results(range(6))
```

Štiri najslabše slike končnega modela:

```python
show_results(np.argsort(iou)[:4])
```

**Razlaga:**
- Končni model doseže povprečni **IoU 0,777** in **Dice 0,846**. Mediana IoU je višja (0,872), ker povprečje znižuje manjši del slabih slik.
- Pri 42,8 % slik je IoU nad 0,9, pri 13,5 % pa pod 0,5. Velik standardni odklon torej pomeni, da rezultat ni enako dober na vseh slikah.
- Z več epohami se rezultat izboljšuje. Modela iz epoh 988 in 1000 sta skoraj enaka: prvi ima nižjo validacijsko napako, drugi na testu za 0,004 višji IoU. Izbira ostane pri prvem, ker modela ne smemo izbirati po testnih slikah.
- **Kontrast** močno vpliva na rezultat: v četrtini slik z najnižjim kontrastom je IoU 0,618, v četrtini z najvišjim pa 0,895.
- Na treh od štirih najslabših slik so črke skoraj enake barve kot ozadje. Na sliki 212 je črka vidna, a majhna. Končni model jo zgreši, čeprav jo model po 1000 epohah delno najde.
- Vse testne slike vsebujejo besedilo, zato so lažne zaznave dodatno izmerjene na 300 slikah **brez besedila**. Pri 35,3 % slik mreža označi vsaj en piksel, pri 12,7 % pa več kot 150 pikslov.

## 6 Preizkus na fotografijah z besedilom

Prave maske za fotografije nimamo, zato rezultat ocenimo na pogled. Mreža ima samo konvolucije, zato sprejme poljubno velikost slike. Tretji stolpec prikazuje verjetnosti, četrti pa piksle z verjetnostjo nad 0,5, označene z rdečo na sivi sliki.

```python
def show_photo(path, crop=None, max_side=None, title=''):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    if crop is not None:
        y0, y1, x0, x1 = crop
        img = img[y0:y1, x0:x1]
    prob = predict(model, img, max_side=max_side)
    # Fotografijo pretvorimo v svetlejšo sivo, da se rdeča oznaka vidi tudi na rdečih napisih.
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    overlay = np.stack([gray // 2 + 110] * 3, axis=-1)
    overlay[prob > 0.5] = [220, 0, 0]
    h, w = img.shape[:2]
    _, axes = plt.subplots(1, 4, figsize=(20, 5 * h / w + 0.6))
    for ax, im, t in zip(axes, [img, prob > 0.5, prob, overlay],
                         [f'{title} ({w} × {h})', 'maska (prag 0,5)', 'verjetnost besedila', 'označeno besedilo']):
        ax.imshow(im, cmap='gray' if im.ndim == 2 else None, vmin=0, vmax=1 if im.ndim == 2 else 255)
        ax.set_title(t); ax.axis('off')
    plt.tight_layout(); plt.show()

show_photo('slike/knjigi_umorke.png', title='Fotografija 1: knjigi')
```

**Razlaga:** Mreža najde večino črk v obeh naslovih „UMORKE“, številko 2 in avtorja „G. T. KARBER“. Prva črka U je označena le delno, črka O pa je nepopolna. Podnaslova „REŠITE 100 UGANK Z UMORI“ ne najde. Napačno označi krajca klobukov, dele plaščev, vogala rdeče knjige in del vzorca na odeji. To so večinoma enobarvne ploskve z ostrim robom, ki so na majhnem območju podobne črkam.

```python
show_photo('slike/skatla_crochet.png', title='Fotografija 2: škatla')
```

**Razlaga:** Najbolje najde bel napis „MAKE AND COLLECT ALL 6!“ na modri podlagi. „MOKOJI“, „BLIND BOX“ in „CROCHET KIT“ najde delno, napis „MAKE YOUR OWN“ pa skoraj v celoti spregleda. Kontrast tega ne pojasni, saj ima najbolje najden napis celo manjši kontrast od drugih. „MAKE YOUR OWN“ in „MOKOJI“ imata obrobo, kakršne v učnih slikah ni bilo, za druga dva napisa pa vzroka iz tega poskusa ne poznamo. Napačno označi okrasne križce, ki so po velikosti in enotni barvi podobni črkam.

```python
show_photo('slike/trgovina_mercator.png', title='Fotografija 3: trgovina')
show_photo('slike/trgovina_mercator.png', crop=(60, 460, 0, 1250), title='Fotografija 3: izrez z napisi')
```

**Razlaga:** Napis „ZA VSAK OKUS“ je v večjem delu najden, prav tako navpični napis „Mercator“ na vratih. Od napisa „SLADKE DOBROTE“ so označeni samo delčki. Napisov na oddaljenih tablah in izdelkih večinoma ne najde, ker so drobni ali poševni. Nekaj polic in delov stropa označi po pomoti. Izrez da na istem delu podoben rezultat, ker je izhod piksla odvisen samo od njegove bližnje okolice.

### Dodatni primer: digitalna grafika

To ni fotografija, ampak posnetek zaslona. Dodana je, ker vsebuje črke s strešicami, ki jih v učnih slikah ni bilo.

```python
show_photo('slike/bozicna_srecka.png', title='Božična srečka')
```

**Razlaga:** Vsi glavni napisi so najdeni skoraj v celoti, tudi strešice so vsaj delno označene. Črke so enobarvne, ostre in dobro vidne. Drobnega napisa na znamki ne najde. Napačno so označeni deli črtastega okvirja, robovi rdečega polja, del znamke in sneg ob drevesih.

### Vpliv učinkov kamere

Mreža je bila naučena dvakrat z enakimi nastavitvami, prvič brez učinkov kamere in s teksturo vedno v izvirni velikosti, drugič z obema dopolnitvama. Primerjava na 1000 testnih slikah obeh vrst in na istih fotografijah:

```python
model_old = load_model('models/brez_ucinkov/model_best.pt', device)
plain_loader = DataLoader(data_generator(sets['testna'], IMG_SIZE, N_TEST, seed=TEST_SEED, effects=False), batch_size=BATCH)

rows = []
for name, m in [('učenje brez učinkov', model_old), ('učenje z učinki (končni model)', model)]:
    a, b = (np.array(evaluate(m, loader, device)[0]) for loader in (plain_loader, test_loader))
    rows.append(f'| {name} | {a.mean():.3f} ± {a.std():.3f} | {b.mean():.3f} ± {b.std():.3f} |'.replace('.', ','))
display(Markdown('| Model | IoU, test brez učinkov | IoU, test z učinki |\n|---|---|---|\n' + '\n'.join(rows)))

photos = [('slike/knjigi_umorke.png', None), ('slike/skatla_crochet.png', None), ('slike/trgovina_mercator.png', np.s_[60:460, 0:1250])]
fig, axes = plt.subplots(3, 3, figsize=(15, 11), height_ratios=[0.68, 1, 0.32])
for row, (path, crop) in zip(axes, photos):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = img if crop is None else img[crop]
    row[0].imshow(img); row[0].set_title('fotografija')
    for ax, m, t in [(row[1], model_old, 'učenje brez učinkov'), (row[2], model, 'učenje z učinki')]:
        ax.imshow(predict(m, img) > 0.5, cmap='gray', vmin=0, vmax=1); ax.set_title(t)
    for ax in row: ax.axis('off')
plt.tight_layout(); plt.show()
```

**Razlaga:**
- Prvi model je na slikah brez učinkov boljši (0,930 proti 0,820), na slikah z učinki pa skoraj odpove (0,220 proti 0,777). Na fotografijah najde le nekaj črk.
- Najverjetnejša razlaga je **bližnjica pri učenju**: umetno dodane črke so bile vedno podobno ostre, brez neostrine, šuma in stiskanja, zato se je mreža zanašala na ostrino robov namesto na obliko črk. Odličen rezultat na umetnih slikah torej še ne pomeni, da je mreža uporabna na fotografijah.
- Popravek ima ceno: končni model je slabši tudi na lažjih slikah brez učinkov (0,820 proti 0,930), na fotografijah pa označi več ozadja. Enako velika mreža se mora v enakem številu epoh naučiti težje naloge.
- Hkrati sta bili spremenjeni dve stvari (učinki kamere in tekstura črk), zato prispevek vsake posebej ni izmerjen.
- Fotografije niso bile uporabljene za učenje, so pa pokazale slabost prvega modela in vplivale na izbiro popravka. Zato niso povsem neodvisen test. Neodvisna ocena je rezultat na 1000 testnih slikah.

## 7 Zaključek

- Mreža U-Net z 1,93 milijona parametrov je bila naučena samo na umetnih slikah, 1000 epoh po 1024 novih slik.
- Na 1000 testnih slikah s fotografijami, ki jih pri učenju ni videla, doseže **IoU 0,777 ± 0,241** in **Dice 0,846 ± 0,211**.
- Na fotografijah najde večino velikih, kontrastnih napisov. Slabša je pri drobnem besedilu, nizkem kontrastu in okrašenih črkah, napačno pa označi nekatere oblike, podobne črkam.
- Delovanje na fotografijah se je izboljšalo samo s spremembo učnih podatkov, pri isti mreži.

**Omejitve:** Mreža za en piksel vidi le okolico približno 100 × 100 pikslov, zato pri zelo velikih črkah ne vidi cele črke. V učnih slikah ni perspektive, senc, obrob črk in znakov s strešicami.

**Možne izboljšave:** daljše učenje, globlja mreža s širšo okolico, več vrst besedila (obrobe, perspektiva, strešice), več slik brez besedila z motečimi oblikami in dodatek ročno označenih fotografij.
